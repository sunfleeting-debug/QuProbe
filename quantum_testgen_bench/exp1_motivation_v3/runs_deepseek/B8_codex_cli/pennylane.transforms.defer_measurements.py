"""Auto-generated pytest suite for pennylane.transforms.defer_measurements.

Deterministic, self-contained unit tests covering helpers, branches, edge
cases and error conditions of the installed module.
"""

import importlib

import numpy as np
import pytest

import pennylane as qp
from pennylane.measurements import CountsMP, MeasurementValue, ProbabilityMP, SampleMP
from pennylane.ops.mid_measure import MidMeasure
from pennylane.tape import QuantumScript

# Import the real installed module (the name is shadowed by the transform object
# in the ``pennylane.transforms`` namespace, so use importlib).
dm = importlib.import_module("pennylane.transforms.defer_measurements")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def make_tape(func):
    """Build a QuantumScript from a quantum function using the queuing API."""
    return qp.tape.make_qscript(func)()


def op_names(tape):
    return [type(op).__name__ for op in tape.operations]


def has_mid_measure(tape):
    return any(isinstance(op, MidMeasure) for op in tape.operations)


# ---------------------------------------------------------------------------
# null_postprocessing
# ---------------------------------------------------------------------------
class TestNullPostprocessing:
    def test_returns_first_element(self):
        assert dm.null_postprocessing([1, 2, 3]) == 1

    def test_returns_the_tape_object_itself(self):
        tape = QuantumScript([qp.Hadamard(0)], [qp.expval(qp.Z(0))])
        assert dm.null_postprocessing([tape]) is tape

    def test_single_element_list(self):
        assert dm.null_postprocessing(["only"]) == "only"


# ---------------------------------------------------------------------------
# module level objects
# ---------------------------------------------------------------------------
class TestModuleLevelObjects:
    def test_transform_is_a_transform_instance(self):
        from pennylane.transforms.core import Transform

        assert isinstance(dm.defer_measurements, Transform)

    def test_transform_is_the_public_pennylane_transform(self):
        assert dm.defer_measurements is qp.defer_measurements

    def test_plxpr_objects_consistency_with_jax_availability(self):
        try:
            import jax  # noqa: F401

            has_jax = True
        except ImportError:
            has_jax = False

        interp, fn = dm._get_plxpr_defer_measurements()
        if has_jax:
            assert interp is not None
            assert fn is not None
        else:
            assert interp is None
            assert fn is None
        # module level names must mirror the factory result
        assert dm.DeferMeasurementsInterpreter is interp
        assert dm.defer_measurements_plxpr_to_plxpr is fn

    def test_plxpr_factory_is_cached(self):
        first = dm._get_plxpr_defer_measurements()
        second = dm._get_plxpr_defer_measurements()
        assert first is second


# ---------------------------------------------------------------------------
# _check_tape_validity
# ---------------------------------------------------------------------------
class TestCheckTapeValidity:
    def test_valid_tape_passes(self):
        tape = QuantumScript([qp.Hadamard(0), qp.measure(0)], [qp.expval(qp.Z(0))])
        dm._check_tape_validity(tape)  # must not raise

    def test_cv_operation_raises(self):
        tape = QuantumScript([qp.Squeezing(0.1, 0.2, wires=0), qp.measure(0)],
                             [qp.expval(qp.Z(0))])
        with pytest.raises(ValueError, match="Continuous variable operations and observables"):
            dm._check_tape_validity(tape)

    def test_cv_observable_raises(self):
        tape = QuantumScript([qp.measure(0)], [qp.expval(qp.QuadOperator(0.2, wires=0))])
        with pytest.raises(ValueError, match="Continuous variable operations and observables"):
            dm._check_tape_validity(tape)

    def test_identity_observable_is_allowed(self):
        tape = QuantumScript([qp.measure(0)], [qp.expval(qp.Identity(wires=0))])
        dm._check_tape_validity(tape)  # must not raise

    @pytest.mark.parametrize(
        "cls_name, mp_factory",
        [
            ("CountsMP", qp.counts),
            ("ProbabilityMP", qp.probs),
            ("SampleMP", qp.sample),
        ],
    )
    def test_sampling_measurements_without_wires_raise(self, cls_name, mp_factory):
        tape = QuantumScript([qp.measure(0)], [mp_factory()])
        with pytest.raises(ValueError, match=cls_name):
            dm._check_tape_validity(tape)

    @pytest.mark.parametrize("mp", [qp.counts(wires=[0]), qp.probs(wires=[0]), qp.sample(wires=[0])])
    def test_sampling_measurements_with_wires_pass(self, mp):
        tape = QuantumScript([qp.measure(0)], [mp])
        dm._check_tape_validity(tape)  # must not raise

    @pytest.mark.parametrize("mp", [qp.counts(op=qp.Z(0)), qp.probs(op=qp.Z(0))])
    def test_sampling_measurements_with_observable_pass(self, mp):
        tape = QuantumScript([qp.measure(0)], [mp])
        dm._check_tape_validity(tape)  # must not raise

    def test_measurement_with_measurement_value_passes(self):
        def body():
            m0 = qp.measure(0)
            return qp.counts(m0)

        tape = make_tape(body)
        assert tape.measurements[0].mv is not None
        dm._check_tape_validity(tape)  # must not raise

    def test_state_measurement_raises(self):
        tape = QuantumScript([qp.measure(0)], [qp.state()])
        with pytest.raises(ValueError, match="Cannot use StateMP"):
            dm._check_tape_validity(tape)

    def test_broadcast_postselect_sample_raises(self):
        def body():
            qp.RX(np.array([0.1, 0.2]), 0)
            qp.measure(0, postselect=0)
            return qp.sample(wires=[0])

        tape = make_tape(body)
        assert tape.batch_size is not None
        with pytest.raises(ValueError, match="broadcasting"):
            dm._check_tape_validity(tape)

    def test_broadcast_without_postselect_does_not_raise(self):
        def body():
            qp.RX(np.array([0.1, 0.2]), 0)
            qp.measure(0)
            return qp.sample(wires=[0])

        dm._check_tape_validity(make_tape(body))  # must not raise


# ---------------------------------------------------------------------------
# _collect_mid_measure_info
# ---------------------------------------------------------------------------
class TestCollectMidMeasureInfo:
    def test_no_mid_measure(self):
        tape = QuantumScript([qp.Hadamard(0)], [qp.expval(qp.Z(0))])
        info = dm._collect_mid_measure_info(tape)
        assert info == ([], set(), False, False)

    def test_single_mid_measure_no_reuse(self):
        def body():
            m0 = qp.measure(0)
            return qp.expval(qp.Z(1))

        tape = make_tape(body)
        measured, reused, repeated, postselecting = dm._collect_mid_measure_info(tape)
        assert measured == [0]
        assert reused == set()
        assert repeated is False
        assert postselecting is False

    def test_reset_marks_wire_reused(self):
        def body():
            m0 = qp.measure(0, reset=True)
            return qp.expval(qp.Z(1))

        tape = make_tape(body)
        measured, reused, repeated, postselecting = dm._collect_mid_measure_info(tape)
        assert measured == [0]
        assert reused == {0}
        assert repeated is False
        assert postselecting is False

    def test_postselect_detected(self):
        def body():
            m0 = qp.measure(0, postselect=1)
            return qp.expval(qp.Z(1))

        tape = make_tape(body)
        _, _, _, postselecting = dm._collect_mid_measure_info(tape)
        assert postselecting is True

    def test_repeated_measurement_same_wire(self):
        def body():
            m0 = qp.measure(0)
            m1 = qp.measure(0)
            return qp.expval(qp.Z(1))

        tape = make_tape(body)
        measured, _, repeated, _ = dm._collect_mid_measure_info(tape)
        assert measured == [0, 0]
        assert repeated is True

    def test_reuse_detected_from_later_operation(self):
        def body():
            m0 = qp.measure(0)
            qp.Hadamard(0)
            return qp.expval(qp.Z(0))

        tape = make_tape(body)
        _, reused, _, _ = dm._collect_mid_measure_info(tape)
        assert reused == {0}

    def test_returns_expected_types(self):
        def body():
            m0 = qp.measure(0)
            return qp.expval(qp.Z(0))

        measured, reused, repeated, postselecting = dm._collect_mid_measure_info(make_tape(body))
        assert isinstance(measured, list)
        assert isinstance(reused, set)
        assert isinstance(repeated, bool)
        assert isinstance(postselecting, bool)


# ---------------------------------------------------------------------------
# defer_measurements: identity behaviour
# ---------------------------------------------------------------------------
class TestDeferMeasurementsIdentity:
    def test_no_mid_measure_returns_tape_unchanged(self):
        tape = QuantumScript([qp.Hadamard(0), qp.CNOT([0, 1])], [qp.expval(qp.Z(0))])
        tapes, fn = dm.defer_measurements(tape)
        assert isinstance(tapes, (list, tuple))
        assert len(tapes) == 1
        assert tapes[0] is tape
        assert fn is dm.null_postprocessing

    def test_no_mid_measure_keeps_operations(self):
        tape = QuantumScript([qp.Hadamard(0)], [qp.expval(qp.Z(0))])
        tapes, _ = dm.defer_measurements(tape)
        assert tapes[0].operations == tape.operations

    def test_postprocessing_returns_single_result(self):
        tape = QuantumScript([qp.Hadamard(0)], [qp.expval(qp.Z(0))])
        _, fn = dm.defer_measurements(tape)
        assert fn([7]) == 7


# ---------------------------------------------------------------------------
# defer_measurements: core transformation
# ---------------------------------------------------------------------------
class TestDeferMeasurementsCore:
    def test_basic_conditional_becomes_controlled(self):
        def body():
            qp.RY(0.123, 0)
            qp.Hadamard(1)
            m0 = qp.measure(1)
            qp.cond(m0, qp.RY)(0.5, 0)
            return qp.expval(qp.Z(0))

        tapes, fn = dm.defer_measurements(make_tape(body))
        out = tapes[0]
        assert isinstance(out, QuantumScript)
        assert not has_mid_measure(out)
        assert fn is dm.null_postprocessing
        # RY controlled on mcm -> CRY on [1, 0]
        assert op_names(out) == ["RY", "Hadamard", "CRY"]
        cry = out.operations[-1]
        assert cry.wires.tolist() == [1, 0]

    def test_measurements_are_preserved(self):
        def body():
            m0 = qp.measure(0)
            qp.cond(m0, qp.RX)(0.3, 1)
            return qp.expval(qp.Z(1)), qp.probs(wires=[0])

        tape = make_tape(body)
        tapes, _ = dm.defer_measurements(tape)
        assert len(tapes[0].measurements) == len(tape.measurements)

    def test_no_reuse_uses_measured_wire_as_control(self):
        def body():
            m0 = qp.measure(0)
            qp.cond(m0, qp.RX)(0.3, 1)
            return qp.expval(qp.Z(1))

        tapes, _ = dm.defer_measurements(make_tape(body))
        op = tapes[0].operations[0]
        assert type(op).__name__ == "CRX"
        assert op.wires.tolist() == [0, 1]

    def test_reuse_allocates_auxiliary_wire_and_cnot(self):
        def body():
            qp.RY(0.3, 0)
            qp.CNOT([0, 1])
            m0 = qp.measure(1, reset=True)
            qp.cond(m0, qp.RY)(0.5, 0)
            qp.RX(0.7, 1)
            return qp.probs(wires=[0, 1])

        tapes, _ = dm.defer_measurements(make_tape(body))
        ops = tapes[0].operations
        names = op_names(tapes[0])
        assert names == ["RY", "CNOT", "CNOT", "CNOT", "CRY", "RX"]
        # storing CNOT then reset CNOT
        assert ops[2].wires.tolist() == [1, 2]
        assert ops[3].wires.tolist() == [2, 1]
        assert ops[4].wires.tolist() == [2, 0]

    def test_repeated_measurement_uses_distinct_auxiliary_wires(self):
        def body():
            m0 = qp.measure(0)
            m1 = qp.measure(0)
            qp.cond(m0, qp.RX)(0.1, 1)
            return qp.expval(qp.Z(0))

        tapes, _ = dm.defer_measurements(make_tape(body))
        ops = tapes[0].operations
        cnots = [o for o in ops if type(o).__name__ == "CNOT"]
        assert [c.wires.tolist() for c in cnots] == [[0, 2], [0, 3]]

    def test_postselect_adds_projector(self):
        def body():
            qp.Hadamard(0)
            m0 = qp.measure(0, postselect=1)
            qp.cond(m0, qp.RX)(0.3, 1)
            return qp.expval(qp.Z(1))

        tapes, _ = dm.defer_measurements(make_tape(body))
        projectors = [o for o in tapes[0].operations if isinstance(o, qp.Projector)]
        assert len(projectors) == 1
        assert projectors[0].wires.tolist() == [0]
        assert list(np.asarray(projectors[0].parameters[0])) == [1]

    def test_reset_postselect_one_uses_pauli_x(self):
        def body():
            qp.Hadamard(0)
            m0 = qp.measure(0, postselect=1, reset=True)
            qp.cond(m0, qp.RX)(0.3, 1)
            return qp.expval(qp.Z(1))

        tapes, _ = dm.defer_measurements(make_tape(body))
        ops = tapes[0].operations
        assert any(type(o).__name__ == "PauliX" for o in ops)
        assert not any(type(o).__name__ == "CNOT" and o.wires.tolist()[1] == 0 for o in ops)

    def test_reset_postselect_zero_skips_reset_gate(self):
        def body():
            qp.Hadamard(0)
            m0 = qp.measure(0, postselect=0, reset=True)
            qp.cond(m0, qp.RX)(0.3, 1)
            return qp.expval(qp.Z(1))

        tapes, _ = dm.defer_measurements(make_tape(body))
        # reset on |0> is a no-op, and the conditional never fires
        ops = tapes[0].operations
        assert type(ops[0]).__name__ == "Hadamard"
        assert isinstance(ops[1], qp.Projector)
        assert type(ops[2]).__name__ == "CNOT"
        assert len(ops) == 3

    def test_result_is_single_tape_list(self):
        def body():
            m0 = qp.measure(0)
            qp.cond(m0, qp.RX)(0.3, 1)
            return qp.expval(qp.Z(1))

        tapes, _ = dm.defer_measurements(make_tape(body))
        assert isinstance(tapes, (list, tuple))
        assert len(tapes) == 1


# ---------------------------------------------------------------------------
# reduce_postselected
# ---------------------------------------------------------------------------
class TestReducePostselected:
    @staticmethod
    def _three_mcm_body():
        def body():
            qp.RX(0.6, 0)
            qp.RX(0.6, 1)
            qp.RX(0.6, 2)
            m0 = qp.measure(0, postselect=0, reset=False)
            m1 = qp.measure(1, postselect=None, reset=True)
            m2 = qp.measure(2, postselect=1, reset=False)
            qp.cond(m0 + m1 + m2 == 1, qp.RX)(0.5, 3)
            return qp.expval(qp.Z(0) @ qp.Z(3))

        return make_tape(body)

    def test_reduce_gives_fewer_controlled_ops(self):
        tape = self._three_mcm_body()
        reduced, _ = dm.defer_measurements(tape, reduce_postselected=True)
        unreduced, _ = dm.defer_measurements(tape, reduce_postselected=False)

        def n_controlled(t):
            return sum("Controlled" in type(o).__name__ for o in t[0].operations)

        assert n_controlled(reduced) == 1
        assert n_controlled(unreduced) == 3

    def test_reduce_uses_fewer_control_wires(self):
        tape = self._three_mcm_body()
        reduced, _ = dm.defer_measurements(tape, reduce_postselected=True)
        unreduced, _ = dm.defer_measurements(tape, reduce_postselected=False)

        def controls(t):
            for o in t[0].operations:
                if "Controlled" in type(o).__name__:
                    return list(o.control_wires)
            return []

        assert len(controls(reduced)) == 1
        assert len(controls(unreduced)) == 3

    def test_default_is_reduce_true(self):
        tape = self._three_mcm_body()
        default, _ = dm.defer_measurements(tape)
        explicit, _ = dm.defer_measurements(tape, reduce_postselected=True)
        assert op_names(default[0]) == op_names(explicit[0])


# ---------------------------------------------------------------------------
# allow_postselect
# ---------------------------------------------------------------------------
class TestAllowPostselect:
    def _postselect_tape(self):
        def body():
            m0 = qp.measure(0, postselect=1)
            qp.cond(m0, qp.RX)(0.3, 1)
            return qp.expval(qp.Z(1))

        return make_tape(body)

    def test_disallowed_postselection_raises(self):
        with pytest.raises(ValueError, match="Postselection is not allowed"):
            dm.defer_measurements(self._postselect_tape(), allow_postselect=False)

    def test_allowed_postselection_does_not_raise(self):
        tapes, _ = dm.defer_measurements(self._postselect_tape(), allow_postselect=True)
        assert len(tapes) == 1

    def test_no_postselection_ignores_allow_postselect(self):
        def body():
            m0 = qp.measure(0)
            qp.cond(m0, qp.RX)(0.3, 1)
            return qp.expval(qp.Z(1))

        tapes, _ = dm.defer_measurements(make_tape(body), allow_postselect=False)
        assert len(tapes) == 1


# ---------------------------------------------------------------------------
# broadcasting
# ---------------------------------------------------------------------------
class TestBroadcasting:
    def test_broadcast_with_postselection_splits_tapes(self):
        def body():
            qp.RX(np.array([0.1, 0.2, 0.3]), 0)
            qp.measure(0, postselect=1)
            return qp.expval(qp.Z(0))

        tape = make_tape(body)
        assert tape.batch_size == 3
        tapes, fn = dm.defer_measurements(tape)
        assert len(tapes) == 3
        for t in tapes:
            assert t.batch_size is None
        assert callable(fn)

    def test_broadcast_without_postselection_keeps_single_tape(self):
        def body():
            qp.RX(np.array([0.1, 0.2]), 0)
            m0 = qp.measure(1)
            qp.cond(m0, qp.RX)(np.array([0.3, 0.4]), 0)
            return qp.expval(qp.Z(0))

        tape = make_tape(body)
        assert tape.batch_size == 2
        tapes, _ = dm.defer_measurements(tape)
        assert len(tapes) == 1
        assert tapes[0].batch_size == 2


# ---------------------------------------------------------------------------
# measurement values remapping
# ---------------------------------------------------------------------------
class TestMeasurementValueRemapping:
    def test_counts_with_mv_remaps_wire_and_keeps_all_outcomes(self):
        def body():
            qp.Hadamard(0)
            m0 = qp.measure(0)
            qp.Hadamard(0)
            return qp.counts(m0, all_outcomes=False)

        tape = make_tape(body)
        assert isinstance(tape.measurements[0], CountsMP)
        tapes, _ = dm.defer_measurements(tape)
        out_mp = tapes[0].measurements[0]
        assert isinstance(out_mp, CountsMP)
        assert out_mp.all_outcomes is False
        mvs = out_mp.mv.measurements if isinstance(out_mp.mv, MeasurementValue) else out_mp.mv
        assert [m.wires.tolist() for m in mvs] == [[1]]

    def test_counts_all_outcomes_true_preserved(self):
        def body():
            qp.Hadamard(0)
            m0 = qp.measure(0)
            qp.Hadamard(0)
            return qp.counts(m0, all_outcomes=True)

        tapes, _ = dm.defer_measurements(make_tape(body))
        assert tapes[0].measurements[0].all_outcomes is True

    def test_expectation_with_mv_remapped(self):
        def body():
            m0 = qp.measure(0)
            qp.Hadamard(0)
            return qp.expval(m0)

        tapes, _ = dm.defer_measurements(make_tape(body))
        out_mp = tapes[0].measurements[0]
        assert isinstance(out_mp.mv, MeasurementValue)
        assert out_mp.mv.measurements[0].wires.tolist() == [1]

    def test_list_of_mvs_remapped(self):
        def body():
            m0 = qp.measure(0)
            m1 = qp.measure(1)
            qp.Hadamard(0)
            qp.Hadamard(1)
            return qp.counts([m0, m1])

        tapes, _ = dm.defer_measurements(make_tape(body))
        out_mp = tapes[0].measurements[0]
        assert isinstance(out_mp.mv, list)
        assert [m.measurements[0].wires.tolist() for m in out_mp.mv] == [[2], [3]]

    def test_non_mv_measurements_are_unchanged(self):
        def body():
            m0 = qp.measure(0)
            qp.cond(m0, qp.RX)(0.3, 1)
            return qp.expval(qp.Z(1))

        tape = make_tape(body)
        tapes, _ = dm.defer_measurements(tape)
        assert tapes[0].measurements[0] is tape.measurements[0]


# ---------------------------------------------------------------------------
# _add_control_gate
# ---------------------------------------------------------------------------
class TestAddControlGate:
    @staticmethod
    def _conditional_op():
        def body():
            m0 = qp.measure(0)
            qp.cond(m0, qp.RX)(0.3, 2)
            return qp.expval(qp.Z(0))

        return make_tape(body).operations[-1]

    def test_reduce_true_produces_controlled_op(self):
        op = self._conditional_op()
        cw = {m.meas_uid: 5 for m in op.meas_val.measurements}
        result = dm._add_control_gate(op, cw, True)
        assert len(result) == 1
        assert type(result[0]).__name__ == "CRX"
        assert result[0].wires.tolist() == [5, 2]

    def test_reduce_false_produces_controlled_op(self):
        op = self._conditional_op()
        cw = {m.meas_uid: 5 for m in op.meas_val.measurements}
        result = dm._add_control_gate(op, cw, False)
        assert len(result) == 1
        assert type(result[0]).__name__ == "CRX"
        assert result[0].wires.tolist() == [5, 2]

    def test_all_postselected_returns_base_op(self):
        def body():
            qp.Hadamard(0)
            m0 = qp.measure(0, postselect=1)
            qp.cond(m0, qp.RX)(0.3, 1)
            return qp.expval(qp.Z(1))

        tape = make_tape(body)
        cond_op = tape.operations[-1]
        cw = {m.meas_uid: 0 for m in cond_op.meas_val.measurements}
        result = dm._add_control_gate(cond_op, cw, True)
        assert result == [cond_op.base]

    def test_returns_list(self):
        op = self._conditional_op()
        cw = {m.meas_uid: 5 for m in op.meas_val.measurements}
        assert isinstance(dm._add_control_gate(op, cw, True), list)


# ---------------------------------------------------------------------------
# end-to-end equivalence against native mid-circuit measurements
# ---------------------------------------------------------------------------
class TestEndToEndEquivalence:
    @pytest.mark.parametrize("x", [0.123, 0.7, 2.5, -1.1])
    def test_matches_native_mid_circuit_execution(self, x):
        def circ(p):
            qp.RY(p, 0)
            qp.Hadamard(1)
            m0 = qp.measure(1)
            qp.cond(m0, qp.RY)(p, 0)
            qp.RX(0.7, 1)
            return qp.expval(qp.Z(0) @ qp.Z(1))

        dev = qp.device("default.qubit", wires=3)
        raw = qp.QNode(circ, dev)(x)
        deferred = qp.QNode(qp.defer_measurements(circ), dev)(x)
        assert np.isclose(float(raw), float(deferred), atol=1e-8)

    @pytest.mark.parametrize("x", [0.2, 1.3])
    def test_matches_with_reset_and_reuse(self, x):
        def circ(p):
            qp.RY(p, 0)
            qp.CNOT([0, 1])
            m0 = qp.measure(1, reset=True)
            qp.cond(m0, qp.RY)(p, 0)
            qp.RX(0.4, 1)
            return qp.probs(wires=[0, 1])

        dev = qp.device("default.qubit", wires=3)
        raw = qp.QNode(circ, dev)(x)
        deferred = qp.QNode(qp.defer_measurements(circ), dev)(x)
        assert np.allclose(np.asarray(raw), np.asarray(deferred), atol=1e-8)

    def test_gradient_is_finite(self):
        def circ(p):
            qp.RY(p, 0)
            qp.Hadamard(1)
            m0 = qp.measure(1)
            qp.cond(m0, qp.RY)(p, 0)
            return qp.expval(qp.Z(0))

        from pennylane import numpy as pnp

        dev = qp.device("default.qubit", wires=2)
        node = qp.QNode(qp.defer_measurements(circ), dev, diff_method="parameter-shift")
        g = qp.grad(node)(pnp.array(0.4, requires_grad=True))
        assert np.isfinite(float(g))
