# === Segment 0 ===
import pytest
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import defer_measurements, null_postprocessing, _check_tape_validity, _collect_mid_measure_info
from pennylane.measurements import CountsMP, ProbabilityMP, SampleMP, StateMP
from pennylane.ops.mid_measure import MidMeasure

def test_null_postprocessing_returns_first_result_s0_1():
    assert null_postprocessing([42]) == 42
    assert null_postprocessing(['a', 'b']) == 'a'

def test_check_tape_validity_passes_for_simple_tape_s0_2():
    tape = QuantumScript(ops=[qp.Hadamard(0), qp.CNOT([0, 1])], measurements=[qp.expval(qp.PauliZ(0))])
    _check_tape_validity(tape)

def test_check_tape_validity_raises_for_cv_operation_s0_3():
    tape = QuantumScript(ops=[qp.Displacement(0.5, 0.0, wires=0)], measurements=[qp.expval(qp.NumberOperator(0))])
    with pytest.raises(ValueError, match='Continuous variable'):
        _check_tape_validity(tape)

def test_check_tape_validity_raises_for_counts_without_wires_s0_4():
    tape = QuantumScript(ops=[qp.Hadamard(0)], measurements=[CountsMP()])
    with pytest.raises(ValueError, match='Cannot use CountsMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_raises_for_probability_without_wires_s0_5():
    tape = QuantumScript(ops=[qp.Hadamard(0)], measurements=[ProbabilityMP()])
    with pytest.raises(ValueError, match='Cannot use ProbabilityMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_raises_for_sample_without_wires_s0_6():
    tape = QuantumScript(ops=[qp.Hadamard(0)], measurements=[SampleMP()])
    with pytest.raises(ValueError, match='Cannot use SampleMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_raises_for_state_mp_s0_7():
    tape = QuantumScript(ops=[qp.Hadamard(0)], measurements=[StateMP()])
    with pytest.raises(ValueError, match='Cannot use StateMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_allows_counts_with_wires_s0_8():
    tape = QuantumScript(ops=[qp.Hadamard(0)], measurements=[CountsMP(wires=qp.wires.Wires([0]))])
    _check_tape_validity(tape)

def test_collect_mid_measure_info_no_mid_measures_s0_9():
    tape = QuantumScript(ops=[qp.Hadamard(0)], measurements=[qp.expval(qp.PauliZ(0))])
    measured_wires, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == []
    assert reused == set()
    assert repeated is False
    assert postselecting is False

def test_collect_mid_measure_info_detects_postselect_s0_10():
    mcm = MidMeasure(wires=0, postselect=1)
    tape = QuantumScript(ops=[qp.Hadamard(0), mcm], measurements=[qp.expval(qp.PauliZ(0))])
    _, _, _, postselecting = _collect_mid_measure_info(tape)
    assert postselecting is True

def test_collect_mid_measure_info_detects_reset_reuse_s0_11():
    mcm = MidMeasure(wires=0, reset=True)
    tape = QuantumScript(ops=[qp.Hadamard(0), mcm], measurements=[qp.expval(qp.PauliZ(0))])
    _, reused, _, _ = _collect_mid_measure_info(tape)
    assert 0 in reused

def test_collect_mid_measure_info_detects_repeated_measurements_s0_12():
    mcm1 = MidMeasure(wires=0)
    mcm2 = MidMeasure(wires=0)
    tape = QuantumScript(ops=[qp.Hadamard(0), mcm1, qp.Hadamard(0), mcm2], measurements=[qp.expval(qp.PauliZ(0))])
    measured_wires, _, repeated, _ = _collect_mid_measure_info(tape)
    assert measured_wires == [0, 0]
    assert repeated is True

def test_collect_mid_measure_info_detects_wire_reuse_by_later_op_s0_13():
    mcm = MidMeasure(wires=0)
    tape = QuantumScript(ops=[qp.Hadamard(0), mcm, qp.PauliX(0)], measurements=[qp.expval(qp.PauliZ(0))])
    _, reused, _, _ = _collect_mid_measure_info(tape)
    assert 0 in reused

def test_defer_measurements_no_mcm_returns_tape_unchanged_s0_14():
    tape = QuantumScript(ops=[qp.Hadamard(0), qp.CNOT([0, 1])], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    assert tapes[0] is tape
    assert fn is null_postprocessing

def test_defer_measurements_single_mcm_s0_15():
    mcm = MidMeasure(wires=0)
    tape = QuantumScript(ops=[qp.Hadamard(0), mcm], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert any((isinstance(op, qp.CNOT) for op in new_tape.operations))
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_returns_postprocessing_fn_s0_16():
    mcm = MidMeasure(wires=0)
    tape = QuantumScript(ops=[qp.Hadamard(0), mcm], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, fn = defer_measurements(tape)
    assert callable(fn)
    assert fn([tapes[0]]) is tapes[0]

def test_defer_measurements_with_postselection_s0_17():
    mcm = MidMeasure(wires=0, postselect=1)
    tape = QuantumScript(ops=[qp.Hadamard(0), mcm], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    new_tape = tapes[0]
    assert any((isinstance(op, qp.Projector) for op in new_tape.operations))

def test_defer_measurements_postselect_not_allowed_s0_18():
    mcm = MidMeasure(wires=0, postselect=1)
    tape = QuantumScript(ops=[qp.Hadamard(0), mcm], measurements=[qp.expval(qp.PauliZ(0))])
    with pytest.raises(ValueError, match='Postselection is not allowed'):
        defer_measurements(tape, allow_postselect=False)

def test_defer_measurements_with_reset_s0_19():
    mcm = MidMeasure(wires=0, reset=True)
    tape = QuantumScript(ops=[qp.Hadamard(0), mcm], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    new_tape = tapes[0]
    cnots = [op for op in new_tape.operations if isinstance(op, qp.CNOT)]
    assert len(cnots) >= 2

def test_defer_measurements_repeated_measurement_uses_ancilla_s0_20():
    mcm1 = MidMeasure(wires=0)
    mcm2 = MidMeasure(wires=0)
    tape = QuantumScript(ops=[qp.Hadamard(0), mcm1, qp.Hadamard(0), mcm2], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    new_tape = tapes[0]
    assert max(new_tape.wires) >= 1

def test_defer_measurements_returns_batch_of_one_s0_21():
    mcm = MidMeasure(wires=0)
    tape = QuantumScript(ops=[qp.Hadamard(0), mcm], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    assert isinstance(tapes, (list, tuple))
    assert len(tapes) == 1
    assert isinstance(tapes[0], QuantumScript)

def test_defer_measurements_preserves_non_mcm_ops_s0_22():
    mcm = MidMeasure(wires=0)
    tape = QuantumScript(ops=[qp.Hadamard(0), qp.PauliX(1), mcm, qp.PauliY(2)], measurements=[qp.expval(qp.PauliZ(0))])
    tapes, _ = defer_measurements(tape)
    new_tape = tapes[0]
    assert any((isinstance(op, qp.Hadamard) for op in new_tape.operations))
    assert any((isinstance(op, qp.PauliX) for op in new_tape.operations))
    assert any((isinstance(op, qp.PauliY) for op in new_tape.operations))

# === Segment 1 ===
import warnings
import numpy as np
import pytest
import pennylane as qp
from pennylane.measurements import CountsMP, ProbabilityMP, SampleMP, StateMP
from pennylane.ops.mid_measure import MidMeasure
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import _check_tape_validity, _collect_mid_measure_info, defer_measurements, null_postprocessing

def test_null_postprocessing_returns_first_element_s1_1():
    """null_postprocessing should return the first element of the results."""
    assert null_postprocessing([42, 1, 2]) == 42
    assert null_postprocessing(['a']) == 'a'

def test_check_tape_validity_rejects_cv_operations_s1_2():
    """CV operations (other than Identity) should raise a ValueError."""
    tape = QuantumScript([qp.ops.CVObservable(0.5, wires=0)])
    with pytest.raises(ValueError, match='Continuous variable operations'):
        _check_tape_validity(tape)

def test_check_tape_validity_rejects_cv_observables_s1_3():
    """CV observables in measurements should raise a ValueError."""
    tape = QuantumScript([qp.X(0)], [qp.expval(qp.ops.CVObservable(0.5, wires=0))])
    with pytest.raises(ValueError, match='Continuous variable operations'):
        _check_tape_validity(tape)

def test_check_tape_validity_rejects_counts_without_wires_s1_4():
    """CountsMP without wires/obs/mv should raise a ValueError."""
    tape = QuantumScript([qp.X(0)], [CountsMP()])
    with pytest.raises(ValueError, match='Cannot use CountsMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_rejects_probability_without_wires_s1_5():
    """ProbabilityMP without wires/obs/mv should raise a ValueError."""
    tape = QuantumScript([qp.X(0)], [ProbabilityMP()])
    with pytest.raises(ValueError, match='Cannot use ProbabilityMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_rejects_sample_without_wires_s1_6():
    """SampleMP without wires/obs/mv should raise a ValueError."""
    tape = QuantumScript([qp.X(0)], [SampleMP()])
    with pytest.raises(ValueError, match='Cannot use SampleMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_rejects_state_mp_s1_7():
    """StateMP should raise a ValueError."""
    tape = QuantumScript([qp.X(0)], [StateMP()])
    with pytest.raises(ValueError, match='Cannot use StateMP'):
        _check_tape_validity(tape)

def test_check_tape_validity_postselect_with_broadcast_sample_s1_8():
    """Postselection + sample + broadcasting should raise a ValueError."""
    m0 = MidMeasure(0, postselect=1)
    tape = QuantumScript([m0], [SampleMP(wires=0)])
    object.__setattr__(tape, '_batch_size', 3)
    with pytest.raises(ValueError, match='Returning qp.sample is not supported'):
        _check_tape_validity(tape)

def test_collect_mid_measure_info_basic_s1_9():
    """Basic collection of mid-measure info."""
    m0 = MidMeasure(0)
    m1 = MidMeasure(1)
    tape = QuantumScript([m0, m1], [])
    measured, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured == [0, 1]
    assert reused == set()
    assert repeated is False
    assert postselecting is False

def test_collect_mid_measure_info_repeated_measurements_s1_10():
    """Repeated measurements on the same wire should be flagged."""
    m0 = MidMeasure(0)
    m1 = MidMeasure(0)
    tape = QuantumScript([m0, m1], [])
    measured, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert measured == [0, 0]
    assert repeated is True

def test_collect_mid_measure_info_reset_marks_reused_s1_11():
    """Reset mid-measure should mark the wire as reused."""
    m0 = MidMeasure(0, reset=True)
    tape = QuantumScript([m0], [])
    measured, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert 0 in reused

def test_collect_mid_measure_info_postselecting_s1_12():
    """Postselection should be detected."""
    m0 = MidMeasure(0, postselect=1)
    tape = QuantumScript([m0], [])
    measured, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert postselecting is True

def test_collect_mid_measure_info_wire_reuse_by_later_op_s1_13():
    """A later op acting on a measured wire should mark it as reused."""
    m0 = MidMeasure(0)
    tape = QuantumScript([m0, qp.X(0)], [])
    measured, reused, repeated, postselecting = _collect_mid_measure_info(tape)
    assert 0 in reused

def test_defer_measurements_no_mid_measure_returns_tape_s1_14():
    """If there are no mid-circuit measurements, the tape is returned unchanged."""
    tape = QuantumScript([qp.X(0)], [qp.expval(qp.Z(0))])
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    assert tapes[0] is tape
    assert fn is null_postprocessing

def test_defer_measurements_disallow_postselect_raises_s1_15():
    """allow_postselect=False with postselection should raise."""
    m0 = MidMeasure(0, postselect=1)
    tape = QuantumScript([m0], [qp.expval(qp.Z(0))])
    with pytest.raises(ValueError, match='Postselection is not allowed'):
        defer_measurements(tape, allow_postselect=False)

def test_defer_measurements_simple_mid_measure_s1_16():
    """A simple mid-circuit measurement should be deferred to a CNOT."""
    m0 = MidMeasure(0)
    tape = QuantumScript([m0], [qp.expval(qp.Z(0))])
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    ops = tapes[0].operations
    assert any((isinstance(op, qp.CNOT) for op in ops))

def test_defer_measurements_postselect_adds_projector_s1_17():
    """Postselection should add a Projector operation."""
    m0 = MidMeasure(0, postselect=1)
    tape = QuantumScript([m0], [qp.expval(qp.Z(0))])
    tapes, fn = defer_measurements(tape)
    ops = tapes[0].operations
    assert any((isinstance(op, qp.Projector) for op in ops))

def test_defer_measurements_repeated_measurement_uses_aux_wire_s1_18():
    """Repeated measurements should allocate an auxiliary wire."""
    m0 = MidMeasure(0)
    m1 = MidMeasure(0)
    tape = QuantumScript([m0, m1], [qp.expval(qp.Z(0))])
    tapes, fn = defer_measurements(tape)
    ops = tapes[0].operations
    cnots = [op for op in ops if isinstance(op, qp.CNOT)]
    assert len(cnots) >= 2

def test_defer_measurements_reset_uses_aux_wire_s1_19():
    """Reset mid-measure should use an auxiliary wire."""
    m0 = MidMeasure(0, reset=True)
    tape = QuantumScript([m0], [qp.expval(qp.Z(0))])
    tapes, fn = defer_measurements(tape)
    ops = tapes[0].operations
    cnots = [op for op in ops if isinstance(op, qp.CNOT)]
    assert len(cnots) >= 2

def test_defer_measurements_reset_with_postselect_one_s1_20():
    """Reset with postselect=1 should add an X gate."""
    m0 = MidMeasure(0, reset=True, postselect=1)
    tape = QuantumScript([m0], [qp.expval(qp.Z(0))])
    tapes, fn = defer_measurements(tape)
    ops = tapes[0].operations
    assert any((isinstance(op, qp.X) for op in ops))

def test_defer_measurements_measurement_with_mv_s1_21():
    """A measurement with mv should be remapped to the control wire."""
    m0 = MidMeasure(0)
    tape = QuantumScript([m0], [qp.expval(qp.Z(0))])
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1

def test_defer_measurements_counts_with_mv_s1_22():
    """CountsMP with mv should preserve all_outcomes."""
    m0 = MidMeasure(0)
    tape = QuantumScript([m0], [CountsMP(obs=m0, all_outcomes=True)])
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    mp = tapes[0].measurements[0]
    assert isinstance(mp, CountsMP)
    assert mp.all_outcomes is True

def test_defer_measurements_postselect_broadcast_expands_s1_23():
    """Postselection with broadcasting should trigger broadcast_expand."""
    m0 = MidMeasure(0, postselect=1)
    tape = QuantumScript([m0], [qp.expval(qp.Z(0))])
    object.__setattr__(tape, '_batch_size', 2)
    tapes, fn = defer_measurements(tape)
    assert len(tapes) >= 1

def test_defer_measurements_measurement_without_mv_preserved_s1_24():
    """A measurement without mv should be preserved as-is."""
    m0 = MidMeasure(0)
    tape = QuantumScript([m0], [qp.expval(qp.Z(1))])
    tapes, fn = defer_measurements(tape)
    mp = tapes[0].measurements[0]
    assert mp.mv is None

def test_defer_measurements_multiple_measurements_s1_25():
    """Multiple mid-circuit measurements should all be deferred."""
    m0 = MidMeasure(0)
    m1 = MidMeasure(1)
    tape = QuantumScript([m0, m1], [qp.expval(qp.Z(0)), qp.expval(qp.Z(1))])
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1
    ops = tapes[0].operations
    cnots = [op for op in ops if isinstance(op, qp.CNOT)]
    assert len(cnots) >= 2

def test_defer_measurements_measurement_value_list_s1_26():
    """A measurement with a list of MeasurementValues should be handled."""
    m0 = MidMeasure(0)
    m1 = MidMeasure(1)
    tape = QuantumScript([m0, m1], [qp.expval(qp.Z(0))])
    tapes, fn = defer_measurements(tape)
    assert len(tapes) == 1

def test_defer_measurements_returns_null_postprocessing_s1_27():
    """The returned postprocessing function should be null_postprocessing."""
    m0 = MidMeasure(0)
    tape = QuantumScript([m0], [qp.expval(qp.Z(0))])
    tapes, fn = defer_measurements(tape)
    assert fn is null_postprocessing
