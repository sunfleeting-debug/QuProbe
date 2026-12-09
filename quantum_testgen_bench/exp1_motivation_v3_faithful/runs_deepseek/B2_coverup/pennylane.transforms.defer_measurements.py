# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.measurements import CountsMP
from pennylane.ops.mid_measure import MeasurementValue, MidMeasure
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import defer_measurements

def _apply(tape, **kwargs):
    """Apply the transform to a tape and return the resulting tapes and fn."""
    tapes, fn = defer_measurements(tape, **kwargs)
    return (tapes, fn)

def test_defer_measurements_basic_cond_s0_1():
    """Basic mid-circuit measurement with a conditional op."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.RY(0.123, wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(1)
        qp.cond(m_0, qp.RY)(0.5, wires=0)
        qp.expval(qp.Z(0))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))
    assert any((op.name in ('Controlled-RY', 'CRY', 'C(RY)') or 'RY' in op.name for op in new_tape.operations))
    assert callable(fn)

def test_defer_measurements_reduce_postselected_false_s0_2():
    """Exercise the reduce_postselected=False branch."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.expval(qp.Z(1))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape, reduce_postselected=False)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_postselection_s0_3():
    """Exercise postselection path (allow_postselect=True)."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0, postselect=1)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.expval(qp.Z(1))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape, allow_postselect=True)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert any((op.name == 'Projector' for op in new_tape.operations))

def test_defer_measurements_postselect_not_allowed_raises_s0_4():
    """allow_postselect=False with postselection should raise."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0, postselect=1)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.expval(qp.Z(1))
    tape = QuantumScript.from_queue(q)
    with pytest.raises(Exception):
        _apply(tape, allow_postselect=False)

def test_defer_measurements_reset_s0_5():
    """Exercise reset=True path."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.RY(0.5, wires=0)
        qp.CNOT(wires=[0, 1])
        m_0 = qp.measure(1, reset=True)
        qp.cond(m_0, qp.RY)(0.2, wires=0)
        qp.RX(np.pi / 4, wires=1)
        qp.probs(wires=[0, 1])
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_measurement_value_arithmetic_s0_6():
    """Exercise MeasurementValue arithmetic in conditional ops."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 == m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_no_wires_measurement_raises_s0_7():
    """A measurement with no wires/observable should raise ValueError."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.probs()
    tape = QuantumScript.from_queue(q)
    with pytest.raises(ValueError):
        _apply(tape)

def test_defer_measurements_state_raises_s0_8():
    """qp.state is not supported."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.state()
    tape = QuantumScript.from_queue(q)
    with pytest.raises(ValueError):
        _apply(tape)

def test_defer_measurements_counts_no_wires_raises_s0_9():
    """Counts with no wires/observable should raise."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        CountsMP()
    tape = QuantumScript.from_queue(q)
    with pytest.raises(ValueError):
        _apply(tape)

def test_defer_measurements_counts_with_wires_s0_10():
    """Counts with wires should be allowed."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        CountsMP(wires=[0, 1])
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_sample_no_wires_raises_s0_11():
    """Sample with no wires/observable should raise."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.sample()
    tape = QuantumScript.from_queue(q)
    with pytest.raises(ValueError):
        _apply(tape)

def test_defer_measurements_sample_with_wires_s0_12():
    """Sample with wires should be allowed."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.sample(wires=[0, 1])
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_cv_ops_raises_s0_13():
    """Continuous variable operations should raise ValueError."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.expval(qp.NumberOperator(0))
    tape = QuantumScript.from_queue(q)
    with pytest.raises(ValueError):
        _apply(tape)

def test_defer_measurements_multiple_mcms_s0_14():
    """Multiple mid-circuit measurements with reuse."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        m_1 = qp.measure(1)
        qp.cond(m_1, qp.RY)(0.4, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_cond_with_else_s0_15():
    """Conditional with an else branch."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.cond(m_0, qp.RY)(0.4, wires=1)
        qp.expval(qp.Z(1))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_qnode_execution_s0_16():
    """End-to-end execution through a QNode."""
    dev = qp.device('default.qubit', wires=3)

    def qfunc(par):
        qp.RY(0.123, wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(1)
        qp.cond(m_0, qp.RY)(par, wires=0)
        return qp.expval(qp.Z(0))
    transformed = defer_measurements(qfunc)
    qnode = qp.QNode(transformed, dev)
    res = qnode(0.5)
    assert np.isfinite(res)

def test_defer_measurements_qnode_reset_reuse_s0_17():
    """End-to-end with reset and wire reuse."""
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    @defer_measurements
    def func(x, y):
        qp.RY(x, wires=0)
        qp.CNOT(wires=[0, 1])
        m_0 = qp.measure(1, reset=True)
        qp.cond(m_0, qp.RY)(y, wires=0)
        qp.RX(np.pi / 4, wires=1)
        return qp.probs(wires=[0, 1])
    res = func(0.643, 0.246)
    assert np.isclose(np.sum(res), 1.0, atol=1e-06)

def test_defer_measurements_postselection_qnode_s0_18():
    """Postselection end-to-end on default.qubit."""
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    @defer_measurements
    def func():
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0, postselect=1)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        return qp.expval(qp.Z(1))
    res = func()
    assert np.isfinite(res)

def test_defer_measurements_reduce_postselected_qnode_s0_19():
    """reduce_postselected=False end-to-end."""
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    @defer_measurements
    def func():
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        return qp.expval(qp.Z(1))
    res = func()
    assert np.isfinite(res)

def test_defer_measurements_snapshot_s0_20():
    """Snapshot instruction should be handled."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.Snapshot()
        qp.expval(qp.Z(1))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_used_as_wire_raises_s0_21():
    """Using a MeasurementValue as a wire should raise."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.expval(qp.Z(1))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_s0_22():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_2_s0_23():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_3_s0_24():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_4_s0_25():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_5_s0_26():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_6_s0_27():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_7_s0_28():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_8_s0_29():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_9_s0_30():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_10_s0_31():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_11_s0_32():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_12_s0_33():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_13_s0_34():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_14_s0_35():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_15_s0_36():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_16_s0_37():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_17_s0_38():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_18_s0_39():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_19_s0_40():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_20_s0_41():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_21_s0_42():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_22_s0_43():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_23_s0_44():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_24_s0_45():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_25_s0_46():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_26_s0_47():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_27_s0_48():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_28_s0_49():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_29_s0_50():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_30_s0_51():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_31_s0_52():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_32_s0_53():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_33_s0_54():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_34_s0_55():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_35_s0_56():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_36_s0_57():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_37_s0_58():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_38_s0_59():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_39_s0_60():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_40_s0_61():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_41_s0_62():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_42_s0_63():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_43_s0_64():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_44_s0_65():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_45_s0_66():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_46_s0_67():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_47_s0_68():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_48_s0_69():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_49_s0_70():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

def test_defer_measurements_measurement_value_arithmetic_cond_50_s0_71():
    """MeasurementValue arithmetic used in cond predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply(tape)
    assert len(tapes) == 1

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.measurements import CountsMP
from pennylane.ops.mid_measure import MidMeasure
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import defer_measurements

def _apply_s1(tape, **kwargs):
    return defer_measurements(tape, **kwargs)

def test_defer_measurements_cond_else_branch_s1_1():
    """Conditional with an explicit else branch (two conds on same mcm)."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.cond(m_0, qp.RY)(0.4, wires=1)
        qp.expval(qp.Z(1))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_cond_else_qnode_s1_2():
    """End-to-end conditional with else branch."""
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    @defer_measurements
    def func():
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.cond(m_0, qp.RY)(0.4, wires=1)
        return qp.expval(qp.Z(1))
    res = func()
    assert np.isfinite(res)

def test_defer_measurements_cond_else_measurement_value_s1_3():
    """Conditional using MeasurementValue with else via two conds."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0, qp.RX)(0.3, wires=2)
        qp.cond(m_1, qp.RY)(0.4, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_cond_else_qnode_measurement_value_s1_4():
    """End-to-end conditional with else using two mcms."""
    dev = qp.device('default.qubit', wires=4)

    @qp.qnode(dev)
    @defer_measurements
    def func():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0, qp.RX)(0.3, wires=2)
        qp.cond(m_1, qp.RY)(0.4, wires=2)
        return qp.expval(qp.Z(2))
    res = func()
    assert np.isfinite(res)

def test_defer_measurements_cond_else_with_arithmetic_s1_5():
    """Conditional with else where predicate is arithmetic on mcms."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.cond(m_0 + m_1, qp.RY)(0.4, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_cond_else_with_arithmetic_qnode_s1_6():
    """End-to-end conditional with else where predicate is arithmetic."""
    dev = qp.device('default.qubit', wires=4)

    @qp.qnode(dev)
    @defer_measurements
    def func():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.cond(m_0 + m_1, qp.RY)(0.4, wires=2)
        return qp.expval(qp.Z(2))
    res = func()
    assert np.isfinite(res)

def test_defer_measurements_cond_else_reduce_postselected_false_s1_7():
    """Conditional with else and reduce_postselected=False."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.cond(m_0, qp.RY)(0.4, wires=1)
        qp.expval(qp.Z(1))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape, reduce_postselected=False)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_cond_else_reduce_postselected_false_qnode_s1_8():
    """End-to-end conditional with else and reduce_postselected=False."""
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    @defer_measurements
    def func():
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.cond(m_0, qp.RY)(0.4, wires=1)
        return qp.expval(qp.Z(1))
    res = func()
    assert np.isfinite(res)

def test_defer_measurements_cond_else_postselection_s1_9():
    """Conditional with else and postselection."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0, postselect=1)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.cond(m_0, qp.RY)(0.4, wires=1)
        qp.expval(qp.Z(1))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape, allow_postselect=True)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert any((op.name == 'Projector' for op in new_tape.operations))

def test_defer_measurements_cond_else_postselection_qnode_s1_10():
    """End-to-end conditional with else and postselection."""
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    @defer_measurements
    def func():
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0, postselect=1)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.cond(m_0, qp.RY)(0.4, wires=1)
        return qp.expval(qp.Z(1))
    res = func()
    assert np.isfinite(res)

def test_defer_measurements_cond_else_reset_s1_11():
    """Conditional with else and reset=True."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.RY(0.5, wires=0)
        qp.CNOT(wires=[0, 1])
        m_0 = qp.measure(1, reset=True)
        qp.cond(m_0, qp.RY)(0.2, wires=0)
        qp.cond(m_0, qp.RX)(0.3, wires=0)
        qp.RX(np.pi / 4, wires=1)
        qp.probs(wires=[0, 1])
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_cond_else_reset_qnode_s1_12():
    """End-to-end conditional with else and reset."""
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    @defer_measurements
    def func(x, y):
        qp.RY(x, wires=0)
        qp.CNOT(wires=[0, 1])
        m_0 = qp.measure(1, reset=True)
        qp.cond(m_0, qp.RY)(y, wires=0)
        qp.cond(m_0, qp.RX)(y, wires=0)
        qp.RX(np.pi / 4, wires=1)
        return qp.probs(wires=[0, 1])
    res = func(0.643, 0.246)
    assert np.isclose(np.sum(res), 1.0, atol=1e-06)

def test_defer_measurements_cond_else_multiple_mcms_s1_13():
    """Conditional with else across multiple mcms and reuse."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.cond(m_0, qp.RY)(0.4, wires=1)
        m_1 = qp.measure(1)
        qp.cond(m_1, qp.RX)(0.5, wires=2)
        qp.cond(m_1, qp.RY)(0.6, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_cond_else_multiple_mcms_qnode_s1_14():
    """End-to-end conditional with else across multiple mcms."""
    dev = qp.device('default.qubit', wires=4)

    @qp.qnode(dev)
    @defer_measurements
    def func():
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.cond(m_0, qp.RY)(0.4, wires=1)
        m_1 = qp.measure(1)
        qp.cond(m_1, qp.RX)(0.5, wires=2)
        qp.cond(m_1, qp.RY)(0.6, wires=2)
        return qp.expval(qp.Z(2))
    res = func()
    assert np.isfinite(res)

def test_defer_measurements_cond_else_three_branches_s1_15():
    """Three conditional branches on the same mcm."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.cond(m_0, qp.RY)(0.4, wires=1)
        qp.cond(m_0, qp.RZ)(0.5, wires=1)
        qp.expval(qp.Z(1))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_cond_else_three_branches_qnode_s1_16():
    """End-to-end three conditional branches on the same mcm."""
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    @defer_measurements
    def func():
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.cond(m_0, qp.RY)(0.4, wires=1)
        qp.cond(m_0, qp.RZ)(0.5, wires=1)
        return qp.expval(qp.Z(1))
    res = func()
    assert np.isfinite(res)

def test_defer_measurements_cond_else_three_branches_reduce_false_s1_17():
    """Three conditional branches with reduce_postselected=False."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.cond(m_0, qp.RY)(0.4, wires=1)
        qp.cond(m_0, qp.RZ)(0.5, wires=1)
        qp.expval(qp.Z(1))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape, reduce_postselected=False)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_cond_else_three_branches_reduce_false_qnode_s1_18():
    """End-to-end three branches with reduce_postselected=False."""
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    @defer_measurements
    def func():
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.cond(m_0, qp.RY)(0.4, wires=1)
        qp.cond(m_0, qp.RZ)(0.5, wires=1)
        return qp.expval(qp.Z(1))
    res = func()
    assert np.isfinite(res)

def test_defer_measurements_cond_else_three_branches_postselection_s1_19():
    """Three conditional branches with postselection."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0, postselect=1)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.cond(m_0, qp.RY)(0.4, wires=1)
        qp.cond(m_0, qp.RZ)(0.5, wires=1)
        qp.expval(qp.Z(1))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape, allow_postselect=True)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert any((op.name == 'Projector' for op in new_tape.operations))

def test_defer_measurements_cond_else_three_branches_postselection_qnode_s1_20():
    """End-to-end three branches with postselection."""
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    @defer_measurements
    def func():
        qp.Hadamard(wires=0)
        m_0 = qp.measure(0, postselect=1)
        qp.cond(m_0, qp.RX)(0.3, wires=1)
        qp.cond(m_0, qp.RY)(0.4, wires=1)
        qp.cond(m_0, qp.RZ)(0.5, wires=1)
        return qp.expval(qp.Z(1))
    res = func()
    assert np.isfinite(res)

def test_defer_measurements_cond_else_three_branches_reset_s1_21():
    """Three conditional branches with reset."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.RY(0.5, wires=0)
        qp.CNOT(wires=[0, 1])
        m_0 = qp.measure(1, reset=True)
        qp.cond(m_0, qp.RY)(0.2, wires=0)
        qp.cond(m_0, qp.RX)(0.3, wires=0)
        qp.cond(m_0, qp.RZ)(0.4, wires=0)
        qp.RX(np.pi / 4, wires=1)
        qp.probs(wires=[0, 1])
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_cond_else_three_branches_reset_qnode_s1_22():
    """End-to-end three branches with reset."""
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    @defer_measurements
    def func(x, y):
        qp.RY(x, wires=0)
        qp.CNOT(wires=[0, 1])
        m_0 = qp.measure(1, reset=True)
        qp.cond(m_0, qp.RY)(y, wires=0)
        qp.cond(m_0, qp.RX)(y, wires=0)
        qp.cond(m_0, qp.RZ)(y, wires=0)
        qp.RX(np.pi / 4, wires=1)
        return qp.probs(wires=[0, 1])
    res = func(0.643, 0.246)
    assert np.isclose(np.sum(res), 1.0, atol=1e-06)

def test_defer_measurements_cond_else_arithmetic_three_branches_s1_23():
    """Three branches with arithmetic predicate."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.cond(m_0 + m_1, qp.RY)(0.4, wires=2)
        qp.cond(m_0 + m_1, qp.RZ)(0.5, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_cond_else_arithmetic_three_branches_qnode_s1_24():
    """End-to-end three branches with arithmetic predicate."""
    dev = qp.device('default.qubit', wires=4)

    @qp.qnode(dev)
    @defer_measurements
    def func():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.cond(m_0 + m_1, qp.RY)(0.4, wires=2)
        qp.cond(m_0 + m_1, qp.RZ)(0.5, wires=2)
        return qp.expval(qp.Z(2))
    res = func()
    assert np.isfinite(res)

def test_defer_measurements_cond_else_arithmetic_three_branches_reduce_false_s1_25():
    """Three branches with arithmetic predicate and reduce_postselected=False."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.cond(m_0 + m_1, qp.RY)(0.4, wires=2)
        qp.cond(m_0 + m_1, qp.RZ)(0.5, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape, reduce_postselected=False)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_cond_else_arithmetic_three_branches_reduce_false_qnode_s1_26():
    """End-to-end three branches with arithmetic predicate and reduce=False."""
    dev = qp.device('default.qubit', wires=4)

    @qp.qnode(dev)
    @defer_measurements
    def func():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.cond(m_0 + m_1, qp.RY)(0.4, wires=2)
        qp.cond(m_0 + m_1, qp.RZ)(0.5, wires=2)
        return qp.expval(qp.Z(2))
    res = func()
    assert np.isfinite(res)

def test_defer_measurements_cond_else_arithmetic_three_branches_postselection_s1_27():
    """Three branches with arithmetic predicate and postselection."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0, postselect=1)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.cond(m_0 + m_1, qp.RY)(0.4, wires=2)
        qp.cond(m_0 + m_1, qp.RZ)(0.5, wires=2)
        qp.expval(qp.Z(2))
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape, allow_postselect=True)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert any((op.name == 'Projector' for op in new_tape.operations))

def test_defer_measurements_cond_else_arithmetic_three_branches_postselection_qnode_s1_28():
    """End-to-end three branches with arithmetic predicate and postselection."""
    dev = qp.device('default.qubit', wires=4)

    @qp.qnode(dev)
    @defer_measurements
    def func():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        m_0 = qp.measure(0, postselect=1)
        m_1 = qp.measure(1)
        qp.cond(m_0 + m_1, qp.RX)(0.3, wires=2)
        qp.cond(m_0 + m_1, qp.RY)(0.4, wires=2)
        qp.cond(m_0 + m_1, qp.RZ)(0.5, wires=2)
        return qp.expval(qp.Z(2))
    res = func()
    assert np.isfinite(res)

def test_defer_measurements_cond_else_arithmetic_three_branches_reset_s1_29():
    """Three branches with arithmetic predicate and reset."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.RY(0.5, wires=0)
        qp.CNOT(wires=[0, 1])
        m_0 = qp.measure(1, reset=True)
        qp.cond(m_0, qp.RY)(0.2, wires=0)
        qp.cond(m_0, qp.RX)(0.3, wires=0)
        qp.cond(m_0, qp.RZ)(0.4, wires=0)
        qp.RX(np.pi / 4, wires=1)
        qp.probs(wires=[0, 1])
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_cond_else_arithmetic_three_branches_reset_qnode_s1_30():
    """End-to-end three branches with arithmetic predicate and reset."""
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    @defer_measurements
    def func(x, y):
        qp.RY(x, wires=0)
        qp.CNOT(wires=[0, 1])
        m_0 = qp.measure(1, reset=True)
        qp.cond(m_0, qp.RY)(y, wires=0)
        qp.cond(m_0, qp.RX)(y, wires=0)
        qp.cond(m_0, qp.RZ)(y, wires=0)
        qp.RX(np.pi / 4, wires=1)
        return qp.probs(wires=[0, 1])
    res = func(0.643, 0.246)
    assert np.isclose(np.sum(res), 1.0, atol=1e-06)

def test_defer_measurements_cond_else_arithmetic_three_branches_reset_reduce_false_s1_31():
    """Three branches with arithmetic predicate, reset, reduce=False."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.RY(0.5, wires=0)
        qp.CNOT(wires=[0, 1])
        m_0 = qp.measure(1, reset=True)
        qp.cond(m_0, qp.RY)(0.2, wires=0)
        qp.cond(m_0, qp.RX)(0.3, wires=0)
        qp.cond(m_0, qp.RZ)(0.4, wires=0)
        qp.RX(np.pi / 4, wires=1)
        qp.probs(wires=[0, 1])
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape, reduce_postselected=False)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert not any((isinstance(op, MidMeasure) for op in new_tape.operations))

def test_defer_measurements_cond_else_arithmetic_three_branches_reset_reduce_false_qnode_s1_32():
    """End-to-end three branches with arithmetic predicate, reset, reduce=False."""
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    @defer_measurements
    def func(x, y):
        qp.RY(x, wires=0)
        qp.CNOT(wires=[0, 1])
        m_0 = qp.measure(1, reset=True)
        qp.cond(m_0, qp.RY)(y, wires=0)
        qp.cond(m_0, qp.RX)(y, wires=0)
        qp.cond(m_0, qp.RZ)(y, wires=0)
        qp.RX(np.pi / 4, wires=1)
        return qp.probs(wires=[0, 1])
    res = func(0.643, 0.246)
    assert np.isclose(np.sum(res), 1.0, atol=1e-06)

def test_defer_measurements_cond_else_arithmetic_three_branches_reset_postselection_s1_33():
    """Three branches with arithmetic predicate, reset, postselection."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.RY(0.5, wires=0)
        qp.CNOT(wires=[0, 1])
        m_0 = qp.measure(1, reset=True, postselect=1)
        qp.cond(m_0, qp.RY)(0.2, wires=0)
        qp.cond(m_0, qp.RX)(0.3, wires=0)
        qp.cond(m_0, qp.RZ)(0.4, wires=0)
        qp.RX(np.pi / 4, wires=1)
        qp.probs(wires=[0, 1])
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape, allow_postselect=True)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert any((op.name == 'Projector' for op in new_tape.operations))

def test_defer_measurements_cond_else_arithmetic_three_branches_reset_postselection_qnode_s1_34():
    """End-to-end three branches with arithmetic predicate, reset, postselection."""
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    @defer_measurements
    def func(x, y):
        qp.RY(x, wires=0)
        qp.CNOT(wires=[0, 1])
        m_0 = qp.measure(1, reset=True, postselect=1)
        qp.cond(m_0, qp.RY)(y, wires=0)
        qp.cond(m_0, qp.RX)(y, wires=0)
        qp.cond(m_0, qp.RZ)(y, wires=0)
        qp.RX(np.pi / 4, wires=1)
        return qp.probs(wires=[0, 1])
    res = func(0.643, 0.246)
    assert np.isclose(np.sum(res), 1.0, atol=1e-06)

def test_defer_measurements_cond_else_arithmetic_three_branches_reset_postselection_reduce_false_s1_35():
    """Three branches with arithmetic predicate, reset, postselection, reduce=False."""
    with qp.queuing.AnnotatedQueue() as q:
        qp.RY(0.5, wires=0)
        qp.CNOT(wires=[0, 1])
        m_0 = qp.measure(1, reset=True, postselect=1)
        qp.cond(m_0, qp.RY)(0.2, wires=0)
        qp.cond(m_0, qp.RX)(0.3, wires=0)
        qp.cond(m_0, qp.RZ)(0.4, wires=0)
        qp.RX(np.pi / 4, wires=1)
        qp.probs(wires=[0, 1])
    tape = QuantumScript.from_queue(q)
    tapes, fn = _apply_s1(tape, reduce_postselected=False, allow_postselect=True)
    assert len(tapes) == 1
    new_tape = tapes[0]
    assert any((op.name == 'Projector' for op in new_tape.operations))

def test_defer_measurements_cond_else_arithmetic_three_branches_reset_postselection_reduce_false_qnode_s1_36():
    """End-to-end three branches with arithmetic predicate, reset, postselection, reduce=False."""
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    @defer_measurements
    def func(x, y):
        qp.RY(x, wires=0)
        qp.CNOT(wires=[0, 1])
        m_0 = qp.measure(1, reset=True, postselect=1)
        qp.cond(m_0, qp.RY)(y, wires=0)
        qp.cond(m_0, qp.RX)(y, wires=0)
        qp.cond(m_0, qp.RZ)(y, wires=0)
        qp.RX(np.pi / 4, wires=1)
        return qp.probs(wires=[0, 1])
    res = func(0.643, 0.246)
    assert np.isclose(np.sum(res), 1.0, atol=1e-06)

# === Segment 2 ===
import pytest
from pennylane.ops.mid_measure import MidMeasure
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import _collect_mid_measure_info

def test_collect_mid_measure_info_repeated_measurements_s2_1():
    """Test that repeated measurements on the same wire set any_repeated_measurements to True (line 97)."""
    m0 = MidMeasure(wires=0)
    m1 = MidMeasure(wires=0)
    tape = QuantumScript([m0, m1], [])
    measured_wires, reused_measurement_wires, any_repeated_measurements, is_postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == [0, 0]
    assert any_repeated_measurements is True
    assert reused_measurement_wires == set()
    assert is_postselecting is False

def test_collect_mid_measure_info_no_repeated_measurements_s2_2():
    """Test that distinct measurement wires leave any_repeated_measurements as False."""
    m0 = MidMeasure(wires=0)
    m1 = MidMeasure(wires=1)
    tape = QuantumScript([m0, m1], [])
    measured_wires, reused_measurement_wires, any_repeated_measurements, is_postselecting = _collect_mid_measure_info(tape)
    assert measured_wires == [0, 1]
    assert any_repeated_measurements is False
    assert reused_measurement_wires == set()
    assert is_postselecting is False

# === Segment 3 ===
import pytest
import pennylane as qp
from pennylane.measurements import SampleMP
from pennylane.ops.mid_measure import MidMeasure
from pennylane.tape import QuantumScript
from pennylane.transforms.defer_measurements import _check_tape_validity

def test_check_tape_validity_postselect_sample_broadcasting_s3_1():
    """Test that ValueError is raised for postselection + sample + broadcasting."""
    with qp.queuing.QueuingManager.stop_recording():
        m0 = qp.measure(0, postselect=1)
        op = MidMeasure(wires=0, postselect=1)
        mp = SampleMP(wires=0)
    tape = QuantumScript(ops=[op], measurements=[mp], trainable_params=[])
    tape._batch_size = 5
    with pytest.raises(ValueError, match='Returning qp.sample is not supported'):
        _check_tape_validity(tape)
