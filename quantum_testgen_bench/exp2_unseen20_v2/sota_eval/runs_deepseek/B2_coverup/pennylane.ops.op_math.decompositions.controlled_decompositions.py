# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops, queuing
from pennylane.operation import Operation, Operator
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_zyz, _multi_control_zyz, _single_control_zyz, _ctrl_global_phase, _not_zero

def test_ctrl_decomp_zyz_raises_for_multi_qubit_target_s0_1():
    """Line 168-172: ValueError when target is not single-qubit."""
    target = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='must be a single-qubit operation'):
        ctrl_decomp_zyz(target, control_wires=Wires([2]))

def test_ctrl_decomp_zyz_single_control_operation_s0_2():
    """Lines 174-212: single control, Operation target (uses single_qubit_rot_angles)."""
    target = ops.RX(0.123, wires=1)
    with queuing.QueuingManager.stop_recording():
        decomp = ctrl_decomp_zyz(target, control_wires=Wires([0]))
    assert isinstance(decomp, list)
    assert len(decomp) > 0
    for op in decomp:
        assert isinstance(op, Operator)
    dev = qp.device('default.qubit', wires=2)

    @qp.qnode(dev)
    def expected_circuit(op):
        qp.Hadamard(wires=0)
        qp.ctrl(op, [0])
        return qp.state()

    @qp.qnode(dev)
    def decomp_circuit(op):
        qp.Hadamard(wires=0)
        ctrl_decomp_zyz(op, [0])
        return qp.state()
    assert np.allclose(expected_circuit(target), decomp_circuit(target))

def test_ctrl_decomp_zyz_multi_control_operation_s0_3():
    """Lines 194-198: multiple control wires branch (Operation target)."""
    target = ops.RX(0.4, wires=2)
    with queuing.QueuingManager.stop_recording():
        decomp = ctrl_decomp_zyz(target, control_wires=Wires([0, 1]))
    assert isinstance(decomp, list)
    assert len(decomp) > 0
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    def expected_circuit(op):
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(op, [0, 1])
        return qp.state()

    @qp.qnode(dev)
    def decomp_circuit(op):
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        ctrl_decomp_zyz(op, [0, 1])
        return qp.state()
    assert np.allclose(expected_circuit(target), decomp_circuit(target))

def test_ctrl_decomp_zyz_non_operation_target_s0_4():
    """Lines 187-190: else branch when target is not an Operation (Operator)."""
    mat = ops.RX(0.3, wires=0).matrix()
    target = Operator.__new__(Operator)
    target = qp.Hermitian(mat, wires=0)
    assert not isinstance(target, Operation)
    with queuing.QueuingManager.stop_recording():
        decomp = ctrl_decomp_zyz(target, control_wires=Wires([1]))
    assert isinstance(decomp, list)
    assert len(decomp) > 0
    dev = qp.device('default.qubit', wires=2)

    @qp.qnode(dev)
    def expected_circuit(op):
        qp.Hadamard(wires=1)
        qp.ctrl(op, [1])
        return qp.state()

    @qp.qnode(dev)
    def decomp_circuit(op):
        qp.Hadamard(wires=1)
        ctrl_decomp_zyz(op, [1])
        return qp.state()
    assert np.allclose(expected_circuit(target), decomp_circuit(target))

def test_ctrl_decomp_zyz_not_implemented_rot_angles_s0_5(monkeypatch):
    """Lines 183-185: NotImplementedError fallback to zyz_rotation_angles."""
    target = ops.RX(0.5, wires=1)

    def raise_not_implemented(self):
        raise NotImplementedError
    monkeypatch.setattr(type(target), 'single_qubit_rot_angles', raise_not_implemented, raising=False)
    with queuing.QueuingManager.stop_recording():
        decomp = ctrl_decomp_zyz(target, control_wires=Wires([0]))
    assert isinstance(decomp, list)
    assert len(decomp) > 0
    dev = qp.device('default.qubit', wires=2)

    @qp.qnode(dev)
    def expected_circuit(op):
        qp.Hadamard(wires=0)
        qp.ctrl(op, [0])
        return qp.state()

    @qp.qnode(dev)
    def decomp_circuit(op):
        qp.Hadamard(wires=0)
        ctrl_decomp_zyz(op, [0])
        return qp.state()
    assert np.allclose(expected_circuit(target), decomp_circuit(target))

def test_ctrl_decomp_zyz_queues_when_recording_s0_6():
    """Lines 208-210: when a queuing context is active, ops are applied."""
    target = ops.RX(0.2, wires=1)
    with queuing.AnnotatedQueue() as q:
        result = ctrl_decomp_zyz(target, control_wires=Wires([0]))
    assert len(q.queue) > 0
    assert len(result) > 0

def test_ctrl_decomp_zyz_global_phase_branch_s0_7():
    """Exercise the global phase cond branch (nonzero global phase)."""
    target = ops.GlobalPhase(0.5, wires=1) @ ops.RX(0.3, wires=1)
    assert len(target.wires) == 1
    with queuing.QueuingManager.stop_recording():
        decomp = ctrl_decomp_zyz(target, control_wires=Wires([0]))
    assert isinstance(decomp, list)
    assert len(decomp) > 0

def test_multi_control_zyz_direct_s0_8():
    """Directly exercise _multi_control_zyz (lines 194-198 helper)."""
    with queuing.AnnotatedQueue() as q:
        _multi_control_zyz(0.1, 0.2, 0.3, wires=Wires([0, 1, 2]), work_wires=None, work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_single_control_zyz_direct_s0_9():
    """Directly exercise _single_control_zyz (lines 199 helper)."""
    with queuing.AnnotatedQueue() as q:
        _single_control_zyz(0.1, 0.2, 0.3, wires=Wires([0, 1]))
    assert len(q.queue) > 0

def test_ctrl_global_phase_direct_s0_10():
    """Directly exercise _ctrl_global_phase."""
    with queuing.AnnotatedQueue() as q:
        _ctrl_global_phase(0.5, control_wires=Wires([0]))
    assert len(q.queue) > 0

def test_not_zero_s0_11():
    """Exercise _not_zero helper for both branches."""
    assert _not_zero(0.0) is False or _not_zero(0.0) == False
    assert _not_zero(0.5) is True or _not_zero(0.5) == True

# === Segment 1 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect

def test_ctrl_decomp_bisect_raises_for_multi_qubit_target_s1_1():
    """Test that a multi-qubit target operation raises a ValueError (lines 95-99)."""
    target = qp.CNOT([0, 1])
    control_wires = qp.wires.Wires([2, 3])
    with pytest.raises(ValueError, match='must be a single-qubit operation'):
        ctrl_decomp_bisect(target, control_wires)

def test_ctrl_decomp_bisect_returns_queue_without_recording_s1_2():
    """Test the non-recording path returns the queued decomposition (lines 101-109)."""
    target = qp.T(0)
    control_wires = qp.wires.Wires([1, 2, 3, 4, 5])
    assert not qp.queuing.QueuingManager.recording()
    result = ctrl_decomp_bisect(target, control_wires)
    assert isinstance(result, list)
    assert len(result) > 0
    assert not qp.queuing.QueuingManager.recording()

def test_ctrl_decomp_bisect_queues_when_recording_s1_3():
    """Test that the decomposition is applied to the active queue (lines 105-107)."""
    target = qp.T(0)
    control_wires = qp.wires.Wires([1, 2, 3, 4, 5])
    with qp.queuing.AnnotatedQueue() as q:
        result = ctrl_decomp_bisect(target, control_wires)
    assert isinstance(result, list)
    assert len(result) > 0
    assert len(q.queue) == len(result)
    for op in result:
        assert op in q.queue

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import ops
from pennylane.ops.op_math.decompositions.controlled_decompositions import controlled_two_qubit_unitary_rule

def _get_rule_impl(rule):
    """Extract the underlying callable from a registered decomposition rule."""
    return getattr(rule, '_impl', rule)

def test_controlled_two_qubit_unitary_rule_with_zero_controls_s2_1():
    """Execute lines 404-414 with at least one zero control value."""
    impl = _get_rule_impl(controlled_two_qubit_unitary_rule)
    U = qp.matrix(qp.QubitUnitary(qp.math.convert_to_su4(np.eye(4)), wires=[2, 3]))
    wires = [0, 1, 2, 3]
    control_values = [True, False]
    with qp.queuing.AnnotatedQueue() as q:
        impl(U, wires=wires, control_values=control_values, work_wires=None, work_wire_type='borrowed')
    ops_list = q.queue
    x_ops = [op for op in ops_list if isinstance(op, ops.PauliX)]
    assert len(x_ops) == 2
    assert all((op.wires.tolist() == [1] for op in x_ops))
    assert isinstance(ops_list[0], ops.PauliX)
    assert ops_list[0].wires.tolist() == [1]
    assert isinstance(ops_list[-1], ops.PauliX)
    assert ops_list[-1].wires.tolist() == [1]

def test_controlled_two_qubit_unitary_rule_all_zero_controls_s2_2():
    """Execute lines 404-414 with all control values being zero."""
    impl = _get_rule_impl(controlled_two_qubit_unitary_rule)
    U = qp.matrix(qp.QubitUnitary(qp.math.convert_to_su4(np.eye(4)), wires=[2, 3]))
    wires = [0, 1, 2, 3]
    control_values = [False, False]
    with qp.queuing.AnnotatedQueue() as q:
        impl(U, wires=wires, control_values=control_values, work_wires=None, work_wire_type='borrowed')
    ops_list = q.queue
    x_ops = [op for op in ops_list if isinstance(op, ops.PauliX)]
    assert len(x_ops) == 4
    x_wires = sorted((op.wires.tolist()[0] for op in x_ops))
    assert x_wires == [0, 0, 1, 1]

def test_controlled_two_qubit_unitary_rule_no_zero_controls_s2_3():
    """Execute lines 404-414 with no zero control values (empty loop bodies)."""
    impl = _get_rule_impl(controlled_two_qubit_unitary_rule)
    U = qp.matrix(qp.QubitUnitary(qp.math.convert_to_su4(np.eye(4)), wires=[2, 3]))
    wires = [0, 1, 2, 3]
    control_values = [True, True]
    with qp.queuing.AnnotatedQueue() as q:
        impl(U, wires=wires, control_values=control_values, work_wires=None, work_wire_type='borrowed')
    ops_list = q.queue
    x_ops = [op for op in ops_list if isinstance(op, ops.PauliX)]
    assert len(x_ops) == 0

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math, ops
from pennylane.ops.op_math.decompositions.controlled_decompositions import multi_control_decomp_zyz_rule

def _has_global_phase(tape):
    """Return True if any queued op is (or wraps) a GlobalPhase."""
    for op in tape.operations:
        if isinstance(op, ops.GlobalPhase):
            return True
        base = getattr(op, 'base', None)
        if base is not None:
            if isinstance(base, ops.GlobalPhase):
                return True
            if isinstance(base, (list, tuple)) and any((isinstance(b, ops.GlobalPhase) for b in base)):
                return True
    return False

def test_multi_control_decomp_zyz_rule_nonzero_phase_s3_1():
    """Execute lines 363-372 including the _ctrl_global_phase branch (nonzero phase)."""
    U = np.array([[1j, 0.0], [0.0, 1j]])
    phi, theta, omega, phase = math.decomposition.zyz_rotation_angles(U, return_global_phase=True)
    assert not math.allclose(phase, 0), 'test setup requires a nonzero global phase'
    wires = [0, 1, 2]
    work_wires = [3]
    with qml.tape.QuantumTape() as tape:
        multi_control_decomp_zyz_rule(U, wires=wires, work_wires=work_wires, work_wire_type='borrowed')
    assert len(tape.operations) > 0
    assert _has_global_phase(tape)

def test_multi_control_decomp_zyz_rule_zero_phase_s3_2():
    """Execute lines 363-372 with zero phase (the _not_zero(phase) False branch)."""
    U = np.eye(2)
    phi, theta, omega, phase = math.decomposition.zyz_rotation_angles(U, return_global_phase=True)
    assert math.allclose(phase, 0), 'test setup requires a zero global phase'
    wires = [0, 1, 2]
    work_wires = [3]
    with qml.tape.QuantumTape() as tape:
        multi_control_decomp_zyz_rule(U, wires=wires, work_wires=work_wires, work_wire_type='borrowed')
    assert not _has_global_phase(tape)

# === Segment 4 ===
import pytest
import pennylane as qml
from pennylane.ops.op_math.decompositions.controlled_decompositions import _build_linear_depth_ladder

def _record(wires):
    """Run the helper inside a recording context and return the queued ops."""
    with qml.tape.QuantumTape() as tape:
        ret = _build_linear_depth_ladder(wires)
    return (ret, tape.operations)

def test_build_linear_depth_ladder_three_wires_s4_1():
    """len(wires) == 3 branch: returns 2 and queues nothing."""
    wires = [0, 1, 2]
    ret, ops = _record(wires)
    assert ret == 2
    assert ops == []

def test_build_linear_depth_ladder_four_wires_s4_2():
    """len(wires) == 4 branch: queues a Toffoli and an X, returns 1."""
    wires = [0, 1, 2, 3]
    ret, ops = _record(wires)
    assert ret == 1
    assert len(ops) == 2
    assert isinstance(ops[0], qml.Toffoli)
    assert ops[0].wires == qml.wires.Wires([wires[2], wires[3], wires[1]])
    assert isinstance(ops[1], qml.X)
    assert ops[1].wires == qml.wires.Wires([wires[1]])

def test_build_linear_depth_ladder_five_wires_else_branch_s4_3():
    """len(wires) == 5: hits the else branch (i, i+3), empty for-loop."""
    wires = [0, 1, 2, 3, 4]
    ret, ops = _record(wires)
    assert ret == 0
    assert len(ops) == 4
    assert isinstance(ops[0], qml.Toffoli)
    assert ops[0].wires == qml.wires.Wires([wires[2], wires[3], wires[1]])
    assert isinstance(ops[1], qml.X)
    assert ops[1].wires == qml.wires.Wires([wires[1]])
    assert isinstance(ops[2], qml.Toffoli)
    assert ops[2].wires == qml.wires.Wires([wires[1], wires[4], wires[0]])
    assert isinstance(ops[3], qml.X)
    assert ops[3].wires == qml.wires.Wires([wires[0]])

def test_build_linear_depth_ladder_six_wires_if_branch_s4_4():
    """len(wires) == 6: hits the if branch (i-2, i), empty for-loop."""
    wires = [0, 1, 2, 3, 4, 5]
    ret, ops = _record(wires)
    assert ret == 0
    assert len(ops) == 6
    assert isinstance(ops[0], qml.Toffoli)
    assert ops[0].wires == qml.wires.Wires([wires[2], wires[3], wires[1]])
    assert isinstance(ops[1], qml.X)
    assert ops[1].wires == qml.wires.Wires([wires[1]])
    assert isinstance(ops[2], qml.Toffoli)
    assert ops[2].wires == qml.wires.Wires([wires[4], wires[5], wires[3]])
    assert isinstance(ops[3], qml.X)
    assert ops[3].wires == qml.wires.Wires([wires[3]])
    assert isinstance(ops[4], qml.Toffoli)
    assert ops[4].wires == qml.wires.Wires([wires[1], wires[3], wires[0]])
    assert isinstance(ops[5], qml.X)
    assert ops[5].wires == qml.wires.Wires([wires[0]])

def test_build_linear_depth_ladder_nine_wires_else_and_for_loop_s4_5():
    """len(wires) == 9: hits the else branch AND the non-empty for-loop body."""
    wires = list(range(9))
    ret, ops = _record(wires)
    assert ret == 0
    assert len(ops) == 12
    expected = [(qml.Toffoli, [wires[2], wires[3], wires[1]]), (qml.X, [wires[1]]), (qml.Toffoli, [wires[4], wires[5], wires[3]]), (qml.X, [wires[3]]), (qml.Toffoli, [wires[6], wires[7], wires[5]]), (qml.X, [wires[5]]), (qml.Toffoli, [wires[5], wires[8], wires[4]]), (qml.X, [wires[4]]), (qml.Toffoli, [wires[3], wires[4], wires[2]]), (qml.X, [wires[2]]), (qml.Toffoli, [wires[1], wires[2], wires[0]]), (qml.X, [wires[0]])]
    for op, (cls, w) in zip(ops, expected):
        assert isinstance(op, cls)
        assert op.wires == qml.wires.Wires(w)

def test_build_linear_depth_ladder_ten_wires_if_and_for_loop_s4_6():
    """len(wires) == 10: hits the if branch AND the non-empty for-loop body."""
    wires = list(range(10))
    ret, ops = _record(wires)
    assert ret == 0
    assert len(ops) == 14
    expected = [(qml.Toffoli, [wires[2], wires[3], wires[1]]), (qml.X, [wires[1]]), (qml.Toffoli, [wires[4], wires[5], wires[3]]), (qml.X, [wires[3]]), (qml.Toffoli, [wires[6], wires[7], wires[5]]), (qml.X, [wires[5]]), (qml.Toffoli, [wires[8], wires[9], wires[7]]), (qml.X, [wires[7]]), (qml.Toffoli, [wires[5], wires[7], wires[4]]), (qml.X, [wires[4]]), (qml.Toffoli, [wires[3], wires[4], wires[2]]), (qml.X, [wires[2]]), (qml.Toffoli, [wires[1], wires[2], wires[0]]), (qml.X, [wires[0]])]
    for op, (cls, w) in zip(ops, expected):
        assert isinstance(op, cls)
        assert op.wires == qml.wires.Wires(w)

def test_build_linear_depth_ladder_no_state_pollution_s4_7():
    """Ensure the helper does not leave operations queued outside a recording context."""
    wires = list(range(9))
    with qml.QueuingManager.stop_recording():
        ret = _build_linear_depth_ladder(wires)
    assert ret == 0
    assert qml.QueuingManager.active_context() is None

# === Segment 5 ===
import pytest
from pennylane.ops.op_math.decompositions.controlled_decompositions import _build_log_n_depth_ccx_ladder

def test_build_log_n_depth_ccx_ladder_enters_inner_loop_s5_1(monkeypatch):
    """Test that the inner while loop (n_to_flip > 1) executes and produces the
    expected list of unmarked control wires."""
    calls = []

    def fake_n_parallel_ccx_x(control_wires_x, control_wires_y, target_wires):
        calls.append((list(control_wires_x), list(control_wires_y), list(target_wires)))
    monkeypatch.setattr('pennylane.ops.op_math.decompositions.controlled_decompositions._n_parallel_ccx_x', fake_n_parallel_ccx_x)
    control_wires = [0, 1, 2, 3, 4, 5]
    result = _build_log_n_depth_ccx_ladder(control_wires)
    assert len(calls) >= 1
    assert result == [0, 5]
    assert calls[0] == ([3], [4], [1])
    assert calls[1] == ([1], [2], [0])

def test_build_log_n_depth_ccx_ladder_multiple_timesteps_s5_2(monkeypatch):
    """Test a larger ladder that exercises multiple timesteps and the inner loop
    with ccx_n > 1."""
    calls = []

    def fake_n_parallel_ccx_x(control_wires_x, control_wires_y, target_wires):
        calls.append((list(control_wires_x), list(control_wires_y), list(target_wires)))
    monkeypatch.setattr('pennylane.ops.op_math.decompositions.controlled_decompositions._n_parallel_ccx_x', fake_n_parallel_ccx_x)
    control_wires = list(range(12))
    result = _build_log_n_depth_ccx_ladder(control_wires)
    assert len(calls) >= 1
    assert isinstance(result, list)
    assert all((w in control_wires for w in result))
    assert any((len(x) > 1 for x, _, _ in calls))

def test_build_log_n_depth_ccx_ladder_no_inner_loop_s5_3(monkeypatch):
    """Test the case where the inner loop is skipped (n_to_flip == 1)."""
    calls = []

    def fake_n_parallel_ccx_x(control_wires_x, control_wires_y, target_wires):
        calls.append((list(control_wires_x), list(control_wires_y), list(target_wires)))
    monkeypatch.setattr('pennylane.ops.op_math.decompositions.controlled_decompositions._n_parallel_ccx_x', fake_n_parallel_ccx_x)
    control_wires = [0, 1, 2]
    result = _build_log_n_depth_ccx_ladder(control_wires)
    assert calls == []
    assert result == [2]

def test_build_log_n_depth_ccx_ladder_too_short_s5_4(monkeypatch):
    """Test that a too-short control wire list returns an empty list."""
    calls = []

    def fake_n_parallel_ccx_x(control_wires_x, control_wires_y, target_wires):
        calls.append((list(control_wires_x), list(control_wires_y), list(target_wires)))
    monkeypatch.setattr('pennylane.ops.op_math.decompositions.controlled_decompositions._n_parallel_ccx_x', fake_n_parallel_ccx_x)
    assert _build_log_n_depth_ccx_ladder([0, 1]) == []
    assert calls == []

# === Segment 6 ===
import pytest
import pennylane as qp
from pennylane import ops
from pennylane.ops.op_math import Adjoint
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_two_workers, _build_log_n_depth_ccx_ladder

def _run_mcx_two_workers(wires, work_wires, work_wire_type):
    """Helper: run _mcx_two_workers inside a tape and return the queued operations."""
    with qp.tape.QuantumTape() as tape:
        _mcx_two_workers(wires=wires, work_wires=work_wires, work_wire_type=work_wire_type)
    return tape.operations

def _is_adjoint_of(op, base_type):
    return isinstance(op, Adjoint) and isinstance(op.base, base_type)

def test_mcx_two_workers_zeroed_small_s6_1():
    """Zeroed work wires, small MCX (ladder length == 1) -> exercises lines 583-607."""
    wires = [0, 1, 2, 3]
    work_wires = [4, 5]
    assert len(_build_log_n_depth_ccx_ladder(wires[:-1])) == 1
    ops_list = _run_mcx_two_workers(wires, work_wires, 'zeroed')
    assert any((isinstance(op, qp.TemporaryAND) and list(op.wires) == [0, 1, 4] for op in ops_list))
    assert any((isinstance(op, ops.Toffoli) and list(op.wires) == [4, 2, 3] for op in ops_list))
    assert any((_is_adjoint_of(op, qp.TemporaryAND) and list(op.wires) == [0, 1, 4] for op in ops_list))
    right_elbow_idx = next((i for i, op in enumerate(ops_list) if _is_adjoint_of(op, qp.TemporaryAND) and list(op.wires) == [0, 1, 4]))
    assert not any((isinstance(op, ops.Toffoli) and list(op.wires) == [4, 2, 3] for op in ops_list[right_elbow_idx + 1:]))

def test_mcx_two_workers_zeroed_large_s6_2():
    """Zeroed work wires, large MCX (ladder length > 1) -> exercises the else branch (594-602)."""
    wires = [0, 1, 2, 3, 4, 5, 6]
    work_wires = [7, 8]
    middle_ctrl_indices = _build_log_n_depth_ccx_ladder(wires[:-1])
    assert len(middle_ctrl_indices) > 1
    ops_list = _run_mcx_two_workers(wires, work_wires, 'zeroed')
    assert any((isinstance(op, qp.TemporaryAND) and list(op.wires) == [0, 1, 7] for op in ops_list))
    assert any((_is_adjoint_of(op, qp.TemporaryAND) and list(op.wires) == [0, 1, 7] for op in ops_list))
    first_middle = wires[middle_ctrl_indices[0]]
    assert any((isinstance(op, qp.TemporaryAND) and list(op.wires) == [7, first_middle, 8] for op in ops_list))

def test_mcx_two_workers_borrowed_small_s6_3():
    """Borrowed work wires, small MCX -> exercises lines 583-623 incl. toggle detection (609-623)."""
    wires = [0, 1, 2, 3]
    work_wires = [4, 5]
    assert len(_build_log_n_depth_ccx_ladder(wires[:-1])) == 1
    ops_list = _run_mcx_two_workers(wires, work_wires, 'borrowed')
    assert any((isinstance(op, ops.Toffoli) and list(op.wires) == [0, 1, 4] for op in ops_list))
    assert not any((isinstance(op, qp.TemporaryAND) for op in ops_list))
    assert not any((_is_adjoint_of(op, qp.TemporaryAND) for op in ops_list))
    middle_toffoli_count = sum((1 for op in ops_list if isinstance(op, ops.Toffoli) and list(op.wires) == [4, 2, 3]))
    assert middle_toffoli_count == 2
    elbow_toffoli_count = sum((1 for op in ops_list if isinstance(op, ops.Toffoli) and list(op.wires) == [0, 1, 4]))
    assert elbow_toffoli_count == 2

def test_mcx_two_workers_borrowed_large_s6_4():
    """Borrowed work wires, large MCX -> exercises the else branch inside toggle detection (615-623)."""
    wires = [0, 1, 2, 3, 4, 5, 6]
    work_wires = [7, 8]
    middle_ctrl_indices = _build_log_n_depth_ccx_ladder(wires[:-1])
    assert len(middle_ctrl_indices) > 1
    ops_list = _run_mcx_two_workers(wires, work_wires, 'borrowed')
    assert not any((isinstance(op, qp.TemporaryAND) for op in ops_list))
    assert not any((_is_adjoint_of(op, qp.TemporaryAND) for op in ops_list))
    first_middle = wires[middle_ctrl_indices[0]]
    inner_toffoli_count = sum((1 for op in ops_list if isinstance(op, ops.Toffoli) and list(op.wires) == [7, first_middle, 8]))
    assert inner_toffoli_count == 4
    elbow_toffoli_count = sum((1 for op in ops_list if isinstance(op, ops.Toffoli) and list(op.wires) == [0, 1, 7]))
    assert elbow_toffoli_count == 2

# === Segment 7 ===
import pytest
import pennylane as qp
from pennylane import ops
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_one_worker

def test_mcx_one_worker_borrowed_toggle_detection_s7_1(monkeypatch):
    """Test _mcx_one_worker with work_wire_type='borrowed' and toggle detection enabled.

    This exercises lines 722-724 (the toggle-detection block) which only runs when
    _skip_toggle_detection is False, i.e. for borrowed work wires.
    """
    recorded = []
    real_ladder = cd._build_linear_depth_ladder

    def spy_ladder(wires):
        recorded.append(('ladder', list(wires)))
        return real_ladder(wires)
    monkeypatch.setattr(cd, '_build_linear_depth_ladder', spy_ladder)
    real_toffoli = ops.Toffoli
    toffoli_calls = []

    def spy_toffoli(wires):
        toffoli_calls.append(list(wires))
        return real_toffoli(wires)
    monkeypatch.setattr(ops, 'Toffoli', spy_toffoli)
    wires = [0, 1, 2, 3]
    work_wires = [4]
    _mcx_one_worker(wires, work_wires, work_wire_type='borrowed')
    ladder_calls = [c for c in recorded if c[0] == 'ladder']
    assert len(ladder_calls) >= 2
    assert any((call[0] == work_wires[0] for call in toffoli_calls))

def test_mcx_one_worker_zeroed_skips_toggle_detection_s7_2(monkeypatch):
    """Test _mcx_one_worker with work_wire_type='zeroed' skips toggle detection.

    This verifies the branch where _skip_toggle_detection is set to True, so the
    toggle-detection block (lines 722-724) is NOT executed.
    """
    recorded = []
    real_ladder = cd._build_linear_depth_ladder

    def spy_ladder(wires):
        recorded.append(('ladder', list(wires)))
        return real_ladder(wires)
    monkeypatch.setattr(cd, '_build_linear_depth_ladder', spy_ladder)
    wires = [0, 1, 2, 3]
    work_wires = [4]
    _mcx_one_worker(wires, work_wires, work_wire_type='zeroed')
    ladder_calls = [c for c in recorded if c[0] == 'ladder']
    assert len(ladder_calls) == 2

# === Segment 8 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.ops.op_math.decompositions.controlled_decompositions import _ctrl_decomp_bisect_general

def _make_unitary():
    """Build a generic single-qubit unitary matrix."""
    return qp.matrix(qp.RX(0.3, wires=0) @ qp.RY(0.7, wires=0) @ qp.RZ(0.5, wires=0))

def test_ctrl_decomp_bisect_general_executes_and_queues_s8_1():
    """Test that _ctrl_decomp_bisect_general executes lines 836-863 and queues ops."""
    U = _make_unitary()
    wires = [0, 1, 2, 3]
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_general(U, wires)
    ops_list = q.queue
    assert len(ops_list) > 0
    for op in ops_list:
        assert isinstance(op, qp.operation.Operator)
    assert wires[-1] == 3

def test_ctrl_decomp_bisect_general_matches_controlled_unitary_s8_2():
    """Verify the decomposition reproduces the controlled-U matrix."""
    U = _make_unitary()
    n_ctrl = 3
    wires = list(range(n_ctrl + 1))
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_general(U, wires)
    ops_list = q.queue
    decomp_matrix = qp.matrix(ops_list, wire_order=wires)
    expected = qp.matrix(qp.ctrl(qp.QubitUnitary(U, wires=wires[-1]), control=wires[:-1]))
    assert math.allclose(decomp_matrix, expected, atol=1e-06)

def test_ctrl_decomp_bisect_general_even_and_odd_wire_count_s8_3():
    """Test with even and odd numbers of wires to exercise the mid split branch."""
    U = _make_unitary()
    for wires in ([0, 1, 2], [0, 1, 2, 3]):
        with qp.queuing.AnnotatedQueue() as q:
            _ctrl_decomp_bisect_general(U, wires)
        assert len(q.queue) > 0
        decomp_matrix = qp.matrix(q.queue, wire_order=wires)
        expected = qp.matrix(qp.ctrl(qp.QubitUnitary(U, wires=wires[-1]), control=wires[:-1]))
        assert math.allclose(decomp_matrix, expected, atol=1e-06)

# === Segment 9 ===
import pytest
import pennylane as qp
from pennylane import ops
from pennylane.decomposition import adjoint_resource_rep, resource_rep
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_many_workers_resource

def test_mcx_many_workers_resource_borrowed_s9_1():
    """Covers the early-return branch for borrowed work wires (line 424)."""
    num_control_wires = 5
    num_used_work_wires = num_control_wires - 2
    result = _mcx_many_workers_resource(num_control_wires=num_control_wires, work_wire_type='borrowed', num_work_wires=10)
    assert result == {ops.Toffoli: 4 * num_used_work_wires}
    assert set(result.keys()) == {ops.Toffoli}

def test_mcx_many_workers_resource_exact_work_wires_s9_2():
    """Covers the branch where num_work_wires == num_used_work_wires (line 426)."""
    num_control_wires = 6
    num_used_work_wires = num_control_wires - 2
    result = _mcx_many_workers_resource(num_control_wires=num_control_wires, work_wire_type='zeroed', num_work_wires=num_used_work_wires)
    expected_mcx_rep = resource_rep(qp.Toffoli)
    expected = {qp.TemporaryAND: num_used_work_wires, adjoint_resource_rep(qp.TemporaryAND): num_used_work_wires, expected_mcx_rep: 1}
    assert result == expected
    assert result[expected_mcx_rep] == 1
    assert result[qp.TemporaryAND] == num_used_work_wires
    assert result[adjoint_resource_rep(qp.TemporaryAND)] == num_used_work_wires

def test_mcx_many_workers_resource_extra_work_wires_s9_3():
    """Covers the else branch building a MultiControlledX resource rep (lines 428-436)."""
    num_control_wires = 7
    num_used_work_wires = num_control_wires - 2
    num_work_wires = num_used_work_wires + 3
    result = _mcx_many_workers_resource(num_control_wires=num_control_wires, work_wire_type='zeroed', num_work_wires=num_work_wires)
    expected_mcx_rep = resource_rep(ops.MultiControlledX, num_control_wires=2, num_work_wires=num_work_wires - num_used_work_wires, num_zero_control_values=0, work_wire_type='zeroed')
    expected = {qp.TemporaryAND: num_used_work_wires, adjoint_resource_rep(qp.TemporaryAND): num_used_work_wires, expected_mcx_rep: 1}
    assert result == expected
    assert result[expected_mcx_rep] == 1
    assert result[qp.TemporaryAND] == num_used_work_wires
    assert result[adjoint_resource_rep(qp.TemporaryAND)] == num_used_work_wires
    assert expected_mcx_rep != resource_rep(qp.Toffoli)

def test_mcx_many_workers_resource_extra_work_wires_borrowed_type_ignored_s9_4():
    """Extra work wires with a non-borrowed type still hits the else branch."""
    num_control_wires = 4
    num_used_work_wires = num_control_wires - 2
    num_work_wires = num_used_work_wires + 1
    result = _mcx_many_workers_resource(num_control_wires=num_control_wires, work_wire_type='zeroed', num_work_wires=num_work_wires)
    expected_mcx_rep = resource_rep(ops.MultiControlledX, num_control_wires=2, num_work_wires=num_work_wires - num_used_work_wires, num_zero_control_values=0, work_wire_type='zeroed')
    assert result[expected_mcx_rep] == 1
    assert result[qp.TemporaryAND] == num_used_work_wires
    assert result[adjoint_resource_rep(qp.TemporaryAND)] == num_used_work_wires

# === Segment 10 ===
import pytest
import pennylane as qp
from pennylane import ops
from pennylane.decomposition import adjoint_resource_rep
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_two_workers_resource

def test_mcx_two_workers_resource_zeroed_small_s10_1():
    """Covers the 'zeroed' branch with is_small_mcx True (num_control_wires < 6)."""
    num_control_wires = 4
    is_small_mcx = num_control_wires < 6
    assert is_small_mcx
    n_ccx = 2 * num_control_wires - 3
    n_temporary_ccx_pairs = 2 - is_small_mcx
    result = _mcx_two_workers_resource(num_control_wires, 'zeroed')
    assert result == {ops.Toffoli: n_ccx - 2 * n_temporary_ccx_pairs, ops.X: n_ccx - 3, qp.TemporaryAND: n_temporary_ccx_pairs, adjoint_resource_rep(qp.TemporaryAND): n_temporary_ccx_pairs}
    assert result[ops.Toffoli] == 3
    assert result[ops.X] == 2
    assert result[qp.TemporaryAND] == 1
    assert result[adjoint_resource_rep(qp.TemporaryAND)] == 1

def test_mcx_two_workers_resource_zeroed_large_s10_2():
    """Covers the 'zeroed' branch with is_small_mcx False (num_control_wires >= 6)."""
    num_control_wires = 6
    is_small_mcx = num_control_wires < 6
    assert not is_small_mcx
    n_ccx = 2 * num_control_wires - 3
    n_temporary_ccx_pairs = 2 - is_small_mcx
    result = _mcx_two_workers_resource(num_control_wires, 'zeroed')
    assert result == {ops.Toffoli: n_ccx - 2 * n_temporary_ccx_pairs, ops.X: n_ccx - 5, qp.TemporaryAND: n_temporary_ccx_pairs, adjoint_resource_rep(qp.TemporaryAND): n_temporary_ccx_pairs}
    assert result[ops.Toffoli] == 5
    assert result[ops.X] == 4
    assert result[qp.TemporaryAND] == 2
    assert result[adjoint_resource_rep(qp.TemporaryAND)] == 2

def test_mcx_two_workers_resource_borrowed_small_s10_3():
    """Covers the borrowed (non-'zeroed') branch with is_small_mcx True."""
    num_control_wires = 5
    is_small_mcx = num_control_wires < 6
    assert is_small_mcx
    n_ccx = 4 * num_control_wires - 8
    result = _mcx_two_workers_resource(num_control_wires, 'borrowed')
    assert result == {ops.Toffoli: n_ccx, ops.X: n_ccx - 4}
    assert result[ops.Toffoli] == 12
    assert result[ops.X] == 8

def test_mcx_two_workers_resource_borrowed_large_s10_4():
    """Covers the borrowed (non-'zeroed') branch with is_small_mcx False."""
    num_control_wires = 7
    is_small_mcx = num_control_wires < 6
    assert not is_small_mcx
    n_ccx = 4 * num_control_wires - 8
    result = _mcx_two_workers_resource(num_control_wires, 'borrowed')
    assert result == {ops.Toffoli: n_ccx, ops.X: n_ccx - 8}
    assert result[ops.Toffoli] == 20
    assert result[ops.X] == 12

def test_mcx_two_workers_resource_extra_kwargs_ignored_s10_5():
    """Covers the **__ catch-all and confirms extra kwargs do not affect output."""
    num_control_wires = 4
    baseline = _mcx_two_workers_resource(num_control_wires, 'zeroed')
    with_extra = _mcx_two_workers_resource(num_control_wires, 'zeroed', some_extra='value', another=123)
    assert with_extra == baseline

# === Segment 11 ===
import pytest
from pennylane import ops
from pennylane.decomposition import adjoint_resource_rep, controlled_resource_rep, resource_rep
from pennylane.ops.op_math.decompositions.controlled_decompositions import _ctrl_decomp_bisect_resources

def test_ctrl_decomp_bisect_resources_equal_lengths_s11_1():
    """Test the branch where len_k1 == len_k2 (even number of control wires)."""
    num_target_wires = 1
    num_control_wires = 4
    result = _ctrl_decomp_bisect_resources(num_target_wires, num_control_wires)
    len_k1 = (num_control_wires + 1) // 2
    len_k2 = num_control_wires - len_k1
    assert len_k1 == len_k2
    expected = {resource_rep(ops.QubitUnitary, num_wires=num_target_wires): 4, adjoint_resource_rep(ops.QubitUnitary, {'num_wires': num_target_wires}): 4, controlled_resource_rep(ops.X, {}, num_control_wires=len_k2, num_work_wires=len_k1, work_wire_type='borrowed'): 6, ops.Hadamard: 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires, num_work_wires=1, work_wire_type='borrowed'): 1}
    assert result == expected

def test_ctrl_decomp_bisect_resources_unequal_lengths_s11_2():
    """Test the branch where len_k1 != len_k2 (odd number of control wires)."""
    num_target_wires = 2
    num_control_wires = 5
    result = _ctrl_decomp_bisect_resources(num_target_wires, num_control_wires)
    len_k1 = (num_control_wires + 1) // 2
    len_k2 = num_control_wires - len_k1
    assert len_k1 != len_k2
    expected = {resource_rep(ops.QubitUnitary, num_wires=num_target_wires): 4, adjoint_resource_rep(ops.QubitUnitary, {'num_wires': num_target_wires}): 4, controlled_resource_rep(ops.X, {}, num_control_wires=len_k2, num_work_wires=len_k1, work_wire_type='borrowed'): 4, controlled_resource_rep(ops.X, {}, num_control_wires=len_k1, num_work_wires=len_k2, work_wire_type='borrowed'): 2, ops.Hadamard: 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires, num_work_wires=1, work_wire_type='borrowed'): 1}
    assert result == expected

# === Segment 12 ===
import pytest
import pennylane as qp
from pennylane import ops
from pennylane.decomposition import adjoint_resource_rep
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_one_worker_resource

def test_mcx_one_worker_resource_zeroed_s12_1():
    """Test the 'zeroed' work wire branch returns the expected resource dict."""
    num_control_wires = 5
    result = _mcx_one_worker_resource(num_control_wires, 'zeroed')
    n_ccx = 2 * num_control_wires - 5
    expected = {ops.Toffoli: n_ccx, qp.TemporaryAND: 1, adjoint_resource_rep(qp.TemporaryAND): 1, ops.X: n_ccx - 1}
    assert result == expected
    assert result[ops.Toffoli] == 5
    assert result[ops.X] == 4

def test_mcx_one_worker_resource_borrowed_s12_2():
    """Test the borrowed work wire branch returns the expected resource dict."""
    num_control_wires = 5
    result = _mcx_one_worker_resource(num_control_wires, 'borrowed')
    n_ccx = 4 * num_control_wires - 8
    expected = {ops.Toffoli: n_ccx, ops.X: n_ccx - 4}
    assert result == expected
    assert result[ops.Toffoli] == 12
    assert result[ops.X] == 8

def test_mcx_one_worker_resource_other_type_s12_3():
    """Test that any non-'zeroed' work wire type falls into the borrowed branch."""
    num_control_wires = 4
    result = _mcx_one_worker_resource(num_control_wires, 'any')
    n_ccx = 4 * num_control_wires - 8
    expected = {ops.Toffoli: n_ccx, ops.X: n_ccx - 4}
    assert result == expected
    assert result[ops.Toffoli] == 8
    assert result[ops.X] == 4

# === Segment 13 ===
import pytest
from pennylane import ops
from pennylane.decomposition import adjoint_resource_rep, controlled_resource_rep, resource_rep
from pennylane.ops.op_math.decompositions.controlled_decompositions import _decompose_mcx_no_worker_resource

def test_decompose_mcx_no_worker_resource_equal_halves_s13_1():
    """Covers the branch where len_k1 == len_k2 (even num_control_wires)."""
    num_control_wires = 4
    len_k1 = (num_control_wires + 1) // 2
    len_k2 = num_control_wires - len_k1
    assert len_k1 == len_k2
    result = _decompose_mcx_no_worker_resource(num_control_wires)
    expected = {ops.Hadamard: 2, resource_rep(ops.QubitUnitary, num_wires=1): 2, controlled_resource_rep(ops.X, {}, num_control_wires=len_k2, num_work_wires=len_k1, work_wire_type='borrowed'): 4, adjoint_resource_rep(ops.QubitUnitary, {'num_wires': 1}): 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires): 1}
    assert result == expected
    assert len(result) == 5

def test_decompose_mcx_no_worker_resource_unequal_halves_s13_2():
    """Covers the fall-through branch where len_k1 != len_k2 (odd num_control_wires)."""
    num_control_wires = 5
    len_k1 = (num_control_wires + 1) // 2
    len_k2 = num_control_wires - len_k1
    assert len_k1 != len_k2
    result = _decompose_mcx_no_worker_resource(num_control_wires)
    expected = {ops.Hadamard: 2, resource_rep(ops.QubitUnitary, num_wires=1): 2, controlled_resource_rep(ops.X, {}, num_control_wires=len_k2, num_work_wires=len_k1, work_wire_type='borrowed'): 2, controlled_resource_rep(ops.X, {}, num_control_wires=len_k1, num_work_wires=len_k2, work_wire_type='borrowed'): 2, adjoint_resource_rep(ops.QubitUnitary, {'num_wires': 1}): 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires): 1}
    assert result == expected
    assert len(result) == 6

def test_decompose_mcx_no_worker_resource_unequal_halves_odd_three_s13_3():
    """Additional odd case to exercise the fall-through branch with num_control_wires=3."""
    num_control_wires = 3
    len_k1 = (num_control_wires + 1) // 2
    len_k2 = num_control_wires - len_k1
    assert len_k1 != len_k2
    result = _decompose_mcx_no_worker_resource(num_control_wires)
    expected = {ops.Hadamard: 2, resource_rep(ops.QubitUnitary, num_wires=1): 2, controlled_resource_rep(ops.X, {}, num_control_wires=len_k2, num_work_wires=len_k1, work_wire_type='borrowed'): 2, controlled_resource_rep(ops.X, {}, num_control_wires=len_k1, num_work_wires=len_k2, work_wire_type='borrowed'): 2, adjoint_resource_rep(ops.QubitUnitary, {'num_wires': 1}): 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires): 1}
    assert result == expected
    assert len(result) == 6

def test_decompose_mcx_no_worker_resource_accepts_extra_kwargs_s13_4():
    """The function ignores extra keyword arguments via **__."""
    num_control_wires = 4
    len_k1 = (num_control_wires + 1) // 2
    len_k2 = num_control_wires - len_k1
    result = _decompose_mcx_no_worker_resource(num_control_wires, some_extra='ignored', another=123)
    expected = {ops.Hadamard: 2, resource_rep(ops.QubitUnitary, num_wires=1): 2, controlled_resource_rep(ops.X, {}, num_control_wires=len_k2, num_work_wires=len_k1, work_wire_type='borrowed'): 4, adjoint_resource_rep(ops.QubitUnitary, {'num_wires': 1}): 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires): 1}
    assert result == expected
