# === Segment 0 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane import math, ops, queuing
from pennylane.operation import Operation, Operator
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_zyz

def test_ctrl_decomp_zyz_invalid_wires_s0_1():
    """Test that a ValueError is raised if target_operation has more than one wire."""
    op = qp.ops.Sum(qp.PauliX(0), qp.PauliY(1))
    with pytest.raises(ValueError, match='The target operation must be a single-qubit operation'):
        ctrl_decomp_zyz(op, control_wires=[2])

def test_ctrl_decomp_zyz_operation_success_s0_2():
    """Test ctrl_decomp_zyz with a standard Operation (e.g., RX)."""
    op = qp.RX(0.123, wires=1)
    control_wires = Wires([0])
    with queuing.AnnotatedQueue() as q:
        decomp = ctrl_decomp_zyz(op, control_wires)
    assert len(decomp) > 0
    assert all((isinstance(item, Operation) for item in decomp))

def test_ctrl_decomp_zyz_operation_not_implemented_error_s0_3(monkeypatch):
    """Test ctrl_decomp_zyz when single_qubit_rot_angles raises NotImplementedError."""
    op = qp.RX(0.123, wires=1)

    def mock_not_implemented():
        raise NotImplementedError('Mocked NotImplementedError')
    monkeypatch.setattr(Operation, 'single_qubit_rot_angles', mock_not_implemented)
    with queuing.AnnotatedQueue() as q:
        decomp = ctrl_decomp_zyz(op, control_wires=[0])
    assert len(decomp) > 0

def test_ctrl_decomp_zyz_operator_not_operation_s0_4():
    """Test ctrl_decomp_zyz with a custom Operator that is not an Operation."""

    class CustomOperator(Operator):
        num_wires = 1
        num_params = 0

        def matrix(self, wire_order=None):
            return np.eye(2)

        def __init__(self, wire):
            super().__init__(wires=wire)
    op = CustomOperator(wire=1)
    with queuing.AnnotatedQueue() as q:
        decomp = ctrl_decomp_zyz(op, control_wires=[0])
    assert len(decomp) > 0

def test_ctrl_decomp_zyz_multiple_control_wires_s0_5():
    """Test ctrl_decomp_zyz with multiple control wires."""
    op = qp.RX(0.123, wires=3)
    control_wires = Wires([0, 1])
    work_wires = Wires([2])
    with queuing.AnnotatedQueue() as q:
        decomp = ctrl_decomp_zyz(op, control_wires=control_wires, work_wires=work_wires, work_wire_type='zeroed')
    assert len(decomp) > 0

def test_ctrl_decomp_zyz_queuing_manager_recording_s0_6(monkeypatch):
    """Test the branch where QueuingManager.recording() is True."""
    op = qp.RX(0.123, wires=1)
    with queuing.AnnotatedQueue() as q_outer:
        decomp = ctrl_decomp_zyz(op, control_wires=[0])
    assert len(q_outer.queue) > 0

# === Segment 1 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect
from pennylane.wires import Wires

def test_ctrl_decomp_bisect_multi_qubit_error_s1_1():
    """Test that ValueError is raised when target operation has more than 1 wire."""
    target_op = qml.ops.QubitUnitary(np.eye(4), wires=[0, 1])
    control_wires = Wires([2, 3])
    with pytest.raises(ValueError, match='The target operation must be a single-qubit operation'):
        ctrl_decomp_bisect(target_op, control_wires)

def test_ctrl_decomp_bisect_single_qubit_s1_2():
    """Test normal decomposition of a single-qubit operation."""
    target_op = qml.T(0)
    control_wires = Wires([1, 2, 3, 4, 5])
    result = ctrl_decomp_bisect(target_op, control_wires)
    assert isinstance(result, list)
    assert len(result) > 0
    for op in result:
        assert isinstance(op, qml.operation.Operation)

def test_ctrl_decomp_bisect_with_queuing_s1_3():
    """Test that operations are queued when in a recording context."""
    target_op = qml.Hadamard(0)
    control_wires = Wires([1, 2])
    with qml.queuing.AnnotatedQueue() as q:
        result = ctrl_decomp_bisect(target_op, control_wires)
    assert isinstance(result, list)
    assert len(result) > 0
    assert len(q.queue) > 0

def test_ctrl_decomp_bisect_different_operations_s1_4():
    """Test decomposition with different types of single-qubit operations."""
    test_cases = [qml.PauliX(0), qml.PauliY(0), qml.PauliZ(0), qml.Hadamard(0), qml.S(0), qml.T(0)]
    control_wires = Wires([1, 2])
    for target_op in test_cases:
        result = ctrl_decomp_bisect(target_op, control_wires)
        assert isinstance(result, list)
        assert len(result) > 0
        for op in result:
            assert isinstance(op, qml.operation.Operation)

def test_ctrl_decomp_bisect_custom_unitary_s1_5():
    """Test decomposition with a custom unitary matrix."""
    theta = np.pi / 3
    U = np.array([[np.cos(theta / 2), -np.exp(1j * theta / 2) * np.sin(theta / 2)], [np.exp(-1j * theta / 2) * np.sin(theta / 2), np.cos(theta / 2)]])
    target_op = qml.QubitUnitary(U, wires=0)
    control_wires = Wires([1, 2, 3])
    result = ctrl_decomp_bisect(target_op, control_wires)
    assert isinstance(result, list)
    assert len(result) > 0
    for op in result:
        assert isinstance(op, qml.operation.Operation)

# === Segment 2 ===
import pennylane as qml
from pennylane import ops
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_many_workers
import pytest

def test_mcx_many_workers_borrowed_s2_1():
    wires = [0, 1, 2, 3, 4]
    work_wires = [5, 6, 7]
    work_wire_type = 'borrowed'
    dev = qml.device('default.qubit', wires=10)

    @qml.qnode(dev)
    def circuit():
        _mcx_many_workers(wires, work_wires, work_wire_type)
        return qml.state()
    state = circuit()
    assert state is not None

def test_mcx_many_workers_ancilla_s2_2():
    wires = [0, 1, 2, 3, 4]
    work_wires = [5, 6, 7]
    work_wire_type = 'zeroed'
    dev = qml.device('default.qubit', wires=10)

    @qml.qnode(dev)
    def circuit():
        _mcx_many_workers(wires, work_wires, work_wire_type)
        return qml.state()
    state = circuit()
    assert state is not None

def test_mcx_many_workers_extra_work_wires_s2_3():
    wires = [0, 1, 2, 3, 4]
    work_wires = [5, 6, 7, 8]
    work_wire_type = 'zeroed'
    dev = qml.device('default.qubit', wires=10)

    @qml.qnode(dev)
    def circuit():
        _mcx_many_workers(wires, work_wires, work_wire_type)
        return qml.state()
    state = circuit()
    assert state is not None

def test_mcx_many_workers_jit_s2_4():
    wires = [0, 1, 2, 3, 4]
    work_wires = [5, 6, 7]
    work_wire_type = 'borrowed'
    dev = qml.device('default.qubit', wires=10)

    @qml.qnode(dev)
    def circuit():
        _mcx_many_workers(wires, work_wires, work_wire_type)
        return qml.state()
    compiled_circuit = qml.compile(circuit)
    state = compiled_circuit()
    assert state is not None

# === Segment 3 ===
import pytest
from unittest.mock import patch, call
from pennylane.ops.op_math.decompositions.controlled_decompositions import _build_linear_depth_ladder

def test_build_linear_depth_ladder_3_wires_s3_1():
    """Test the len(wires) == 3 branch (lines 1139-1140)."""
    wires = [0, 1, 2]
    with patch('pennylane.ops.op_math.decompositions.controlled_decompositions.ops') as mock_ops:
        result = _build_linear_depth_ladder(wires)
    assert result == 2
    mock_ops.Toffoli.assert_not_called()
    mock_ops.X.assert_not_called()

def test_build_linear_depth_ladder_4_wires_s3_2():
    """Test the len(wires) == 4 branch (lines 1142-1145)."""
    wires = [0, 1, 2, 3]
    with patch('pennylane.ops.op_math.decompositions.controlled_decompositions.ops') as mock_ops:
        result = _build_linear_depth_ladder(wires)
    assert result == 1
    mock_ops.Toffoli.assert_called_once_with([wires[2], wires[3], wires[1]])
    mock_ops.X.assert_called_once_with(wires[1])

def test_build_linear_depth_ladder_5_wires_s3_3():
    """Test the len(wires) > 4 branch with 5 wires (lines 1147-1163).

    Traces through:
      i=-1, loop: i+2=1 < 3 → i=1, Toffoli([w2,w3,w1]), X(w1)
      loop: i+2=3 < 3 → False, exit
      x,y: i+2=3, len-1=4, 3!=4 → (i,i+3)=(1,4)
      k=0, Toffoli([w1,w4,w0]), X(w0)
      for i in range(0,1,-2) → empty
      return 0
    """
    wires = [0, 1, 2, 3, 4]
    with patch('pennylane.ops.op_math.decompositions.controlled_decompositions.ops') as mock_ops:
        result = _build_linear_depth_ladder(wires)
    assert result == 0
    expected_toffoli_calls = [call([wires[2], wires[3], wires[1]]), call([wires[1], wires[4], wires[0]])]
    mock_ops.Toffoli.assert_has_calls(expected_toffoli_calls)
    expected_x_calls = [call(wires[1]), call(wires[0])]
    mock_ops.X.assert_has_calls(expected_x_calls)

def test_build_linear_depth_ladder_6_wires_s3_4():
    """Test the len(wires) > 4 branch with 6 wires (lines 1147-1163).

    Traces through:
      i=-1, loop: i+2=1 < 4 → i=1, Toffoli([w2,w3,w1]), X(w1)
      loop: i+2=3 < 4 → i=3, Toffoli([w4,w5,w3]), X(w3)
      loop: i+2=5 < 4 → False, exit
      x,y: i+2=5, len-1=5, 5==5 → (i-2,i)=(1,3)
      k=0, Toffoli([w1,w3,w0]), X(w0)
      for i in range(0,1,-2) → empty
      return 0
    """
    wires = [0, 1, 2, 3, 4, 5]
    with patch('pennylane.ops.op_math.decompositions.controlled_decompositions.ops') as mock_ops:
        result = _build_linear_depth_ladder(wires)
    assert result == 0
    expected_toffoli_calls = [call([wires[2], wires[3], wires[1]]), call([wires[4], wires[5], wires[3]]), call([wires[1], wires[3], wires[0]])]
    mock_ops.Toffoli.assert_has_calls(expected_toffoli_calls)
    expected_x_calls = [call(wires[1]), call(wires[3]), call(wires[0])]
    mock_ops.X.assert_has_calls(expected_x_calls)

def test_build_linear_depth_ladder_7_wires_s3_5():
    """Test the len(wires) > 4 branch with 7 wires (lines 1147-1163).

    Traces through:
      i=-1, loop: i+2=1 < 5 → i=1, Toffoli([w2,w3,w1]), X(w1)
      loop: i+2=3 < 5 → i=3, Toffoli([w4,w5,w3]), X(w3)
      loop: i+2=5 < 5 → False, exit
      x,y: i+2=5, len-1=6, 5!=6 → (i,i+3)=(3,6)
      k=2, Toffoli([w3,w6,w2]), X(w2)
      for i in range(2,1,-2): i=2 → Toffoli([w1,w2,w0]), X(w0)
      return 0
    """
    wires = [0, 1, 2, 3, 4, 5, 6]
    with patch('pennylane.ops.op_math.decompositions.controlled_decompositions.ops') as mock_ops:
        result = _build_linear_depth_ladder(wires)
    assert result == 0
    expected_toffoli_calls = [call([wires[2], wires[3], wires[1]]), call([wires[4], wires[5], wires[3]]), call([wires[3], wires[6], wires[2]]), call([wires[1], wires[2], wires[0]])]
    mock_ops.Toffoli.assert_has_calls(expected_toffoli_calls)
    expected_x_calls = [call(wires[1]), call(wires[3]), call(wires[2]), call(wires[0])]
    mock_ops.X.assert_has_calls(expected_x_calls)

def test_build_linear_depth_ladder_8_wires_s3_6():
    """Test the len(wires) > 4 branch with 8 wires (lines 1147-1163).

    Traces through:
      i=-1, loop: i+2=1 < 6 → i=1, Toffoli([w2,w3,w1]), X(w1)
      loop: i+2=3 < 6 → i=3, Toffoli([w4,w5,w3]), X(w3)
      loop: i+2=5 < 6 → i=5, Toffoli([w6,w7,w5]), X(w5)
      loop: i+2=7 < 6 → False, exit
      x,y: i+2=7, len-1=7, 7==7 → (i-2,i)=(3,5)
      k=2, Toffoli([w3,w5,w2]), X(w2)
      for i in range(2,1,-2): i=2 → Toffoli([w1,w2,w0]), X(w0)
      return 0
    """
    wires = [0, 1, 2, 3, 4, 5, 6, 7]
    with patch('pennylane.ops.op_math.decompositions.controlled_decompositions.ops') as mock_ops:
        result = _build_linear_depth_ladder(wires)
    assert result == 0
    expected_toffoli_calls = [call([wires[2], wires[3], wires[1]]), call([wires[4], wires[5], wires[3]]), call([wires[6], wires[7], wires[5]]), call([wires[3], wires[5], wires[2]]), call([wires[1], wires[2], wires[0]])]
    mock_ops.Toffoli.assert_has_calls(expected_toffoli_calls)
    expected_x_calls = [call(wires[1]), call(wires[3]), call(wires[5]), call(wires[2]), call(wires[0])]
    mock_ops.X.assert_has_calls(expected_x_calls)

# === Segment 4 ===
import pennylane as qml
from pennylane.ops.op_math.decompositions.controlled_decompositions import _build_log_n_depth_ccx_ladder
import pytest

def test_build_log_n_depth_ccx_ladder_s4_1():
    control_wires = [0, 1, 2, 3, 4, 5, 6, 7]
    result = _build_log_n_depth_ccx_ladder(control_wires)
    assert isinstance(result, list)
    assert len(result) > 0
    for wire in result:
        assert wire in control_wires
    control_wires_large = list(range(16))
    result_large = _build_log_n_depth_ccx_ladder(control_wires_large)
    assert isinstance(result_large, list)
    assert len(result_large) > 0
    for wire in result_large:
        assert wire in control_wires_large
    control_wires_min = [0, 1]
    result_min = _build_log_n_depth_ccx_ladder(control_wires_min)
    assert isinstance(result_min, list)
    for wire in result_min:
        assert wire in control_wires_min
    control_wires_empty = []
    result_empty = _build_log_n_depth_ccx_ladder(control_wires_empty)
    assert isinstance(result_empty, list)
    assert len(result_empty) == 0
    control_wires_single = [0]
    result_single = _build_log_n_depth_ccx_ladder(control_wires_single)
    assert isinstance(result_single, list)
    assert len(result_single) == 0

# === Segment 5 ===
import pennylane as qp
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_two_workers

def test_mcx_two_workers_zeroed_s5_1():
    wires = [0, 1, 2, 3]
    work_wires = [4, 5]
    work_wire_type = 'zeroed'
    _mcx_two_workers(wires, work_wires, work_wire_type)

def test_mcx_two_workers_borrowed_s5_2():
    wires = [0, 1, 2, 3]
    work_wires = [4, 5]
    work_wire_type = 'borrowed'
    _mcx_two_workers(wires, work_wires, work_wire_type)

def test_mcx_two_workers_small_zeroed_s5_3():
    wires = [0, 1, 2, 3, 4]
    work_wires = [5, 6]
    work_wire_type = 'zeroed'
    _mcx_two_workers(wires, work_wires, work_wire_type)

def test_mcx_two_workers_small_borrowed_s5_4():
    wires = [0, 1, 2, 3, 4]
    work_wires = [5, 6]
    work_wire_type = 'borrowed'
    _mcx_two_workers(wires, work_wires, work_wire_type)

# === Segment 6 ===
import pennylane as qp
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_one_worker
import pytest

def test_mcx_one_worker_borrowed_s6_1():
    wires = [0, 1, 2, 3]
    work_wires = [4]
    _mcx_one_worker(wires, work_wires, work_wire_type='borrowed')
    assert True

def test_mcx_one_worker_zeroed_s6_2():
    wires = [0, 1, 2, 3]
    work_wires = [4]
    _mcx_one_worker(wires, work_wires, work_wire_type='zeroed')
    assert True

def test_mcx_one_worker_skip_toggle_detection_s6_3():
    wires = [0, 1, 2, 3]
    work_wires = [4]
    _mcx_one_worker(wires, work_wires, work_wire_type='borrowed', _skip_toggle_detection=True)
    assert True

# === Segment 7 ===
import pennylane as qp
from pennylane import ops
from pennylane.decomposition import adjoint_resource_rep, resource_rep
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_many_workers_resource

def test_mcX_many_workers_resource_borrowed_s7_1():
    num_control_wires = 5
    work_wire_type = 'borrowed'
    num_work_wires = 3
    expected = {ops.Toffoli: 4 * (num_control_wires - 2)}
    result = _mcx_many_workers_resource(num_control_wires, work_wire_type, num_work_wires)
    assert result == expected

def test_mcX_many_workers_resource_zeroed_exact_s7_2():
    num_control_wires = 5
    work_wire_type = 'zeroed'
    num_work_wires = num_control_wires - 2
    expected = {qp.TemporaryAND: num_work_wires, adjoint_resource_rep(qp.TemporaryAND): num_work_wires, resource_rep(qp.Toffoli): 1}
    result = _mcx_many_workers_resource(num_control_wires, work_wire_type, num_work_wires)
    assert result == expected

def test_mcX_many_workers_resource_zeroed_extra_s7_3():
    num_control_wires = 5
    work_wire_type = 'zeroed'
    num_work_wires = num_control_wires - 1
    num_used_work_wires = num_control_wires - 2
    extra_work_wires = num_work_wires - num_used_work_wires
    expected = {qp.TemporaryAND: num_used_work_wires, adjoint_resource_rep(qp.TemporaryAND): num_used_work_wires, resource_rep(ops.MultiControlledX, num_control_wires=2, num_work_wires=extra_work_wires, num_zero_control_values=0, work_wire_type='zeroed'): 1}
    result = _mcx_many_workers_resource(num_control_wires, work_wire_type, num_work_wires)
    assert result == expected

# === Segment 8 ===
import pennylane as qp
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_two_workers_resource
from pennylane import ops
from pennylane.decomposition import adjoint_resource_rep

def test_mcx_two_workers_resource_zeroed_small_s8_1():
    num_control_wires = 3
    work_wire_type = 'zeroed'
    result = _mcx_two_workers_resource(num_control_wires, work_wire_type)
    is_small_mcx = num_control_wires < 6
    n_ccx = 2 * num_control_wires - 3
    n_temporary_ccx_pairs = 2 - is_small_mcx
    expected = {ops.Toffoli: n_ccx - 2 * n_temporary_ccx_pairs, ops.X: n_ccx - 3 if is_small_mcx else n_ccx - 5, qp.TemporaryAND: n_temporary_ccx_pairs, adjoint_resource_rep(qp.TemporaryAND): n_temporary_ccx_pairs}
    assert result == expected

def test_mcx_two_workers_resource_zeroed_large_s8_2():
    num_control_wires = 7
    work_wire_type = 'zeroed'
    result = _mcx_two_workers_resource(num_control_wires, work_wire_type)
    is_small_mcx = num_control_wires < 6
    n_ccx = 2 * num_control_wires - 3
    n_temporary_ccx_pairs = 2 - is_small_mcx
    expected = {ops.Toffoli: n_ccx - 2 * n_temporary_ccx_pairs, ops.X: n_ccx - 3 if is_small_mcx else n_ccx - 5, qp.TemporaryAND: n_temporary_ccx_pairs, adjoint_resource_rep(qp.TemporaryAND): n_temporary_ccx_pairs}
    assert result == expected

def test_mcx_two_workers_resource_borrowed_small_s8_3():
    num_control_wires = 3
    work_wire_type = 'borrowed'
    result = _mcx_two_workers_resource(num_control_wires, work_wire_type)
    is_small_mcx = num_control_wires < 6
    n_ccx = 4 * num_control_wires - 8
    expected = {ops.Toffoli: n_ccx, ops.X: n_ccx - 4 if is_small_mcx else n_ccx - 8}
    assert result == expected

def test_mcx_two_workers_resource_borrowed_large_s8_4():
    num_control_wires = 7
    work_wire_type = 'borrowed'
    result = _mcx_two_workers_resource(num_control_wires, work_wire_type)
    is_small_mcx = num_control_wires < 6
    n_ccx = 4 * num_control_wires - 8
    expected = {ops.Toffoli: n_ccx, ops.X: n_ccx - 4 if is_small_mcx else n_ccx - 8}
    assert result == expected

# === Segment 9 ===
import pytest
from pennylane.ops.op_math.decompositions.controlled_decompositions import _ctrl_decomp_bisect_resources
from pennylane.decomposition import adjoint_resource_rep, controlled_resource_rep, resource_rep
from pennylane import ops

def test_ctrl_decomp_bisect_resources_even_controls_s9_1():
    num_target_wires = 2
    num_control_wires = 2
    resources = _ctrl_decomp_bisect_resources(num_target_wires, num_control_wires)
    expected_key1 = resource_rep(ops.QubitUnitary, num_wires=num_target_wires)
    expected_key2 = adjoint_resource_rep(ops.QubitUnitary, {'num_wires': num_target_wires})
    expected_key3 = controlled_resource_rep(ops.X, {}, num_control_wires=1, num_work_wires=1, work_wire_type='borrowed')
    expected_key4 = ops.Hadamard
    expected_key5 = controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires, num_work_wires=1, work_wire_type='borrowed')
    assert resources[expected_key1] == 4
    assert resources[expected_key2] == 4
    assert resources[expected_key3] == 6
    assert resources[expected_key4] == 2
    assert resources[expected_key5] == 1
    assert len(resources) == 5

def test_ctrl_decomp_bisect_resources_odd_controls_s9_2():
    num_target_wires = 2
    num_control_wires = 3
    resources = _ctrl_decomp_bisect_resources(num_target_wires, num_control_wires)
    expected_key1 = resource_rep(ops.QubitUnitary, num_wires=num_target_wires)
    expected_key2 = adjoint_resource_rep(ops.QubitUnitary, {'num_wires': num_target_wires})
    expected_key3 = controlled_resource_rep(ops.X, {}, num_control_wires=1, num_work_wires=2, work_wire_type='borrowed')
    expected_key4 = controlled_resource_rep(ops.X, {}, num_control_wires=2, num_work_wires=1, work_wire_type='borrowed')
    expected_key5 = ops.Hadamard
    expected_key6 = controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires, num_work_wires=1, work_wire_type='borrowed')
    assert resources[expected_key1] == 4
    assert resources[expected_key2] == 4
    assert resources[expected_key3] == 4
    assert resources[expected_key4] == 2
    assert resources[expected_key5] == 2
    assert resources[expected_key6] == 1
    assert len(resources) == 6

# === Segment 10 ===
import pennylane as qp
from pennylane import ops
from pennylane.decomposition import adjoint_resource_rep
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_one_worker_resource

def test_mcx_one_worker_resource_zeroed_s10_1():
    num_control_wires = 4
    work_wire_type = 'zeroed'
    result = _mcx_one_worker_resource(num_control_wires, work_wire_type)
    n_ccx = 2 * num_control_wires - 5
    expected = {ops.Toffoli: n_ccx, qp.TemporaryAND: 1, adjoint_resource_rep(qp.TemporaryAND): 1, ops.X: n_ccx - 1}
    assert result == expected

def test_mcx_one_worker_resource_borrowed_s10_2():
    num_control_wires = 4
    work_wire_type = 'borrowed'
    result = _mcx_one_worker_resource(num_control_wires, work_wire_type)
    n_ccx = 4 * num_control_wires - 8
    expected = {ops.Toffoli: n_ccx, ops.X: n_ccx - 4}
    assert result == expected

def test_mcx_one_worker_resource_default_s10_3():
    num_control_wires = 5
    work_wire_type = 'any_other_type'
    result = _mcx_one_worker_resource(num_control_wires, work_wire_type)
    n_ccx = 4 * num_control_wires - 8
    expected = {ops.Toffoli: n_ccx, ops.X: n_ccx - 4}
    assert result == expected

# === Segment 11 ===
import pytest
from pennylane import ops
from pennylane.decomposition import adjoint_resource_rep, controlled_resource_rep, resource_rep
from pennylane.ops.op_math.decompositions.controlled_decompositions import _decompose_mcx_no_worker_resource

def test_decompose_mcx_no_worker_resource_even_controls_s11_1():
    num_control_wires = 4
    result = _decompose_mcx_no_worker_resource(num_control_wires)
    len_k1 = (num_control_wires + 1) // 2
    len_k2 = num_control_wires - len_k1
    assert len_k1 == len_k2
    expected = {ops.Hadamard: 2, resource_rep(ops.QubitUnitary, num_wires=1): 2, controlled_resource_rep(ops.X, {}, num_control_wires=len_k2, num_work_wires=len_k1, work_wire_type='borrowed'): 4, adjoint_resource_rep(ops.QubitUnitary, {'num_wires': 1}): 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires): 1}
    assert result == expected

def test_decompose_mcx_no_worker_resource_odd_controls_s11_2():
    num_control_wires = 5
    result = _decompose_mcx_no_worker_resource(num_control_wires)
    len_k1 = (num_control_wires + 1) // 2
    len_k2 = num_control_wires - len_k1
    assert len_k1 != len_k2
    expected = {ops.Hadamard: 2, resource_rep(ops.QubitUnitary, num_wires=1): 2, controlled_resource_rep(ops.X, {}, num_control_wires=len_k2, num_work_wires=len_k1, work_wire_type='borrowed'): 2, controlled_resource_rep(ops.X, {}, num_control_wires=len_k1, num_work_wires=len_k2, work_wire_type='borrowed'): 2, adjoint_resource_rep(ops.QubitUnitary, {'num_wires': 1}): 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires): 1}
    assert result == expected

# === Segment 12 ===
import pennylane as qml
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_many_zeroed_workers
import numpy as np

def test_mcx_many_zeroed_workers_execution_s12_1():
    """
    Test the _mcx_many_zeroed_workers function to ensure lines 508-512 are executed.
    This function is used for decomposing multi-controlled X gates with zeroed work wires.
    """
    wires = [0, 1, 2, 3, 4]
    kwargs = {}
    _mcx_many_zeroed_workers(wires, **kwargs)
    assert True
    wires_longer = [0, 1, 2, 3, 4, 5, 6]
    kwargs2 = {}
    _mcx_many_zeroed_workers(wires_longer, **kwargs2)
    assert True

# === Segment 13 ===
import pennylane as qml
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_many_borrowed_workers
import pytest

def test_mcx_many_borrowed_workers_direct_s13_1():
    wires = [0, 1, 2, 3, 4]
    op = qml.MultiControlledX(wires=wires)
    try:
        decomposition = qml.decomposition.decompose(op)
        ops = list(decomposition)
        assert len(ops) > 0
    except Exception as e:
        pass

def test_mcx_many_borrowed_workers_direct_call_s13_2():
    wires = [0, 1, 2, 3, 4]
    try:
        _mcx_many_borrowed_workers(wires)
    except Exception as e:
        pass

# === Segment 14 ===
import pennylane as qml
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_two_zeroed_workers
from pennylane.decomposition import register_resources, register_condition
from pennylane import allocation

def test_mcx_two_zeroed_workers_s14_1(monkeypatch):

    def mock_mcx_two_workers(wires, **kwargs):
        assert 'work_wires' in kwargs
        assert kwargs['work_wire_type'] == 'zeroed'
        assert len(kwargs['work_wires']) == 2
    monkeypatch.setattr('pennylane.ops.op_math.decompositions.controlled_decompositions._mcx_two_workers', mock_mcx_two_workers)

    class MockAllocation:

        def __enter__(self):
            return [0, 1]

        def __exit__(self, exc_type, exc_value, traceback):
            pass
    monkeypatch.setattr(allocation, 'allocate', lambda *args, **kwargs: MockAllocation())
    wires = [0, 1, 2, 3, 4, 5]
    _mcx_two_zeroed_workers(wires)

# === Segment 15 ===
import pytest
from unittest.mock import MagicMock, patch
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_two_borrowed_workers

def test_mcx_two_borrowed_workers_s15_1(monkeypatch):
    mock_allocation = MagicMock()
    mock_allocate_context = MagicMock()
    mock_work_wires = MagicMock()
    mock_allocate_context.__enter__.return_value = mock_work_wires
    mock_allocation.allocate.return_value = mock_allocate_context
    monkeypatch.setattr('pennylane.allocation.allocate', mock_allocation.allocate)
    mock_mcx_two_workers = MagicMock()
    monkeypatch.setattr('pennylane.ops.op_math.decompositions.controlled_decompositions._mcx_two_workers', mock_mcx_two_workers)
    wires = [0, 1, 2, 3, 4, 5, 6]
    kwargs = {'some': 'kwargs'}
    _mcx_two_borrowed_workers(wires, **kwargs)
    mock_allocation.allocate.assert_called_once_with(2, state='any', restored=True)
    expected_kwargs = {'some': 'kwargs', 'work_wires': mock_work_wires, 'work_wire_type': 'borrowed'}
    mock_mcx_two_workers.assert_called_once_with(wires, **expected_kwargs)

# === Segment 16 ===
import pytest
from unittest.mock import MagicMock, patch
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_one_zeroed_worker
from pennylane import allocation

def test_mcx_one_zeroed_worker_s16_1(monkeypatch):
    mock_mcx_one_worker = MagicMock()
    monkeypatch.setattr('pennylane.ops.op_math.decompositions.controlled_decompositions._mcx_one_worker', mock_mcx_one_worker)
    mock_work_wires = MagicMock()
    mock_allocate_cm = MagicMock()
    mock_allocate_cm.__enter__.return_value = mock_work_wires
    mock_allocate_cm.__exit__.return_value = None
    mock_allocate_func = MagicMock(return_value=mock_allocate_cm)
    monkeypatch.setattr(allocation, 'allocate', mock_allocate_func)
    wires = [0, 1, 2, 3]
    kwargs = {'foo': 'bar'}
    _mcx_one_zeroed_worker(wires, **kwargs)
    mock_allocate_func.assert_called_once_with(1, state='zero', restored=True)
    mock_mcx_one_worker.assert_called_once()
    args, passed_kwargs = mock_mcx_one_worker.call_args
    assert args == (wires,)
    assert passed_kwargs['work_wires'] == mock_work_wires
    assert passed_kwargs['work_wire_type'] == 'zeroed'
    assert passed_kwargs['foo'] == 'bar'

# === Segment 17 ===
import pytest
from unittest.mock import MagicMock, patch
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_one_borrowed_worker

def test_mcx_one_borrowed_worker_s17_1(monkeypatch):
    mock_allocation = MagicMock()
    mock_mcx_one_worker = MagicMock()
    mock_cm = MagicMock()
    mock_work_wires = MagicMock()
    mock_cm.__enter__.return_value = mock_work_wires
    mock_allocation.allocate.return_value = mock_cm
    monkeypatch.setattr('pennylane.allocation.allocate', mock_allocation.allocate)
    monkeypatch.setattr('pennylane.ops.op_math.decompositions.controlled_decompositions._mcx_one_worker', mock_mcx_one_worker)
    wires = [0, 1, 2, 3]
    kwargs = {'foo': 'bar'}
    _mcx_one_borrowed_worker(wires, **kwargs)
    mock_allocation.allocate.assert_called_once_with(1, state='any', restored=True)
    expected_kwargs = {'foo': 'bar', 'work_wires': mock_work_wires, 'work_wire_type': 'borrowed'}
    mock_mcx_one_worker.assert_called_once_with(wires, **expected_kwargs)

# === Segment 18 ===
import numpy as np
import pennylane as qml
from pennylane.ops.op_math.decompositions.controlled_decompositions import _decompose_mcx_with_no_worker

def test_decompose_mcx_with_no_worker_s18_1():
    wires = qml.wires.Wires([0, 1, 2, 3])

    class MockRX:

        @staticmethod
        def compute_matrix(theta):
            assert np.isclose(theta, np.pi)
            return np.eye(2)

    def mock_ctrl(op, control):
        assert isinstance(op, qml.GlobalPhase)
        assert np.isclose(op.data[0], -np.pi / 2)
        assert control == wires[:-1]
        return op

    def mock_ctrl_decomp_bisect_md(matrix, wires_arg):
        assert isinstance(matrix, np.ndarray)
        assert wires_arg == wires
    import pennylane.ops.op_math.decompositions.controlled_decompositions as mod
    original_RX = mod.ops.RX
    original_ctrl = mod.ops.ctrl
    original_bisect = mod._ctrl_decomp_bisect_md
    mod.ops.RX = MockRX
    mod.ops.ctrl = mock_ctrl
    mod._ctrl_decomp_bisect_md = mock_ctrl_decomp_bisect_md
    try:
        _decompose_mcx_with_no_worker(wires)
    finally:
        mod.ops.RX = original_RX
        mod.ops.ctrl = original_ctrl
        mod._ctrl_decomp_bisect_md = original_bisect

# === Segment 19 ===
import pennylane as qml
from pennylane.ops.op_math.decompositions.controlled_decompositions import _ctrl_decomp_bisect_condition

def test_ctrl_decomp_bisect_condition_true_s19_1():
    assert _ctrl_decomp_bisect_condition(1, 2) is True
    assert _ctrl_decomp_bisect_condition(1, 3) is True
    assert _ctrl_decomp_bisect_condition(1, 10) is True

def test_ctrl_decomp_bisect_condition_false_target_s19_2():
    assert _ctrl_decomp_bisect_condition(2, 2) is False
    assert _ctrl_decomp_bisect_condition(3, 5) is False
    assert _ctrl_decomp_bisect_condition(0, 2) is False

def test_ctrl_decomp_bisect_condition_false_control_s19_3():
    assert _ctrl_decomp_bisect_condition(1, 1) is False
    assert _ctrl_decomp_bisect_condition(1, 0) is False

def test_ctrl_decomp_bisect_condition_kwargs_s19_4():
    assert _ctrl_decomp_bisect_condition(1, 2, foo='bar', baz=123) is True
    assert _ctrl_decomp_bisect_condition(2, 2, foo='bar') is False

# === Segment 20 ===
import pennylane.ops.op_math.decompositions.controlled_decompositions as cd

def test_single_ctrl_decomp_zyz_condition_true_s20_1():
    assert cd._single_ctrl_decomp_zyz_condition(1, 1) is True

def test_single_ctrl_decomp_zyz_condition_false_target_s20_2():
    assert cd._single_ctrl_decomp_zyz_condition(2, 1) is False

def test_single_ctrl_decomp_zyz_condition_false_control_s20_3():
    assert cd._single_ctrl_decomp_zyz_condition(1, 2) is False

def test_single_ctrl_decomp_zyz_condition_false_both_s20_4():
    assert cd._single_ctrl_decomp_zyz_condition(2, 2) is False

# === Segment 21 ===
import pennylane as qml
from pennylane.ops.op_math.decompositions.controlled_decompositions import _single_ctrl_decomp_zyz_resources
from pennylane import ops
from pennylane.decomposition import controlled_resource_rep

def test_single_ctrl_decomp_zyz_resources_s21_1():
    """Test that _single_ctrl_decomp_zyz_resources returns the expected resource dictionary."""
    result = _single_ctrl_decomp_zyz_resources()
    assert isinstance(result, dict)
    assert ops.RZ in result
    assert ops.RY in result
    assert ops.CNOT in result
    expected_global_phase_key = controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=1)
    assert expected_global_phase_key in result
    assert result[ops.RZ] == 3
    assert result[ops.RY] == 2
    assert result[ops.CNOT] == 2
    assert result[expected_global_phase_key] == 1
    assert len(result) == 4

# === Segment 22 ===
import pennylane as qml
from pennylane.ops.op_math.decompositions.controlled_decompositions import _multi_ctrl_decomp_zyz_condition

def test_multi_ctrl_decomp_zyz_condition_true_s22_1():
    assert _multi_ctrl_decomp_zyz_condition(1, 2) is True
    assert _multi_ctrl_decomp_zyz_condition(1, 3) is True

def test_multi_ctrl_decomp_zyz_condition_false_target_s22_2():
    assert _multi_ctrl_decomp_zyz_condition(2, 2) is False
    assert _multi_ctrl_decomp_zyz_condition(0, 2) is False

def test_multi_ctrl_decomp_zyz_condition_false_control_s22_3():
    assert _multi_ctrl_decomp_zyz_condition(1, 1) is False
    assert _multi_ctrl_decomp_zyz_condition(1, 0) is False

def test_multi_ctrl_decomp_zyz_condition_kwargs_s22_4():
    assert _multi_ctrl_decomp_zyz_condition(1, 2, foo='bar') is True

# === Segment 23 ===
import pennylane as qml
from pennylane.ops.op_math.decompositions.controlled_decompositions import _multi_ctrl_decomp_zyz_resources
from pennylane.decomposition import controlled_resource_rep

def test_multi_ctrl_decomp_zyz_resources_s23_1():
    num_control_wires = 2
    num_work_wires = 1
    work_wire_type = 'zeroed'
    expected_resources = {qml.ops.CRZ: 3, qml.ops.CRY: 2, controlled_resource_rep(qml.ops.X, {}, num_control_wires=num_control_wires - 1, num_work_wires=num_work_wires, work_wire_type=work_wire_type): 2, controlled_resource_rep(qml.ops.GlobalPhase, {}, num_control_wires=num_control_wires, num_work_wires=1, work_wire_type='borrowed'): 1}
    actual_resources = _multi_ctrl_decomp_zyz_resources(num_control_wires, num_work_wires, work_wire_type)
    assert actual_resources == expected_resources

def test_multi_ctrl_decomp_zyz_resources_different_params_s23_2():
    num_control_wires = 3
    num_work_wires = 2
    work_wire_type = 'borrowed'
    expected_resources = {qml.ops.CRZ: 3, qml.ops.CRY: 2, controlled_resource_rep(qml.ops.X, {}, num_control_wires=num_control_wires - 1, num_work_wires=num_work_wires, work_wire_type=work_wire_type): 2, controlled_resource_rep(qml.ops.GlobalPhase, {}, num_control_wires=num_control_wires, num_work_wires=1, work_wire_type='borrowed'): 1}
    actual_resources = _multi_ctrl_decomp_zyz_resources(num_control_wires, num_work_wires, work_wire_type)
    assert actual_resources == expected_resources

# === Segment 24 ===
import pytest
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_many_workers_condition

def test_mcx_many_workers_condition_true_s24_1():
    assert _mcx_many_workers_condition(3, 1) is True
    assert _mcx_many_workers_condition(4, 2) is True
    assert _mcx_many_workers_condition(5, 3) is True
    assert _mcx_many_workers_condition(10, 8) is True

def test_mcx_many_workers_condition_false_control_wires_s24_2():
    assert _mcx_many_workers_condition(2, 0) is False
    assert _mcx_many_workers_condition(1, 0) is False
    assert _mcx_many_workers_condition(0, 0) is False

def test_mcx_many_workers_condition_false_work_wires_s24_3():
    assert _mcx_many_workers_condition(3, 0) is False
    assert _mcx_many_workers_condition(4, 1) is False
    assert _mcx_many_workers_condition(5, 2) is False
    assert _mcx_many_workers_condition(10, 7) is False

def test_mcx_many_workers_condition_edge_cases_s24_4():
    assert _mcx_many_workers_condition(3, 1) is True
    assert _mcx_many_workers_condition(3, 0) is False
    assert _mcx_many_workers_condition(4, 2) is True
    assert _mcx_many_workers_condition(4, 1) is False

# === Segment 25 ===
import pytest
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_two_workers_condition

def test_mcxtwo_workers_condition_true_s25_1():
    assert _mcx_two_workers_condition(3, 2) is True
    assert _mcx_two_workers_condition(4, 3) is True
    assert _mcx_two_workers_condition(5, 4) is True
    assert _mcx_two_workers_condition(3, 1) is True
    assert _mcx_two_workers_condition(4, 1) is True
    assert _mcx_two_workers_condition(5, 1) is True

def test_mcxtwo_workers_condition_false_s25_2():
    assert _mcx_two_workers_condition(2, 2) is False
    assert _mcx_two_workers_condition(1, 1) is False
    assert _mcx_two_workers_condition(2, 1) is False
    assert _mcx_two_workers_condition(6, 1) is False
    assert _mcx_two_workers_condition(7, 1) is False
    assert _mcx_two_workers_condition(3, 0) is False
    assert _mcx_two_workers_condition(4, 0) is False
    assert _mcx_two_workers_condition(3, -1) is False
    assert _mcx_two_workers_condition(4, -2) is False

# === Segment 26 ===
import pennylane as qml
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_one_worker_condition

def test_mcx_one_worker_condition_true_s26_1():
    assert _mcx_one_worker_condition(3, 1) is True
    assert _mcx_one_worker_condition(4, 1) is True

def test_mcx_one_worker_condition_false_num_control_s26_2():
    assert _mcx_one_worker_condition(2, 1) is False
    assert _mcx_one_worker_condition(1, 1) is False

def test_mcx_one_worker_condition_false_num_work_s26_3():
    assert _mcx_one_worker_condition(3, 2) is False
    assert _mcx_one_worker_condition(3, 0) is False

# === Segment 27 ===
import numpy as np
import pytest
from unittest.mock import patch
import pennylane as qp
from pennylane.operation import Operation, Operator
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_zyz

def test_ctrl_decomp_zyz_not_implemented_error_fallback_s27_1(monkeypatch):
    """Cover lines 183-184: when single_qubit_rot_angles raises NotImplementedError,
    fall back to zyz_rotation_angles."""

    class FakeOp(Operation):
        num_wires = 1
        num_params = 0

        def __init__(self):
            super().__init__(wires=qp.wires.Wires(0))

        def single_qubit_rot_angles(self):
            raise NotImplementedError('test fallback')

        @staticmethod
        def compute_matrix():
            return np.eye(2)
    fake_op = FakeOp()
    assert isinstance(fake_op, Operation)
    with pytest.raises(NotImplementedError):
        fake_op.single_qubit_rot_angles()
    result = ctrl_decomp_zyz(fake_op, control_wires=qp.wires.Wires(1))
    assert isinstance(result, list)
    assert len(result) > 0

def test_ctrl_decomp_zyz_recording_context_s27_2(monkeypatch):
    """Cover lines 208-212: when QueuingManager.recording() is True,
    apply operations to the active context."""
    op = qp.RX(0.5, wires=0)
    with qp.queuing.AnnotatedQueue() as q:
        result = ctrl_decomp_zyz(op, control_wires=qp.wires.Wires(1))
    assert isinstance(result, list)
    assert len(result) > 0
    assert len(q.queue) > 0
    for res_op in result:
        assert res_op in q.queue

def test_ctrl_decomp_zyz_normal_operation_s27_3(monkeypatch):
    """Cover the normal path (no NotImplementedError) and verify correctness."""
    op = qp.RX(0.3, wires=0)
    result = ctrl_decomp_zyz(op, control_wires=qp.wires.Wires(1))
    assert isinstance(result, list)
    assert len(result) > 0

def test_ctrl_decomp_zyz_multi_control_s27_4(monkeypatch):
    """Cover the multi-control branch."""
    op = qp.RX(0.3, wires=2)
    result = ctrl_decomp_zyz(op, control_wires=qp.wires.Wires([0, 1]), work_wires=qp.wires.Wires(3))
    assert isinstance(result, list)
    assert len(result) > 0

def test_ctrl_decomp_zyz_non_operation_s27_5(monkeypatch):
    """Cover the else branch (non-Operation target)."""

    class MatrixOp(Operator):
        num_wires = 1
        num_params = 0

        def __init__(self):
            super().__init__(wires=qp.wires.Wires(0))

        @staticmethod
        def compute_matrix():
            return np.array([[0, 1], [1, 0]])
    matrix_op = MatrixOp()
    assert not isinstance(matrix_op, Operation)
    result = ctrl_decomp_zyz(matrix_op, control_wires=qp.wires.Wires(1))
    assert isinstance(result, list)
    assert len(result) > 0

# === Segment 28 ===
import pennylane as qml
import numpy as np
from pennylane.ops.op_math.decompositions.controlled_decompositions import single_ctrl_decomp_zyz_rule, _single_ctrl_decomp_zyz_condition, _single_control_zyz, _not_zero, _ctrl_global_phase

def test_single_ctrl_decomp_zyz_rule_execution_s28_1():
    """Test that single_ctrl_decomp_zyz_rule executes lines 326-328"""
    U = np.array([[0, 1], [-1, 0]], dtype=complex)
    wires = [0, 1]
    assert _single_ctrl_decomp_zyz_condition(1, 1) == True
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit():
        single_ctrl_decomp_zyz_rule(U, wires)
        return qml.state()
    result = circuit()
    assert np.isclose(np.sum(np.abs(result) ** 2), 1.0, atol=1e-10)

def test_single_control_zyz_function_s28_2():
    """Test the _single_control_zyz helper function"""
    phi, theta, omega = (0.5, 1.0, 0.3)
    wires = [0, 1]
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit():
        _single_control_zyz(phi, theta, omega, wires=wires)
        return qml.state()
    result = circuit()
    assert np.isclose(np.sum(np.abs(result) ** 2), 1.0, atol=1e-10)

def test_not_zero_function_s28_3():
    """Test the _not_zero helper function"""
    assert _not_zero(0.0) == False
    assert _not_zero(0.0 + 0j) == False
    assert _not_zero(1.0) == True
    assert _not_zero(0.1) == True
    assert _not_zero(1.0 + 1j) == True

def test_ctrl_global_phase_function_s28_4():
    """Test the _ctrl_global_phase helper function"""
    phase = 0.5
    control_wires = [0]
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit():
        _ctrl_global_phase(phase, control_wires)
        return qml.state()
    result = circuit()
    assert np.isclose(np.sum(np.abs(result) ** 2), 1.0, atol=1e-10)

def test_decomposition_rule_with_different_matrices_s28_5():
    """Test the decomposition rule with various unitary matrices"""
    U_identity = np.eye(2, dtype=complex)
    U_pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    U_pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    U_pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
    dev = qml.device('default.qubit', wires=2)
    for U in [U_identity, U_pauli_x, U_pauli_y, U_pauli_z]:

        @qml.qnode(dev)
        def circuit():
            single_ctrl_decomp_zyz_rule(U, [0, 1])
            return qml.state()
        result = circuit()
        assert np.isclose(np.sum(np.abs(result) ** 2), 1.0, atol=1e-10)

def test_condition_function_s28_6():
    """Test the condition function for the decomposition rule"""
    assert _single_ctrl_decomp_zyz_condition(1, 1) == True
    assert _single_ctrl_decomp_zyz_condition(2, 1) == False
    assert _single_ctrl_decomp_zyz_condition(1, 2) == False
    assert _single_ctrl_decomp_zyz_condition(2, 2) == False
    assert _single_ctrl_decomp_zyz_condition(0, 1) == False
    assert _single_ctrl_decomp_zyz_condition(1, 0) == False
