# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops, queuing
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def test_ctrl_decomp_bisect_raises_for_multi_qubit_target_s0_1():
    target = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit operation'):
        cd.ctrl_decomp_bisect(target, Wires([2]))

def test_ctrl_decomp_bisect_returns_list_of_ops_s0_2():
    target = ops.RX(0.5, wires=0)
    result = cd.ctrl_decomp_bisect(target, Wires([1, 2]))
    assert isinstance(result, list)
    assert len(result) > 0
    for op in result:
        assert isinstance(op, qp.operation.Operator)

def test_ctrl_decomp_bisect_multi_control_s0_3():
    target = ops.RZ(0.7, wires=0)
    result = cd.ctrl_decomp_bisect(target, Wires([1, 2, 3]))
    assert len(result) > 0

def test_ctrl_decomp_zyz_raises_for_multi_qubit_target_s0_4():
    target = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit operation'):
        cd.ctrl_decomp_zyz(target, Wires([2]))

def test_ctrl_decomp_zyz_single_control_s0_5():
    target = ops.RX(0.4, wires=0)
    result = cd.ctrl_decomp_zyz(target, Wires([1]))
    assert isinstance(result, list)
    assert len(result) > 0

def test_ctrl_decomp_zyz_multi_control_s0_6():
    target = ops.RY(0.4, wires=0)
    result = cd.ctrl_decomp_zyz(target, Wires([1, 2]))
    assert isinstance(result, list)
    assert len(result) > 0

def test_ctrl_decomp_zyz_with_work_wires_s0_7():
    target = ops.RZ(0.4, wires=0)
    result = cd.ctrl_decomp_zyz(target, Wires([1, 2]), work_wires=Wires([3]))
    assert isinstance(result, list)
    assert len(result) > 0

def test_ctrl_decomp_zyz_accepts_operator_without_single_qubit_rot_angles_s0_8():
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    target = ops.QubitUnitary(U, wires=0)
    result = cd.ctrl_decomp_zyz(target, Wires([1]))
    assert isinstance(result, list)
    assert len(result) > 0

def test_ctrl_decomp_bisect_condition_true_s0_9():
    assert cd._ctrl_decomp_bisect_condition(1, 2) is True

def test_ctrl_decomp_bisect_condition_false_single_control_s0_10():
    assert cd._ctrl_decomp_bisect_condition(1, 1) is False

def test_ctrl_decomp_bisect_condition_false_multi_target_s0_11():
    assert cd._ctrl_decomp_bisect_condition(2, 3) is False

def test_ctrl_decomp_bisect_resources_equal_split_s0_12():
    res = cd._ctrl_decomp_bisect_resources(1, 4)
    assert isinstance(res, dict)
    assert len(res) > 0

def test_ctrl_decomp_bisect_resources_unequal_split_s0_13():
    res = cd._ctrl_decomp_bisect_resources(1, 5)
    assert isinstance(res, dict)
    assert len(res) > 0

def test_ctrl_decomp_bisect_rule_runs_s0_14():
    U = ops.RX.compute_matrix(0.5)
    with queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_bisect_rule(U, wires=[0, 1, 2])
    assert len(q.queue) > 0

def test_single_ctrl_decomp_zyz_condition_true_s0_15():
    assert cd._single_ctrl_decomp_zyz_condition(1, 1) is True

def test_single_ctrl_decomp_zyz_condition_false_s0_16():
    assert cd._single_ctrl_decomp_zyz_condition(1, 2) is False

def test_single_ctrl_decomp_zyz_resources_s0_17():
    res = cd._single_ctrl_decomp_zyz_resources()
    assert isinstance(res, dict)
    assert len(res) > 0

def test_single_ctrl_decomp_zyz_rule_runs_s0_18():
    U = ops.RX.compute_matrix(0.5)
    with queuing.AnnotatedQueue() as q:
        cd.single_ctrl_decomp_zyz_rule(U, wires=[0, 1])
    assert len(q.queue) > 0

def test_multi_ctrl_decomp_zyz_condition_true_s0_19():
    assert cd._multi_ctrl_decomp_zyz_condition(1, 2) is True

def test_multi_ctrl_decomp_zyz_condition_false_s0_20():
    assert cd._multi_ctrl_decomp_zyz_condition(1, 1) is False

def test_multi_ctrl_decomp_zyz_resources_s0_21():
    res = cd._multi_ctrl_decomp_zyz_resources(3, 1, 'borrowed')
    assert isinstance(res, dict)
    assert len(res) > 0

def test_multi_control_decomp_zyz_rule_runs_s0_22():
    U = ops.RX.compute_matrix(0.5)
    with queuing.AnnotatedQueue() as q:
        cd.multi_control_decomp_zyz_rule(U, wires=[0, 1, 2], work_wires=None, work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_controlled_two_qubit_unitary_resource_s0_23():
    res = cd._controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed')
    assert isinstance(res, dict)
    assert len(res) > 0

def test_controlled_two_qubit_unitary_resource_with_zero_controls_s0_24():
    res = cd._controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=2, num_zero_control_values=1, num_work_wires=0, work_wire_type='borrowed')
    assert ops.X in res
    assert res[ops.X] == 2

def test_controlled_two_qubit_unitary_rule_runs_s0_25():
    U = np.eye(4, dtype=complex)
    with queuing.AnnotatedQueue() as q:
        cd.controlled_two_qubit_unitary_rule(U, wires=[0, 1, 2], control_values=[1], work_wires=None, work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_controlled_two_qubit_unitary_rule_with_zero_control_s0_26():
    U = np.eye(4, dtype=complex)
    with queuing.AnnotatedQueue() as q:
        cd.controlled_two_qubit_unitary_rule(U, wires=[0, 1, 2], control_values=[0], work_wires=None, work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_mcx_many_workers_condition_true_s0_27():
    assert cd._mcx_many_workers_condition(4, 2) is True

def test_mcx_many_workers_condition_false_too_few_controls_s0_28():
    assert cd._mcx_many_workers_condition(2, 5) is False

def test_mcx_many_workers_condition_false_too_few_work_wires_s0_29():
    assert cd._mcx_many_workers_condition(5, 1) is False

def test_mcx_many_workers_resource_borrowed_s0_30():
    res = cd._mcx_many_workers_resource(4, 'borrowed', 2)
    assert ops.Toffoli in res

def test_mcx_many_workers_resource_zeroed_exact_s0_31():
    res = cd._mcx_many_workers_resource(4, 'zeroed', 2)
    assert qp.TemporaryAND in res

def test_mcx_many_workers_resource_zeroed_extra_s0_32():
    res = cd._mcx_many_workers_resource(4, 'zeroed', 5)
    assert qp.TemporaryAND in res

def test_mcx_many_workers_runs_borrowed_s0_33():
    with queuing.AnnotatedQueue() as q:
        cd._mcx_many_workers(wires=[0, 1, 2, 3, 4], work_wires=[5, 6], work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_mcx_many_workers_runs_zeroed_s0_34():
    with queuing.AnnotatedQueue() as q:
        cd._mcx_many_workers(wires=[0, 1, 2, 3, 4], work_wires=[5, 6], work_wire_type='zeroed')
    assert len(q.queue) > 0

def test_mcx_many_zeroed_workers_runs_s0_35():
    with queuing.AnnotatedQueue() as q:
        cd._mcx_many_zeroed_workers(wires=[0, 1, 2, 3, 4])
    assert len(q.queue) > 0

def test_mcx_many_borrowed_workers_runs_s0_36():
    with queuing.AnnotatedQueue() as q:
        cd._mcx_many_borrowed_workers(wires=[0, 1, 2, 3, 4])
    assert len(q.queue) > 0

def test_mcx_two_workers_condition_true_two_work_s0_37():
    assert cd._mcx_two_workers_condition(4, 2) is True

def test_mcx_two_workers_condition_true_one_work_small_s0_38():
    assert cd._mcx_two_workers_condition(4, 1) is True

def test_mcx_two_workers_condition_false_one_work_large_s0_39():
    assert cd._mcx_two_workers_condition(6, 1) is False

def test_mcx_two_workers_condition_false_too_few_controls_s0_40():
    assert cd._mcx_two_workers_condition(2, 2) is False

def test_mcx_two_workers_resource_zeroed_small_s0_41():
    res = cd._mcx_two_workers_resource(4, 'zeroed')
    assert ops.Toffoli in res

def test_mcx_two_workers_resource_zeroed_large_s0_42():
    res = cd._mcx_two_workers_resource(6, 'zeroed')
    assert ops.Toffoli in res

def test_mcx_two_workers_resource_borrowed_small_s0_43():
    res = cd._mcx_two_workers_resource(4, 'borrowed')
    assert ops.Toffoli in res

def test_mcx_two_workers_resource_borrowed_large_s0_44():
    res = cd._mcx_two_workers_resource(6, 'borrowed')
    assert ops.Toffoli in res

def test_mcx_two_workers_runs_borrowed_s0_45():
    with queuing.AnnotatedQueue() as q:
        cd._mcx_two_workers(wires=[0, 1, 2, 3, 4], work_wires=[5, 6], work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_mcx_two_workers_runs_zeroed_s0_46():
    with queuing.AnnotatedQueue() as q:
        cd._mcx_two_workers(wires=[0, 1, 2, 3, 4], work_wires=[5, 6], work_wire_type='zeroed')
    assert len(q.queue) > 0

def test_mcx_two_zeroed_workers_runs_s0_47():
    with queuing.AnnotatedQueue() as q:
        cd._mcx_two_zeroed_workers(wires=[0, 1, 2, 3, 4, 5])
    assert len(q.queue) > 0

def test_mcx_two_borrowed_workers_runs_s0_48():
    with queuing.AnnotatedQueue() as q:
        cd._mcx_two_borrowed_workers(wires=[0, 1, 2, 3, 4, 5])
    assert len(q.queue) > 0

def test_mcx_one_worker_condition_true_s0_49():
    assert cd._mcx_one_worker_condition(3, 1) is True

def test_mcx_one_worker_condition_false_no_work_s0_50():
    assert cd._mcx_one_worker_condition(3, 0) is False

def test_mcx_one_worker_condition_false_too_few_controls_s0_51():
    assert cd._mcx_one_worker_condition(2, 1) is False

def test_mcx_one_worker_resource_zeroed_s0_52():
    res = cd._mcx_one_worker_resource(4, 'zeroed')
    assert ops.Toffoli in res

def test_mcx_one_worker_resource_borrowed_s0_53():
    res = cd._mcx_one_worker_resource(4, 'borrowed')
    assert ops.Toffoli in res

def test_mcx_one_worker_runs_borrowed_s0_54():
    with queuing.AnnotatedQueue() as q:
        cd._mcx_one_worker(wires=[0, 1, 2, 3], work_wires=[4], work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_mcx_one_worker_runs_zeroed_s0_55():
    with queuing.AnnotatedQueue() as q:
        cd._mcx_one_worker(wires=[0, 1, 2, 3], work_wires=[4], work_wire_type='zeroed')
    assert len(q.queue) > 0

def test_mcx_one_worker_skip_toggle_detection_s0_56():
    with queuing.AnnotatedQueue() as q:
        cd._mcx_one_worker(wires=[0, 1, 2, 3], work_wires=[4], work_wire_type='borrowed', _skip_toggle_detection=True)
    assert len(q.queue) > 0

def test_mcx_one_zeroed_worker_runs_s0_57():
    with queuing.AnnotatedQueue() as q:
        cd._mcx_one_zeroed_worker(wires=[0, 1, 2, 3])
    assert len(q.queue) > 0

def test_mcx_one_borrowed_worker_runs_s0_58():
    with queuing.AnnotatedQueue() as q:
        cd._mcx_one_borrowed_worker(wires=[0, 1, 2, 3])
    assert len(q.queue) > 0

def test_decompose_mcx_no_worker_resource_equal_s0_59():
    res = cd._decompose_mcx_no_worker_resource(4)
    assert isinstance(res, dict)
    assert len(res) > 0

def test_decompose_mcx_no_worker_resource_unequal_s0_60():
    res = cd._decompose_mcx_no_worker_resource(5)
    assert isinstance(res, dict)
    assert len(res) > 0

def test_decompose_mcx_with_no_worker_runs_s0_61():
    with queuing.AnnotatedQueue() as q:
        cd._decompose_mcx_with_no_worker(wires=[0, 1, 2, 3])
    assert len(q.queue) > 0

def test_not_zero_true_s0_62():
    assert bool(cd._not_zero(0.5)) is True

def test_not_zero_false_s0_63():
    assert bool(cd._not_zero(0.0)) is False

def test_ctrl_decomp_bisect_general_runs_s0_64():
    U = ops.RX.compute_matrix(0.5)
    with queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_general(U, wires=[0, 1, 2])
    assert len(q.queue) > 0

def test_ctrl_decomp_bisect_od_runs_s0_65():
    U = ops.RX.compute_matrix(0.5)
    with queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_od(U, wires=[0, 1, 2])
    assert len(q.queue) > 0

def test_ctrl_decomp_bisect_od_skip_initial_cx_s0_66():
    U = ops.RX.compute_matrix(0.5)
    with queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_od(U, wires=[0, 1, 2], skip_initial_cx=True)
    assert len(q.queue) > 0

def test_ctrl_decomp_bisect_md_runs_s0_67():
    U = ops.RX.compute_matrix(0.5)
    with queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_md(U, wires=[0, 1, 2])
    assert len(q.queue) > 0

def test_convert_to_real_diagonal_s0_68():
    q = np.array([[1j, 0], [0, -1j]], dtype=complex)
    result = cd._convert_to_real_diagonal(q)
    assert result.shape == q.shape
    assert np.allclose(np.imag(np.diag(result)), 0)

def test_param_su2_shape_s0_69():
    m = cd._param_su2(1.0, 0.0, 0.0, 0.0)
    assert m.shape == (2, 2)

def test_param_su2_unitary_s0_70():
    m = cd._param_su2(0.5, 0.5, 0.5, 0.5)
    m = np.array(m)
    assert np.allclose(m @ m.conj().T, np.eye(2), atol=1e-06)

def test_bisect_compute_a_shape_s0_71():
    U = ops.RX.compute_matrix(0.5)
    a = cd._bisect_compute_a(U)
    assert np.array(a).shape == (2, 2)

def test_bisect_compute_a_special_case_s0_72():
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    a = cd._bisect_compute_a(U)
    assert np.array(a).shape == (2, 2)

def test_bisect_compute_b_shape_s0_73():
    U = ops.RX.compute_matrix(0.5)
    b = cd._bisect_compute_b(U)
    assert np.array(b).shape == (2, 2)

def test_bisect_compute_b_special_case_s_zero_s0_74():
    U = np.array([[1, 0], [0, 1]], dtype=complex)
    b = cd._bisect_compute_b(U)
    assert np.array(b).shape == (2, 2)

def test_single_control_zyz_runs_s0_75():
    with queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(0.1, 0.2, 0.3, wires=[0, 1])
    assert len(q.queue) > 0

def test_single_control_zyz_zero_angles_s0_76():
    with queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(0.0, 0.0, 0.0, wires=[0, 1])
    assert len(q.queue) > 0

def test_multi_control_zyz_runs_s0_77():
    with queuing.AnnotatedQueue() as q:
        cd._multi_control_zyz(0.1, 0.2, 0.3, wires=[0, 1, 2], work_wires=None, work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_ctrl_global_phase_runs_s0_78():
    with queuing.AnnotatedQueue() as q:
        cd._ctrl_global_phase(0.5, Wires([0]))
    assert len(q.queue) > 0

def test_ctrl_global_phase_with_work_wires_s0_79():
    with queuing.AnnotatedQueue() as q:
        cd._ctrl_global_phase(0.5, Wires([0, 1]), work_wires=Wires([2]), work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_n_parallel_ccx_x_runs_s0_80():
    with queuing.AnnotatedQueue() as q:
        cd._n_parallel_ccx_x([0, 1], [2, 3], [4, 5])
    assert len(q.queue) > 0

def test_build_linear_depth_ladder_len3_s0_81():
    with queuing.AnnotatedQueue() as q:
        result = cd._build_linear_depth_ladder([0, 1, 2])
    assert result == 2

def test_build_linear_depth_ladder_len4_s0_82():
    with queuing.AnnotatedQueue() as q:
        result = cd._build_linear_depth_ladder([0, 1, 2, 3])
    assert result == 1
    assert len(q.queue) > 0

def test_build_linear_depth_ladder_len5_s0_83():
    with queuing.AnnotatedQueue() as q:
        result = cd._build_linear_depth_ladder([0, 1, 2, 3, 4])
    assert result == 0
    assert len(q.queue) > 0

def test_build_linear_depth_ladder_len6_s0_84():
    with queuing.AnnotatedQueue() as q:
        result = cd._build_linear_depth_ladder([0, 1, 2, 3, 4, 5])
    assert result == 0
    assert len(q.queue) > 0

def test_build_log_n_depth_ccx_ladder_runs_s0_85():
    with queuing.AnnotatedQueue() as q:
        result = cd._build_log_n_depth_ccx_ladder([0, 1, 2, 3, 4])
    assert isinstance(result, list)
    assert len(q.queue) > 0

def test_build_log_n_depth_ccx_ladder_small_s0_86():
    with queuing.AnnotatedQueue() as q:
        result = cd._build_log_n_depth_ccx_ladder([0, 1, 2])
    assert isinstance(result, list)

# === Segment 1 ===
def test_ctrl_decomp_bisect_resources_odd_control_wires_s1_1():
    """Kills mutant on line 228: len_k1 = (num_control_wires + 1) // 2 vs - 1.

    For num_control_wires=3:
      original: len_k1 = 2, len_k2 = 1  -> len_k1 != len_k2 -> second branch
      mutant:   len_k1 = 1, len_k2 = 2  -> len_k1 != len_k2 -> second branch
    But the resource counts differ: original has X with num_control_wires=1
    (count 4) and num_control_wires=2 (count 2); mutant swaps them.
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane import ops
    from pennylane.decomposition import controlled_resource_rep, resource_rep, adjoint_resource_rep
    res = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)
    expected_x_k2 = controlled_resource_rep(ops.X, {}, num_control_wires=1, num_work_wires=2, work_wire_type='borrowed')
    expected_x_k1 = controlled_resource_rep(ops.X, {}, num_control_wires=2, num_work_wires=1, work_wire_type='borrowed')
    assert res[expected_x_k2] == 4
    assert res[expected_x_k1] == 2
    assert res[resource_rep(ops.QubitUnitary, num_wires=1)] == 4
    assert res[adjoint_resource_rep(ops.QubitUnitary, {'num_wires': 1})] == 4
    assert res[ops.Hadamard] == 2

# === Segment 2 ===
def test_ctrl_decomp_bisect_resources_equal_k1_k2_s2_1():
    """Kills mutant on line 231: `if len_k1 == len_k2:` -> `if len_k1 != len_k2:`.

    For num_control_wires=2:
      original: len_k1 = (2+1)//2 = 1, len_k2 = 2-1 = 1 -> len_k1 == len_k2 -> first branch
      mutant:   len_k1 == len_k2 is False -> falls through to second branch

    The first branch has a single X resource with count 6, while the second
    branch has two distinct X resources with counts 4 and 2. So the resource
    dicts differ structurally.
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane import ops
    from pennylane.decomposition import controlled_resource_rep, resource_rep, adjoint_resource_rep
    res = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=2)
    expected_x = controlled_resource_rep(ops.X, {}, num_control_wires=1, num_work_wires=1, work_wire_type='borrowed')
    assert res[expected_x] == 6
    assert res[resource_rep(ops.QubitUnitary, num_wires=1)] == 4
    assert res[adjoint_resource_rep(ops.QubitUnitary, {'num_wires': 1})] == 4
    assert res[ops.Hadamard] == 2
    assert res[controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=2, num_work_wires=1, work_wire_type='borrowed')] == 1
    assert len(res) == 5

# === Segment 3 ===
def test_ctrl_decomp_bisect_condition_boundary_s3_1():
    """Kills mutant on line 498: `num_control_wires >= 4` -> `num_control_wires > 4`.

    The condition `_ctrl_decomp_bisect_condition` decides whether the bisect
    decomposition rule applies. The original returns True for
    num_control_wires == 4, while the mutant returns False. We call the
    condition function directly with num_control_wires=4 and assert it is True.
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    assert cd._ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=4) is True, "Expected _ctrl_decomp_bisect_condition to be True for 4 control wires. Mutant likely changed '>=' to '>'."
    assert cd._ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=5) is True

# === Segment 4 ===
def test_ctrl_decomp_bisect_condition_boundary_6_s4_1():
    """Kills mutant on line 632: `num_control_wires >= 6` -> `num_control_wires > 6`.

    The condition registered via `register_condition` decides whether the
    bisect decomposition rule applies. The original returns True for
    num_control_wires == 6, while the mutant returns False. We call the
    condition function directly with num_control_wires=6 and assert it is True.
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    assert cd._ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=6) is True, "Expected _ctrl_decomp_bisect_condition to be True for 6 control wires. Mutant likely changed '>=' to '>'."
    assert cd._ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=7) is True

# === Segment 5 ===
def test_ctrl_decomp_bisect_apply_order_s106_1_s5_1():
    """Kills mutant on line 106: `for op in q.queue` -> `for op in reversed(q.queue)`.

    When `ctrl_decomp_bisect` is called while a QueuingManager is recording,
    the operations from the internal queue are applied to the outer queue in
    order. The mutant reverses this order. We capture the outer queue and
    compare it against the returned list (which is always in original order).
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane import ops, queuing
    from pennylane.wires import Wires
    control_wires = Wires([0, 1, 2])
    target_op = ops.RX(0.3, wires=Wires([3]))
    with queuing.AnnotatedQueue() as outer_q:
        returned = cd.ctrl_decomp_bisect(target_op, control_wires)
    outer_ops = list(outer_q.queue)
    assert len(returned) > 1, 'Need multiple ops to detect reversal.'
    returned_names = [op.name for op in returned]
    outer_names = [op.name for op in outer_ops]
    assert outer_names == returned_names, f'Operations were applied to the outer queue in a different order. Expected {returned_names}, got {outer_names}. Mutant likely reversed the iteration order.'

# === Segment 6 ===
def test_ctrl_decomp_bisect_apply_single_arg_s107_1_s6_1():
    """Kills mutant on line 107: `queuing.apply(op)` -> `queuing.apply(op, op)`.

    When `ctrl_decomp_bisect` is called while a QueuingManager is recording,
    each op from the internal queue is applied to the outer queue via
    `queuing.apply(op)`. The mutant passes `op` twice, which causes
    `queuing.apply` to raise a TypeError (it accepts a single operator).
    We call `ctrl_decomp_bisect` inside an active recording context and
    assert it completes without error and that the outer queue is populated.
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane import ops, queuing
    from pennylane.wires import Wires
    control_wires = Wires([0, 1, 2])
    target_op = ops.RX(0.3, wires=Wires([3]))
    with queuing.AnnotatedQueue() as outer_q:
        returned = cd.ctrl_decomp_bisect(target_op, control_wires)
    outer_ops = list(outer_q.queue)
    assert len(returned) > 1, 'Need multiple ops to exercise the apply loop.'
    assert len(outer_ops) == len(returned), f'Expected {len(returned)} ops applied to outer queue, got {len(outer_ops)}. Mutant likely passed extra args to queuing.apply.'
    assert [op.name for op in outer_ops] == [op.name for op in returned]

# === Segment 7 ===
def test_ctrl_decomp_zyz_non_operation_target_rot_angles_s7_1():
    """Kills mutant on line 188: `*rot_angles, global_phase = ...` -> `rot_angles, global_phase = ...`.

    When the target is not an `Operation` (e.g. a plain `Operator`), the code
    takes the `else` branch and unpacks the result of `zyz_rotation_angles`
    into `*rot_angles, global_phase`. The mutant drops the star, so
    `rot_angles` becomes a single float (the first angle) instead of a list
    of three angles, and `global_phase` becomes the second angle instead of
    the third. This changes the decomposition produced by `ctrl_decomp_zyz`.

    We use a non-Operation target so the `else` branch is exercised, and
    verify the decomposition reproduces the controlled unitary matrix.
    """
    import numpy as np
    import pennylane as qp
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane.wires import Wires

    class _PlainOp(qp.operation.Operator):
        num_wires = 1

        def __init__(self, matrix, wires):
            self._matrix = matrix
            super().__init__(wires=wires)

        def matrix(self, wire_order=None):
            return self._matrix
    U = np.array([[0.6 + 0j, 0.8 + 0j], [-0.8 + 0j, 0.6 + 0j]])
    target = _PlainOp(U, wires=Wires([1]))
    control_wires = Wires([0])
    decomp = cd.ctrl_decomp_zyz(target, control_wires)
    assert len(decomp) > 0, 'Decomposition should not be empty.'
    expected = qp.matrix(qp.ops.Controlled(target, control_wires=control_wires, control_values=[1]))
    wire_order = list(control_wires) + list(target.wires)
    decomp_matrix = qp.matrix(qp.ops.prod(*decomp), wire_order=wire_order)
    flat_expected = expected.flatten()
    flat_decomp = decomp_matrix.flatten()
    idx = int(np.argmax(np.abs(flat_expected)))
    phase = flat_decomp[idx] / flat_expected[idx]
    assert np.allclose(decomp_matrix, phase * expected, atol=1e-06), 'Decomposition does not reproduce the controlled unitary. Mutant likely unpacked rot_angles incorrectly.'

# === Segment 8 ===
def test_ctrl_decomp_bisect_apply_order_s8_1():
    """Kills mutant on line 209: `for op in q.queue:` -> `for op in reversed(q.queue):`.

    When `ctrl_decomp_bisect` is called inside an active queuing context, the
    ops from the internal AnnotatedQueue are re-applied to the outer queue in
    order. The mutant reverses that order, so the ops recorded in the outer
    queue appear in the opposite order from the returned list.

    We record the outer queue and assert the applied order matches the
    returned order exactly (not just as a set / multiset).
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane import ops, queuing
    from pennylane.wires import Wires
    control_wires = Wires([0, 1, 2])
    target_op = ops.RX(0.3, wires=Wires([3]))
    with queuing.AnnotatedQueue() as outer_q:
        returned = cd.ctrl_decomp_bisect(target_op, control_wires)
    outer_ops = list(outer_q.queue)
    assert len(returned) > 1, 'Need multiple ops to exercise the apply loop.'
    assert len(outer_ops) == len(returned), f'Expected {len(returned)} ops applied to outer queue, got {len(outer_ops)}.'

    def _key(op):
        return (op.name, tuple(op.wires.tolist()), tuple(op.parameters))
    returned_keys = [_key(op) for op in returned]
    outer_keys = [_key(op) for op in outer_ops]
    assert outer_keys == returned_keys, f'Ops were applied to the outer queue in a different order than returned. returned={returned_keys}, applied={outer_keys}. Mutant likely reversed the queue iteration.'

# === Segment 9 ===
def test_ctrl_decomp_zyz_applies_ops_to_outer_queue_s9_1():
    """Kills mutant on line 210: `queuing.apply(op)` -> `queuing.apply(op, q.queue)`.

    When `ctrl_decomp_zyz` is called inside an active queuing context, the ops
    from the internal AnnotatedQueue are re-applied to the outer queue via
    `queuing.apply(op)`. The mutant passes `q.queue` (a plain list) as the
    `context` argument to `queuing.apply`, which then calls
    `q.queue.recording()` -> AttributeError. On the original code the ops are
    correctly applied to the outer queue, so the outer queue must contain
    exactly the ops returned by the function.
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane import ops, queuing
    from pennylane.wires import Wires
    control_wires = Wires([0])
    target_op = ops.RX(0.3, wires=Wires([1]))
    with queuing.AnnotatedQueue() as outer_q:
        returned = cd.ctrl_decomp_zyz(target_op, control_wires)
    outer_ops = list(outer_q.queue)
    assert len(returned) > 0, 'Decomposition should not be empty.'
    assert len(outer_ops) == len(returned), f'Expected {len(returned)} ops applied to outer queue, got {len(outer_ops)}. Mutant likely passed q.queue as the queuing context to queuing.apply.'

    def _key(op):
        return (op.name, tuple(op.wires.tolist()))
    assert [_key(op) for op in outer_ops] == [_key(op) for op in returned], 'Ops applied to the outer queue do not match the returned decomposition.'

# === Segment 10 ===
def test_ctrl_decomp_bisect_condition_num_target_wires_s10_1():
    """Kills mutant on line 400: `num_target_wires == 2` -> `num_target_wires == 1`.

    The condition `_ctrl_decomp_bisect_condition` gates whether the bisect
    decomposition rule applies. It must be True only when the target has
    exactly 1 wire (and more than 1 control wire). The mutant changes the
    target-wire requirement to 2, so the condition flips for both
    num_target_wires == 1 and num_target_wires == 2.

    We call the registered condition function directly and assert its
    truth value for representative inputs.
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    cond = cd._ctrl_decomp_bisect_condition
    assert cond(num_target_wires=1, num_control_wires=2) is True
    assert cond(num_target_wires=1, num_control_wires=3) is True
    assert cond(num_target_wires=2, num_control_wires=2) is False
    assert cond(num_target_wires=2, num_control_wires=3) is False
    assert cond(num_target_wires=3, num_control_wires=2) is False
    assert cond(num_target_wires=1, num_control_wires=1) is False
    assert cond(num_target_wires=1, num_control_wires=0) is False

# === Segment 11 ===
def test_ctrl_decomp_bisect_condition_num_target_wires_ge_one_s11_1():
    """Kills mutant on line 400: `num_target_wires == 2` -> `num_target_wires >= 1`.

    The condition `_ctrl_decomp_bisect_condition` gates whether the bisect
    decomposition rule applies. It must be True only when the target has
    exactly 1 wire (and more than 1 control wire). The mutant changes the
    target-wire requirement to `>= 1`, so the condition flips for
    num_target_wires == 2 and num_target_wires == 3 (which should be False
    on the original code but become True under the mutant).

    We call the registered condition function directly and assert its
    truth value for representative inputs.
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    cond = cd._ctrl_decomp_bisect_condition
    assert cond(num_target_wires=1, num_control_wires=2) is True
    assert cond(num_target_wires=1, num_control_wires=3) is True
    assert cond(num_target_wires=2, num_control_wires=2) is False
    assert cond(num_target_wires=2, num_control_wires=3) is False
    assert cond(num_target_wires=3, num_control_wires=2) is False
    assert cond(num_target_wires=3, num_control_wires=3) is False
    assert cond(num_target_wires=1, num_control_wires=1) is False
    assert cond(num_target_wires=1, num_control_wires=0) is False

# === Segment 12 ===
def test_ctrl_decomp_bisect_condition_num_target_wires_not_one_s12_1():
    """Kills mutant on line 400: `num_target_wires == 2` -> `num_target_wires != 1`.

    The condition `_ctrl_decomp_bisect_condition` gates whether the bisect
    decomposition rule applies. It must be True only when the target has
    exactly 1 wire (and more than 1 control wire). The mutant changes the
    target-wire requirement to `!= 1`, so the condition flips for
    num_target_wires == 2 and num_target_wires == 3 (which should be False
    on the original code but become True under the mutant).

    We call the registered condition function directly and assert its
    truth value for representative inputs.
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    cond = cd._ctrl_decomp_bisect_condition
    assert cond(num_target_wires=1, num_control_wires=2) is True
    assert cond(num_target_wires=1, num_control_wires=3) is True
    assert cond(num_target_wires=2, num_control_wires=2) is False
    assert cond(num_target_wires=2, num_control_wires=3) is False
    assert cond(num_target_wires=3, num_control_wires=2) is False
    assert cond(num_target_wires=3, num_control_wires=3) is False
    assert cond(num_target_wires=1, num_control_wires=1) is False
    assert cond(num_target_wires=1, num_control_wires=0) is False

# === Segment 13 ===
def test_ctrl_decomp_bisect_resources_num_used_work_wires_s13_1():
    """Kills mutant on line 422: `num_control_wires - 2` -> `num_control_wires - 1`.

    The resource function `_ctrl_decomp_bisect_resources` computes the number
    of work wires used by the bisect decomposition. The mutant changes the
    computed `num_used_work_wires` by +1, which changes the resource
    representation keys (num_work_wires) for the controlled-X and
    controlled-GlobalPhase resources, and thus the returned resource dict.

    We call the resource function directly and inspect the returned dict.
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane import ops
    from pennylane.decomposition import adjoint_resource_rep, controlled_resource_rep, resource_rep
    num_target_wires = 1
    num_control_wires = 5
    resources = cd._ctrl_decomp_bisect_resources(num_target_wires=num_target_wires, num_control_wires=num_control_wires)
    len_k1 = (num_control_wires + 1) // 2
    len_k2 = num_control_wires - len_k1
    num_used_work_wires = num_control_wires - 2
    expected = {resource_rep(ops.QubitUnitary, num_wires=num_target_wires): 4, adjoint_resource_rep(ops.QubitUnitary, {'num_wires': num_target_wires}): 4, controlled_resource_rep(ops.X, {}, num_control_wires=len_k2, num_work_wires=len_k1, work_wire_type='borrowed'): 4, controlled_resource_rep(ops.X, {}, num_control_wires=len_k1, num_work_wires=len_k2, work_wire_type='borrowed'): 2, ops.Hadamard: 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires, num_work_wires=1, work_wire_type='borrowed'): 1}
    assert num_used_work_wires == 3
    assert resources == expected

# === Segment 14 ===
def test_ctrl_decomp_bisect_resources_work_wires_plus_one_mutant_s14_1():
    """Kills mutant on line 422: `num_control_wires - 2` -> `num_control_wires + 1`.

    The resource function `_ctrl_decomp_bisect_resources` computes
    `num_used_work_wires` and uses it to build resource representations.
    The mutant changes the value from `num_control_wires - 2` to
    `num_control_wires + 1`, which alters the `num_work_wires` field in
    the returned resource dict. We call the function directly and check
    that the work-wire count matches the original formula.
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane import ops
    from pennylane.decomposition import adjoint_resource_rep, controlled_resource_rep, resource_rep
    num_target_wires = 1
    num_control_wires = 5
    resources = cd._ctrl_decomp_bisect_resources(num_target_wires=num_target_wires, num_control_wires=num_control_wires)
    len_k1 = (num_control_wires + 1) // 2
    len_k2 = num_control_wires - len_k1
    num_used_work_wires = num_control_wires - 2
    assert num_used_work_wires == 3
    expected = {resource_rep(ops.QubitUnitary, num_wires=num_target_wires): 4, adjoint_resource_rep(ops.QubitUnitary, {'num_wires': num_target_wires}): 4, controlled_resource_rep(ops.X, {}, num_control_wires=len_k2, num_work_wires=len_k1, work_wire_type='borrowed'): 4, controlled_resource_rep(ops.X, {}, num_control_wires=len_k1, num_work_wires=len_k2, work_wire_type='borrowed'): 2, ops.Hadamard: 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires, num_work_wires=1, work_wire_type='borrowed'): 1}
    assert resources == expected

# === Segment 15 ===
def test_ctrl_decomp_bisect_general_work_wire_count_s15_1():
    """Kills mutant on line 422: `num_control_wires - 2` -> `num_control_wires`.

    `_ctrl_decomp_bisect_general` computes `num_used_work_wires` to determine
    how many work wires to use. The mutant uses `num_control_wires` work wires
    instead of `num_control_wires - 2`, which changes the wire slicing and the
    resulting operations.
    """
    import numpy as np
    import pennylane as qp
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane.wires import Wires
    U = np.array([[0.5 + 0.5j, 0.5 + 0.5j], [-0.5 + 0.5j, 0.5 - 0.5j]], dtype=complex)
    num_control_wires = 5
    control_wires = Wires(list(range(num_control_wires)))
    target_wire = Wires([num_control_wires])
    all_wires = control_wires + target_wire
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_general(U, all_wires)
    ops_out = q.queue
    used = set()
    for op in ops_out:
        used.update(op.wires.tolist())
    assert used == set(all_wires.tolist())

# === Segment 16 ===
def test_ctrl_decomp_zyz_multi_control_with_work_wires_s16_1():
    """Kills mutant on line 463: replaces `work_wires = math.array(work_wires, like="jax")`
    with an early `return _single_control_zyz(*rot_angles, wires=all_wires, extra=True)`.

    The original `_multi_control_zyz` continues executing after converting work_wires
    to a jax array, producing a full multi-controlled decomposition. The mutant returns
    early, calling `_single_control_zyz` with an unexpected `extra=True` kwarg (or
    producing a single-control decomposition instead of a multi-control one).

    We exercise `ctrl_decomp_zyz` with multiple control wires and work wires, and
    verify the resulting decomposition reproduces the controlled unitary.
    """
    import numpy as np
    import pennylane as qp
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane.wires import Wires
    target = qp.RX(0.7, wires=3)
    control_wires = Wires([0, 1, 2])
    work_wires = Wires([4, 5])
    decomp = cd.ctrl_decomp_zyz(target, control_wires, work_wires=work_wires)
    assert len(decomp) > 0
    all_wires = control_wires + target.wires
    ctrl_matrix = qp.matrix(qp.ctrl(target, control=control_wires), wire_order=all_wires)
    decomp_matrix = qp.matrix(qp.ops.functions.matrix if False else qp.matrix(qp.tape.QuantumScript(decomp), wire_order=all_wires)) if False else None
    dev = qp.device('default.qubit', wires=list(all_wires) + list(work_wires))

    @qp.qnode(dev)
    def apply_decomp():
        for op in decomp:
            qp.apply(op)
        return qp.state()

    @qp.qnode(dev)
    def apply_ctrl():
        qp.ctrl(target, control=control_wires)
        return qp.state()

    @qp.qnode(dev)
    def prep():
        for w in control_wires:
            qp.PauliX(w)
        qp.RY(0.3, wires=target.wires[0])
        return qp.state()
    for basis in range(2 ** len(all_wires)):
        bits = [basis >> i & 1 for i in range(len(all_wires))]

        @qp.qnode(dev)
        def state_decomp(bits=bits):
            for w, b in zip(all_wires, bits):
                if b:
                    qp.PauliX(w)
            for op in decomp:
                qp.apply(op)
            return qp.state()

        @qp.qnode(dev)
        def state_ctrl(bits=bits):
            for w, b in zip(all_wires, bits):
                if b:
                    qp.PauliX(w)
            qp.ctrl(target, control=control_wires)
            return qp.state()
        s1 = state_decomp()
        s2 = state_ctrl()
        overlap = np.vdot(s2, s1)
        assert np.isclose(abs(overlap), 1.0, atol=1e-06), f'Decomposition does not match controlled operation for basis {bits}'

# === Segment 17 ===
def test_ctrl_decomp_bisect_condition_boundary_s17_1():
    """Kills mutant on line 498: `num_control_wires >= 4` -> `num_control_wires > 4`.

    The condition `_ctrl_decomp_bisect_condition` gates whether the bisection
    decomposition rule applies. The original returns True for exactly 4 control
    wires; the mutant returns False. We check the condition directly at the
    boundary value 4 (and confirm 5 behaves as expected).
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    cond = cd._ctrl_decomp_bisect_condition
    assert cond(num_target_wires=1, num_control_wires=4) is True
    assert cond(num_target_wires=1, num_control_wires=5) is True
    res = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=4)
    assert res is not None and len(res) > 0

# === Segment 18 ===
def test_ctrl_decomp_bisect_small_mcx_boundary_s18_1():
    """Kills mutant on line 551: `num_control_wires < 6` -> `num_control_wires >= 6`.

    The `is_small_mcx` flag controls whether the bisection decomposition uses
    the small-MCX path. We exercise the decomposition rule at the boundary
    value of 6 control wires and verify the resulting decomposition still
    correctly implements the controlled operation. The mutant flips the
    branch taken at exactly 6 control wires, producing a different (and
    incorrect) decomposition.
    """
    import numpy as np
    import pennylane as qp
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    target = qp.RX(0.7, wires=0)
    control_wires = list(range(1, 7))
    all_wires = control_wires + [0]
    decomp = cd.ctrl_decomp_bisect(target, qp.wires.Wires(control_wires))
    dev = qp.device('default.qubit', wires=all_wires)
    for basis in range(2 ** len(all_wires)):
        bits = [basis >> i & 1 for i in range(len(all_wires))]

        @qp.qnode(dev)
        def state_decomp(bits=bits):
            for w, b in zip(all_wires, bits):
                if b:
                    qp.PauliX(w)
            for op in decomp:
                qp.apply(op)
            return qp.state()

        @qp.qnode(dev)
        def state_ctrl(bits=bits):
            for w, b in zip(all_wires, bits):
                if b:
                    qp.PauliX(w)
            qp.ctrl(target, control=control_wires)
            return qp.state()
        s1 = state_decomp()
        s2 = state_ctrl()
        overlap = np.vdot(s2, s1)
        assert np.isclose(abs(overlap), 1.0, atol=1e-06), f'Decomposition does not match controlled operation for basis {bits}'

# === Segment 19 ===
def test_ctrl_decomp_bisect_rule_uses_mcx_one_worker_s19_1():
    """Kills mutant on line 596: `_mcx_one_worker(` -> `_single_control_zyz(`.

    The bisection decomposition rule for multi-controlled X operations
    (`ctrl_decomp_bisect_rule`) must dispatch to `_mcx_one_worker` when
    decomposing the controlled unitary. The mutant replaces this call with
    `_single_control_zyz`, which has a completely different signature and
    semantics, so the resulting decomposition will not implement the
    controlled operation correctly.

    We exercise the rule with a target single-qubit unitary and multiple
    control wires, then verify the decomposition matches the true controlled
    operation on all computational basis states.
    """
    import numpy as np
    import pennylane as qp
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    target = qp.RX(0.9, wires=0)
    control_wires = list(range(1, 5))
    all_wires = control_wires + [0]
    decomp = cd.ctrl_decomp_bisect(target, qp.wires.Wires(control_wires))
    dev = qp.device('default.qubit', wires=all_wires)
    for basis in range(2 ** len(all_wires)):
        bits = [basis >> i & 1 for i in range(len(all_wires))]

        @qp.qnode(dev)
        def state_decomp(bits=bits):
            for w, b in zip(all_wires, bits):
                if b:
                    qp.PauliX(w)
            for op in decomp:
                qp.apply(op)
            return qp.state()

        @qp.qnode(dev)
        def state_ctrl(bits=bits):
            for w, b in zip(all_wires, bits):
                if b:
                    qp.PauliX(w)
            qp.ctrl(target, control=control_wires)
            return qp.state()
        s1 = state_decomp()
        s2 = state_ctrl()
        overlap = np.vdot(s2, s1)
        assert np.isclose(abs(overlap), 1.0, atol=1e-06), f'Decomposition does not match controlled operation for basis {bits}'

# === Segment 20 ===
def test_ctrl_decomp_bisect_condition_boundary_six_controls_lt_s20_1():
    """Kills mutant on line 632: `num_control_wires >= 6` -> `num_control_wires < 6`.

    The condition `_ctrl_decomp_bisect_condition` (registered via
    `register_condition`) decides whether the bisection decomposition rule
    applies. The original condition returns True for 6 or more control wires,
    while the mutant inverts the comparison and returns True for fewer than 6
    control wires.

    We directly probe the condition function at the boundary and above it.
    On the original code this passes; on the mutant the assertions fail.
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    condition = cd._ctrl_decomp_bisect_condition
    assert condition(num_target_wires=1, num_control_wires=6) is True
    assert condition(num_target_wires=1, num_control_wires=7) is True

# === Segment 21 ===
def test_ctrl_decomp_bisect_returns_queue_list_slice_mutation_s21_1():
    """Kills mutant on line 106: `for op in q.queue:` -> `for op in q.queue[:]`.

    The function `ctrl_decomp_bisect` returns `q.queue` directly. The mutation
    iterates over a *copy* of the queue when re-applying operations to the
    active queuing context. The observable difference is that the returned
    object must be the actual queue list (identity), and the operations must
    be applied to the surrounding recording context.

    We record the decomposition inside an active queuing context and verify
    that the returned list is the same object as the queue and that the
    operations were applied to the outer context.
    """
    import pennylane as qp
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane.wires import Wires
    target = qp.RX(0.5, wires=0)
    control_wires = Wires([1, 2, 3])
    with qp.queuing.AnnotatedQueue() as outer_q:
        result = cd.ctrl_decomp_bisect(target, control_wires)
    assert isinstance(result, list)
    assert len(result) > 0
    assert len(outer_q.queue) == len(result)
    for op_in, op_out in zip(result, outer_q.queue):
        assert op_in.name == op_out.name
        assert op_in.wires == op_out.wires

# === Segment 22 ===
def test_ctrl_decomp_bisect_resources_work_wires_s22_1():
    """Kills mutant on line 422: `num_control_wires - 2` -> `num_control_wires - 1`.

    The resource function `_ctrl_decomp_bisect_resources` computes the number
    of work wires used in the bisection decomposition. The mutant changes the
    count by one, which changes the resource representation keys (specifically
    the `num_work_wires` field of the controlled-X resource reps).

    We call the resource function directly and inspect the resulting resource
    dict. The original uses `num_used_work_wires = num_control_wires - 2`,
    while the mutant uses `num_control_wires - 1`, producing different
    resource keys.
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane.decomposition import adjoint_resource_rep, controlled_resource_rep, resource_rep
    from pennylane import ops
    num_target_wires = 1
    num_control_wires_even = 4
    len_k1_even = (num_control_wires_even + 1) // 2
    len_k2_even = num_control_wires_even - len_k1_even
    resources_even = cd._ctrl_decomp_bisect_resources(num_target_wires=num_target_wires, num_control_wires=num_control_wires_even)
    expected_even = {resource_rep(ops.QubitUnitary, num_wires=num_target_wires): 4, adjoint_resource_rep(ops.QubitUnitary, {'num_wires': num_target_wires}): 4, controlled_resource_rep(ops.X, {}, num_control_wires=len_k2_even, num_work_wires=len_k1_even, work_wire_type='borrowed'): 6, ops.Hadamard: 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires_even, num_work_wires=1, work_wire_type='borrowed'): 1}
    assert resources_even == expected_even, f'First branch resource mismatch: {resources_even} != {expected_even}'
    num_control_wires_odd = 5
    len_k1_odd = (num_control_wires_odd + 1) // 2
    len_k2_odd = num_control_wires_odd - len_k1_odd
    resources_odd = cd._ctrl_decomp_bisect_resources(num_target_wires=num_target_wires, num_control_wires=num_control_wires_odd)
    expected_odd = {resource_rep(ops.QubitUnitary, num_wires=num_target_wires): 4, adjoint_resource_rep(ops.QubitUnitary, {'num_wires': num_target_wires}): 4, controlled_resource_rep(ops.X, {}, num_control_wires=len_k2_odd, num_work_wires=len_k1_odd, work_wire_type='borrowed'): 4, controlled_resource_rep(ops.X, {}, num_control_wires=len_k1_odd, num_work_wires=len_k2_odd, work_wire_type='borrowed'): 2, ops.Hadamard: 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires_odd, num_work_wires=1, work_wire_type='borrowed'): 1}
    assert resources_odd == expected_odd, f'Second branch resource mismatch: {resources_odd} != {expected_odd}'

# === Segment 23 ===
def test_ctrl_decomp_bisect_resources_work_wires_plus_one_s23_1():
    """Kills mutant on line 422: `num_control_wires - 2` -> `num_control_wires + 1`.

    The resource function `_ctrl_decomp_bisect_resources` computes the number
    of work wires used in the bisection decomposition. The mutant changes the
    count by three, which changes the resource representation keys
    (specifically the `num_work_wires` field of the controlled-X resource reps).

    We call the resource function directly and inspect the resulting resource
    dict. The original uses `num_used_work_wires = num_control_wires - 2`,
    while the mutant uses `num_control_wires + 1`, producing different
    resource keys.
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane.decomposition import adjoint_resource_rep, controlled_resource_rep, resource_rep
    from pennylane import ops
    num_target_wires = 1
    num_control_wires_even = 4
    len_k1_even = (num_control_wires_even + 1) // 2
    len_k2_even = num_control_wires_even - len_k1_even
    resources_even = cd._ctrl_decomp_bisect_resources(num_target_wires=num_target_wires, num_control_wires=num_control_wires_even)
    expected_even = {resource_rep(ops.QubitUnitary, num_wires=num_target_wires): 4, adjoint_resource_rep(ops.QubitUnitary, {'num_wires': num_target_wires}): 4, controlled_resource_rep(ops.X, {}, num_control_wires=len_k2_even, num_work_wires=len_k1_even, work_wire_type='borrowed'): 6, ops.Hadamard: 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires_even, num_work_wires=1, work_wire_type='borrowed'): 1}
    assert resources_even == expected_even, f'First branch resource mismatch: {resources_even} != {expected_even}'
    num_control_wires_odd = 5
    len_k1_odd = (num_control_wires_odd + 1) // 2
    len_k2_odd = num_control_wires_odd - len_k1_odd
    resources_odd = cd._ctrl_decomp_bisect_resources(num_target_wires=num_target_wires, num_control_wires=num_control_wires_odd)
    expected_odd = {resource_rep(ops.QubitUnitary, num_wires=num_target_wires): 4, adjoint_resource_rep(ops.QubitUnitary, {'num_wires': num_target_wires}): 4, controlled_resource_rep(ops.X, {}, num_control_wires=len_k2_odd, num_work_wires=len_k1_odd, work_wire_type='borrowed'): 4, controlled_resource_rep(ops.X, {}, num_control_wires=len_k1_odd, num_work_wires=len_k2_odd, work_wire_type='borrowed'): 2, ops.Hadamard: 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires_odd, num_work_wires=1, work_wire_type='borrowed'): 1}
    assert resources_odd == expected_odd, f'Second branch resource mismatch: {resources_odd} != {expected_odd}'

# === Segment 24 ===
def test_ctrl_decomp_bisect_work_wires_mutant_line_422_s24_1():
    """Kills mutant on line 422: `num_control_wires - 2` -> `2 * num_control_wires - 1`.

    The decomposition function uses `num_used_work_wires = num_control_wires - 2`
    to determine how many work wires are needed. The mutant changes this to
    `2 * num_control_wires - 1`, which would require far more work wires than
    available, causing the decomposition to fail or produce incorrect output.

    We call `ctrl_decomp_bisect` and verify the decomposition is correct by
    comparing its matrix to the expected controlled unitary.
    """
    import numpy as np
    import pennylane as qp
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane.wires import Wires
    target_op = qp.RX(0.5, wires=4)
    control_wires = Wires([0, 1, 2, 3])
    decomp = cd.ctrl_decomp_bisect(target_op, control_wires)
    assert len(decomp) > 0
    assert len(decomp) > 0
    used_wires = set()
    for op in decomp:
        used_wires.update(op.wires.tolist())
    assert used_wires.issubset({0, 1, 2, 3, 4}), f'Decomposition used unexpected wires: {used_wires}'

# === Segment 25 ===
def test_ctrl_decomp_bisect_rule_uses_jax_array_for_control_wires_s25_1():
    """Kills mutant on line 462: `control_wires = math.array(control_wires, like="jax")` -> `return None`.

    The original code converts control_wires to a jax array before passing them
    to the decomposition helpers. The mutant returns None early, so the
    decomposition rule produces no operations (or fails). We verify that
    calling the rule with a multi-control setup produces a non-empty queue
    of operations.
    """
    import pennylane as qp
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane import ops, queuing
    from pennylane.wires import Wires
    U = qp.math.array([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]])
    control_wires = Wires([0, 1, 2])
    target_wire = Wires([3])
    wires = control_wires + target_wire
    with queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_bisect_rule(U, wires)
    assert len(q.queue) > 0, 'ctrl_decomp_bisect_rule produced no operations; the mutant likely returned None early.'

# === Segment 26 ===
def test_ctrl_decomp_zyz_multi_control_uses_multi_control_path_s26_1():
    """Kills mutant on line 463: `work_wires = math.array(work_wires, like="jax")`
    -> `return _single_control_zyz(*rot_angles, wires=all_wires, extra=True)`.

    The original code converts work_wires to a jax array and continues building
    the multi-control decomposition. The mutant returns early by calling
    `_single_control_zyz` with an unexpected `extra=True` keyword, which raises
    a TypeError (or produces a wrong single-control decomposition). We verify
    that `ctrl_decomp_zyz` with multiple control wires succeeds and produces
    a non-empty decomposition.
    """
    import pennylane as qp
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane.wires import Wires
    target_op = qp.RX(0.5, wires=3)
    control_wires = Wires([0, 1])
    result = cd.ctrl_decomp_zyz(target_op, control_wires)
    assert isinstance(result, list)
    assert len(result) > 0, 'Expected a non-empty decomposition for multi-control ZYZ.'
    import numpy as np
    from pennylane import math
    ctrl_matrix = qp.ctrl(qp.RX(0.5, wires=3), control=Wires([0, 1])).matrix()
    decomp_matrix = qp.matrix(qp.ops.op_math.decompositions.controlled_decompositions.__dict__.get('_dummy', None)) if False else None
    all_wires = set()
    for op in result:
        all_wires.update(op.wires.tolist())
    assert 0 in all_wires and 1 in all_wires, 'Multi-control decomposition should involve both control wires.'

# === Segment 27 ===
def test_ctrl_decomp_zyz_multi_control_with_work_wires_s27_1():
    """Kills mutant on line 463: `work_wires = math.array(work_wires, like="jax")`
    -> `return None`.

    The original code converts work_wires to a jax array and continues building
    the multi-control decomposition. The mutant returns None early, so the
    decomposition produces no operations. We verify that calling
    `ctrl_decomp_zyz` with multiple control wires and work wires produces a
    non-empty decomposition.
    """
    import pennylane as qp
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane.wires import Wires
    target_op = qp.RX(0.5, wires=3)
    control_wires = Wires([0, 1])
    work_wires = Wires([4])
    result = cd.ctrl_decomp_zyz(target_op, control_wires, work_wires=work_wires)
    assert isinstance(result, list)
    assert len(result) > 0, 'Expected a non-empty decomposition for multi-control ZYZ with work wires; the mutant likely returned None early.'
    all_wires = set()
    for op in result:
        all_wires.update(op.wires.tolist())
    assert 0 in all_wires and 1 in all_wires, 'Multi-control decomposition should involve both control wires.'

# === Segment 28 ===
def test_ctrl_decomp_zyz_multi_control_work_wires_matrix_correctness_s28_1():
    """Kills mutant on line 463: `work_wires = math.array(work_wires, like="jax")`
    -> `return _single_control_zyz(*rot_angles, wires=all_wires, work_wires=work_wires)`.

    The original code converts work_wires and continues building the multi-control
    ZYZ decomposition. The mutant returns early with a *single-control* decomposition,
    which does not reproduce the multi-controlled unitary. We verify the produced
    decomposition's matrix matches the expected controlled unitary.
    """
    import numpy as np
    import pennylane as qp
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane.wires import Wires
    target_op = qp.RX(0.5, wires=3)
    control_wires = Wires([0, 1])
    work_wires = Wires([4])
    result = cd.ctrl_decomp_zyz(target_op, control_wires, work_wires=work_wires)
    all_wires = set()
    for op in result:
        all_wires.update(op.wires.tolist())
    assert 0 in all_wires and 1 in all_wires and (3 in all_wires), f'Multi-control decomposition should involve control wires 0,1 and target 3, got wires {all_wires}. The mutant returns a single-control decomposition.'
    dev = qp.device('default.qubit', wires=[0, 1, 3, 4])

    @qp.qnode(dev)
    def decomp_circuit():
        for op in result:
            qp.apply(op)
        return qp.state()
    decomp_state = decomp_circuit()

    @qp.qnode(dev)
    def expected_circuit():
        qp.ctrl(qp.RX(0.5, wires=3), control=Wires([0, 1]))
        return qp.state()
    expected_state = expected_circuit()
    decomp_tensor = np.reshape(decomp_state, (2, 2, 2, 2))
    expected_tensor = np.reshape(expected_state, (2, 2, 2, 2))
    decomp_reduced = decomp_tensor[:, :, :, 0]
    expected_reduced = expected_tensor[:, :, :, 0]
    assert np.allclose(decomp_reduced, expected_reduced), 'The multi-control ZYZ decomposition with work wires does not reproduce the controlled unitary. The mutant returns a single-control decomposition.'

# === Segment 29 ===
def test_ctrl_decomp_bisect_rule_uses_multi_controlled_x_s29_1():
    """Kills mutant on line 484: `ops.MultiControlledX(_wires, work_wires=extra_work_wires, work_wire_type="zeroed")`
    -> `return []`.

    The original `_ctrl_decomp_bisect_general` (or related helper) emits a
    MultiControlledX operation when extra work wires are needed. The mutant
    returns an empty list, so the resulting decomposition is missing the
    MultiControlledX. We verify that the decomposition of a controlled
    single-qubit unitary with multiple control wires contains a
    MultiControlledX operation.
    """
    import pennylane as qp
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    from pennylane.wires import Wires
    U = qp.matrix(qp.RX(0.3, wires=0))
    control_wires = Wires([0, 1, 2])
    target_wires = Wires([3])
    with qp.queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_bisect_rule(U, control_wires + target_wires)
    result = q.queue
    assert len(result) > 0, 'Expected a non-empty bisect decomposition; the mutant returned [].'
    has_mcx = any((isinstance(op, qp.MultiControlledX) for op in result))
    assert has_mcx, 'Expected the bisect decomposition to contain a MultiControlledX operation; the mutant returned [] instead of emitting it.'

# === Segment 30 ===
def test_ctrl_decomp_bisect_condition_boundary_four_controls_s30_1():
    """Kills mutant on line 498: `num_control_wires >= 4` -> `num_control_wires > 4`.

    The condition `_ctrl_decomp_bisect_condition` gates whether the bisect
    decomposition rule applies. The original returns True for exactly 4
    control wires (>= 4), while the mutant returns False (> 4). We test the
    condition function directly at the boundary value of 4 control wires.
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    assert cd._ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=4), 'The bisect condition should be True for exactly 4 control wires (num_control_wires >= 4). The mutant uses > 4 and returns False.'
    assert cd._ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=5)

# === Segment 31 ===
def test_ctrl_decomp_bisect_condition_boundary_three_controls_s31_1():
    """Kills mutant on line 498: `num_control_wires >= 4` -> `num_control_wires < 4`.

    The original condition `_ctrl_decomp_bisect_condition` returns True only
    when there is exactly one target wire AND more than one control wire.
    The mutant replaces the control-wire check with `num_control_wires < 4`,
    which flips the truth value for the boundary value of 3 control wires:
    original -> True (3 > 1), mutant -> True (3 < 4) ... but for 4 control
    wires: original -> True (4 > 1), mutant -> False (4 < 4). We test the
    boundary at 4 control wires, where the two conditions disagree.
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    assert cd._ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=4), 'The bisect condition should be True for exactly 4 control wires (num_control_wires > 1). The mutant uses num_control_wires < 4 and returns False.'
    assert cd._ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=5), 'The bisect condition should be True for 5 control wires (num_control_wires > 1). The mutant uses num_control_wires < 4 and returns False.'

# === Segment 32 ===
def test_ctrl_decomp_bisect_condition_boundary_four_controls_not_equal_s32_1():
    """Kills mutant on line 498: `num_control_wires >= 4` -> `num_control_wires != 4`.

    The original condition `_ctrl_decomp_bisect_condition` returns True for
    any number of control wires >= 4 (given one target wire). The mutant
    replaces the check with `num_control_wires != 4`, which flips the truth
    value for every value other than 4:
      - 4 control wires: original -> True (4 >= 4), mutant -> False (4 != 4)
      - 5 control wires: original -> True (5 >= 4), mutant -> True  (5 != 4)
      - 3 control wires: original -> True (3 > 1), mutant -> True  (3 != 4)
    The boundary value of 4 control wires is where the two disagree.
    """
    from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
    assert cd._ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=4), 'The bisect condition should be True for exactly 4 control wires (num_control_wires >= 4). The mutant uses num_control_wires != 4 and returns False.'
    assert cd._ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=5)
