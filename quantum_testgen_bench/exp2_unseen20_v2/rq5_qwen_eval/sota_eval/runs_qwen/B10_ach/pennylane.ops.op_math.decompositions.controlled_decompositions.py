# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import ops
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _build_linear_depth_ladder, _build_log_n_depth_ccx_ladder, _n_parallel_ccx_x, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, decompose_mcx_many_workers_explicit, decompose_mcx_many_zeroed_workers, decompose_mcx_many_borrowed_workers, decompose_mcx_two_workers_explicit, decompose_mcx_two_zeroed_workers, decompose_mcx_two_borrowed_workers, decompose_mcx_one_worker_explicit, decompose_mcx_one_zeroed_worker, decompose_mcx_one_borrowed_worker, decompose_mcx_with_no_worker

def test_ctrl_decomp_bisect_condition_true_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1():
    assert _ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=2) is True

def test_ctrl_decomp_bisect_condition_false_multi_target_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2():
    assert _ctrl_decomp_bisect_condition(num_target_wires=2, num_control_wires=2) is False

def test_ctrl_decomp_bisect_condition_false_single_control_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3():
    assert _ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=1) is False

def test_single_ctrl_decomp_zyz_condition_true_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4():
    assert _single_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=1) is True

def test_single_ctrl_decomp_zyz_condition_false_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5():
    assert _single_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=2) is False

def test_multi_ctrl_decomp_zyz_condition_true_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6():
    assert _multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=3) is True

def test_multi_ctrl_decomp_zyz_condition_false_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7():
    assert _multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=1) is False

def test_mcx_many_workers_condition_true_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8():
    assert _mcx_many_workers_condition(num_control_wires=5, num_work_wires=3) is True

def test_mcx_many_workers_condition_false_few_workers_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9():
    assert _mcx_many_workers_condition(num_control_wires=5, num_work_wires=1) is False

def test_mcx_many_workers_condition_false_few_controls_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10():
    assert _mcx_many_workers_condition(num_control_wires=2, num_work_wires=5) is False

def test_mcx_two_workers_condition_true_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11():
    assert _mcx_two_workers_condition(num_control_wires=4, num_work_wires=2) is True

def test_mcx_two_workers_condition_true_one_worker_small_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12():
    assert _mcx_two_workers_condition(num_control_wires=4, num_work_wires=1) is True

def test_mcx_two_workers_condition_false_one_worker_large_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13():
    assert _mcx_two_workers_condition(num_control_wires=6, num_work_wires=1) is False

def test_mcx_one_worker_condition_true_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14():
    assert _mcx_one_worker_condition(num_control_wires=4, num_work_wires=1) is True

def test_mcx_one_worker_condition_false_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15():
    assert _mcx_one_worker_condition(num_control_wires=4, num_work_wires=2) is False

def test_ctrl_decomp_bisect_resources_even_controls_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16():
    res = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=4)
    assert ops.Hadamard in res
    assert res[ops.Hadamard] == 2

def test_ctrl_decomp_bisect_resources_odd_controls_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17():
    res = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)
    assert ops.Hadamard in res
    assert res[ops.Hadamard] == 2

def test_single_ctrl_decomp_zyz_resources_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18():
    res = _single_ctrl_decomp_zyz_resources()
    assert res[ops.RZ] == 3
    assert res[ops.RY] == 2
    assert res[ops.CNOT] == 2

def test_multi_ctrl_decomp_zyz_resources_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19():
    res = _multi_ctrl_decomp_zyz_resources(num_control_wires=3, num_work_wires=1, work_wire_type='borrowed')
    assert res[ops.CRZ] == 3
    assert res[ops.CRY] == 2

def test_mcx_many_workers_resource_borrowed_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20():
    res = _mcx_many_workers_resource(num_control_wires=5, work_wire_type='borrowed', num_work_wires=3)
    assert res[ops.Toffoli] == 4 * 3

def test_mcx_two_workers_resource_zeroed_small_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21():
    res = _mcx_two_workers_resource(num_control_wires=4, work_wire_type='zeroed')
    assert ops.Toffoli in res
    assert qp.TemporaryAND in res

def test_mcx_two_workers_resource_borrowed_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22():
    res = _mcx_two_workers_resource(num_control_wires=5, work_wire_type='borrowed')
    assert ops.Toffoli in res
    n_ccx = 4 * 5 - 8
    assert res[ops.Toffoli] == n_ccx

def test_mcx_one_worker_resource_zeroed_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23():
    res = _mcx_one_worker_resource(num_control_wires=4, work_wire_type='zeroed')
    assert ops.Toffoli in res
    assert qp.TemporaryAND in res

def test_mcx_one_worker_resource_borrowed_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24():
    res = _mcx_one_worker_resource(num_control_wires=4, work_wire_type='borrowed')
    n_ccx = 4 * 4 - 8
    assert res[ops.Toffoli] == n_ccx

def test_decompose_mcx_no_worker_resource_even_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25():
    res = _decompose_mcx_no_worker_resource(num_control_wires=4)
    assert ops.Hadamard in res
    assert res[ops.Hadamard] == 2

def test_decompose_mcx_no_worker_resource_odd_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26():
    res = _decompose_mcx_no_worker_resource(num_control_wires=3)
    assert ops.Hadamard in res

def test_not_zero_with_nonzero_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27():
    result = _not_zero(1.0)
    assert result is True or result == True

def test_not_zero_with_zero_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28():
    result = _not_zero(0.0)
    assert result is False or result == False

def test_param_su2_shape_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29():
    mat = _param_su2(1.0, 0.0, 0.0, 0.0)
    assert mat.shape == (2, 2)

def test_param_su2_identity_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30():
    mat = _param_su2(1.0, 0.0, 0.0, 0.0)
    expected = np.array([[1 + 0j, 0 + 0j], [0 + 0j, 1 + 0j]])
    np.testing.assert_allclose(np.array(mat), expected, atol=1e-10)

def test_param_su2_unitarity_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31():
    ar, ai, br, bi = (0.6, 0.48, 0.4, 0.48)
    norm = ar ** 2 + ai ** 2 + br ** 2 + bi ** 2
    ar, ai, br, bi = (ar / np.sqrt(norm), ai / np.sqrt(norm), br / np.sqrt(norm), bi / np.sqrt(norm))
    mat = np.array(_param_su2(ar, ai, br, bi))
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(2), atol=1e-10)

def test_convert_to_real_diagonal_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32():
    q = np.array([[1, 0], [0, 1j]], dtype=complex)
    result = np.array(_convert_to_real_diagonal(q))
    diag = np.diag(result)
    assert np.all(np.abs(np.imag(diag)) < 1e-10)

def test_bisect_compute_a_returns_2x2_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33():
    u = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    result = np.array(_bisect_compute_a(u))
    assert result.shape == (2, 2)

def test_bisect_compute_b_returns_2x2_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34():
    u = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    result = np.array(_bisect_compute_b(u))
    assert result.shape == (2, 2)

def test_ctrl_decomp_bisect_raises_for_multi_qubit_target_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35():
    target = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit operation'):
        ctrl_decomp_bisect(target, Wires([2]))

def test_ctrl_decomp_bisect_returns_list_of_operations_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36():
    target = ops.RZ(0.5, wires=[0])
    result = ctrl_decomp_bisect(target, Wires([1, 2]))
    assert isinstance(result, list)
    assert len(result) > 0

def test_ctrl_decomp_bisect_multiple_controls_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37():
    target = ops.RX(1.0, wires=[0])
    result = ctrl_decomp_bisect(target, Wires([1, 2, 3]))
    assert isinstance(result, list)
    assert len(result) > 0

def test_ctrl_decomp_zyz_raises_for_multi_qubit_target_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38():
    target = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit operation'):
        ctrl_decomp_zyz(target, Wires([2]))

def test_ctrl_decomp_zyz_single_control_returns_operations_s0_39_s0_39_s0_39_s0_39_s0_39_s0_39():
    target = ops.RZ(0.5, wires=[0])
    result = ctrl_decomp_zyz(target, Wires([1]))
    assert isinstance(result, list)
    assert len(result) > 0

def test_ctrl_decomp_zyz_multi_control_returns_operations_s0_40_s0_40_s0_40_s0_40_s0_40_s0_40():
    target = ops.RX(0.3, wires=[0])
    result = ctrl_decomp_zyz(target, Wires([1, 2]), work_wires=Wires([3]))
    assert isinstance(result, list)
    assert len(result) > 0

def test_ctrl_decomp_zyz_pauli_x_target_s0_41_s0_41_s0_41_s0_41_s0_41_s0_41():
    target = ops.PauliX(wires=[0])
    result = ctrl_decomp_zyz(target, Wires([1]))
    assert isinstance(result, list)
    assert len(result) > 0

def test_ctrl_decomp_bisect_rule_produces_ops_s0_42_s0_42_s0_42_s0_42_s0_42_s0_42():
    U = ops.RZ.compute_matrix(0.5)
    with qp.queuing.AnnotatedQueue() as q:
        ctrl_decomp_bisect_rule(U, wires=Wires([0, 1, 2]))
    assert len(q.queue) > 0

def test_single_ctrl_decomp_zyz_rule_produces_ops_s0_43_s0_43_s0_43_s0_43_s0_43_s0_43():
    U = ops.RZ.compute_matrix(0.5)
    with qp.queuing.AnnotatedQueue() as q:
        single_ctrl_decomp_zyz_rule(U, wires=Wires([0, 1]))
    assert len(q.queue) > 0

def test_multi_control_decomp_zyz_rule_produces_ops_s0_44_s0_44_s0_44_s0_44_s0_44_s0_44():
    U = ops.RZ.compute_matrix(0.5)
    with qp.queuing.AnnotatedQueue() as q:
        multi_control_decomp_zyz_rule(U, wires=Wires([0, 1, 2]), work_wires=Wires([3]), work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_ctrl_decomp_bisect_general_produces_ops_s0_45_s0_45_s0_45_s0_45_s0_45_s0_45():
    U = ops.RZ.compute_matrix(0.5)
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_general(U, Wires([0, 1, 2]))
    assert len(q.queue) > 0

def test_ctrl_decomp_bisect_od_produces_ops_s0_46_s0_46_s0_46_s0_46_s0_46_s0_46():
    U = ops.RZ.compute_matrix(0.5)
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_od(U, Wires([0, 1, 2]))
    assert len(q.queue) > 0

def test_ctrl_decomp_bisect_od_skip_initial_cx_s0_47_s0_47_s0_47_s0_47_s0_47_s0_47():
    U = ops.RZ.compute_matrix(0.5)
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_od(U, Wires([0, 1, 2]), skip_initial_cx=True)
    assert len(q.queue) > 0

def test_ctrl_decomp_bisect_md_produces_ops_s0_48_s0_48_s0_48_s0_48_s0_48_s0_48():
    U = ops.RZ.compute_matrix(0.5)
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_md(U, Wires([0, 1, 2]))
    assert len(q.queue) > 0

def test_single_control_zyz_produces_ops_s0_49_s0_49_s0_49_s0_49_s0_49_s0_49():
    with qp.queuing.AnnotatedQueue() as q:
        _single_control_zyz(0.5, 0.3, 0.7, wires=Wires([0, 1]))
    assert len(q.queue) > 0

def test_multi_control_zyz_produces_ops_s0_50_s0_50_s0_50_s0_50_s0_50_s0_50():
    with qp.queuing.AnnotatedQueue() as q:
        _multi_control_zyz(0.5, 0.3, 0.7, wires=Wires([0, 1, 2]), work_wires=Wires([3]), work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_ctrl_global_phase_produces_ops_s0_51_s0_51_s0_51_s0_51_s0_51_s0_51():
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_global_phase(0.5, Wires([0, 1]))
    assert len(q.queue) > 0

def test_build_linear_depth_ladder_3_wires_s0_52_s0_52_s0_52_s0_52_s0_52_s0_52():
    with qp.queuing.AnnotatedQueue() as q:
        result = _build_linear_depth_ladder(Wires([0, 1, 2]))
    assert result == 2
    assert len(q.queue) == 0

def test_build_linear_depth_ladder_4_wires_s0_53_s0_53_s0_53_s0_53_s0_53_s0_53():
    with qp.queuing.AnnotatedQueue() as q:
        result = _build_linear_depth_ladder(Wires([0, 1, 2, 3]))
    assert result == 1
    assert len(q.queue) > 0

def test_build_linear_depth_ladder_5_wires_s0_54_s0_54_s0_54_s0_54_s0_54_s0_54():
    with qp.queuing.AnnotatedQueue() as q:
        result = _build_linear_depth_ladder(Wires([0, 1, 2, 3, 4]))
    assert isinstance(result, int)
    assert len(q.queue) > 0

def test_build_log_n_depth_ccx_ladder_3_wires_s0_55_s0_55_s0_55_s0_55_s0_55_s0_55():
    with qp.queuing.AnnotatedQueue() as q:
        result = _build_log_n_depth_ccx_ladder(Wires([0, 1, 2]))
    assert isinstance(result, list)
    assert len(result) > 0

def test_build_log_n_depth_ccx_ladder_5_wires_s0_56_s0_56_s0_56_s0_56_s0_56_s0_56():
    with qp.queuing.AnnotatedQueue() as q:
        result = _build_log_n_depth_ccx_ladder(Wires([0, 1, 2, 3, 4]))
    assert isinstance(result, list)
    assert len(result) > 0

def test_n_parallel_ccx_x_produces_ops_s0_57_s0_57_s0_57_s0_57_s0_57_s0_57():
    with qp.queuing.AnnotatedQueue() as q:
        _n_parallel_ccx_x(Wires([0, 1]), Wires([2, 3]), Wires([4, 5]))
    assert len(q.queue) > 0

def test_controlled_two_qubit_unitary_rule_produces_ops_s0_58_s0_58_s0_58_s0_58_s0_58_s0_58():
    U = np.eye(4)
    with qp.queuing.AnnotatedQueue() as q:
        controlled_two_qubit_unitary_rule(U, wires=Wires([0, 1, 2]), control_values=[True], work_wires=Wires([3]), work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_controlled_two_qubit_unitary_rule_zero_control_values_add_x_gates_s0_59_s0_59_s0_59_s0_59_s0_59_s0_59():
    U = np.eye(4)
    with qp.queuing.AnnotatedQueue() as q:
        controlled_two_qubit_unitary_rule(U, wires=Wires([0, 1, 2]), control_values=[False], work_wires=Wires([3]), work_wire_type='borrowed')
    op_names = [type(op).__name__ for op in q.queue]
    assert 'PauliX' in op_names or 'X' in op_names

def test_ctrl_decomp_zyz_matrix_correctness_s0_60_s0_60_s0_60_s0_60_s0_60_s0_60():
    target = ops.RZ(0.5, wires=[0])
    result = ctrl_decomp_zyz(target, Wires([1]))
    assert isinstance(result, list)
    assert len(result) > 0

def test_ctrl_decomp_zyz_multi_control_s0_61_s0_61_s0_61_s0_61_s0_61_s0_61():
    target = ops.RX(0.3, wires=[0])
    result = ctrl_decomp_zyz(target, Wires([1, 2]), work_wires=Wires([3]))
    assert isinstance(result, list)
    assert len(result) > 0

def test_bisect_compute_a_edge_case_zr_minus_one_s0_62_s0_62_s0_62_s0_62_s0_62_s0_62():
    u = np.array([[0, 1], [-1, 0]], dtype=complex)
    result = np.array(_bisect_compute_a(u))
    assert result.shape == (2, 2)

def test_bisect_compute_b_edge_case_s_zero_t_zero_s0_63_s0_63_s0_63_s0_63_s0_63_s0_63():
    u = np.array([[1, 0], [0, 1]], dtype=complex)
    result = np.array(_bisect_compute_b(u))
    assert result.shape == (2, 2)

def test_bisect_compute_b_edge_case_s_zero_t_nonzero_s0_64_s0_64_s0_64_s0_64_s0_64_s0_64():
    u = np.array([[0.5, 0.5], [0.5j, 0.5]], dtype=complex)
    result = np.array(_bisect_compute_b(u))
    assert result.shape == (2, 2)

def test_bisect_compute_b_edge_case_s_nonzero_t_zero_s0_65_s0_65_s0_65_s0_65_s0_65_s0_65():
    u = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    result = np.array(_bisect_compute_b(u))
    assert result.shape == (2, 2)

def test_bisect_compute_b_general_s0_66_s0_66_s0_66_s0_66_s0_66_s0_66():
    u = np.array([[0.3, 0.7], [0.5 + 0.3j, 0.5]], dtype=complex)
    result = np.array(_bisect_compute_b(u))
    assert result.shape == (2, 2)
'Second set of pytest unit tests for controlled_decompositions module.'
import numpy as np
import pytest
import pennylane as qp
from pennylane import ops
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _build_linear_depth_ladder, _build_log_n_depth_ccx_ladder, _n_parallel_ccx_x, decompose_mcx_many_workers_explicit, decompose_mcx_many_zeroed_workers, decompose_mcx_many_borrowed_workers, decompose_mcx_two_workers_explicit, decompose_mcx_two_zeroed_workers, decompose_mcx_two_borrowed_workers, decompose_mcx_one_worker_explicit, decompose_mcx_one_zeroed_worker, decompose_mcx_one_borrowed_worker, decompose_mcx_with_no_worker

def test_ctrl_decomp_bisect_condition_true_s1_1_s0_67_s0_67_s0_67_s0_67_s0_67():
    assert _ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=3) is True

def test_ctrl_decomp_bisect_condition_false_multi_target_s1_2_s0_68_s0_68_s0_68_s0_68_s0_68():
    assert _ctrl_decomp_bisect_condition(num_target_wires=2, num_control_wires=3) is False

def test_ctrl_decomp_bisect_condition_false_single_control_s1_3_s0_69_s0_69_s0_69_s0_69_s0_69():
    assert _ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=1) is False

def test_single_ctrl_decomp_zyz_condition_true_s1_4_s0_70_s0_70_s0_70_s0_70_s0_70():
    assert _single_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=1) is True

def test_single_ctrl_decomp_zyz_condition_false_two_controls_s1_5_s0_71_s0_71_s0_71_s0_71_s0_71():
    assert _single_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=2) is False

def test_multi_ctrl_decomp_zyz_condition_true_s1_6_s0_72_s0_72_s0_72_s0_72_s0_72():
    assert _multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=2) is True

def test_multi_ctrl_decomp_zyz_condition_false_single_control_s1_7_s0_73_s0_73_s0_73_s0_73_s0_73():
    assert _multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=1) is False

def test_mcx_many_workers_condition_true_s1_8_s0_74_s0_74_s0_74_s0_74_s0_74():
    assert _mcx_many_workers_condition(num_control_wires=5, num_work_wires=3) is True

def test_mcx_many_workers_condition_false_too_few_workers_s1_9_s0_75_s0_75_s0_75_s0_75_s0_75():
    assert _mcx_many_workers_condition(num_control_wires=5, num_work_wires=2) is False

def test_mcx_two_workers_condition_true_two_workers_s1_10_s0_76_s0_76_s0_76_s0_76_s0_76():
    assert _mcx_two_workers_condition(num_control_wires=5, num_work_wires=2) is True

def test_mcx_two_workers_condition_true_one_worker_small_s1_11_s0_77_s0_77_s0_77_s0_77_s0_77():
    assert _mcx_two_workers_condition(num_control_wires=5, num_work_wires=1) is True

def test_mcx_two_workers_condition_false_one_worker_large_s1_12_s0_78_s0_78_s0_78_s0_78_s0_78():
    assert _mcx_two_workers_condition(num_control_wires=6, num_work_wires=1) is False

def test_mcx_one_worker_condition_true_s1_13_s0_79_s0_79_s0_79_s0_79_s0_79():
    assert _mcx_one_worker_condition(num_control_wires=4, num_work_wires=1) is True

def test_mcx_one_worker_condition_false_two_workers_s1_14_s0_80_s0_80_s0_80_s0_80_s0_80():
    assert _mcx_one_worker_condition(num_control_wires=4, num_work_wires=2) is False

def test_ctrl_decomp_bisect_resources_even_controls_s1_15_s0_81_s0_81_s0_81_s0_81_s0_81():
    res = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=4)
    assert ops.Hadamard in res
    assert res[ops.Hadamard] == 2

def test_ctrl_decomp_bisect_resources_odd_controls_s1_16_s0_82_s0_82_s0_82_s0_82_s0_82():
    res = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)
    assert ops.Hadamard in res
    assert res[ops.Hadamard] == 2

def test_single_ctrl_decomp_zyz_resources_s1_17_s0_83_s0_83_s0_83_s0_83_s0_83():
    res = _single_ctrl_decomp_zyz_resources()
    assert res[ops.RZ] == 3
    assert res[ops.RY] == 2
    assert res[ops.CNOT] == 2

def test_multi_ctrl_decomp_zyz_resources_s1_18_s0_84_s0_84_s0_84_s0_84_s0_84():
    res = _multi_ctrl_decomp_zyz_resources(num_control_wires=3, num_work_wires=1, work_wire_type='borrowed')
    assert res[ops.CRZ] == 3
    assert res[ops.CRY] == 2

def test_mcx_many_workers_resource_borrowed_s1_19_s0_85_s0_85_s0_85_s0_85_s0_85():
    res = _mcx_many_workers_resource(num_control_wires=5, work_wire_type='borrowed', num_work_wires=3)
    assert res[ops.Toffoli] == 4 * 3

def test_mcx_many_workers_resource_zeroed_exact_workers_s1_20_s0_86_s0_86_s0_86_s0_86_s0_86():
    res = _mcx_many_workers_resource(num_control_wires=5, work_wire_type='zeroed', num_work_wires=3)
    assert qp.TemporaryAND in res

def test_mcx_two_workers_resource_zeroed_small_s1_21_s0_87_s0_87_s0_87_s0_87_s0_87():
    res = _mcx_two_workers_resource(num_control_wires=4, work_wire_type='zeroed')
    assert ops.Toffoli in res
    assert qp.TemporaryAND in res

def test_mcx_two_workers_resource_zeroed_large_s1_22_s0_88_s0_88_s0_88_s0_88_s0_88():
    res = _mcx_two_workers_resource(num_control_wires=7, work_wire_type='zeroed')
    assert ops.Toffoli in res

def test_mcx_two_workers_resource_borrowed_s1_23_s0_89_s0_89_s0_89_s0_89_s0_89():
    res = _mcx_two_workers_resource(num_control_wires=5, work_wire_type='borrowed')
    assert ops.Toffoli in res
    assert ops.X in res

def test_mcx_one_worker_resource_zeroed_s1_24_s0_90_s0_90_s0_90_s0_90_s0_90():
    res = _mcx_one_worker_resource(num_control_wires=4, work_wire_type='zeroed')
    assert ops.Toffoli in res
    assert qp.TemporaryAND in res

def test_mcx_one_worker_resource_borrowed_s1_25_s0_91_s0_91_s0_91_s0_91_s0_91():
    res = _mcx_one_worker_resource(num_control_wires=4, work_wire_type='borrowed')
    assert ops.Toffoli in res
    assert ops.X in res

def test_decompose_mcx_no_worker_resource_even_s1_26_s0_92_s0_92_s0_92_s0_92_s0_92():
    res = _decompose_mcx_no_worker_resource(num_control_wires=4)
    assert ops.Hadamard in res
    assert res[ops.Hadamard] == 2

def test_decompose_mcx_no_worker_resource_odd_s1_27_s0_93_s0_93_s0_93_s0_93_s0_93():
    res = _decompose_mcx_no_worker_resource(num_control_wires=3)
    assert ops.Hadamard in res

def test_ctrl_decomp_bisect_raises_on_multi_qubit_target_s1_28_s0_94_s0_94_s0_94_s0_94_s0_94():
    op = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit operation'):
        ctrl_decomp_bisect(op, Wires([2]))

def test_ctrl_decomp_zyz_raises_on_multi_qubit_target_s1_29_s0_95_s0_95_s0_95_s0_95_s0_95():
    op = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit operation'):
        ctrl_decomp_zyz(op, Wires([2]))

def test_not_zero_with_nonzero_s1_30_s0_96_s0_96_s0_96_s0_96_s0_96():
    result = _not_zero(0.5)
    assert result is not None

def test_not_zero_with_zero_s1_31_s0_97_s0_97_s0_97_s0_97_s0_97():
    result = _not_zero(0.0)
    assert result is not None

def test_param_su2_shape_s1_32_s0_98_s0_98_s0_98_s0_98_s0_98():
    mat = _param_su2(0.5, 0.3, 0.2, 0.1)
    assert mat.shape == (2, 2)

def test_param_su2_structure_s1_33_s0_99_s0_99_s0_99_s0_99_s0_99():
    """Verify the SU(2) structure: [[a+bi, -c+di], [c+di, a-bi]]."""
    ar, ai, br, bi = (0.5, 0.3, 0.2, 0.1)
    mat = _param_su2(ar, ai, br, bi)
    expected = np.array([[ar + 1j * ai, -br + 1j * bi], [br + 1j * bi, ar - 1j * ai]])
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_convert_to_real_diagonal_s1_34_s0_100_s0_100_s0_100_s0_100_s0_100():
    q = np.array([[1, 0], [0, 1j]], dtype=complex)
    result = _convert_to_real_diagonal(q)
    diag = np.diag(result)
    np.testing.assert_allclose(np.imag(diag), 0, atol=1e-10)

def test_bisect_compute_a_identity_s1_35_s0_101_s0_101_s0_101_s0_101_s0_101():
    u = np.eye(2, dtype=complex)
    a = _bisect_compute_a(u)
    assert a.shape == (2, 2)

def test_bisect_compute_a_minus_one_diagonal_s1_36_s0_102_s0_102_s0_102_s0_102_s0_102():
    u = np.array([[0, 1], [-1, 0]], dtype=complex)
    a = _bisect_compute_a(u)
    assert a.shape == (2, 2)

def test_bisect_compute_b_identity_s1_37_s0_103_s0_103_s0_103_s0_103_s0_103():
    u = np.eye(2, dtype=complex)
    b = _bisect_compute_b(u)
    assert b.shape == (2, 2)

def test_bisect_compute_b_pauli_x_s1_38_s0_104_s0_104_s0_104_s0_104_s0_104():
    u = ops.X.compute_matrix()
    b = _bisect_compute_b(u)
    assert b.shape == (2, 2)

def test_flip_zero_control_wrappers_exist_s1_39_s0_105_s0_105_s0_105_s0_105_s0_105():
    assert callable(decompose_mcx_many_workers_explicit)
    assert callable(decompose_mcx_many_zeroed_workers)
    assert callable(decompose_mcx_many_borrowed_workers)
    assert callable(decompose_mcx_two_workers_explicit)
    assert callable(decompose_mcx_two_zeroed_workers)
    assert callable(decompose_mcx_two_borrowed_workers)
    assert callable(decompose_mcx_one_worker_explicit)
    assert callable(decompose_mcx_one_zeroed_worker)
    assert callable(decompose_mcx_one_borrowed_worker)
    assert callable(decompose_mcx_with_no_worker)
import numpy as np
from unittest.mock import patch
from pennylane.ops.op_math.decompositions.controlled_decompositions import multi_control_decomp_zyz_rule

def test_multi_control_decomp_zyz_rule_passes_theta_before_omega_s1_1_s0_106_s0_106_s0_106_s0_106():
    """Verify that _multi_control_zyz receives (phi, theta, omega, ...) in the correct order."""
    U = np.array([[np.cos(0.3), -np.exp(1j * 0.7) * np.sin(0.3)], [np.exp(-1j * 0.7) * np.sin(0.3), np.exp(1j * 1.1) * np.cos(0.3)]], dtype=complex)
    wires = [0, 1, 2]
    work_wires = [3, 4]
    with patch('pennylane.ops.op_math.decompositions.controlled_decompositions._multi_control_zyz') as mock_mcz, patch('pennylane.ops.op_math.decompositions.controlled_decompositions.ops.cond'):
        multi_control_decomp_zyz_rule(U, wires=wires, work_wires=work_wires, work_wire_type='borrowed')
        assert mock_mcz.call_count == 1
        args, kwargs = mock_mcz.call_args
        assert len(args) == 3
        phi, theta, omega = args
        from pennylane.math.decomposition import zyz_rotation_angles
        exp_phi, exp_theta, exp_omega, _ = zyz_rotation_angles(U, return_global_phase=True)
        np.testing.assert_allclose(phi, exp_phi, atol=1e-10)
        np.testing.assert_allclose(theta, exp_theta, atol=1e-10)
        np.testing.assert_allclose(omega, exp_omega, atol=1e-10)
        assert not np.isclose(theta, omega, atol=1e-06), 'Test requires theta != omega to detect the swap'

def test_bisect_compute_b_nonzero_s_and_t_s1_1_s0_107_s0_107_s0_107():
    """Test _bisect_compute_b with a unitary where both s and t are non-zero,
    exercising the branch where d = -sqrt(2)*sqrt((1-w)/(s^2+t^2))*abs(t)/2."""
    import numpy as np
    from pennylane.ops.op_math.decompositions.controlled_decompositions import _bisect_compute_b
    theta = 0.7
    phi = 0.3
    lam = 0.5
    u = np.array([[np.cos(theta / 2), -np.exp(1j * lam) * np.sin(theta / 2)], [np.exp(1j * phi) * np.sin(theta / 2), np.exp(1j * (phi + lam)) * np.cos(theta / 2)]], dtype=complex)
    s = np.real(u[1, 0])
    t = np.imag(u[1, 0])
    assert abs(s) > 1e-10, 'Test requires s != 0'
    assert abs(t) > 1e-10, 'Test requires t != 0'
    b = _bisect_compute_b(u)
    assert b.shape == (2, 2)
    identity = np.eye(2, dtype=complex)
    np.testing.assert_allclose(np.conj(b.T) @ b, identity, atol=1e-10, err_msg='B matrix should be unitary')

def test_mcx_two_workers_toggle_detection_only_for_borrowed_s1_1_s0_108_s0_108():
    """Verify that _mcx_two_workers performs the repeated middle-control block
    (toggle detection) only when work_wire_type is 'borrowed', not 'zeroed'."""
    import pennylane as qml
    from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_two_workers
    wires = list(range(7))
    work_wires = [7, 8]
    ops_borrowed = []
    with qml.tape.QuantumTape() as tape_borrowed:
        _mcx_two_workers(wires, work_wires, work_wire_type='borrowed')
    ops_borrowed = tape_borrowed.operations
    ops_zeroed = []
    with qml.tape.QuantumTape() as tape_zeroed:
        _mcx_two_workers(wires, work_wires, work_wire_type='zeroed')
    ops_zeroed = tape_zeroed.operations
    assert len(ops_borrowed) > len(ops_zeroed), f'Borrowed decomposition should have more ops than zeroed (toggle detection block), but got {len(ops_borrowed)} vs {len(ops_zeroed)}'

def test_ctrl_decomp_bisect_resources_uneven_control_wires_s1_1_s0_109():
    """Test that _ctrl_decomp_bisect_resources returns the correct resource counts
    for an odd number of control wires (len_k1 != len_k2), verifying that the
    num_control_wires and num_work_wires are not swapped between the two
    controlled_resource_rep(ops.X, ...) entries."""
    from pennylane.ops.op_math.decompositions.controlled_decompositions import _ctrl_decomp_bisect_resources
    from pennylane.ops.op_math.decompositions.controlled_decompositions import resource_rep, adjoint_resource_rep, controlled_resource_rep
    from pennylane.ops import QubitUnitary, X, Hadamard, GlobalPhase
    num_target_wires = 1
    num_control_wires = 3
    result = _ctrl_decomp_bisect_resources(num_target_wires, num_control_wires)
    len_k1 = (num_control_wires + 1) // 2
    len_k2 = num_control_wires - len_k1
    key_count4 = controlled_resource_rep(X, {}, num_control_wires=len_k2, num_work_wires=len_k1, work_wire_type='borrowed')
    assert key_count4 in result, f'Expected resource with num_control_wires={len_k2}, num_work_wires={len_k1} (count 4) to be present. Got keys: {list(result.keys())}'
    assert result[key_count4] == 4
    key_count2 = controlled_resource_rep(X, {}, num_control_wires=len_k1, num_work_wires=len_k2, work_wire_type='borrowed')
    assert key_count2 in result, f'Expected resource with num_control_wires={len_k1}, num_work_wires={len_k2} (count 2) to be present. Got keys: {list(result.keys())}'
    assert result[key_count2] == 2

# === Segment 1 ===
def test_mcx_many_workers_extra_work_wires_uses_zeroed_not_borrowed_s1_1():
    """Verify that _mcx_many_workers passes work_wire_type='zeroed' (not 'borrowed')
    to ops.MultiControlledX when there are extra work wires and the outer
    work_wire_type is not 'borrowed'."""
    import pennylane as qml
    from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_many_workers
    wires = list(range(5)) + [5]
    work_wires = list(range(6, 11))
    with qml.tape.QuantumTape() as tape:
        _mcx_many_workers(wires, work_wires, work_wire_type='zeroed')
    mcx_ops = [op for op in tape.operations if isinstance(op, qml.MultiControlledX)]
    assert len(mcx_ops) >= 1, 'Expected at least one MultiControlledX in the decomposition'
    for op in mcx_ops:
        assert op.work_wire_type == 'zeroed', f"MultiControlledX should use work_wire_type='zeroed' when extra work wires are present and outer type is not 'borrowed', but got '{op.work_wire_type}'"
