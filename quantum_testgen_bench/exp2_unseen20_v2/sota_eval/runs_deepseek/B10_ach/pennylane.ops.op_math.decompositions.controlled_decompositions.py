# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def test_ctrl_decomp_bisect_returns_operations_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1():
    target = ops.RX(0.5, wires=2)
    result = cd.ctrl_decomp_bisect(target, Wires([0, 1]))
    assert isinstance(result, list)
    assert len(result) > 0
    for op in result:
        assert isinstance(op, qp.operation.Operator)

def test_ctrl_decomp_bisect_multi_control_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2():
    target = ops.RZ(0.7, wires=3)
    result = cd.ctrl_decomp_bisect(target, Wires([0, 1, 2]))
    assert len(result) > 0

def test_ctrl_decomp_bisect_raises_for_multi_qubit_target_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3():
    target = ops.CNOT(wires=[1, 2])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_bisect(target, Wires([0, 1]))

def test_ctrl_decomp_bisect_raises_for_three_qubit_target_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4():
    target = ops.Toffoli(wires=[1, 2, 3])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_bisect(target, Wires([0, 1]))

def test_ctrl_decomp_zyz_single_control_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5():
    target = ops.RX(0.4, wires=1)
    result = cd.ctrl_decomp_zyz(target, Wires([0]))
    assert isinstance(result, list)
    assert len(result) > 0

def test_ctrl_decomp_zyz_multi_control_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6():
    target = ops.RY(0.6, wires=3)
    result = cd.ctrl_decomp_zyz(target, Wires([0, 1, 2]))
    assert len(result) > 0

def test_ctrl_decomp_zyz_with_work_wires_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7():
    target = ops.RZ(0.2, wires=3)
    result = cd.ctrl_decomp_zyz(target, Wires([0, 1, 2]), work_wires=Wires([4, 5]))
    assert len(result) > 0

def test_ctrl_decomp_zyz_raises_for_multi_qubit_target_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8():
    target = ops.CNOT(wires=[1, 2])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_zyz(target, Wires([0]))

def test_ctrl_decomp_zyz_accepts_list_of_control_wires_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9():
    target = ops.RX(0.1, wires=2)
    result = cd.ctrl_decomp_zyz(target, [0, 1])
    assert len(result) > 0

def test_ctrl_decomp_bisect_rule_runs_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10():
    U = ops.RX.compute_matrix(0.5)
    wires = Wires([0, 1, 2])
    cd.ctrl_decomp_bisect_rule(U, wires)

def test_ctrl_decomp_bisect_rule_identity_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11():
    U = np.eye(2, dtype=complex)
    wires = Wires([0, 1, 2])
    cd.ctrl_decomp_bisect_rule(U, wires)

def test_single_ctrl_decomp_zyz_rule_runs_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12():
    U = ops.RY.compute_matrix(0.3)
    wires = Wires([0, 1])
    cd.single_ctrl_decomp_zyz_rule(U, wires)

def test_single_ctrl_decomp_zyz_rule_identity_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13():
    U = np.eye(2, dtype=complex)
    wires = Wires([0, 1])
    cd.single_ctrl_decomp_zyz_rule(U, wires)

def test_multi_control_decomp_zyz_rule_runs_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14():
    U = ops.RX.compute_matrix(0.4)
    wires = Wires([0, 1, 2])
    cd.multi_control_decomp_zyz_rule(U, wires, work_wires=None, work_wire_type='borrowed')

def test_multi_control_decomp_zyz_rule_with_work_wires_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15():
    U = ops.RZ.compute_matrix(0.9)
    wires = Wires([0, 1, 2, 3])
    cd.multi_control_decomp_zyz_rule(U, wires, work_wires=Wires([4, 5]), work_wire_type='borrowed')

def test_controlled_two_qubit_unitary_rule_runs_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16():
    U = np.eye(4, dtype=complex)
    wires = Wires([0, 1, 2, 3])
    control_values = [1, 1]
    cd.controlled_two_qubit_unitary_rule(U, wires, control_values, work_wires=None, work_wire_type='borrowed')

def test_controlled_two_qubit_unitary_rule_with_zero_controls_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17():
    U = np.eye(4, dtype=complex)
    wires = Wires([0, 1, 2, 3])
    control_values = [0, 1]
    cd.controlled_two_qubit_unitary_rule(U, wires, control_values, work_wires=None, work_wire_type='borrowed')

def test_mcx_many_workers_borrowed_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18():
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6, 7])
    cd._mcx_many_workers(wires, work_wires, work_wire_type='borrowed')

def test_mcx_many_workers_zeroed_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19():
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6, 7])
    cd._mcx_many_workers(wires, work_wires, work_wire_type='zeroed')

def test_mcx_many_zeroed_workers_runs_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20():
    wires = Wires([0, 1, 2, 3, 4])
    cd._mcx_many_zeroed_workers(wires)

def test_mcx_many_borrowed_workers_runs_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21():
    wires = Wires([0, 1, 2, 3, 4])
    cd._mcx_many_borrowed_workers(wires)

def test_mcx_two_workers_borrowed_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22():
    wires = Wires([0, 1, 2, 3, 4, 5])
    work_wires = Wires([6, 7])
    cd._mcx_two_workers(wires, work_wires, work_wire_type='borrowed')

def test_mcx_two_workers_zeroed_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23():
    wires = Wires([0, 1, 2, 3, 4, 5])
    work_wires = Wires([6, 7])
    cd._mcx_two_workers(wires, work_wires, work_wire_type='zeroed')

def test_mcx_two_zeroed_workers_runs_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24():
    wires = Wires([0, 1, 2, 3, 4, 5])
    cd._mcx_two_zeroed_workers(wires)

def test_mcx_two_borrowed_workers_runs_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25():
    wires = Wires([0, 1, 2, 3, 4, 5])
    cd._mcx_two_borrowed_workers(wires)

def test_mcx_one_worker_borrowed_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26():
    wires = Wires([0, 1, 2, 3])
    work_wires = Wires([4])
    cd._mcx_one_worker(wires, work_wires, work_wire_type='borrowed')

def test_mcx_one_worker_zeroed_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27():
    wires = Wires([0, 1, 2, 3])
    work_wires = Wires([4])
    cd._mcx_one_worker(wires, work_wires, work_wire_type='zeroed')

def test_mcx_one_worker_skip_toggle_detection_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28():
    wires = Wires([0, 1, 2, 3])
    work_wires = Wires([4])
    cd._mcx_one_worker(wires, work_wires, work_wire_type='borrowed', _skip_toggle_detection=True)

def test_mcx_one_zeroed_worker_runs_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29():
    wires = Wires([0, 1, 2, 3])
    cd._mcx_one_zeroed_worker(wires)

def test_mcx_one_borrowed_worker_runs_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30():
    wires = Wires([0, 1, 2, 3])
    cd._mcx_one_borrowed_worker(wires)

def test_decompose_mcx_with_no_worker_runs_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31():
    wires = Wires([0, 1, 2, 3])
    cd._decompose_mcx_with_no_worker(wires)

def test_decompose_mcx_with_no_worker_odd_controls_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32():
    wires = Wires([0, 1, 2, 3, 4])
    cd._decompose_mcx_with_no_worker(wires)

def test_not_zero_true_for_nonzero_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33():
    assert bool(cd._not_zero(0.5))

def test_not_zero_false_for_zero_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34():
    assert not bool(cd._not_zero(0.0))

def test_not_zero_false_for_near_zero_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35():
    assert not bool(cd._not_zero(1e-12))

def test_ctrl_decomp_bisect_general_runs_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36():
    U = ops.RX.compute_matrix(0.5)
    wires = Wires([0, 1, 2])
    cd._ctrl_decomp_bisect_general(U, wires)

def test_ctrl_decomp_bisect_od_runs_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37():
    U = ops.RY.compute_matrix(0.3)
    wires = Wires([0, 1, 2])
    cd._ctrl_decomp_bisect_od(U, wires)

def test_ctrl_decomp_bisect_od_skip_initial_cx_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38():
    U = ops.RY.compute_matrix(0.3)
    wires = Wires([0, 1, 2])
    cd._ctrl_decomp_bisect_od(U, wires, skip_initial_cx=True)

def test_ctrl_decomp_bisect_md_runs_s0_39_s0_39_s0_39_s0_39_s0_39_s0_39_s0_39_s0_39_s0_39_s0_39():
    U = ops.RZ.compute_matrix(0.4)
    wires = Wires([0, 1, 2])
    cd._ctrl_decomp_bisect_md(U, wires)

def test_convert_to_real_diagonal_s0_40_s0_40_s0_40_s0_40_s0_40_s0_40_s0_40_s0_40_s0_40_s0_40():
    q = np.array([[1j, 0], [0, -1j]], dtype=complex)
    result = cd._convert_to_real_diagonal(q)
    assert np.array(result).shape == q.shape
    assert np.allclose(np.imag(np.diag(np.array(result))), 0)

def test_param_su2_shape_s0_41_s0_41_s0_41_s0_41_s0_41_s0_41_s0_41_s0_41_s0_41_s0_41():
    result = cd._param_su2(1.0, 0.0, 0.0, 0.0)
    assert np.array(result).shape == (2, 2)

def test_param_su2_unitary_s0_42_s0_42_s0_42_s0_42_s0_42_s0_42_s0_42_s0_42_s0_42_s0_42():
    result = np.array(cd._param_su2(0.5, 0.5, 0.5, 0.5))
    assert np.allclose(result @ result.conj().T, np.eye(2), atol=1e-06)

def test_bisect_compute_a_shape_s0_43_s0_43_s0_43_s0_43_s0_43_s0_43_s0_43_s0_43_s0_43_s0_43():
    U = ops.RX.compute_matrix(0.5)
    a = cd._bisect_compute_a(U)
    assert np.array(a).shape == (2, 2)

def test_bisect_compute_a_identity_s0_44_s0_44_s0_44_s0_44_s0_44_s0_44_s0_44_s0_44_s0_44_s0_44():
    U = np.eye(2, dtype=complex)
    a = cd._bisect_compute_a(U)
    assert np.array(a).shape == (2, 2)

def test_bisect_compute_b_shape_s0_45_s0_45_s0_45_s0_45_s0_45_s0_45_s0_45_s0_45_s0_45_s0_45():
    U = ops.RX.compute_matrix(0.5)
    b = cd._bisect_compute_b(U)
    assert np.array(b).shape == (2, 2)

def test_bisect_compute_b_identity_s0_46_s0_46_s0_46_s0_46_s0_46_s0_46_s0_46_s0_46_s0_46_s0_46():
    U = np.eye(2, dtype=complex)
    b = cd._bisect_compute_b(U)
    assert np.array(b).shape == (2, 2)

def test_single_control_zyz_runs_s0_47_s0_47_s0_47_s0_47_s0_47_s0_47_s0_47_s0_47_s0_47_s0_47():
    wires = Wires([0, 1])
    cd._single_control_zyz(0.1, 0.2, 0.3, wires)

def test_single_control_zyz_zero_angles_s0_48_s0_48_s0_48_s0_48_s0_48_s0_48_s0_48_s0_48_s0_48_s0_48():
    wires = Wires([0, 1])
    cd._single_control_zyz(0.0, 0.0, 0.0, wires)

def test_multi_control_zyz_runs_s0_49_s0_49_s0_49_s0_49_s0_49_s0_49_s0_49_s0_49_s0_49_s0_49():
    wires = Wires([0, 1, 2])
    cd._multi_control_zyz(0.1, 0.2, 0.3, wires, work_wires=None, work_wire_type='borrowed')

def test_multi_control_zyz_with_work_wires_s0_50_s0_50_s0_50_s0_50_s0_50_s0_50_s0_50_s0_50_s0_50_s0_50():
    wires = Wires([0, 1, 2, 3])
    cd._multi_control_zyz(0.1, 0.2, 0.3, wires, work_wires=Wires([4]), work_wire_type='borrowed')

def test_ctrl_global_phase_runs_s0_51_s0_51_s0_51_s0_51_s0_51_s0_51_s0_51_s0_51_s0_51_s0_51():
    cd._ctrl_global_phase(0.5, Wires([0, 1]))

def test_ctrl_global_phase_with_work_wires_s0_52_s0_52_s0_52_s0_52_s0_52_s0_52_s0_52_s0_52_s0_52_s0_52():
    cd._ctrl_global_phase(0.5, Wires([0, 1]), work_wires=Wires([2]), work_wire_type='borrowed')

def test_n_parallel_ccx_x_runs_s0_53_s0_53_s0_53_s0_53_s0_53_s0_53_s0_53_s0_53_s0_53_s0_53():
    control_x = Wires([0, 1])
    control_y = Wires([2, 3])
    targets = Wires([4, 5])
    cd._n_parallel_ccx_x(control_x, control_y, targets)

def test_build_linear_depth_ladder_three_wires_s0_54_s0_54_s0_54_s0_54_s0_54_s0_54_s0_54_s0_54_s0_54_s0_54():
    wires = Wires([0, 1, 2])
    result = cd._build_linear_depth_ladder(wires)
    assert result == 2

def test_build_linear_depth_ladder_four_wires_s0_55_s0_55_s0_55_s0_55_s0_55_s0_55_s0_55_s0_55_s0_55_s0_55():
    wires = Wires([0, 1, 2, 3])
    result = cd._build_linear_depth_ladder(wires)
    assert result == 1

def test_build_linear_depth_ladder_five_wires_s0_56_s0_56_s0_56_s0_56_s0_56_s0_56_s0_56_s0_56_s0_56_s0_56():
    wires = Wires([0, 1, 2, 3, 4])
    result = cd._build_linear_depth_ladder(wires)
    assert result == 0

def test_build_log_n_depth_ccx_ladder_returns_list_s0_57_s0_57_s0_57_s0_57_s0_57_s0_57_s0_57_s0_57_s0_57_s0_57():
    wires = Wires([0, 1, 2, 3])
    result = cd._build_log_n_depth_ccx_ladder(wires)
    assert isinstance(result, list)

def test_build_log_n_depth_ccx_ladder_five_wires_s0_58_s0_58_s0_58_s0_58_s0_58_s0_58_s0_58_s0_58_s0_58_s0_58():
    wires = Wires([0, 1, 2, 3, 4])
    result = cd._build_log_n_depth_ccx_ladder(wires)
    assert isinstance(result, list)

def test_ctrl_decomp_bisect_condition_true_s0_59_s0_59_s0_59_s0_59_s0_59_s0_59_s0_59_s0_59_s0_59_s0_59():
    assert cd._ctrl_decomp_bisect_condition(1, 2)

def test_ctrl_decomp_bisect_condition_false_single_control_s0_60_s0_60_s0_60_s0_60_s0_60_s0_60_s0_60_s0_60_s0_60_s0_60():
    assert not cd._ctrl_decomp_bisect_condition(1, 1)

def test_ctrl_decomp_bisect_condition_false_multi_target_s0_61_s0_61_s0_61_s0_61_s0_61_s0_61_s0_61_s0_61_s0_61_s0_61():
    assert not cd._ctrl_decomp_bisect_condition(2, 3)

def test_ctrl_decomp_bisect_resources_equal_split_s0_62_s0_62_s0_62_s0_62_s0_62_s0_62_s0_62_s0_62_s0_62_s0_62():
    res = cd._ctrl_decomp_bisect_resources(1, 4)
    assert isinstance(res, dict)
    assert len(res) > 0

def test_ctrl_decomp_bisect_resources_unequal_split_s0_63_s0_63_s0_63_s0_63_s0_63_s0_63_s0_63_s0_63_s0_63_s0_63():
    res = cd._ctrl_decomp_bisect_resources(1, 5)
    assert isinstance(res, dict)
    assert len(res) > 0

def test_single_ctrl_decomp_zyz_condition_s0_64_s0_64_s0_64_s0_64_s0_64_s0_64_s0_64_s0_64_s0_64_s0_64():
    assert cd._single_ctrl_decomp_zyz_condition(1, 1)
    assert not cd._single_ctrl_decomp_zyz_condition(1, 2)
    assert not cd._single_ctrl_decomp_zyz_condition(2, 1)

def test_single_ctrl_decomp_zyz_resources_s0_65_s0_65_s0_65_s0_65_s0_65_s0_65_s0_65_s0_65_s0_65_s0_65():
    res = cd._single_ctrl_decomp_zyz_resources()
    assert isinstance(res, dict)
    assert len(res) > 0

def test_multi_ctrl_decomp_zyz_condition_s0_66_s0_66_s0_66_s0_66_s0_66_s0_66_s0_66_s0_66_s0_66_s0_66():
    assert cd._multi_ctrl_decomp_zyz_condition(1, 2)
    assert not cd._multi_ctrl_decomp_zyz_condition(1, 1)

def test_multi_ctrl_decomp_zyz_resources_s0_67_s0_67_s0_67_s0_67_s0_67_s0_67_s0_67_s0_67_s0_67_s0_67():
    res = cd._multi_ctrl_decomp_zyz_resources(3, 1, 'borrowed')
    assert isinstance(res, dict)
    assert len(res) > 0

def test_controlled_two_qubit_unitary_resource_s0_68_s0_68_s0_68_s0_68_s0_68_s0_68_s0_68_s0_68_s0_68_s0_68():
    res = cd._controlled_two_qubit_unitary_resource(2, 1, 0, 0, 'borrowed')
    assert isinstance(res, dict)

def test_mcx_many_workers_condition_s0_69_s0_69_s0_69_s0_69_s0_69_s0_69_s0_69_s0_69_s0_69_s0_69():
    assert cd._mcx_many_workers_condition(4, 2)
    assert not cd._mcx_many_workers_condition(2, 2)

def test_mcx_many_workers_resource_borrowed_s0_70_s0_70_s0_70_s0_70_s0_70_s0_70_s0_70_s0_70_s0_70_s0_70():
    res = cd._mcx_many_workers_resource(4, 'borrowed', 2)
    assert isinstance(res, dict)

def test_mcx_many_workers_resource_zeroed_s0_71_s0_71_s0_71_s0_71_s0_71_s0_71_s0_71_s0_71_s0_71_s0_71():
    res = cd._mcx_many_workers_resource(4, 'zeroed', 2)
    assert isinstance(res, dict)

def test_mcx_two_workers_condition_s0_72_s0_72_s0_72_s0_72_s0_72_s0_72_s0_72_s0_72_s0_72_s0_72():
    assert cd._mcx_two_workers_condition(4, 2)
    assert cd._mcx_two_workers_condition(4, 1)
    assert not cd._mcx_two_workers_condition(2, 2)

def test_mcx_two_workers_resource_zeroed_s0_73_s0_73_s0_73_s0_73_s0_73_s0_73_s0_73_s0_73_s0_73_s0_73():
    res = cd._mcx_two_workers_resource(4, 'zeroed')
    assert isinstance(res, dict)

def test_mcx_two_workers_resource_borrowed_s0_74_s0_74_s0_74_s0_74_s0_74_s0_74_s0_74_s0_74_s0_74_s0_74():
    res = cd._mcx_two_workers_resource(4, 'borrowed')
    assert isinstance(res, dict)

def test_mcx_one_worker_condition_s0_75_s0_75_s0_75_s0_75_s0_75_s0_75_s0_75_s0_75_s0_75_s0_75():
    assert cd._mcx_one_worker_condition(3, 1)
    assert not cd._mcx_one_worker_condition(3, 2)

def test_mcx_one_worker_resource_zeroed_s0_76_s0_76_s0_76_s0_76_s0_76_s0_76_s0_76_s0_76_s0_76_s0_76():
    res = cd._mcx_one_worker_resource(4, 'zeroed')
    assert isinstance(res, dict)

def test_mcx_one_worker_resource_borrowed_s0_77_s0_77_s0_77_s0_77_s0_77_s0_77_s0_77_s0_77_s0_77_s0_77():
    res = cd._mcx_one_worker_resource(4, 'borrowed')
    assert isinstance(res, dict)

def test_decompose_mcx_no_worker_resource_equal_s0_78_s0_78_s0_78_s0_78_s0_78_s0_78_s0_78_s0_78_s0_78_s0_78():
    res = cd._decompose_mcx_no_worker_resource(4)
    assert isinstance(res, dict)

def test_decompose_mcx_no_worker_resource_unequal_s0_79_s0_79_s0_79_s0_79_s0_79_s0_79_s0_79_s0_79_s0_79_s0_79():
    res = cd._decompose_mcx_no_worker_resource(5)
    assert isinstance(res, dict)

def test_decompose_mcx_many_workers_explicit_exists_s0_80_s0_80_s0_80_s0_80_s0_80_s0_80_s0_80_s0_80_s0_80_s0_80():
    assert cd.decompose_mcx_many_workers_explicit is not None

def test_decompose_mcx_many_zeroed_workers_exists_s0_81_s0_81_s0_81_s0_81_s0_81_s0_81_s0_81_s0_81_s0_81_s0_81():
    assert cd.decompose_mcx_many_zeroed_workers is not None

def test_decompose_mcx_many_borrowed_workers_exists_s0_82_s0_82_s0_82_s0_82_s0_82_s0_82_s0_82_s0_82_s0_82_s0_82():
    assert cd.decompose_mcx_many_borrowed_workers is not None

def test_decompose_mcx_two_workers_explicit_exists_s0_83_s0_83_s0_83_s0_83_s0_83_s0_83_s0_83_s0_83_s0_83_s0_83():
    assert cd.decompose_mcx_two_workers_explicit is not None

def test_decompose_mcx_two_zeroed_workers_exists_s0_84_s0_84_s0_84_s0_84_s0_84_s0_84_s0_84_s0_84_s0_84_s0_84():
    assert cd.decompose_mcx_two_zeroed_workers is not None

def test_decompose_mcx_two_borrowed_workers_exists_s0_85_s0_85_s0_85_s0_85_s0_85_s0_85_s0_85_s0_85_s0_85_s0_85():
    assert cd.decompose_mcx_two_borrowed_workers is not None

def test_decompose_mcx_one_worker_explicit_exists_s0_86_s0_86_s0_86_s0_86_s0_86_s0_86_s0_86_s0_86_s0_86_s0_86():
    assert cd.decompose_mcx_one_worker_explicit is not None

def test_decompose_mcx_one_zeroed_worker_exists_s0_87_s0_87_s0_87_s0_87_s0_87_s0_87_s0_87_s0_87_s0_87_s0_87():
    assert cd.decompose_mcx_one_zeroed_worker is not None

def test_decompose_mcx_one_borrowed_worker_exists_s0_88_s0_88_s0_88_s0_88_s0_88_s0_88_s0_88_s0_88_s0_88_s0_88():
    assert cd.decompose_mcx_one_borrowed_worker is not None

def test_decompose_mcx_with_no_worker_exists_s0_89_s0_89_s0_89_s0_89_s0_89_s0_89_s0_89_s0_89_s0_89_s0_89():
    assert cd.decompose_mcx_with_no_worker is not None
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def test_ctrl_decomp_bisect_raises_for_multi_qubit_target_s1_1_s0_90_s0_90_s0_90_s0_90_s0_90_s0_90_s0_90_s0_90_s0_90():
    """ctrl_decomp_bisect must reject targets acting on more than one wire."""
    target = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit operation'):
        cd.ctrl_decomp_bisect(target, Wires([2]))

def test_ctrl_decomp_bisect_raises_for_three_wire_target_s1_2_s0_91_s0_91_s0_91_s0_91_s0_91_s0_91_s0_91_s0_91_s0_91():
    target = ops.Toffoli(wires=[0, 1, 2])
    with pytest.raises(ValueError, match='single-qubit operation'):
        cd.ctrl_decomp_bisect(target, Wires([3]))

def test_ctrl_decomp_zyz_raises_for_multi_qubit_target_s1_3_s0_92_s0_92_s0_92_s0_92_s0_92_s0_92_s0_92_s0_92_s0_92():
    target = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit operation'):
        cd.ctrl_decomp_zyz(target, Wires([2]))

def test_ctrl_decomp_zyz_raises_for_zero_wire_target_s1_4_s0_93_s0_93_s0_93_s0_93_s0_93_s0_93_s0_93_s0_93_s0_93():
    target = ops.GlobalPhase(0.1)
    with pytest.raises(ValueError, match='single-qubit operation'):
        cd.ctrl_decomp_zyz(target, Wires([0]))

def test_ctrl_decomp_bisect_condition_true_s1_5_s0_94_s0_94_s0_94_s0_94_s0_94_s0_94_s0_94_s0_94_s0_94():
    assert cd._ctrl_decomp_bisect_condition(1, 2) is True

def test_ctrl_decomp_bisect_condition_false_single_control_s1_6_s0_95_s0_95_s0_95_s0_95_s0_95_s0_95_s0_95_s0_95_s0_95():
    assert cd._ctrl_decomp_bisect_condition(1, 1) is False

def test_ctrl_decomp_bisect_condition_false_multi_target_s1_7_s0_96_s0_96_s0_96_s0_96_s0_96_s0_96_s0_96_s0_96_s0_96():
    assert cd._ctrl_decomp_bisect_condition(2, 3) is False

def test_single_ctrl_decomp_zyz_condition_s1_8_s0_97_s0_97_s0_97_s0_97_s0_97_s0_97_s0_97_s0_97_s0_97():
    assert cd._single_ctrl_decomp_zyz_condition(1, 1) is True
    assert cd._single_ctrl_decomp_zyz_condition(1, 2) is False
    assert cd._single_ctrl_decomp_zyz_condition(2, 1) is False

def test_multi_ctrl_decomp_zyz_condition_s1_9_s0_98_s0_98_s0_98_s0_98_s0_98_s0_98_s0_98_s0_98_s0_98():
    assert cd._multi_ctrl_decomp_zyz_condition(1, 2) is True
    assert cd._multi_ctrl_decomp_zyz_condition(1, 1) is False
    assert cd._multi_ctrl_decomp_zyz_condition(2, 3) is False

def test_mcx_many_workers_condition_s1_10_s0_99_s0_99_s0_99_s0_99_s0_99_s0_99_s0_99_s0_99_s0_99():
    assert cd._mcx_many_workers_condition(5, 3) is True
    assert cd._mcx_many_workers_condition(5, 2) is False
    assert cd._mcx_many_workers_condition(2, 5) is False

def test_mcx_two_workers_condition_s1_11_s0_100_s0_100_s0_100_s0_100_s0_100_s0_100_s0_100_s0_100_s0_100():
    assert cd._mcx_two_workers_condition(4, 2) is True
    assert cd._mcx_two_workers_condition(4, 1) is True
    assert cd._mcx_two_workers_condition(6, 1) is False
    assert cd._mcx_two_workers_condition(2, 2) is False

def test_mcx_one_worker_condition_s1_12_s0_101_s0_101_s0_101_s0_101_s0_101_s0_101_s0_101_s0_101_s0_101():
    assert cd._mcx_one_worker_condition(3, 1) is True
    assert cd._mcx_one_worker_condition(3, 2) is False
    assert cd._mcx_one_worker_condition(2, 1) is False

def test_ctrl_decomp_bisect_resources_even_split_s1_13_s0_102_s0_102_s0_102_s0_102_s0_102_s0_102_s0_102_s0_102_s0_102():
    res = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=4)
    assert isinstance(res, dict)
    assert len(res) > 0

def test_ctrl_decomp_bisect_resources_odd_split_s1_14_s0_103_s0_103_s0_103_s0_103_s0_103_s0_103_s0_103_s0_103_s0_103():
    res = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=5)
    assert isinstance(res, dict)
    assert len(res) > 0

def test_single_ctrl_decomp_zyz_resources_s1_15_s0_104_s0_104_s0_104_s0_104_s0_104_s0_104_s0_104_s0_104_s0_104():
    res = cd._single_ctrl_decomp_zyz_resources()
    assert isinstance(res, dict)
    assert ops.RZ in res
    assert ops.RY in res
    assert ops.CNOT in res

def test_multi_ctrl_decomp_zyz_resources_s1_16_s0_105_s0_105_s0_105_s0_105_s0_105_s0_105_s0_105_s0_105_s0_105():
    res = cd._multi_ctrl_decomp_zyz_resources(num_control_wires=3, num_work_wires=1, work_wire_type='borrowed')
    assert isinstance(res, dict)
    assert ops.CRZ in res
    assert ops.CRY in res

def test_mcx_many_workers_resource_borrowed_s1_17_s0_106_s0_106_s0_106_s0_106_s0_106_s0_106_s0_106_s0_106_s0_106():
    res = cd._mcx_many_workers_resource(num_control_wires=5, work_wire_type='borrowed', num_work_wires=3)
    assert isinstance(res, dict)
    assert ops.Toffoli in res

def test_mcx_many_workers_resource_zeroed_exact_s1_18_s0_107_s0_107_s0_107_s0_107_s0_107_s0_107_s0_107_s0_107_s0_107():
    res = cd._mcx_many_workers_resource(num_control_wires=5, work_wire_type='zeroed', num_work_wires=3)
    assert isinstance(res, dict)
    assert qp.TemporaryAND in res

def test_mcx_many_workers_resource_zeroed_extra_s1_19_s0_108_s0_108_s0_108_s0_108_s0_108_s0_108_s0_108_s0_108_s0_108():
    res = cd._mcx_many_workers_resource(num_control_wires=5, work_wire_type='zeroed', num_work_wires=5)
    assert isinstance(res, dict)
    assert qp.TemporaryAND in res

def test_mcx_two_workers_resource_zeroed_small_s1_20_s0_109_s0_109_s0_109_s0_109_s0_109_s0_109_s0_109_s0_109_s0_109():
    res = cd._mcx_two_workers_resource(num_control_wires=4, work_wire_type='zeroed')
    assert isinstance(res, dict)
    assert ops.Toffoli in res

def test_mcx_two_workers_resource_zeroed_large_s1_21_s0_110_s0_110_s0_110_s0_110_s0_110_s0_110_s0_110_s0_110_s0_110():
    res = cd._mcx_two_workers_resource(num_control_wires=8, work_wire_type='zeroed')
    assert isinstance(res, dict)
    assert ops.Toffoli in res

def test_mcx_two_workers_resource_borrowed_small_s1_22_s0_111_s0_111_s0_111_s0_111_s0_111_s0_111_s0_111_s0_111_s0_111():
    res = cd._mcx_two_workers_resource(num_control_wires=4, work_wire_type='borrowed')
    assert isinstance(res, dict)
    assert ops.Toffoli in res

def test_mcx_two_workers_resource_borrowed_large_s1_23_s0_112_s0_112_s0_112_s0_112_s0_112_s0_112_s0_112_s0_112_s0_112():
    res = cd._mcx_two_workers_resource(num_control_wires=8, work_wire_type='borrowed')
    assert isinstance(res, dict)
    assert ops.Toffoli in res

def test_mcx_one_worker_resource_zeroed_s1_24_s0_113_s0_113_s0_113_s0_113_s0_113_s0_113_s0_113_s0_113_s0_113():
    res = cd._mcx_one_worker_resource(num_control_wires=4, work_wire_type='zeroed')
    assert isinstance(res, dict)
    assert ops.Toffoli in res
    assert qp.TemporaryAND in res

def test_mcx_one_worker_resource_borrowed_s1_25_s0_114_s0_114_s0_114_s0_114_s0_114_s0_114_s0_114_s0_114_s0_114():
    res = cd._mcx_one_worker_resource(num_control_wires=4, work_wire_type='borrowed')
    assert isinstance(res, dict)
    assert ops.Toffoli in res

def test_decompose_mcx_no_worker_resource_even_s1_26_s0_115_s0_115_s0_115_s0_115_s0_115_s0_115_s0_115_s0_115_s0_115():
    res = cd._decompose_mcx_no_worker_resource(num_control_wires=4)
    assert isinstance(res, dict)
    assert ops.Hadamard in res

def test_decompose_mcx_no_worker_resource_odd_s1_27_s0_116_s0_116_s0_116_s0_116_s0_116_s0_116_s0_116_s0_116_s0_116():
    res = cd._decompose_mcx_no_worker_resource(num_control_wires=5)
    assert isinstance(res, dict)
    assert ops.Hadamard in res

def test_not_zero_true_for_nonzero_s1_28_s0_117_s0_117_s0_117_s0_117_s0_117_s0_117_s0_117_s0_117_s0_117():
    assert bool(cd._not_zero(0.5)) is True

def test_not_zero_false_for_zero_s1_29_s0_118_s0_118_s0_118_s0_118_s0_118_s0_118_s0_118_s0_118_s0_118():
    assert bool(cd._not_zero(0.0)) is False

def test_not_zero_false_for_near_zero_s1_30_s0_119_s0_119_s0_119_s0_119_s0_119_s0_119_s0_119_s0_119_s0_119():
    assert bool(cd._not_zero(1e-12)) is False

def test_convert_to_real_diagonal_produces_real_diagonal_s1_31_s0_120_s0_120_s0_120_s0_120_s0_120_s0_120_s0_120_s0_120_s0_120():
    q = np.array([[1 + 0j, 0j], [0j, np.exp(1j * 0.3)]])
    result = cd._convert_to_real_diagonal(q)
    diag = np.diag(np.asarray(result))
    assert np.allclose(np.imag(diag), 0.0, atol=1e-08)

def test_param_su2_shape_and_values_s1_32_s0_121_s0_121_s0_121_s0_121_s0_121_s0_121_s0_121_s0_121_s0_121():
    m = cd._param_su2(1.0, 0.0, 0.0, 0.0)
    m = np.asarray(m)
    assert m.shape == (2, 2)
    assert np.allclose(m, np.eye(2))

def test_param_su2_with_imaginary_parts_s1_33_s0_122_s0_122_s0_122_s0_122_s0_122_s0_122_s0_122_s0_122_s0_122():
    m = cd._param_su2(0.5, 0.5, 0.5, 0.5)
    m = np.asarray(m)
    assert m.shape == (2, 2)

def test_bisect_compute_a_returns_2x2_s1_34_s0_123_s0_123_s0_123_s0_123_s0_123_s0_123_s0_123_s0_123_s0_123():
    U = ops.RX(0.3, wires=0).matrix()
    a = np.asarray(cd._bisect_compute_a(U))
    assert a.shape == (2, 2)

def test_bisect_compute_a_special_case_zr_minus_one_s1_35_s0_124_s0_124_s0_124_s0_124_s0_124_s0_124_s0_124_s0_124_s0_124():
    U = np.array([[0j, 1j], [1j, 0j]])
    a = np.asarray(cd._bisect_compute_a(U))
    assert a.shape == (2, 2)

def test_bisect_compute_b_returns_2x2_s1_36_s0_125_s0_125_s0_125_s0_125_s0_125_s0_125_s0_125_s0_125_s0_125():
    U = ops.RY(0.4, wires=0).matrix()
    b = np.asarray(cd._bisect_compute_b(U))
    assert b.shape == (2, 2)

def test_bisect_compute_b_s_zero_branch_s1_37_s0_126_s0_126_s0_126_s0_126_s0_126_s0_126_s0_126_s0_126_s0_126():
    U = np.array([[1 + 0j, 0j], [0j, 1 + 0j]])
    b = np.asarray(cd._bisect_compute_b(U))
    assert b.shape == (2, 2)

def test_bisect_compute_b_s_zero_t_zero_w_negative_s1_38_s0_127_s0_127_s0_127_s0_127_s0_127_s0_127_s0_127_s0_127_s0_127():
    U = np.array([[-1 + 0j, 0j], [0j, -1 + 0j]])
    b = np.asarray(cd._bisect_compute_b(U))
    assert b.shape == (2, 2)

def test_single_control_zyz_emits_ops_s1_39_s0_128_s0_128_s0_128_s0_128_s0_128_s0_128_s0_128_s0_128_s0_128():
    with qp.queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(0.1, 0.2, 0.3, wires=Wires([0, 1]))
    assert len(q.queue) > 0

def test_single_control_zyz_zero_angles_s1_40_s0_129_s0_129_s0_129_s0_129_s0_129_s0_129_s0_129_s0_129_s0_129():
    with qp.queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(0.0, 0.0, 0.0, wires=Wires([0, 1]))
    assert any((isinstance(op, ops.CNOT) for op in q.queue))

def test_multi_control_zyz_emits_ops_s1_41_s0_130_s0_130_s0_130_s0_130_s0_130_s0_130_s0_130_s0_130_s0_130():
    with qp.queuing.AnnotatedQueue() as q:
        cd._multi_control_zyz(0.1, 0.2, 0.3, wires=Wires([0, 1, 2]), work_wires=None, work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_multi_control_zyz_zero_angles_s1_42_s0_131_s0_131_s0_131_s0_131_s0_131_s0_131_s0_131_s0_131_s0_131():
    with qp.queuing.AnnotatedQueue() as q:
        cd._multi_control_zyz(0.0, 0.0, 0.0, wires=Wires([0, 1, 2]), work_wires=None, work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_ctrl_global_phase_default_work_wire_type_s1_43_s0_132_s0_132_s0_132_s0_132_s0_132_s0_132_s0_132_s0_132_s0_132():
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_global_phase(0.5, Wires([0]))
    assert len(q.queue) == 1

def test_ctrl_global_phase_zeroed_s1_44_s0_133_s0_133_s0_133_s0_133_s0_133_s0_133_s0_133_s0_133_s0_133():
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_global_phase(0.5, Wires([0, 1]), work_wires=Wires([2]), work_wire_type='zeroed')
    assert len(q.queue) == 1

def test_build_linear_depth_ladder_three_wires_s1_45_s0_134_s0_134_s0_134_s0_134_s0_134_s0_134_s0_134_s0_134_s0_134():
    with qp.queuing.AnnotatedQueue() as q:
        result = cd._build_linear_depth_ladder(Wires([0, 1, 2]))
    assert result == 2
    assert len(q.queue) == 0

def test_build_linear_depth_ladder_four_wires_s1_46_s0_135_s0_135_s0_135_s0_135_s0_135_s0_135_s0_135_s0_135_s0_135():
    with qp.queuing.AnnotatedQueue() as q:
        result = cd._build_linear_depth_ladder(Wires([0, 1, 2, 3]))
    assert result == 1
    assert len(q.queue) > 0

def test_build_linear_depth_ladder_five_wires_s1_47_s0_136_s0_136_s0_136_s0_136_s0_136_s0_136_s0_136_s0_136_s0_136():
    with qp.queuing.AnnotatedQueue() as q:
        result = cd._build_linear_depth_ladder(Wires([0, 1, 2, 3, 4]))
    assert result == 0
    assert len(q.queue) > 0

def test_build_linear_depth_ladder_six_wires_s1_48_s0_137_s0_137_s0_137_s0_137_s0_137_s0_137_s0_137_s0_137_s0_137():
    with qp.queuing.AnnotatedQueue() as q:
        result = cd._build_linear_depth_ladder(Wires([0, 1, 2, 3, 4, 5]))
    assert result == 0
    assert len(q.queue) > 0

def test_build_log_n_depth_ccx_ladder_returns_list_s1_49_s0_138_s0_138_s0_138_s0_138_s0_138_s0_138_s0_138_s0_138_s0_138():
    with qp.queuing.AnnotatedQueue() as q:
        result = cd._build_log_n_depth_ccx_ladder(Wires([0, 1, 2, 3]))
    assert isinstance(result, list)

def test_build_log_n_depth_ccx_ladder_many_wires_s1_50_s0_139_s0_139_s0_139_s0_139_s0_139_s0_139_s0_139_s0_139_s0_139():
    with qp.queuing.AnnotatedQueue() as q:
        result = cd._build_log_n_depth_ccx_ladder(Wires(list(range(8))))
    assert isinstance(result, list)
    assert len(result) > 0

def test_n_parallel_ccx_x_emits_ops_s1_51_s0_140_s0_140_s0_140_s0_140_s0_140_s0_140_s0_140_s0_140_s0_140():
    with qp.queuing.AnnotatedQueue() as q:
        cd._n_parallel_ccx_x([0, 1], [2, 3], [4, 5])
    assert len(q.queue) > 0

def test_mcx_one_worker_borrowed_s1_52_s0_141_s0_141_s0_141_s0_141_s0_141_s0_141_s0_141_s0_141_s0_141():
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_one_worker(Wires([0, 1, 2, 3]), Wires([4]), work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_mcx_one_worker_zeroed_s1_53_s0_142_s0_142_s0_142_s0_142_s0_142_s0_142_s0_142_s0_142_s0_142():
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_one_worker(Wires([0, 1, 2, 3]), Wires([4]), work_wire_type='zeroed')
    assert len(q.queue) > 0

def test_mcx_one_worker_skip_toggle_detection_s1_54_s0_143_s0_143_s0_143_s0_143_s0_143_s0_143_s0_143_s0_143_s0_143():
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_one_worker(Wires([0, 1, 2, 3]), Wires([4]), work_wire_type='borrowed', _skip_toggle_detection=True)
    assert len(q.queue) > 0

def test_mcx_two_workers_borrowed_s1_55_s0_144_s0_144_s0_144_s0_144_s0_144_s0_144_s0_144_s0_144_s0_144():
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_two_workers(Wires([0, 1, 2, 3, 4]), Wires([5, 6]), work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_mcx_two_workers_zeroed_s1_56_s0_145_s0_145_s0_145_s0_145_s0_145_s0_145_s0_145_s0_145_s0_145():
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_two_workers(Wires([0, 1, 2, 3, 4]), Wires([5, 6]), work_wire_type='zeroed')
    assert len(q.queue) > 0

def test_mcx_many_workers_borrowed_s1_57_s0_146_s0_146_s0_146_s0_146_s0_146_s0_146_s0_146_s0_146_s0_146():
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_many_workers(Wires([0, 1, 2, 3, 4]), Wires([5, 6, 7]), work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_mcx_many_workers_zeroed_s1_58_s0_147_s0_147_s0_147_s0_147_s0_147_s0_147_s0_147_s0_147_s0_147():
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_many_workers(Wires([0, 1, 2, 3, 4]), Wires([5, 6, 7]), work_wire_type='zeroed')
    assert len(q.queue) > 0

def test_mcx_many_workers_zeroed_with_extra_work_wires_s1_59_s0_148_s0_148_s0_148_s0_148_s0_148_s0_148_s0_148_s0_148_s0_148():
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_many_workers(Wires([0, 1, 2, 3, 4]), Wires([5, 6, 7, 8, 9]), work_wire_type='zeroed')
    assert len(q.queue) > 0

def test_decompose_mcx_with_no_worker_emits_ops_s1_60_s0_149_s0_149_s0_149_s0_149_s0_149_s0_149_s0_149_s0_149_s0_149():
    with qp.queuing.AnnotatedQueue() as q:
        cd._decompose_mcx_with_no_worker(Wires([0, 1, 2, 3]))
    assert len(q.queue) > 0

def test_ctrl_decomp_bisect_general_emits_ops_s1_61_s0_150_s0_150_s0_150_s0_150_s0_150_s0_150_s0_150_s0_150_s0_150():
    U = ops.RX(0.3, wires=0).matrix()
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_general(U, Wires([0, 1, 2]))
    assert len(q.queue) > 0

def test_ctrl_decomp_bisect_od_emits_ops_s1_62_s0_151_s0_151_s0_151_s0_151_s0_151_s0_151_s0_151_s0_151_s0_151():
    U = ops.RX(0.3, wires=0).matrix()
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_od(U, Wires([0, 1, 2]))
    assert len(q.queue) > 0

def test_ctrl_decomp_bisect_od_skip_initial_cx_s1_63_s0_152_s0_152_s0_152_s0_152_s0_152_s0_152_s0_152_s0_152_s0_152():
    U = ops.RX(0.3, wires=0).matrix()
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_od(U, Wires([0, 1, 2]), skip_initial_cx=True)
    assert len(q.queue) > 0

def test_ctrl_decomp_bisect_md_emits_ops_s1_64_s0_153_s0_153_s0_153_s0_153_s0_153_s0_153_s0_153_s0_153_s0_153():
    U = ops.RX(0.3, wires=0).matrix()
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_md(U, Wires([0, 1, 2]))
    assert len(q.queue) > 0

def test_controlled_two_qubit_unitary_rule_no_zero_controls_s1_65_s0_154_s0_154_s0_154_s0_154_s0_154_s0_154_s0_154_s0_154_s0_154():
    U = np.eye(4)
    with qp.queuing.AnnotatedQueue() as q:
        cd.controlled_two_qubit_unitary_rule(U, wires=Wires([0, 1, 2, 3]), control_values=[1, 1], work_wires=None, work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_controlled_two_qubit_unitary_rule_with_zero_controls_s1_66_s0_155_s0_155_s0_155_s0_155_s0_155_s0_155_s0_155_s0_155_s0_155():
    U = np.eye(4)
    with qp.queuing.AnnotatedQueue() as q:
        cd.controlled_two_qubit_unitary_rule(U, wires=Wires([0, 1, 2, 3]), control_values=[0, 1], work_wires=None, work_wire_type='borrowed')
    assert any((isinstance(op, ops.PauliX) for op in q.queue))

def test_controlled_two_qubit_unitary_resource_s1_67_s0_156_s0_156_s0_156_s0_156_s0_156_s0_156_s0_156_s0_156_s0_156():
    res = cd._controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=2, num_zero_control_values=1, num_work_wires=0, work_wire_type='borrowed')
    assert isinstance(res, dict)
    assert ops.X in res
    assert res[ops.X] == 2

def test_mcx_one_zeroed_worker_allocates_s1_68_s0_157_s0_157_s0_157_s0_157_s0_157_s0_157_s0_157_s0_157_s0_157():
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_one_zeroed_worker(Wires([0, 1, 2, 3]))
    assert len(q.queue) > 0

def test_mcx_one_borrowed_worker_allocates_s1_69_s0_158_s0_158_s0_158_s0_158_s0_158_s0_158_s0_158_s0_158_s0_158():
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_one_borrowed_worker(Wires([0, 1, 2, 3]))
    assert len(q.queue) > 0

def test_mcx_two_zeroed_workers_allocates_s1_70_s0_159_s0_159_s0_159_s0_159_s0_159_s0_159_s0_159_s0_159_s0_159():
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_two_zeroed_workers(Wires([0, 1, 2, 3, 4, 5]))
    assert len(q.queue) > 0

def test_mcx_two_borrowed_workers_allocates_s1_71_s0_160_s0_160_s0_160_s0_160_s0_160_s0_160_s0_160_s0_160_s0_160():
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_two_borrowed_workers(Wires([0, 1, 2, 3, 4, 5]))
    assert len(q.queue) > 0

def test_mcx_many_zeroed_workers_allocates_s1_72_s0_161_s0_161_s0_161_s0_161_s0_161_s0_161_s0_161_s0_161_s0_161():
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_many_zeroed_workers(Wires([0, 1, 2, 3, 4]))
    assert len(q.queue) > 0

def test_mcx_many_borrowed_workers_allocates_s1_73_s0_162_s0_162_s0_162_s0_162_s0_162_s0_162_s0_162_s0_162_s0_162():
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_many_borrowed_workers(Wires([0, 1, 2, 3, 4]))
    assert len(q.queue) > 0

def test_flip_zero_control_wrappers_are_callable_s1_74_s0_163_s0_163_s0_163_s0_163_s0_163_s0_163_s0_163_s0_163_s0_163():
    for name in ['decompose_mcx_many_workers_explicit', 'decompose_mcx_many_zeroed_workers', 'decompose_mcx_many_borrowed_workers', 'decompose_mcx_two_workers_explicit', 'decompose_mcx_two_zeroed_workers', 'decompose_mcx_two_borrowed_workers', 'decompose_mcx_one_worker_explicit', 'decompose_mcx_one_zeroed_worker', 'decompose_mcx_one_borrowed_worker', 'decompose_mcx_with_no_worker']:
        assert hasattr(cd, name)
        assert callable(getattr(cd, name))
import pytest
import pennylane as qp
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def test_ctrl_decomp_bisect_zero_wire_raises_s1_1_s0_164_s0_164_s0_164_s0_164_s0_164_s0_164_s0_164_s0_164():
    """A zero-wire target operation should raise ValueError in the original
    (len(wires) > 1 is False, so it proceeds and fails downstream), but the
    mutant (len(wires) != 1) raises ValueError immediately.

    We distinguish by checking that the original does NOT raise the specific
    'single-qubit operation' ValueError for a zero-wire op, while the mutant does.
    """
    op = qp.Identity(0)

    class ZeroWireOp(qp.operation.Operator):
        num_wires = 0

        def __init__(self):
            super().__init__(wires=Wires([]))

        @property
        def wires(self):
            return Wires([])

        def matrix(self):
            return qp.numpy.eye(2)
    zero_op = ZeroWireOp()
    try:
        cd.ctrl_decomp_bisect(zero_op, Wires([1, 2]))
    except ValueError as e:
        assert 'single-qubit operation' not in str(e), 'Original should not raise the single-qubit ValueError for a zero-wire op'
    except Exception:
        pass
import numpy as np
import pennylane as qp
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def test_ctrl_decomp_bisect_rule_selects_od_only_when_both_offdiag_imag_zero_s1_1_s0_165_s0_165_s0_165_s0_165_s0_165_s0_165_s0_165(monkeypatch):
    """Verify the branch selection condition uses AND, not OR.

    We monkeypatch the three sub-decomposition functions to record which
    one is called, then feed a matrix where exactly one off-diagonal
    imaginary part is (numerically) zero and the other is not. With AND,
    the od branch should NOT be selected; with OR, the od branch would be.
    """
    calls = []

    def fake_od(U, wires):
        calls.append('od')

    def fake_general(U, wires):
        calls.append('general')

    def fake_md(U, wires):
        calls.append('md')
    monkeypatch.setattr(cd, '_ctrl_decomp_bisect_od', fake_od)
    monkeypatch.setattr(cd, '_ctrl_decomp_bisect_general', fake_general)
    monkeypatch.setattr(cd, '_ctrl_decomp_bisect_md', fake_md)

    def fake_convert(U, return_global_phase=False):
        if return_global_phase:
            return (U, 0.0)
        return U
    monkeypatch.setattr(cd.math, 'convert_to_su2', fake_convert)
    U = np.array([[1.0 + 0.5j, 0.5j], [0.5, 1.0 + 0.5j]], dtype=complex)
    assert np.isclose(np.imag(U[1, 0]), 0)
    assert not np.isclose(np.imag(U[0, 1]), 0)
    assert not np.isclose(np.imag(U[0, 0]), 0)
    assert not np.isclose(np.imag(U[1, 1]), 0)
    wires = Wires([0, 1])
    cd.ctrl_decomp_bisect_rule(U, wires)
    assert calls == ['general'], f"Expected 'general' branch (AND condition), got {calls}. Mutant uses OR and would select 'od'."
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def test_multi_control_decomp_zyz_rule_uses_borrowed_work_wire_s1_1_s0_166_s0_166_s0_166_s0_166_s0_166_s0_166(monkeypatch):
    """The global-phase correction must use work_wire_type='borrowed'.

    We monkeypatch the helper functions used by the rule so that we can
    capture the work_wire_type passed to the conditional global-phase
    correction. The original passes 'borrowed'; the mutant passes 'zeroed'.
    """
    captured = {}

    def fake_zyz_rotation_angles(U, return_global_phase=False):
        return (0.1, 0.2, 0.3, 0.5)

    def fake_multi_control_zyz(phi, theta, omega, wires, work_wires, work_wire_type):
        captured['multi_control_zyz_work_wire_type'] = work_wire_type

    def fake_not_zero(phase):
        return True

    def fake_ctrl_global_phase(phase, control_wires, target_wire, work_wire_type):
        captured['ctrl_global_phase_work_wire_type'] = work_wire_type

    def fake_cond(predicate, true_fn):

        def apply(*args, **kwargs):
            return true_fn(*args, **kwargs)
        return apply
    monkeypatch.setattr(cd.math.decomposition, 'zyz_rotation_angles', fake_zyz_rotation_angles)
    monkeypatch.setattr(cd, '_multi_control_zyz', fake_multi_control_zyz)
    monkeypatch.setattr(cd, '_not_zero', fake_not_zero)
    monkeypatch.setattr(cd, '_ctrl_global_phase', fake_ctrl_global_phase)
    monkeypatch.setattr(cd.ops, 'cond', fake_cond)
    U = np.eye(2, dtype=complex)
    wires = Wires([0, 1, 2])
    work_wires = Wires([3])
    cd.multi_control_decomp_zyz_rule(U, wires, work_wires, work_wire_type='borrowed')
    assert 'ctrl_global_phase_work_wire_type' in captured, 'The conditional global-phase correction was not invoked.'
    assert captured['ctrl_global_phase_work_wire_type'] == 'borrowed', f"The global-phase correction must use work_wire_type='borrowed', but got {captured['ctrl_global_phase_work_wire_type']!r}. The mutant incorrectly passes 'zeroed'."
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def test_controlled_two_qubit_unitary_rule_zero_control_wires_s1_1_s0_167_s0_167_s0_167_s0_167_s0_167(monkeypatch):
    """The rule must apply PauliX to wires whose control value is 0 (falsy).

    The original builds zero_control_wires with `if not val`, so a control
    value of 0 selects that wire for an X. The mutant uses `if val`, which
    selects the opposite set. We capture the wires passed to ops.PauliX and
    verify the correct set is chosen.
    """
    x_wires = []

    def fake_pauli_x(w):
        x_wires.append(w)

    def fake_ctrl(*args, **kwargs):

        def apply(*a, **k):
            return None
        return apply
    monkeypatch.setattr(cd.ops, 'PauliX', fake_pauli_x)
    monkeypatch.setattr(cd.ops, 'ctrl', fake_ctrl)
    U = np.eye(4, dtype=complex)
    wires = Wires([0, 1, 2, 3])
    control_values = [0, 1]
    cd.controlled_two_qubit_unitary_rule(U, wires, control_values, work_wires=None, work_wire_type='borrowed')
    assert x_wires == [0, 0], f'Expected PauliX applied to wire 0 (falsy control) twice, got {x_wires}. The mutant selects truthy control values instead of falsy ones.'

def test_controlled_two_qubit_unitary_rule_all_zero_controls_s1_2_s0_168_s0_168_s0_168_s0_168_s0_168(monkeypatch):
    """With all control values 0, all control wires must receive an X.

    Original: `if not val` selects all control wires.
    Mutant: `if val` selects none.
    """
    x_wires = []

    def fake_pauli_x(w):
        x_wires.append(w)

    def fake_ctrl(*args, **kwargs):

        def apply(*a, **k):
            return None
        return apply
    monkeypatch.setattr(cd.ops, 'PauliX', fake_pauli_x)
    monkeypatch.setattr(cd.ops, 'ctrl', fake_ctrl)
    U = np.eye(4, dtype=complex)
    wires = Wires([0, 1, 2, 3])
    control_values = [0, 0]
    cd.controlled_two_qubit_unitary_rule(U, wires, control_values, work_wires=None, work_wire_type='borrowed')
    assert x_wires == [0, 1, 0, 1], f'Expected PauliX on wires [0, 1, 0, 1] for all-zero controls, got {x_wires}. The mutant selects truthy control values instead of falsy ones.'
import numpy as np
import pytest
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def test_single_ctrl_decomp_zyz_rule_global_phase_wires_s1_1_s0_169_s0_169_s0_169_s0_169(monkeypatch):
    """The conditional global-phase correction must act on all wires except the last.

    Original: `wires[:-1]` (all but last).
    Mutant:   `wires[1:]`  (all but first).

    With 3 wires these differ: original -> [0, 1], mutant -> [1, 2].
    """
    captured = {}

    def fake_zyz_rotation_angles(U, return_global_phase=False):
        return (0.1, 0.2, 0.3, 0.5)

    def fake_single_control_zyz(phi, theta, omega, wires=None):
        return None

    def fake_not_zero(phase):
        return True

    def fake_ctrl_global_phase(phase, wires=None):
        captured['wires'] = list(wires)
        return None

    def fake_cond(pred, true_fn):

        def apply(*args, **kwargs):
            return true_fn(*args, **kwargs)
        return apply
    monkeypatch.setattr(cd.math.decomposition, 'zyz_rotation_angles', fake_zyz_rotation_angles)
    monkeypatch.setattr(cd, '_single_control_zyz', fake_single_control_zyz)
    monkeypatch.setattr(cd, '_not_zero', fake_not_zero)
    monkeypatch.setattr(cd, '_ctrl_global_phase', fake_ctrl_global_phase)
    monkeypatch.setattr(cd.ops, 'cond', fake_cond)
    U = np.eye(2, dtype=complex)
    wires = Wires([0, 1, 2])
    cd.single_ctrl_decomp_zyz_rule(U, wires)
    assert captured.get('wires') == [0, 1], f"Expected global-phase correction on wires [0, 1] (all but last), got {captured.get('wires')}. The mutant uses wires[1:] instead of wires[:-1]."
import numpy as np
import pytest
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd

def test_bisect_compute_b_d_branch_s_nonzero_t_nonzero_s1_1_s0_170_s0_170_s0_170():
    """The d-branch for s != 0 and t != 0 must divide by 2, not by (2*t).

    Original: -sqrt(2) * sqrt((1-w)/(s^2+t^2)) * |t| / 2
    Mutant:   -sqrt(2) * sqrt((1-w)/(s^2+t^2)) * |t| / (2*t)

    Choose a U with s != 0, t != 0, and t != 1 so the two expressions differ.
    """
    w = 0.3
    s = 0.5
    t = 0.7
    u = np.array([[w + 0j, 0.0 + 0j], [s + 1j * t, 0.0 + 0j]], dtype=complex)
    result = cd._bisect_compute_b(u)
    expected_d = -np.sqrt(2) * np.sqrt((1 - w) / (s ** 2 + t ** 2)) * abs(t) / 2
    mutant_d = -np.sqrt(2) * np.sqrt((1 - w) / (s ** 2 + t ** 2)) * abs(t) / (2 * t)
    assert not np.isclose(expected_d, mutant_d), f'Test input does not distinguish original from mutant; expected_d={expected_d}, mutant_d={mutant_d}'
    expected_matrix = cd._param_su2(_orig_c(w, s, t), expected_d, _orig_b(w, s, t), 0)
    assert np.allclose(result, expected_matrix), f'd-branch mismatch: got {result}, expected {expected_matrix}. The mutant divides by (2*t) instead of 2.'

def _orig_b(w, s, t):
    return np.sqrt(2) * s * np.sqrt((1 - w) / (s ** 2 + t ** 2)) * abs(t) / (2 * t)

def _orig_c(w, s, t):
    return np.sqrt(2) * np.sqrt((1 - w) / (s ** 2 + t ** 2)) * (w + 1) * abs(t) / (2 * t)
import numpy as np
import pytest
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def test_mcx_two_workers_borrowed_final_ladder_wires_s1_1_s0_171_s0_171(monkeypatch):
    """The final uncompute ladder for borrowed work wires must act on wires[:-1] (all but last),
    not wires[1:] (all but first).

    We capture the wire set passed to the adjoint of `_build_log_n_depth_ccx_ladder` during the
    borrowed-work-wire toggle-detection block. With >= 3 wires these differ.
    """
    captured = []

    def fake_build_ladder(wires):
        return list(range(len(wires)))

    def fake_adjoint(fn, lazy=False):

        def apply(wires):
            captured.append(list(wires))
            return None
        return apply

    def fake_mcx_one_worker(wires, work_wires, work_wire_type, **kwargs):
        return None

    class _NoOp:

        def __init__(self, *args, **kwargs):
            pass
    monkeypatch.setattr(cd, '_build_log_n_depth_ccx_ladder', fake_build_ladder)
    monkeypatch.setattr(cd.ops, 'adjoint', fake_adjoint)
    monkeypatch.setattr(cd, '_mcx_one_worker', fake_mcx_one_worker)
    monkeypatch.setattr(cd.ops, 'Toffoli', _NoOp)
    monkeypatch.setattr(cd.qp, 'TemporaryAND', _NoOp)
    monkeypatch.setattr(cd.qp, 'adjoint', lambda x: x)
    wires = Wires([0, 1, 2, 3])
    work_wires = Wires([4, 5])
    cd._mcx_two_workers(wires, work_wires, work_wire_type='borrowed')
    assert captured, 'No adjoint ladder application was captured.'
    final_wires = captured[-1]
    assert final_wires == [0, 1, 2], f'Final borrowed-work-wire uncompute ladder must act on wires[:-1] = [0, 1, 2], got {final_wires}. The mutant uses wires[1:] = [1, 2, 3].'
import pytest
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.ops.op_math.decompositions.controlled_decompositions import _ctrl_decomp_bisect_resources
from pennylane.ops import X
from pennylane.ops.op_math.decompositions.controlled_decompositions import controlled_resource_rep

def test_ctrl_decomp_bisect_resources_unequal_branch_x_counts_s1_1_s0_172():
    """In the unequal branch (len_k1 != len_k2), the two controlled-X resource entries
    must have distinct keys (len_k2/len_k1 and len_k1/len_k2) with counts 4 and 2.

    The mutant duplicates the first key, so the second entry overwrites the first,
    collapsing the two distinct controlled-X resources into a single one with count 2.
    """
    num_target_wires = 1
    num_control_wires = 3
    len_k1 = (num_control_wires + 1) // 2
    len_k2 = num_control_wires - len_k1
    assert len_k1 != len_k2
    res = _ctrl_decomp_bisect_resources(num_target_wires, num_control_wires)
    key_a = controlled_resource_rep(X, {}, num_control_wires=len_k2, num_work_wires=len_k1, work_wire_type='borrowed')
    key_b = controlled_resource_rep(X, {}, num_control_wires=len_k1, num_work_wires=len_k2, work_wire_type='borrowed')
    assert key_a in res, f'Missing controlled-X resource {key_a} in {res}'
    assert key_b in res, f'Missing controlled-X resource {key_b} in {res}. The mutant reuses the key_a entry, so key_b is absent.'
    assert res[key_a] == 4, f'Expected count 4 for {key_a}, got {res[key_a]}'
    assert res[key_b] == 2, f'Expected count 2 for {key_b}, got {res[key_b]}'

# === Segment 1 ===
import pytest
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def test_mcx_many_workers_final_up_gate_wire_order_s1_1(monkeypatch):
    """The final up_gate (uncompute) must act on [control_wires[-1], control_wires[-2], work_wires[-1]].

    The mutant swaps the first two control wires, which is observable for the
    non-borrowed (TemporaryAND) case where the gate is not symmetric in its controls.
    """
    captured = []

    class _Recorder:

        def __init__(self, *args, **kwargs):
            wires = kwargs.get('wires', args[0] if args else None)
            captured.append(list(wires))

    def fake_adjoint(fn):

        def apply(*args, **kwargs):
            wires = kwargs.get('wires', args[0] if args else None)
            captured.append(list(wires))
        return apply
    monkeypatch.setattr(cd.ops, 'Toffoli', _Recorder)
    monkeypatch.setattr(cd.qp, 'TemporaryAND', _Recorder)
    monkeypatch.setattr(cd.qp, 'adjoint', fake_adjoint)
    monkeypatch.setattr(cd.ops, 'adjoint', fake_adjoint)
    monkeypatch.setattr(cd.ops, 'MultiControlledX', _Recorder)
    monkeypatch.setattr(cd.compiler, 'active', lambda: False)
    monkeypatch.setattr(cd.qp.capture, 'enabled', lambda: False)
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    cd._mcx_many_workers(wires, work_wires, work_wire_type='zeroed')
    final_wires = captured[-1]
    assert final_wires == [3, 2, 6], f'Final up_gate must act on [control_wires[-1], control_wires[-2], work_wires[-1]] = [3, 2, 6], got {final_wires}. The mutant swaps the two control wires.'
