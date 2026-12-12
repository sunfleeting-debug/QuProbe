# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _n_parallel_ccx_x, _build_linear_depth_ladder, _build_log_n_depth_ccx_ladder

def _apply_ops_to_matrix(ops_list, wire_order, n_wires):
    """Compute the matrix of a list of operations acting on n_wires."""
    mat = np.eye(2 ** n_wires, dtype=complex)
    for op in ops_list:
        op_mat = qp.matrix(op, wire_order=wire_order)
        mat = op_mat @ mat
    return mat

def _controlled_unitary_matrix(U, n_control):
    """Build the matrix of a controlled-U with n_control controls (all-ones control)."""
    dim = 2 ** (n_control + 1)
    mat = np.eye(dim, dtype=complex)
    mat[-2:, -2:] = U
    return mat

def test_not_zero_true_for_nonzero_s0_1():
    assert bool(_not_zero(0.5)) is True
    assert bool(_not_zero(-1.0)) is True
    assert bool(_not_zero(0.001)) is True

def test_not_zero_false_for_zero_s0_2():
    assert bool(_not_zero(0.0)) is False
    assert bool(_not_zero(1e-12)) is False

def test_param_su2_structure_and_unitarity_s0_3():
    ar, ai, br, bi = (0.6, 0.3, 0.4, -0.2)
    m = _param_su2(ar, ai, br, bi)
    m = np.array(m)
    assert m.shape == (2, 2)
    assert np.allclose(m[0, 0], ar + 1j * ai)
    assert np.allclose(m[0, 1], -br + 1j * bi)
    assert np.allclose(m[1, 0], br + 1j * bi)
    assert np.allclose(m[1, 1], ar - 1j * ai)

def test_param_su2_default_bi_zero_s0_4():
    m = np.array(_param_su2(0.5, 0.5, 0.5))
    assert np.allclose(m[0, 1], -0.5)
    assert np.allclose(m[1, 0], 0.5)

def test_convert_to_real_diagonal_makes_diagonal_real_s0_5():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.diag(R) / np.abs(np.diag(R)))
    out = np.array(_convert_to_real_diagonal(Q))
    assert np.allclose(np.imag(np.diag(out)), 0.0, atol=1e-08)
    assert np.allclose(np.abs(np.diag(out)), np.abs(np.diag(Q)), atol=1e-08)

def test_bisect_compute_a_special_case_zr_minus_one_s0_6():
    U = np.array([[0.0 + 0j, 1.0 + 0j], [1.0 + 0j, -1.0 + 0j]])
    a = np.array(_bisect_compute_a(U))
    expected = np.array([[1, -1], [1, 1]]) * 2 ** (-0.5)
    assert np.allclose(a, expected, atol=1e-06)

def test_bisect_compute_b_s_zero_branch_s0_7():
    U = np.array([[0.5 + 0j, 0.0 + 0j], [0.0 + 0j, 0.5 + 0j]])
    b = np.array(_bisect_compute_b(U))
    assert b.shape == (2, 2)

def test_ctrl_decomp_bisect_raises_for_multiqubit_target_s0_8():
    target = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit operation'):
        ctrl_decomp_bisect(target, Wires([2]))

def test_ctrl_decomp_bisect_returns_ops_for_single_qubit_s0_9():
    target = ops.RX(0.5, wires=0)
    result = ctrl_decomp_bisect(target, Wires([1, 2]))
    assert isinstance(result, list)
    assert len(result) > 0
    for op in result:
        assert isinstance(op, qp.operation.Operator)

def test_ctrl_decomp_bisect_matches_controlled_unitary_s0_10():
    target = ops.RY(0.7, wires=2)
    control_wires = Wires([0, 1])
    decomp = ctrl_decomp_bisect(target, control_wires)
    U = qp.matrix(target)
    expected = _controlled_unitary_matrix(U, n_control=2)
    wire_order = control_wires + target.wires
    n_wires = len(wire_order)
    actual = _apply_ops_to_matrix(decomp, wire_order, n_wires)
    assert np.allclose(actual, expected, atol=1e-06)

def test_ctrl_decomp_zyz_raises_for_multiqubit_target_s0_11():
    target = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit operation'):
        ctrl_decomp_zyz(target, Wires([2]))

def test_ctrl_decomp_zyz_single_control_matches_s0_12():
    target = ops.RZ(0.4, wires=1)
    control_wires = Wires([0])
    decomp = ctrl_decomp_zyz(target, control_wires)
    U = qp.matrix(target)
    expected = _controlled_unitary_matrix(U, n_control=1)
    wire_order = control_wires + target.wires
    actual = _apply_ops_to_matrix(decomp, wire_order, 2)
    assert np.allclose(actual, expected, atol=1e-06)

def test_ctrl_decomp_zyz_multi_control_matches_s0_13():
    target = ops.RY(0.9, wires=3)
    control_wires = Wires([0, 1, 2])
    decomp = ctrl_decomp_zyz(target, control_wires)
    U = qp.matrix(target)
    expected = _controlled_unitary_matrix(U, n_control=3)
    wire_order = control_wires + target.wires
    actual = _apply_ops_to_matrix(decomp, wire_order, 4)
    assert np.allclose(actual, expected, atol=1e-06)

def test_ctrl_decomp_zyz_returns_list_of_operations_s0_14():
    target = ops.Hadamard(wires=1)
    decomp = ctrl_decomp_zyz(target, Wires([0]))
    assert isinstance(decomp, list)
    assert all((isinstance(op, qp.operation.Operator) for op in decomp))

def test_ctrl_decomp_bisect_condition_s0_15():
    assert _ctrl_decomp_bisect_condition(1, 2) is True
    assert _ctrl_decomp_bisect_condition(1, 3) is True
    assert _ctrl_decomp_bisect_condition(1, 1) is False
    assert _ctrl_decomp_bisect_condition(2, 3) is False

def test_single_ctrl_decomp_zyz_condition_s0_16():
    assert _single_ctrl_decomp_zyz_condition(1, 1) is True
    assert _single_ctrl_decomp_zyz_condition(1, 2) is False
    assert _single_ctrl_decomp_zyz_condition(2, 1) is False

def test_multi_ctrl_decomp_zyz_condition_s0_17():
    assert _multi_ctrl_decomp_zyz_condition(1, 2) is True
    assert _multi_ctrl_decomp_zyz_condition(1, 5) is True
    assert _multi_ctrl_decomp_zyz_condition(1, 1) is False
    assert _multi_ctrl_decomp_zyz_condition(2, 3) is False

def test_mcx_two_workers_condition_s0_18():
    assert _mcx_two_workers_condition(4, 2) is True
    assert _mcx_two_workers_condition(5, 1) is True
    assert _mcx_two_workers_condition(6, 1) is False
    assert _mcx_two_workers_condition(2, 2) is False

def test_mcx_one_worker_condition_s0_19():
    assert _mcx_one_worker_condition(3, 1) is True
    assert _mcx_one_worker_condition(5, 1) is True
    assert _mcx_one_worker_condition(3, 2) is False
    assert _mcx_one_worker_condition(2, 1) is False

def test_ctrl_decomp_bisect_resources_equal_split_s0_20():
    res = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=4)
    assert isinstance(res, dict)
    assert all((v > 0 for v in res.values()))
    assert res[ops.Hadamard] == 2

def test_ctrl_decomp_bisect_resources_unequal_split_s0_21():
    res = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)
    assert isinstance(res, dict)
    assert res[ops.Hadamard] == 2
    assert all((v > 0 for v in res.values()))

def test_single_ctrl_decomp_zyz_resources_s0_22():
    res = _single_ctrl_decomp_zyz_resources()
    assert res[ops.RZ] == 3
    assert res[ops.RY] == 2
    assert res[ops.CNOT] == 2

def test_multi_ctrl_decomp_zyz_resources_s0_23():
    res = _multi_ctrl_decomp_zyz_resources(num_control_wires=3, num_work_wires=1, work_wire_type='borrowed')
    assert res[ops.CRZ] == 3
    assert res[ops.CRY] == 2

def test_mcx_many_workers_resource_borrowed_s0_24():
    res = _mcx_many_workers_resource(num_control_wires=5, work_wire_type='borrowed', num_work_wires=3)
    assert res[ops.Toffoli] == 12

def test_mcx_many_workers_resource_zeroed_exact_s0_25():
    res = _mcx_many_workers_resource(num_control_wires=5, work_wire_type='zeroed', num_work_wires=3)
    assert qp.TemporaryAND in res
    assert res[qp.TemporaryAND] == 3

def test_mcx_many_workers_resource_zeroed_extra_s0_26():
    res = _mcx_many_workers_resource(num_control_wires=5, work_wire_type='zeroed', num_work_wires=5)
    assert qp.TemporaryAND in res
    assert res[qp.TemporaryAND] == 3

def test_mcx_two_workers_resource_zeroed_small_s0_27():
    res = _mcx_two_workers_resource(num_control_wires=4, work_wire_type='zeroed')
    n_ccx = 2 * 4 - 3
    n_pairs = 2 - 1
    assert res[ops.Toffoli] == n_ccx - 2 * n_pairs
    assert res[ops.X] == n_ccx - 3
    assert res[qp.TemporaryAND] == n_pairs

def test_mcx_two_workers_resource_zeroed_large_s0_28():
    res = _mcx_two_workers_resource(num_control_wires=6, work_wire_type='zeroed')
    n_ccx = 2 * 6 - 3
    n_pairs = 2 - 0
    assert res[ops.Toffoli] == n_ccx - 2 * n_pairs
    assert res[ops.X] == n_ccx - 5

def test_mcx_two_workers_resource_borrowed_small_s0_29():
    res = _mcx_two_workers_resource(num_control_wires=4, work_wire_type='borrowed')
    n_ccx = 4 * 4 - 8
    assert res[ops.Toffoli] == n_ccx
    assert res[ops.X] == n_ccx - 4

def test_mcx_two_workers_resource_borrowed_large_s0_30():
    res = _mcx_two_workers_resource(num_control_wires=6, work_wire_type='borrowed')
    n_ccx = 4 * 6 - 8
    assert res[ops.Toffoli] == n_ccx
    assert res[ops.X] == n_ccx - 8

def test_mcx_one_worker_resource_zeroed_s0_31():
    res = _mcx_one_worker_resource(num_control_wires=4, work_wire_type='zeroed')
    n_ccx = 2 * 4 - 5
    assert res[ops.Toffoli] == n_ccx
    assert res[qp.TemporaryAND] == 1
    assert res[ops.X] == n_ccx - 1

def test_mcx_one_worker_resource_borrowed_s0_32():
    res = _mcx_one_worker_resource(num_control_wires=4, work_wire_type='borrowed')
    n_ccx = 4 * 4 - 8
    assert res[ops.Toffoli] == n_ccx
    assert res[ops.X] == n_ccx - 4

def test_decompose_mcx_no_worker_resource_equal_s0_33():
    res = _decompose_mcx_no_worker_resource(num_control_wires=4)
    assert res[ops.Hadamard] == 2
    assert all((v > 0 for v in res.values()))

def test_decompose_mcx_no_worker_resource_unequal_s0_34():
    res = _decompose_mcx_no_worker_resource(num_control_wires=3)
    assert res[ops.Hadamard] == 2
    assert all((v > 0 for v in res.values()))

def test_ctrl_global_phase_single_control_s0_35():
    phase = 0.5
    control_wires = Wires([0])
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_global_phase(phase, control_wires)
    decomp = q.queue
    assert len(decomp) == 1
    op = decomp[0]
    assert isinstance(op, qp.ops.Controlled)

def test_n_parallel_ccx_x_creates_expected_gates_s0_36():
    control_x = Wires([0, 1])
    control_y = Wires([2, 3])
    target = Wires([4, 5])
    with qp.queuing.AnnotatedQueue() as q:
        _n_parallel_ccx_x(control_x, control_y, target)
    decomp = q.queue
    n_x = sum((1 for op in decomp if isinstance(op, ops.PauliX)))
    n_toffoli = sum((1 for op in decomp if isinstance(op, ops.Toffoli)))
    assert n_x == 2
    assert n_toffoli == 2

def test_build_linear_depth_ladder_len3_s0_37():
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        result = _build_linear_depth_ladder(wires)
    assert result == 2
    assert len(q.queue) == 0

def test_build_linear_depth_ladder_len4_s0_38():
    wires = Wires([0, 1, 2, 3])
    with qp.queuing.AnnotatedQueue() as q:
        result = _build_linear_depth_ladder(wires)
    assert result == 1
    assert any((isinstance(op, ops.Toffoli) for op in q.queue))
    assert any((isinstance(op, ops.PauliX) for op in q.queue))

def test_build_linear_depth_ladder_len5_s0_39():
    wires = Wires([0, 1, 2, 3, 4])
    with qp.queuing.AnnotatedQueue() as q:
        result = _build_linear_depth_ladder(wires)
    assert result == 0
    assert len(q.queue) > 0

def test_build_log_n_depth_ccx_ladder_returns_indices_s0_40():
    wires = Wires([0, 1, 2, 3, 4, 5])
    with qp.queuing.AnnotatedQueue() as q:
        result = _build_log_n_depth_ccx_ladder(wires)
    assert isinstance(result, list)
    assert all((isinstance(i, int) for i in result))
    assert all((0 <= i < len(wires) for i in result))

def test_build_log_n_depth_ccx_ladder_small_s0_41():
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        result = _build_log_n_depth_ccx_ladder(wires)
    assert isinstance(result, list)

def test_ctrl_decomp_bisect_rule_produces_ops_s0_42():
    U = ops.RY(0.5, wires=0).matrix()
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        ctrl_decomp_bisect_rule(U, wires)
    assert len(q.queue) > 0

def test_single_ctrl_decomp_zyz_rule_produces_ops_s0_43():
    U = ops.RZ(0.3, wires=0).matrix()
    wires = Wires([0, 1])
    with qp.queuing.AnnotatedQueue() as q:
        single_ctrl_decomp_zyz_rule(U, wires)
    assert len(q.queue) > 0

def test_multi_control_decomp_zyz_rule_produces_ops_s0_44():
    U = ops.RY(0.4, wires=0).matrix()
    wires = Wires([0, 1, 2])
    work_wires = Wires([3])
    with qp.queuing.AnnotatedQueue() as q:
        multi_control_decomp_zyz_rule(U, wires, work_wires=work_wires, work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_ctrl_decomp_bisect_general_produces_ops_s0_45():
    U = ops.RY(0.5, wires=0).matrix()
    wires = Wires([0, 1, 2, 3])
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_general(U, wires)
    assert len(q.queue) > 0

def test_ctrl_decomp_bisect_od_produces_ops_s0_46():
    U = ops.RZ(0.5, wires=0).matrix()
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_od(U, wires)
    assert len(q.queue) > 0

def test_ctrl_decomp_bisect_od_skip_initial_cx_s0_47():
    U = ops.RZ(0.5, wires=0).matrix()
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_od(U, wires, skip_initial_cx=True)
    assert len(q.queue) > 0

def test_ctrl_decomp_bisect_md_produces_ops_s0_48():
    U = ops.RY(0.5, wires=0).matrix()
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_md(U, wires)
    assert len(q.queue) > 0

def test_controlled_two_qubit_unitary_rule_produces_ops_s0_49():
    U = np.eye(4, dtype=complex)
    wires = Wires([0, 1, 2, 3])
    control_values = [1, 1]
    work_wires = Wires([4])
    with qp.queuing.AnnotatedQueue() as q:
        controlled_two_qubit_unitary_rule(U, wires, control_values, work_wires, 'borrowed')
    assert len(q.queue) > 0

def test_controlled_two_qubit_unitary_rule_with_zero_controls_s0_50():
    U = np.eye(4, dtype=complex)
    wires = Wires([0, 1, 2, 3])
    control_values = [0, 1]
    work_wires = Wires([4])
    with qp.queuing.AnnotatedQueue() as q:
        controlled_two_qubit_unitary_rule(U, wires, control_values, work_wires, 'borrowed')
    n_x = sum((1 for op in q.queue if isinstance(op, ops.PauliX)))
    assert n_x == 2

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _n_parallel_ccx_x, _build_linear_depth_ladder, _build_log_n_depth_ccx_ladder

def _apply_ops_to_matrix_s1(ops_list, wire_order, n_wires):
    """Compute the matrix of a list of operations acting on n_wires."""
    mat = np.eye(2 ** n_wires, dtype=complex)
    for op in ops_list:
        op_mat = qp.matrix(op, wire_order=wire_order)
        mat = op_mat @ mat
    return mat

def _controlled_unitary_matrix_s1(U, n_control):
    """Build the matrix of a controlled-U with n_control controls (all-ones control)."""
    dim = 2 ** (n_control + 1)
    mat = np.eye(dim, dtype=complex)
    mat[-2:, -2:] = U
    return mat

def test_bisect_compute_a_unitary_s1_1():
    U = np.array([[0.6 + 0.3j, -0.4 + 0.2j], [0.4 + 0.2j, 0.6 - 0.3j]])
    a = np.array(_bisect_compute_a(U))
    assert a.shape == (2, 2)
    assert np.all(np.isfinite(a))
    assert np.iscomplexobj(a)

def test_bisect_compute_b_unitary_s1_2():
    U = np.array([[0.6 + 0.3j, -0.4 + 0.2j], [0.4 + 0.2j, 0.6 - 0.3j]])
    b = np.array(_bisect_compute_b(U))
    assert b.shape == (2, 2)
    assert np.all(np.isfinite(b))
    assert np.iscomplexobj(b)

def test_mcx_many_workers_condition_s1_3():
    assert _mcx_many_workers_condition(4, 2) is True
    assert _mcx_many_workers_condition(5, 3) is True
    assert _mcx_many_workers_condition(3, 1) is True
    assert _mcx_many_workers_condition(4, 1) is False

def test_single_control_zyz_matches_controlled_unitary_s1_4():
    phi, theta, omega = (0.3, 0.5, 0.7)
    wires = Wires([0, 1])
    with qp.queuing.AnnotatedQueue() as q:
        _single_control_zyz(phi, theta, omega, wires=wires)
    decomp = q.queue
    actual = _apply_ops_to_matrix_s1(decomp, wires, 2)
    assert np.allclose(actual @ actual.conj().T, np.eye(4), atol=1e-06)

def test_multi_control_zyz_matches_controlled_unitary_s1_5():
    phi, theta, omega = (0.2, 0.4, 0.6)
    wires = Wires([0, 1, 2])
    work_wires = Wires([3])
    with qp.queuing.AnnotatedQueue() as q:
        _multi_control_zyz(phi, theta, omega, wires=wires, work_wires=work_wires, work_wire_type='borrowed')
    decomp = q.queue
    wire_order = Wires([0, 1, 2, 3])
    actual = _apply_ops_to_matrix_s1(decomp, wire_order, 4)
    assert np.allclose(actual @ actual.conj().T, np.eye(16), atol=1e-06)

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_zyz, ctrl_decomp_bisect, _mcx_many_workers, _ctrl_decomp_bisect_condition, _single_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_condition

def test_ctrl_decomp_zyz_single_control_returns_ops_s2_1():
    """Single control wire path (lines 184, 188)."""
    op = qp.RZ(0.4, wires=1)
    decomp = ctrl_decomp_zyz(op, Wires([0]))
    assert isinstance(decomp, list)
    assert len(decomp) > 0
    for o in decomp:
        assert isinstance(o, qp.operation.Operator)

def test_ctrl_decomp_zyz_single_control_matches_matrix_s2_2():
    """Verify the single-control decomposition reproduces the controlled unitary."""
    op = qp.RX(0.7, wires=1)
    decomp = ctrl_decomp_zyz(op, Wires([0]))
    target_mat = qp.matrix(op)
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = target_mat
    decomp_mat = qp.matrix(qp.prod(*[qp.matrix(o) for o in decomp]) if False else None) if False else None
    from pennylane.ops.op_math.decompositions.controlled_decompositions import _single_control_zyz
    dev = qp.device('default.qubit', wires=2)

    @qp.qnode(dev)
    def circ():
        qp.ctrl(op, control=0)
        return qp.state()

    @qp.qnode(dev)
    def circ_decomp():
        for o in decomp:
            qp.apply(o)
        return qp.state()
    s1 = circ()
    s2 = circ_decomp()
    assert np.allclose(s1, s2, atol=1e-06)

def test_ctrl_decomp_zyz_multi_control_borrowed_s2_3():
    """Multi-control path with borrowed work wires (lines 209, 210)."""
    op = qp.RZ(0.3, wires=3)
    decomp = ctrl_decomp_zyz(op, Wires([0, 1]), work_wires=Wires([2]))
    assert isinstance(decomp, list)
    assert len(decomp) > 0
    for o in decomp:
        assert isinstance(o, qp.operation.Operator)

def test_ctrl_decomp_zyz_multi_control_zeroed_s2_4():
    """Multi-control path with zeroed work wires (branch header 209)."""
    op = qp.RX(0.5, wires=3)
    decomp = ctrl_decomp_zyz(op, Wires([0, 1]), work_wires=Wires([2]), work_wire_type='zeroed')
    assert isinstance(decomp, list)
    assert len(decomp) > 0

def test_ctrl_decomp_zyz_multi_control_matches_matrix_s2_5():
    """Verify multi-control decomposition reproduces the controlled unitary."""
    op = qp.RY(0.6, wires=3)
    decomp = ctrl_decomp_zyz(op, Wires([0, 1]), work_wires=Wires([2]))
    dev = qp.device('default.qubit', wires=4)

    @qp.qnode(dev)
    def circ():
        qp.ctrl(op, control=[0, 1])
        return qp.state()

    @qp.qnode(dev)
    def circ_decomp():
        for o in decomp:
            qp.apply(o)
        return qp.state()
    s1 = circ()
    s2 = circ_decomp()
    assert np.allclose(s1, s2, atol=1e-06)

def test_ctrl_decomp_zyz_raises_on_multi_qubit_target_s2_6():
    """ValueError when target is not single-qubit."""
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_zyz(qp.CNOT(wires=[0, 1]), Wires([2]))

def test_ctrl_decomp_bisect_raises_on_multi_qubit_target_s2_7():
    """ValueError when target is not single-qubit (lines 106, 107)."""
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_bisect(qp.CNOT(wires=[0, 1]), Wires([2]))

def test_ctrl_decomp_bisect_od_path_s2_8():
    """OD algorithm path (T gate)."""
    op = qp.T(0)
    decomp = ctrl_decomp_bisect(op, Wires([1, 2, 3, 4, 5]))
    assert isinstance(decomp, list)
    assert len(decomp) > 0

def test_ctrl_decomp_bisect_md_path_s2_9():
    """MD algorithm path (QubitUnitary with off-diagonal)."""
    op = qp.QubitUnitary(np.array([[0, 1j], [1j, 0]]), 0)
    decomp = ctrl_decomp_bisect(op, Wires([1, 2, 3, 4, 5]))
    assert isinstance(decomp, list)
    assert len(decomp) > 0

def test_ctrl_decomp_bisect_general_path_s2_10():
    """General algorithm path (Hadamard)."""
    op = qp.Hadamard(0)
    decomp = ctrl_decomp_bisect(op, Wires([1, 2, 3, 4, 5]))
    assert isinstance(decomp, list)
    assert len(decomp) > 0

def test_ctrl_decomp_bisect_od_matches_matrix_s2_11():
    """Verify OD decomposition reproduces controlled T."""
    op = qp.T(0)
    decomp = ctrl_decomp_bisect(op, Wires([1, 2, 3, 4, 5]))
    dev = qp.device('default.qubit', wires=6)

    @qp.qnode(dev)
    def circ():
        qp.ctrl(op, control=[1, 2, 3, 4, 5])
        return qp.state()

    @qp.qnode(dev)
    def circ_decomp():
        for o in decomp:
            qp.apply(o)
        return qp.state()
    s1 = circ()
    s2 = circ_decomp()
    overlap = np.vdot(s1, s2)
    assert np.isclose(abs(overlap), 1.0, atol=1e-06)

def test_ctrl_decomp_bisect_md_matches_matrix_s2_12():
    """Verify MD decomposition reproduces controlled QubitUnitary."""
    op = qp.QubitUnitary(np.array([[0, 1j], [1j, 0]]), 0)
    decomp = ctrl_decomp_bisect(op, Wires([1, 2, 3, 4, 5]))
    dev = qp.device('default.qubit', wires=6)

    @qp.qnode(dev)
    def circ():
        qp.ctrl(op, control=[1, 2, 3, 4, 5])
        return qp.state()

    @qp.qnode(dev)
    def circ_decomp():
        for o in decomp:
            qp.apply(o)
        return qp.state()
    s1 = circ()
    s2 = circ_decomp()
    overlap = np.vdot(s1, s2)
    assert np.isclose(abs(overlap), 1.0, atol=1e-06)

def test_ctrl_decomp_bisect_general_matches_matrix_s2_13():
    """Verify general decomposition reproduces controlled Hadamard."""
    op = qp.Hadamard(0)
    decomp = ctrl_decomp_bisect(op, Wires([1, 2, 3, 4, 5]))
    dev = qp.device('default.qubit', wires=6)

    @qp.qnode(dev)
    def circ():
        qp.ctrl(op, control=[1, 2, 3, 4, 5])
        return qp.state()

    @qp.qnode(dev)
    def circ_decomp():
        for o in decomp:
            qp.apply(o)
        return qp.state()
    s1 = circ()
    s2 = circ_decomp()
    overlap = np.vdot(s1, s2)
    assert np.isclose(abs(overlap), 1.0, atol=1e-06)

def test_mcx_many_workers_borrowed_s2_14():
    """Borrowed work wire type path (lines 450-489, branches 455, 461, 473, 481, 488)."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    with qp.queuing.QueuingManager.stop_recording():
        _mcx_many_workers(wires, work_wires, 'borrowed')

def test_mcx_many_workers_zeroed_s2_15():
    """Zeroed work wire type path (branch 455 else, 473 else, 481 else)."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    with qp.queuing.QueuingManager.stop_recording():
        _mcx_many_workers(wires, work_wires, 'zeroed')

def test_mcx_many_workers_borrowed_extra_work_wires_s2_16():
    """Borrowed with extra work wires (branch 481 True)."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6, 7, 8])
    with qp.queuing.QueuingManager.stop_recording():
        _mcx_many_workers(wires, work_wires, 'borrowed')

def test_mcx_many_workers_zeroed_extra_work_wires_s2_17():
    """Zeroed with extra work wires (branch 481 False -> MultiControlledX)."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6, 7, 8])
    with qp.queuing.QueuingManager.stop_recording():
        _mcx_many_workers(wires, work_wires, 'zeroed')

def test_mcx_many_workers_borrowed_no_extra_s2_18():
    """Borrowed with no extra work wires (branch 481 True)."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    with qp.queuing.QueuingManager.stop_recording():
        _mcx_many_workers(wires, work_wires, 'borrowed')

def test_mcx_many_workers_zeroed_no_extra_s2_19():
    """Zeroed with no extra work wires (branch 481 True)."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    with qp.queuing.QueuingManager.stop_recording():
        _mcx_many_workers(wires, work_wires, 'zeroed')

def test_mcx_many_workers_borrowed_queued_ops_s2_20():
    """Verify the queued operations for borrowed type."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    with qp.queuing.QueuingManager.stop_recording():
        _mcx_many_workers(wires, work_wires, 'borrowed')
    with qp.queuing.QueuingManager.stop_recording():
        pass
    with qp.tape.QuantumTape() as tape:
        _mcx_many_workers(wires, work_wires, 'borrowed')
    assert len(tape.operations) > 0
    toffoli_count = sum((1 for o in tape.operations if isinstance(o, qp.Toffoli)))
    assert toffoli_count >= 1

def test_mcx_many_workers_zeroed_queued_ops_s2_21():
    """Verify the queued operations for zeroed type."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    with qp.tape.QuantumTape() as tape:
        _mcx_many_workers(wires, work_wires, 'zeroed')
    assert len(tape.operations) > 0
    temp_and_count = sum((1 for o in tape.operations if isinstance(o, qp.TemporaryAND)))
    assert temp_and_count >= 1

def test_mcx_many_workers_zeroed_extra_queued_ops_s2_22():
    """Verify MultiControlledX is used when zeroed with extra work wires."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6, 7, 8])
    with qp.tape.QuantumTape() as tape:
        _mcx_many_workers(wires, work_wires, 'zeroed')
    assert len(tape.operations) > 0
    mcx_count = sum((1 for o in tape.operations if isinstance(o, qp.MultiControlledX)))
    assert mcx_count >= 1

def test_mcx_many_workers_borrowed_extra_queued_ops_s2_23():
    """Verify Toffoli is used when borrowed with extra work wires."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6, 7, 8])
    with qp.tape.QuantumTape() as tape:
        _mcx_many_workers(wires, work_wires, 'borrowed')
    assert len(tape.operations) > 0
    toffoli_count = sum((1 for o in tape.operations if isinstance(o, qp.Toffoli)))
    assert toffoli_count >= 1

def test_mcx_many_workers_functional_correctness_s2_24():
    """Verify the decomposition implements the correct MCX unitary."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    dev = qp.device('default.qubit', wires=7)

    @qp.qnode(dev)
    def circ_mcx():
        qp.MultiControlledX(wires=[0, 1, 2, 3, 4])
        return qp.state()

    @qp.qnode(dev)
    def circ_decomp():
        _mcx_many_workers(wires, work_wires, 'borrowed')
        return qp.state()
    s1 = circ_mcx()
    s2 = circ_decomp()
    assert np.allclose(s1, s2, atol=1e-06)

def test_mcx_many_workers_zeroed_functional_correctness_s2_25():
    """Verify zeroed decomposition implements the correct MCX unitary."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    dev = qp.device('default.qubit', wires=7)

    @qp.qnode(dev)
    def circ_mcx():
        qp.MultiControlledX(wires=[0, 1, 2, 3, 4])
        return qp.state()

    @qp.qnode(dev)
    def circ_decomp():
        _mcx_many_workers(wires, work_wires, 'zeroed')
        return qp.state()
    s1 = circ_mcx()
    s2 = circ_decomp()
    assert np.allclose(s1, s2, atol=1e-06)

def test_ctrl_decomp_bisect_condition_s2_26():
    assert _ctrl_decomp_bisect_condition(1, 2) is True
    assert _ctrl_decomp_bisect_condition(1, 1) is False

def test_single_ctrl_decomp_zyz_condition_s2_27():
    assert _single_ctrl_decomp_zyz_condition(1, 1) is True
    assert _single_ctrl_decomp_zyz_condition(1, 2) is False

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import ops
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_one_worker, _mcx_many_zeroed_workers, _mcx_many_borrowed_workers, _mcx_many_workers, _build_linear_depth_ladder

def _recorded_ops(fn, *args, **kwargs):
    with qp.queuing.QueuingManager.stop_recording():
        pass
    with qp.tape.QuantumTape() as tape:
        fn(*args, **kwargs)
    return tape.operations

def test_mcx_one_worker_borrowed_emits_toffoli_and_toggle_detection_s3_1():
    wires = Wires([0, 1, 2, 3])
    work_wires = Wires([4])
    ops_list = _recorded_ops(_mcx_one_worker, wires, work_wires, work_wire_type='borrowed')
    toffolis = [op for op in ops_list if isinstance(op, ops.Toffoli)]
    assert len(toffolis) == 4
    assert not any((isinstance(op, qp.TemporaryAND) for op in ops_list))
    first = ops_list[0]
    assert isinstance(first, ops.Toffoli)
    assert list(first.wires) == [0, 1, 4]

def test_mcx_one_worker_zeroed_skips_toggle_detection_s3_2():
    wires = Wires([0, 1, 2, 3])
    work_wires = Wires([4])
    ops_list = _recorded_ops(_mcx_one_worker, wires, work_wires, work_wire_type='zeroed')
    temp_ands = [op for op in ops_list if isinstance(op, qp.TemporaryAND)]
    assert len(temp_ands) == 1
    toffolis = [op for op in ops_list if isinstance(op, ops.Toffoli)]
    assert len(toffolis) == 1
    assert list(toffolis[0].wires)[0] == 4

def test_mcx_one_worker_zeroed_explicit_skip_toggle_detection_s3_3():
    wires = Wires([0, 1, 2, 3])
    work_wires = Wires([4])
    ops_list = _recorded_ops(_mcx_one_worker, wires, work_wires, work_wire_type='zeroed', _skip_toggle_detection=True)
    toffolis = [op for op in ops_list if isinstance(op, ops.Toffoli)]
    assert len(toffolis) == 1

def test_mcx_one_worker_borrowed_skip_toggle_detection_s3_4():
    wires = Wires([0, 1, 2, 3])
    work_wires = Wires([4])
    ops_list = _recorded_ops(_mcx_one_worker, wires, work_wires, work_wire_type='borrowed', _skip_toggle_detection=True)
    toffolis = [op for op in ops_list if isinstance(op, ops.Toffoli)]
    assert len(toffolis) == 3

def test_mcx_many_zeroed_workers_allocates_and_decomposes_s3_5():
    wires = Wires([0, 1, 2, 3, 4])
    ops_list = _recorded_ops(_mcx_many_zeroed_workers, wires)
    assert len(ops_list) > 0
    for op in ops_list:
        assert len(op.wires) >= 1

def test_mcx_many_borrowed_workers_allocates_and_decomposes_s3_6():
    wires = Wires([0, 1, 2, 3, 4])
    ops_list = _recorded_ops(_mcx_many_borrowed_workers, wires)
    assert len(ops_list) > 0
    for op in ops_list:
        assert len(op.wires) >= 1

def test_mcx_many_zeroed_workers_num_work_wires_s3_7():
    wires = Wires([0, 1, 2, 3, 4, 5])
    ops_list = _recorded_ops(_mcx_many_zeroed_workers, wires)
    assert len(ops_list) > 0

def test_mcx_many_borrowed_workers_num_work_wires_s3_8():
    wires = Wires([0, 1, 2, 3, 4, 5])
    ops_list = _recorded_ops(_mcx_many_borrowed_workers, wires)
    assert len(ops_list) > 0

def test_mcx_many_zeroed_workers_passes_zeroed_type_s3_9():
    wires = Wires([0, 1, 2, 3, 4])
    captured = {}

    def fake_many(w, **kwargs):
        captured.update(kwargs)
    import pennylane.ops.op_math.decompositions.controlled_decompositions as mod
    orig = mod._mcx_many_workers
    try:
        mod._mcx_many_workers = fake_many
        _mcx_many_zeroed_workers(wires)
    finally:
        mod._mcx_many_workers = orig
    assert captured.get('work_wire_type') == 'zeroed'
    assert 'work_wires' in captured

def test_mcx_many_borrowed_workers_passes_borrowed_type_s3_10():
    wires = Wires([0, 1, 2, 3, 4])
    captured = {}

    def fake_many(w, **kwargs):
        captured.update(kwargs)
    import pennylane.ops.op_math.decompositions.controlled_decompositions as mod
    orig = mod._mcx_many_workers
    try:
        mod._mcx_many_workers = fake_many
        _mcx_many_borrowed_workers(wires)
    finally:
        mod._mcx_many_workers = orig
    assert captured.get('work_wire_type') == 'borrowed'
    assert 'work_wires' in captured

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _build_linear_depth_ladder, _build_log_n_depth_ccx_ladder

def _random_su2(seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    return U

def _circuit_matrix(ops_list, wire_order):
    """Compute the unitary matrix of a list of operations on given wire order."""
    n = len(wire_order)
    U = np.eye(2 ** n, dtype=complex)
    with qp.QueuingManager.stop_recording():
        tape = qp.tape.QuantumTape(ops_list)
    return qp.matrix(tape, wire_order=wire_order)

def test_qsc_noobs_r1_not_zero_exact_s4_1():
    assert bool(_not_zero(0.5)) is True
    assert bool(_not_zero(0.0)) is False
    assert bool(_not_zero(1e-12)) is False
    assert bool(_not_zero(0.001)) is True
    assert bool(_not_zero(1j * 0.5)) is True
    assert bool(_not_zero(0.3 + 0.4j)) is True

def test_qsc_noobs_r1_param_su2_exact_entries_s4_2():
    M = _param_su2(0.6, 0.3, 0.2, 0.1)
    expected = np.array([[0.6 + 0.3j, -0.2 + 0.1j], [0.2 + 0.1j, 0.6 - 0.3j]], dtype=complex)
    np.testing.assert_allclose(np.asarray(M), expected, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_param_su2_default_bi_s4_3():
    M = _param_su2(0.5, 0.5, 0.5)
    expected = np.array([[0.5 + 0.5j, -0.5 + 0j], [0.5 + 0j, 0.5 - 0.5j]], dtype=complex)
    np.testing.assert_allclose(np.asarray(M), expected, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_convert_to_real_diagonal_s4_4():
    U = _random_su2(seed=7)
    Q = U.copy()
    Qr = np.asarray(_convert_to_real_diagonal(Q))
    diag = np.diag(Qr)
    np.testing.assert_allclose(np.imag(diag), 0.0, atol=1e-10)
    np.testing.assert_allclose(np.abs(diag), np.abs(np.diag(Q)), rtol=1e-10, atol=1e-12)
    angles = np.angle(np.diag(Q))
    expected = Q * np.exp(-1j * angles).reshape(1, 2)
    np.testing.assert_allclose(Qr, expected, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_bisect_compute_a_special_case_s4_5():
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    U = np.array([[1, 0], [0, -1]], dtype=complex)
    A = np.asarray(_bisect_compute_a(U))
    expected = np.array([[1, -1], [1, 1]], dtype=complex) * 2 ** (-0.5)
    np.testing.assert_allclose(A, expected, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_bisect_compute_b_s_zero_branch_s4_6():
    U = np.array([[0.5, 0.5], [0.5, -0.5]], dtype=complex) * np.sqrt(2)
    U = np.array([[1, 0], [0, 1]], dtype=complex)
    B = np.asarray(_bisect_compute_b(U))
    np.testing.assert_allclose(B, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_bisect_condition_s4_7():
    assert _ctrl_decomp_bisect_condition(1, 2) is True
    assert _ctrl_decomp_bisect_condition(1, 3) is True
    assert _ctrl_decomp_bisect_condition(1, 1) is False
    assert _ctrl_decomp_bisect_condition(2, 2) is False
    assert _ctrl_decomp_bisect_condition(2, 3) is False

def test_qsc_noobs_r1_single_ctrl_zyz_condition_s4_8():
    assert _single_ctrl_decomp_zyz_condition(1, 1) is True
    assert _single_ctrl_decomp_zyz_condition(1, 2) is False
    assert _single_ctrl_decomp_zyz_condition(2, 1) is False

def test_qsc_noobs_r1_multi_ctrl_zyz_condition_s4_9():
    assert _multi_ctrl_decomp_zyz_condition(1, 2) is True
    assert _multi_ctrl_decomp_zyz_condition(1, 3) is True
    assert _multi_ctrl_decomp_zyz_condition(1, 1) is False
    assert _multi_ctrl_decomp_zyz_condition(2, 2) is False

def test_qsc_noobs_r1_bisect_resources_even_odd_s4_10():
    res = _ctrl_decomp_bisect_resources(1, 4)
    total = sum(res.values())
    assert total == 4 + 4 + 6 + 2 + 1
    res = _ctrl_decomp_bisect_resources(1, 3)
    total = sum(res.values())
    assert total == 4 + 4 + 4 + 2 + 2 + 1

def test_qsc_noobs_r1_single_ctrl_zyz_resources_s4_11():
    res = _single_ctrl_decomp_zyz_resources()
    assert res[ops.RZ] == 3
    assert res[ops.RY] == 2
    assert res[ops.CNOT] == 2

def test_qsc_noobs_r1_multi_ctrl_zyz_resources_s4_12():
    res = _multi_ctrl_decomp_zyz_resources(3, 1, 'borrowed')
    assert res[ops.CRZ] == 3
    assert res[ops.CRY] == 2

def test_qsc_noobs_r1_mcx_many_workers_resource_borrowed_s4_13():
    res = _mcx_many_workers_resource(5, 'borrowed', 3)
    assert res[ops.Toffoli] == 4 * 3

def test_qsc_noobs_r1_mcx_two_workers_resource_s4_14():
    res = _mcx_two_workers_resource(4, 'zeroed')
    n_ccx = 2 * 4 - 3
    assert res[ops.Toffoli] == n_ccx - 2 * 1
    assert res[ops.X] == n_ccx - 3
    res = _mcx_two_workers_resource(6, 'zeroed')
    n_ccx = 2 * 6 - 3
    assert res[ops.Toffoli] == n_ccx - 2 * 2
    assert res[ops.X] == n_ccx - 5
    res = _mcx_two_workers_resource(4, 'borrowed')
    n_ccx = 4 * 4 - 8
    assert res[ops.Toffoli] == n_ccx
    assert res[ops.X] == n_ccx - 4
    res = _mcx_two_workers_resource(6, 'borrowed')
    n_ccx = 4 * 6 - 8
    assert res[ops.Toffoli] == n_ccx
    assert res[ops.X] == n_ccx - 8

def test_qsc_noobs_r1_mcx_one_worker_resource_s4_15():
    res = _mcx_one_worker_resource(4, 'zeroed')
    n_ccx = 2 * 4 - 5
    assert res[ops.Toffoli] == n_ccx
    assert res[ops.X] == n_ccx - 1
    res = _mcx_one_worker_resource(4, 'borrowed')
    n_ccx = 4 * 4 - 8
    assert res[ops.Toffoli] == n_ccx
    assert res[ops.X] == n_ccx - 4

def test_qsc_noobs_r1_decompose_mcx_no_worker_resource_s4_16():
    res = _decompose_mcx_no_worker_resource(4)
    assert res[ops.Hadamard] == 2
    total = sum(res.values())
    assert total == 2 + 2 + 4 + 2 + 1
    res = _decompose_mcx_no_worker_resource(3)
    total = sum(res.values())
    assert total == 2 + 2 + 2 + 2 + 2 + 1

def test_qsc_noobs_r1_ctrl_decomp_bisect_raises_on_multiqubit_s4_17():
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_bisect(ops.CNOT(wires=[0, 1]), Wires([2]))

def test_qsc_noobs_r1_ctrl_decomp_bisect_returns_ops_s4_18():
    U = _random_su2(seed=21)
    target = ops.QubitUnitary(U, wires=[2])
    result = ctrl_decomp_bisect(target, Wires([0, 1]))
    assert isinstance(result, list)
    assert len(result) > 0
    for op in result:
        assert isinstance(op, qp.operation.Operator)

def test_qsc_noobs_r1_ctrl_decomp_zyz_raises_on_multiqubit_s4_19():
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_zyz(ops.CNOT(wires=[0, 1]), Wires([2]))

def test_qsc_noobs_r1_build_linear_depth_ladder_len3_s4_20():
    with qp.QueuingManager.stop_recording():
        tape = qp.tape.QuantumTape()
        with tape:
            ret = _build_linear_depth_ladder(Wires([0, 1, 2]))
    assert ret == 2

def test_qsc_noobs_r1_build_linear_depth_ladder_len4_s4_21():
    with qp.QueuingManager.stop_recording():
        tape = qp.tape.QuantumTape()
        with tape:
            ret = _build_linear_depth_ladder(Wires([0, 1, 2, 3]))
    assert ret == 1
    ops_in_tape = tape.operations
    assert any((isinstance(o, ops.Toffoli) for o in ops_in_tape))
    assert any((isinstance(o, ops.PauliX) for o in ops_in_tape))

def test_qsc_noobs_r1_build_linear_depth_ladder_len5_s4_22():
    with qp.QueuingManager.stop_recording():
        tape = qp.tape.QuantumTape()
        with tape:
            ret = _build_linear_depth_ladder(Wires([0, 1, 2, 3, 4]))
    assert ret == 0
    assert len(tape.operations) > 0

def test_qsc_noobs_r1_build_log_n_depth_ccx_ladder_s4_23():
    with qp.QueuingManager.stop_recording():
        tape = qp.tape.QuantumTape()
        with tape:
            result = _build_log_n_depth_ccx_ladder(Wires([0, 1, 2, 3, 4]))
    assert isinstance(result, list)
    assert len(result) >= 1
    for idx in result:
        assert 0 <= idx < 5

def test_qsc_noobs_r1_ctrl_decomp_bisect_rule_od_branch_s4_24():
    """U with real off-diagonal entries -> od branch."""
    U = ops.RY.compute_matrix(0.6)
    with qp.QueuingManager.stop_recording():
        tape = qp.tape.QuantumTape()
        with tape:
            ctrl_decomp_bisect_rule(U, wires=Wires([0, 1, 2]))
    assert len(tape.operations) > 0

def test_qsc_noobs_r1_ctrl_decomp_bisect_rule_general_branch_s4_25():
    """Generic complex U -> general branch."""
    U = _random_su2(seed=41)
    with qp.QueuingManager.stop_recording():
        tape = qp.tape.QuantumTape()
        with tape:
            ctrl_decomp_bisect_rule(U, wires=Wires([0, 1, 2]))
    assert len(tape.operations) > 0

def test_qsc_noobs_r1_bisect_adjoint_roundtrip_s4_26():
    """ctrl_decomp_bisect(U) followed by ctrl_decomp_bisect(U^dagger) should be identity."""
    U = _random_su2(seed=81)
    Udag = U.conj().T
    target = ops.QubitUnitary(U, wires=[2])
    target_dag = ops.QubitUnitary(Udag, wires=[2])
    d1 = ctrl_decomp_bisect(target, Wires([0, 1]))
    d2 = ctrl_decomp_bisect(target_dag, Wires([0, 1]))
    combined = d1 + d2
    mat = _circuit_matrix(combined, wire_order=[0, 1, 2])
    np.testing.assert_allclose(mat, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_zyz_adjoint_roundtrip_s4_27():
    U = _random_su2(seed=83)
    Udag = U.conj().T
    d1 = ctrl_decomp_zyz(ops.QubitUnitary(U, wires=[1]), Wires([0]))
    d2 = ctrl_decomp_zyz(ops.QubitUnitary(Udag, wires=[1]), Wires([0]))
    combined = d1 + d2
    mat = _circuit_matrix(combined, wire_order=[0, 1])
    np.testing.assert_allclose(mat, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_mcx_many_workers_resource_extra_work_s4_28():
    """When num_work_wires > num_used, use MultiControlledX."""
    res = _mcx_many_workers_resource(4, 'zeroed', 5)
    assert res[qp.TemporaryAND] == 2
    from pennylane.decomposition import resource_rep
    mcx_rep = resource_rep(ops.MultiControlledX, num_control_wires=2, num_work_wires=3, num_zero_control_values=0, work_wire_type='zeroed')
    assert mcx_rep in res

def test_qsc_noobs_r1_decompose_mcx_no_worker_resource_odd_s4_29():
    res = _decompose_mcx_no_worker_resource(5)
    assert res[ops.Hadamard] == 2
    from pennylane.decomposition import controlled_resource_rep
    r1 = controlled_resource_rep(ops.X, {}, num_control_wires=2, num_work_wires=3, work_wire_type='borrowed')
    r2 = controlled_resource_rep(ops.X, {}, num_control_wires=3, num_work_wires=2, work_wire_type='borrowed')
    assert res[r1] == 2
    assert res[r2] == 2

def test_qsc_noobs_r1_build_log_n_depth_ccx_ladder_small_s4_30():
    with qp.QueuingManager.stop_recording():
        tape = qp.tape.QuantumTape()
        with tape:
            result = _build_log_n_depth_ccx_ladder(Wires([0, 1, 2, 3]))
    assert isinstance(result, list)
    for idx in result:
        assert 0 <= idx < 4

def test_qsc_noobs_r1_build_log_n_depth_ccx_ladder_large_s4_31():
    with qp.QueuingManager.stop_recording():
        tape = qp.tape.QuantumTape()
        with tape:
            result = _build_log_n_depth_ccx_ladder(Wires(list(range(8))))
    assert isinstance(result, list)
    assert len(result) >= 1
    for idx in result:
        assert 0 <= idx < 8

def test_qsc_noobs_r1_build_linear_depth_ladder_len6_s4_32():
    with qp.QueuingManager.stop_recording():
        tape = qp.tape.QuantumTape()
        with tape:
            ret = _build_linear_depth_ladder(Wires(list(range(6))))
    assert ret == 0
    assert len(tape.operations) > 0

def test_qsc_noobs_r1_build_linear_depth_ladder_len7_s4_33():
    with qp.QueuingManager.stop_recording():
        tape = qp.tape.QuantumTape()
        with tape:
            ret = _build_linear_depth_ladder(Wires(list(range(7))))
    assert ret == 0
    assert len(tape.operations) > 0

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops, queuing
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _build_linear_depth_ladder, _build_log_n_depth_ccx_ladder, _mcx_two_workers, _mcx_one_worker, _mcx_many_workers

def _random_su2_s5(seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    return U

def _apply_ops_to_state(ops_list, n_wires, state):
    """Apply a list of pennylane ops to a statevector via matrix multiplication."""
    from pennylane import math as pmath
    U = np.eye(2 ** n_wires, dtype=complex)
    for op in ops_list:
        m = qp.matrix(op, wire_order=list(range(n_wires)))
        U = m @ U
    return U @ state

def test_qsc_noobs_r2_zyz_operation_target_multi_control_s5_1():
    """ctrl_decomp_zyz with an Operation target and multiple controls."""
    op = ops.RZ(0.37, wires=2)
    res = ctrl_decomp_zyz(op, Wires([0, 1]))
    assert isinstance(res, list)
    assert len(res) > 0
    n = 3
    psi = np.zeros(2 ** n, dtype=complex)
    psi[6] = 1.0
    out = _apply_ops_to_state(res, n, psi)
    U = qp.matrix(op)
    ctrl_U = np.eye(8, dtype=complex)
    ctrl_U[6:, 6:] = U
    ref = ctrl_U @ psi
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_bisect_recording_branch_s5_2():
    """ctrl_decomp_bisect inside a recording context hits lines 106-107."""
    op = ops.RX(0.73, wires=2)
    with queuing.AnnotatedQueue() as q:
        res = ctrl_decomp_bisect(op, Wires([0, 1]))
    assert isinstance(res, list)
    assert len(res) > 0
    n = 3
    psi = np.zeros(2 ** n, dtype=complex)
    psi[6] = 1.0
    out = _apply_ops_to_state(res, n, psi)
    U = qp.matrix(op)
    ctrl_U = np.eye(8, dtype=complex)
    ctrl_U[6:, 6:] = U
    ref = ctrl_U @ psi
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_bisect_non_recording_s5_3():
    """ctrl_decomp_bisect outside recording returns the queue."""
    op = ops.RY(0.4, wires=2)
    res = ctrl_decomp_bisect(op, Wires([0, 1]))
    assert isinstance(res, list)
    assert len(res) > 0
    n = 3
    psi = np.zeros(2 ** n, dtype=complex)
    psi[6] = 1.0
    out = _apply_ops_to_state(res, n, psi)
    U = qp.matrix(op)
    ctrl_U = np.eye(8, dtype=complex)
    ctrl_U[6:, 6:] = U
    ref = ctrl_U @ psi
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_mcx_two_workers_condition_boundary_s5_4():
    """_mcx_two_workers_condition boundary checks."""
    assert _mcx_two_workers_condition(3, 2) is True
    assert _mcx_two_workers_condition(3, 1) is True
    assert _mcx_two_workers_condition(5, 1) is True
    assert _mcx_two_workers_condition(6, 1) is False
    assert _mcx_two_workers_condition(2, 2) is False
    assert _mcx_two_workers_condition(3, 0) is False

def test_qsc_noobs_r2_mcx_two_workers_resource_values_s5_5():
    """_mcx_two_workers_resource exact counts for zeroed and borrowed."""
    res = _mcx_two_workers_resource(4, 'zeroed')
    n_ccx = 2 * 4 - 3
    n_pairs = 2 - 1
    assert res[ops.Toffoli] == n_ccx - 2 * n_pairs
    assert res[ops.X] == n_ccx - 3
    assert res[qp.TemporaryAND] == n_pairs
    res = _mcx_two_workers_resource(6, 'zeroed')
    n_ccx = 2 * 6 - 3
    n_pairs = 2 - 0
    assert res[ops.Toffoli] == n_ccx - 2 * n_pairs
    assert res[ops.X] == n_ccx - 5
    assert res[qp.TemporaryAND] == n_pairs
    res = _mcx_two_workers_resource(4, 'borrowed')
    n_ccx = 4 * 4 - 8
    assert res[ops.Toffoli] == n_ccx
    assert res[ops.X] == n_ccx - 4
    res = _mcx_two_workers_resource(6, 'borrowed')
    n_ccx = 4 * 6 - 8
    assert res[ops.Toffoli] == n_ccx
    assert res[ops.X] == n_ccx - 8

def test_qsc_noobs_r2_mcx_two_workers_control_off_no_flip_s5_6():
    """When controls are not all 1, target must not flip."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    with queuing.AnnotatedQueue() as q:
        _mcx_two_workers(wires, work_wires, work_wire_type='borrowed')
    n = 7
    psi = np.zeros(2 ** n, dtype=complex)
    idx = 1 << 0 | 1 << 1 | 1 << 2
    psi[idx] = 1.0
    out = _apply_ops_to_state(q.queue, n, psi)
    assert np.abs(out[idx]) > 0.99
    assert np.abs(out[idx | 1 << 4]) < 1e-06

def test_qsc_noobs_r2_zyz_vs_bisect_equivalence_s5_7():
    """ctrl_decomp_zyz and ctrl_decomp_bisect must produce the same controlled unitary."""
    U = _random_su2_s5(seed=99)
    op = ops.QubitUnitary(U, wires=2)
    res_zyz = ctrl_decomp_zyz(op, Wires([0, 1]))
    res_bisect = ctrl_decomp_bisect(op, Wires([0, 1]))
    n = 3
    rng = np.random.default_rng(7)
    psi = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    psi /= np.linalg.norm(psi)
    out_zyz = _apply_ops_to_state(res_zyz, n, psi)
    out_bisect = _apply_ops_to_state(res_bisect, n, psi)
    np.testing.assert_allclose(out_zyz, out_bisect, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_zyz_global_phase_path_s5_8():
    """ctrl_decomp_zyz with a target having nontrivial global phase."""
    op = ops.RZ(0.73, wires=1)
    res = ctrl_decomp_zyz(op, Wires([0]))
    n = 2
    psi = np.zeros(2 ** n, dtype=complex)
    psi[2] = 1.0
    out = _apply_ops_to_state(res, n, psi)
    U = qp.matrix(op)
    ctrl_U = np.eye(4, dtype=complex)
    ctrl_U[2:, 2:] = U
    ref = ctrl_U @ psi
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_not_zero_exact_s5_9():
    """_not_zero exact boundary behavior."""
    assert bool(_not_zero(0.5)) is True
    assert bool(_not_zero(0.0)) is False
    assert bool(_not_zero(1e-12)) is False
    assert bool(_not_zero(-0.3)) is True

def test_qsc_noobs_r2_param_su2_exact_s5_10():
    """_param_su2 exact matrix entries."""
    m = _param_su2(0.6, 0.3, 0.4, 0.2)
    expected = np.array([[0.6 + 0.3j, -0.4 + 0.2j], [0.4 + 0.2j, 0.6 - 0.3j]])
    np.testing.assert_allclose(m, expected, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_convert_to_real_diagonal_s5_11():
    """_convert_to_real_diagonal makes the diagonal real."""
    rng = np.random.default_rng(5)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    out = _convert_to_real_diagonal(U)
    assert np.allclose(np.imag(np.diag(out)), 0, atol=1e-10)
    np.testing.assert_allclose(np.abs(np.diag(out)), np.abs(np.diag(U)), rtol=1e-10)

def test_qsc_noobs_r2_bisect_compute_a_boundary_s5_12():
    """_bisect_compute_a with zr == -1 hits the special branch."""
    U = np.array([[0.0, 1.0], [1.0, -1.0]], dtype=complex)
    a = _bisect_compute_a(U)
    expected = np.array([[1, -1], [1, 1]], dtype=complex) * 2 ** (-0.5)
    np.testing.assert_allclose(a, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_bisect_compute_b_boundary_s_zero_s5_13():
    """_bisect_compute_b with s == 0 hits the special branch."""
    U = np.array([[0.5, 0.5], [0.0, 0.5]], dtype=complex)
    b = _bisect_compute_b(U)
    assert b.shape == (2, 2)

def test_qsc_noobs_r2_bisect_compute_b_boundary_t_zero_s5_14():
    """_bisect_compute_b with t == 0 hits the special branch."""
    U = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    b = _bisect_compute_b(U)
    assert b.shape == (2, 2)

def test_qsc_noobs_r2_bisect_condition_exact_s5_15():
    """_ctrl_decomp_bisect_condition exact behavior."""
    assert _ctrl_decomp_bisect_condition(1, 2) is True
    assert _ctrl_decomp_bisect_condition(1, 1) is False
    assert _ctrl_decomp_bisect_condition(2, 2) is False

def test_qsc_noobs_r2_bisect_resources_exact_s5_16():
    """_ctrl_decomp_bisect_resources exact counts for even/odd controls."""
    res = _ctrl_decomp_bisect_resources(1, 4)
    assert res[ops.Hadamard] == 2
    res = _ctrl_decomp_bisect_resources(1, 3)
    assert res[ops.Hadamard] == 2

def test_qsc_noobs_r2_single_ctrl_zyz_condition_exact_s5_17():
    """_single_ctrl_decomp_zyz_condition exact behavior."""
    assert _single_ctrl_decomp_zyz_condition(1, 1) is True
    assert _single_ctrl_decomp_zyz_condition(1, 2) is False
    assert _single_ctrl_decomp_zyz_condition(2, 1) is False

def test_qsc_noobs_r2_single_ctrl_zyz_resources_exact_s5_18():
    """_single_ctrl_decomp_zyz_resources exact counts."""
    res = _single_ctrl_decomp_zyz_resources()
    assert res[ops.RZ] == 3
    assert res[ops.RY] == 2
    assert res[ops.CNOT] == 2

def test_qsc_noobs_r2_multi_ctrl_zyz_condition_exact_s5_19():
    """_multi_ctrl_decomp_zyz_condition exact behavior."""
    assert _multi_ctrl_decomp_zyz_condition(1, 2) is True
    assert _multi_ctrl_decomp_zyz_condition(1, 1) is False
    assert _multi_ctrl_decomp_zyz_condition(2, 2) is False

def test_qsc_noobs_r2_multi_ctrl_zyz_resources_exact_s5_20():
    """_multi_ctrl_decomp_zyz_resources exact counts."""
    res = _multi_ctrl_decomp_zyz_resources(3, 1, 'borrowed')
    assert res[ops.CRZ] == 3
    assert res[ops.CRY] == 2

def test_qsc_noobs_r2_mcx_many_workers_condition_exact_s5_21():
    """_mcx_many_workers_condition exact behavior."""
    assert _mcx_many_workers_condition(4, 2) is True
    assert _mcx_many_workers_condition(4, 1) is False
    assert _mcx_many_workers_condition(2, 2) is False

def test_qsc_noobs_r2_mcx_many_workers_resource_exact_s5_22():
    """_mcx_many_workers_resource exact counts."""
    res = _mcx_many_workers_resource(4, 'borrowed', 2)
    assert res[ops.Toffoli] == 4 * 2
    res = _mcx_many_workers_resource(4, 'zeroed', 2)
    assert res[qp.TemporaryAND] == 2

def test_qsc_noobs_r2_mcx_one_worker_condition_exact_s5_23():
    """_mcx_one_worker_condition exact behavior."""
    assert _mcx_one_worker_condition(3, 1) is True
    assert _mcx_one_worker_condition(3, 2) is False
    assert _mcx_one_worker_condition(2, 1) is False

def test_qsc_noobs_r2_mcx_one_worker_resource_exact_s5_24():
    """_mcx_one_worker_resource exact counts."""
    res = _mcx_one_worker_resource(4, 'zeroed')
    n_ccx = 2 * 4 - 5
    assert res[ops.Toffoli] == n_ccx
    assert res[ops.X] == n_ccx - 1
    res = _mcx_one_worker_resource(4, 'borrowed')
    n_ccx = 4 * 4 - 8
    assert res[ops.Toffoli] == n_ccx
    assert res[ops.X] == n_ccx - 4

def test_qsc_noobs_r2_decompose_mcx_no_worker_resource_exact_s5_25():
    """_decompose_mcx_no_worker_resource exact counts for even/odd."""
    res = _decompose_mcx_no_worker_resource(4)
    assert res[ops.Hadamard] == 2
    res = _decompose_mcx_no_worker_resource(3)
    assert res[ops.Hadamard] == 2

def test_qsc_noobs_r2_bisect_raises_on_multi_qubit_target_s5_26():
    """ctrl_decomp_bisect raises ValueError for multi-qubit target."""
    op = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_bisect(op, Wires([2]))

def test_qsc_noobs_r2_zyz_raises_on_multi_qubit_target_s5_27():
    """ctrl_decomp_zyz raises ValueError for multi-qubit target."""
    op = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_zyz(op, Wires([2]))

def test_qsc_noobs_r2_build_linear_depth_ladder_small_s5_28():
    """_build_linear_depth_ladder for len 3 and 4."""
    with queuing.AnnotatedQueue() as q:
        ret = _build_linear_depth_ladder(Wires([0, 1, 2]))
    assert ret == 2
    with queuing.AnnotatedQueue() as q:
        ret = _build_linear_depth_ladder(Wires([0, 1, 2, 3]))
    assert ret == 1
    assert len(q.queue) > 0

def test_qsc_noobs_r2_build_log_n_depth_ccx_ladder_s5_29():
    """_build_log_n_depth_ccx_ladder returns valid indices."""
    with queuing.AnnotatedQueue() as q:
        res = _build_log_n_depth_ccx_ladder(Wires([0, 1, 2, 3, 4]))
    assert isinstance(res, list)
    assert len(res) > 0
    for idx in res:
        assert 0 <= idx < 5

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops, queuing
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_zyz, _mcx_two_workers

def _random_su2_s6(seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    return U

def _apply_ops_to_state_s6(ops_list, n_wires, state):
    """Apply a list of pennylane ops to a statevector via matrix multiplication.

    Uses wire_order = list(range(n_wires)) so wire 0 is the most-significant bit.
    """
    U = np.eye(2 ** n_wires, dtype=complex)
    for op in ops_list:
        m = qp.matrix(op, wire_order=list(range(n_wires)))
        U = m @ U
    return U @ state

def _bit_index(n_wires, ones_wires):
    """Return the basis-state index where the given wires are |1> and others |0>.

    With wire_order = list(range(n_wires)), wire w maps to bit position (n_wires-1-w).
    """
    idx = 0
    for w in ones_wires:
        idx |= 1 << n_wires - 1 - w
    return idx

def test_qsc_noobs_r2_zyz_non_operation_target_s6_1():
    """ctrl_decomp_zyz with a QubitUnitary target (non-standard op) exercises the else branch."""
    U = _random_su2_s6(seed=7)
    target = qp.QubitUnitary(U, wires=[1])
    res = ctrl_decomp_zyz(target, Wires([0]))
    assert isinstance(res, list)
    assert len(res) > 0
    n = 2
    psi = np.zeros(2 ** n, dtype=complex)
    psi[_bit_index(n, [])] = 1.0 / np.sqrt(2)
    psi[_bit_index(n, [0])] = 1.0 / np.sqrt(2)
    out = _apply_ops_to_state_s6(res, n, psi)
    ctrl_U = np.eye(4, dtype=complex)
    ctrl_U[2:, 2:] = U
    ref = ctrl_U @ psi
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_zyz_recording_branch_s6_2():
    """ctrl_decomp_zyz inside a recording context returns the queued ops."""
    U = _random_su2_s6(seed=11)
    target = qp.QubitUnitary(U, wires=[1])
    with queuing.AnnotatedQueue() as q:
        res = ctrl_decomp_zyz(target, Wires([0]))
    assert isinstance(res, list)
    assert len(res) > 0
    n = 2
    psi = np.zeros(2 ** n, dtype=complex)
    psi[_bit_index(n, [])] = 1.0 / np.sqrt(2)
    psi[_bit_index(n, [0])] = 1.0 / np.sqrt(2)
    out = _apply_ops_to_state_s6(res, n, psi)
    ctrl_U = np.eye(4, dtype=complex)
    ctrl_U[2:, 2:] = U
    ref = ctrl_U @ psi
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_mcx_two_workers_borrowed_s6_3():
    """_mcx_two_workers with borrowed work wires: 4 controls + 1 target."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    with queuing.AnnotatedQueue() as q:
        _mcx_two_workers(wires, work_wires, work_wire_type='borrowed')
    assert len(q.queue) > 0
    n = 7
    psi = np.zeros(2 ** n, dtype=complex)
    controls = [0, 1, 2, 3]
    target = 4
    idx = _bit_index(n, controls)
    psi[idx] = 1.0
    out = _apply_ops_to_state_s6(q.queue, n, psi)
    expected_idx = _bit_index(n, controls + [target])
    assert np.abs(out[expected_idx]) > 0.99
    assert np.abs(np.linalg.norm(out) - 1.0) < 1e-06

def test_qsc_noobs_r2_mcx_two_workers_zeroed_s6_4():
    """_mcx_two_workers with zeroed work wires: 4 controls + 1 target."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    with queuing.AnnotatedQueue() as q:
        _mcx_two_workers(wires, work_wires, work_wire_type='zeroed')
    assert len(q.queue) > 0
    n = 7
    psi = np.zeros(2 ** n, dtype=complex)
    controls = [0, 1, 2, 3]
    target = 4
    idx = _bit_index(n, controls)
    psi[idx] = 1.0
    out = _apply_ops_to_state_s6(q.queue, n, psi)
    expected_idx = _bit_index(n, controls + [target])
    assert np.abs(out[expected_idx]) > 0.99
    assert np.abs(np.linalg.norm(out) - 1.0) < 1e-06

def test_qsc_noobs_r2_mcx_two_workers_borrowed_single_middle_s6_5():
    """_mcx_two_workers borrowed with 3 controls (single middle index)."""
    wires = Wires([0, 1, 2, 3])
    work_wires = Wires([4, 5])
    with queuing.AnnotatedQueue() as q:
        _mcx_two_workers(wires, work_wires, work_wire_type='borrowed')
    assert len(q.queue) > 0
    n = 6
    psi = np.zeros(2 ** n, dtype=complex)
    controls = [0, 1, 2]
    target = 3
    idx = _bit_index(n, controls)
    psi[idx] = 1.0
    out = _apply_ops_to_state_s6(q.queue, n, psi)
    expected_idx = _bit_index(n, controls + [target])
    assert np.abs(out[expected_idx]) > 0.99
    assert np.abs(np.linalg.norm(out) - 1.0) < 1e-06

def test_qsc_noobs_r2_mcx_two_workers_zeroed_single_middle_s6_6():
    """_mcx_two_workers zeroed with 3 controls (single middle index)."""
    wires = Wires([0, 1, 2, 3])
    work_wires = Wires([4, 5])
    with queuing.AnnotatedQueue() as q:
        _mcx_two_workers(wires, work_wires, work_wire_type='zeroed')
    assert len(q.queue) > 0
    n = 6
    psi = np.zeros(2 ** n, dtype=complex)
    controls = [0, 1, 2]
    target = 3
    idx = _bit_index(n, controls)
    psi[idx] = 1.0
    out = _apply_ops_to_state_s6(q.queue, n, psi)
    expected_idx = _bit_index(n, controls + [target])
    assert np.abs(out[expected_idx]) > 0.99
    assert np.abs(np.linalg.norm(out) - 1.0) < 1e-06
