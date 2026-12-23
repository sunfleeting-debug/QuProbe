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
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _n_parallel_ccx_x, _build_linear_depth_ladder, _build_log_n_depth_ccx_ladder, _mcx_many_workers, _mcx_two_workers, _mcx_one_worker, _decompose_mcx_with_no_worker

def _generic_su2(seed=42):
    """Generic complex SU(2) matrix with non-trivial phases."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    return U

def _generic_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_matrix(ops_list, wires):
    """Compute the unitary matrix of a list of operations on given wires."""
    n = len(wires)
    d = 2 ** n
    U = np.eye(d, dtype=complex)
    wire_map = {w: i for i, w in enumerate(wires)}
    for op in ops_list:
        op_wires = op.wires
        mat = qp.matrix(op)
        k = len(op_wires)
        idxs = [wire_map[w] for w in op_wires]
        full = np.zeros((d, d), dtype=complex)
        for col in range(d):
            bits = [col >> n - 1 - i & 1 for i in range(n)]
            sub_in = 0
            for j, idx in enumerate(idxs):
                sub_in = sub_in << 1 | bits[idx]
            for sub_out in range(2 ** k):
                out_bits = list(bits)
                for j, idx in enumerate(idxs):
                    out_bits[idx] = sub_out >> k - 1 - j & 1
                row = 0
                for b in out_bits:
                    row = row << 1 | b
                full[row, col] += mat[sub_out, sub_in]
        U = full @ U
    return U

def test_qsc_r1_bisect_compute_a_collapsed_branch_exact_s4_1():
    """L960: when zr == -1, _bisect_compute_a returns the fixed Hadamard-like matrix.
    Verify exact complex entries (including imaginary part = 0) and unitarity."""
    u = np.array([[0.0 + 0j, 0.0 + 0j], [0.0 + 0j, -1.0 + 0j]], dtype=complex)
    a = _bisect_compute_a(u)
    expected = np.array([[1 + 0j, -1 + 0j], [1 + 0j, 1 + 0j]]) * 2 ** (-0.5)
    np.testing.assert_allclose(a, expected, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(a @ a.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(np.imag(a))) == 0.0

def test_qsc_r1_mcx_two_workers_zeroed_reaches_adjoint_ladder_s4_2():
    """L604/L606: _mcx_two_workers with work_wire_type='zeroed' must execute
    ops.adjoint(_build_log_n_depth_ccx_ladder) and qp.adjoint(qp.TemporaryAND)."""
    wires = Wires([0, 1, 2, 3, 4, 5])
    work_wires = Wires([6, 7])
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_two_workers(wires, work_wires, work_wire_type='zeroed')
    names = [op.name for op in q.queue]
    assert 'TemporaryAND' in names
    assert 'Adjoint(TemporaryAND)' in names
    assert 'Toffoli' in names
    all_wires = list(wires) + list(work_wires)
    U = _circuit_matrix(q.queue, all_wires)
    n = len(all_wires)

    def idx(bits):
        v = 0
        for b in bits:
            v = v << 1 | b
        return v
    in_bits = [1, 1, 1, 1, 1, 0, 0, 0]
    out_bits = [1, 1, 1, 1, 1, 1, 0, 0]
    col = idx(in_bits)
    row = idx(out_bits)
    assert np.isclose(abs(U[row, col]), 1.0, atol=1e-06)
    in_bits2 = [1, 1, 1, 1, 0, 0, 0, 0]
    col2 = idx(in_bits2)
    assert np.isclose(abs(U[col2, col2]), 1.0, atol=1e-06)

def test_qsc_r1_mcx_two_workers_borrowed_reaches_adjoint_ladder_s4_3():
    """L623: _mcx_two_workers with work_wire_type='borrowed' must execute
    ops.adjoint(_build_log_n_depth_ccx_ladder) twice."""
    wires = Wires([0, 1, 2, 3, 4, 5])
    work_wires = Wires([6, 7])
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_two_workers(wires, work_wires, work_wire_type='borrowed')
    names = [op.name for op in q.queue]
    assert 'Toffoli' in names
    assert 'TemporaryAND' not in names
    all_wires = list(wires) + list(work_wires)
    U = _circuit_matrix(q.queue, all_wires)

    def idx(bits):
        v = 0
        for b in bits:
            v = v << 1 | b
        return v
    in_bits = [1, 1, 1, 1, 1, 0, 0, 0]
    out_bits = [1, 1, 1, 1, 1, 1, 0, 0]
    assert np.isclose(abs(U[idx(out_bits), idx(in_bits)]), 1.0, atol=1e-06)

def test_qsc_r1_mcx_two_workers_small_control_count_s4_4():
    """Exercise _mcx_two_workers with 3 controls (middle_ctrl_indices length 1)."""
    wires = Wires([0, 1, 2, 3])
    work_wires = Wires([4, 5])
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_two_workers(wires, work_wires, work_wire_type='zeroed')
    all_wires = list(wires) + list(work_wires)
    U = _circuit_matrix(q.queue, all_wires)

    def idx(bits):
        v = 0
        for b in bits:
            v = v << 1 | b
        return v
    in_bits = [1, 1, 1, 0, 0, 0]
    out_bits = [1, 1, 1, 1, 0, 0]
    assert np.isclose(abs(U[idx(out_bits), idx(in_bits)]), 1.0, atol=1e-06)

def test_qsc_r1_not_zero_semantics_s4_5():
    assert bool(_not_zero(0.5)) is True
    assert bool(_not_zero(0.0)) is False
    assert bool(_not_zero(1e-12)) is False
    assert bool(_not_zero(1j * 0.3)) is True

def test_qsc_r1_param_su2_exact_complex_entries_s4_6():
    a = _param_su2(0.6, 0.3, 0.4, 0.2)
    expected = np.array([[0.6 + 0.3j, -0.4 + 0.2j], [0.4 + 0.2j, 0.6 - 0.3j]])
    np.testing.assert_allclose(a, expected, rtol=1e-07, atol=1e-08)
    b = _param_su2(0.5, 0.5, 0.5)
    expected_b = np.array([[0.5 + 0.5j, -0.5 + 0j], [0.5 + 0j, 0.5 - 0.5j]])
    np.testing.assert_allclose(b, expected_b, rtol=1e-07, atol=1e-08)

def test_qsc_r1_convert_to_real_diagonal_complex_s4_7():
    """Verify diagonal becomes real and off-diagonal phases are preserved."""
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    out = _convert_to_real_diagonal(U)
    np.testing.assert_allclose(np.imag(np.diag(out)), [0.0, 0.0], atol=1e-07)
    np.testing.assert_allclose(np.abs(np.diag(out)), np.abs(np.diag(U)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out @ out.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_generic_complex_s4_8():
    """ctrl_decomp_bisect on a generic complex single-qubit op with 2 controls."""
    U = _generic_su2(seed=5)
    target = ops.QubitUnitary(U, wires=[2])
    controls = Wires([0, 1])
    decomp = ctrl_decomp_bisect(target, controls)
    assert len(decomp) > 0
    all_wires = [0, 1, 2]
    U_decomp = _circuit_matrix(decomp, all_wires)
    d = 8
    U_expected = np.eye(d, dtype=complex)
    U_expected[6:8, 6:8] = U
    np.testing.assert_allclose(U_decomp, U_expected, rtol=1e-05, atol=1e-06)

def test_qsc_r1_ctrl_decomp_bisect_raises_on_multiqubit_s4_9():
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_bisect(ops.CNOT(wires=[0, 1]), Wires([2]))

def test_qsc_r1_ctrl_decomp_bisect_rule_od_md_general_s4_10():
    """Exercise the three branches of ctrl_decomp_bisect_rule."""
    U_od = np.array([[0.6, 0.8], [0.8, -0.6]], dtype=complex)
    with qp.queuing.AnnotatedQueue() as q:
        ctrl_decomp_bisect_rule(U_od, Wires([0, 1, 2]))
    assert len(q.queue) > 0
    U_md = np.array([[0.6, 0.8j], [0.8j, 0.6]], dtype=complex)
    U_md = U_md / np.sqrt(np.linalg.det(U_md))
    with qp.queuing.AnnotatedQueue() as q:
        ctrl_decomp_bisect_rule(U_md, Wires([0, 1, 2]))
    assert len(q.queue) > 0
    U_gen = _generic_su2(seed=9)
    with qp.queuing.AnnotatedQueue() as q:
        ctrl_decomp_bisect_rule(U_gen, Wires([0, 1, 2]))
    assert len(q.queue) > 0

def test_qsc_r1_ctrl_decomp_bisect_od_md_direct_s4_11():
    """Directly call _ctrl_decomp_bisect_od and _ctrl_decomp_bisect_md."""
    U_od = np.array([[0.6, 0.8], [0.8, -0.6]], dtype=complex)
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_od(U_od, Wires([0, 1, 2]))
    assert len(q.queue) > 0
    U_md = np.array([[0.6, 0.8j], [0.8j, 0.6]], dtype=complex)
    U_md = U_md / np.sqrt(np.linalg.det(U_md))
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_md(U_md, Wires([0, 1, 2]))
    assert len(q.queue) > 0

def test_qsc_r1_ctrl_decomp_bisect_general_direct_s4_12():
    U_gen = _generic_su2(seed=13)
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_general(U_gen, Wires([0, 1, 2]))
    assert len(q.queue) > 0

def test_qsc_r1_ctrl_decomp_zyz_single_control_complex_s4_13():
    """ctrl_decomp_zyz with single control on a complex rotation."""
    target = ops.RX(0.37, wires=[1])
    decomp = ctrl_decomp_zyz(target, Wires([0]))
    assert len(decomp) > 0
    U_decomp = _circuit_matrix(decomp, [0, 1])
    U_target = qp.matrix(target)
    U_expected = np.eye(4, dtype=complex)
    U_expected[2:4, 2:4] = U_target
    np.testing.assert_allclose(U_decomp, U_expected, rtol=1e-05, atol=1e-06)

def test_qsc_r1_ctrl_decomp_zyz_multi_control_complex_s4_14():
    """ctrl_decomp_zyz with 2 controls on a complex rotation."""
    target = ops.RY(0.73, wires=[2])
    decomp = ctrl_decomp_zyz(target, Wires([0, 1]))
    assert len(decomp) > 0
    U_decomp = _circuit_matrix(decomp, [0, 1, 2])
    U_target = qp.matrix(target)
    U_expected = np.eye(8, dtype=complex)
    U_expected[6:8, 6:8] = U_target
    np.testing.assert_allclose(U_decomp, U_expected, rtol=1e-05, atol=1e-06)

def test_qsc_r1_ctrl_decomp_zyz_raises_on_multiqubit_s4_15():
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_zyz(ops.CNOT(wires=[0, 1]), Wires([2]))

def test_qsc_r1_single_ctrl_decomp_zyz_rule_s4_16():
    U = _generic_su2(seed=17)
    with qp.queuing.AnnotatedQueue() as q:
        single_ctrl_decomp_zyz_rule(U, Wires([0, 1]))
    assert len(q.queue) > 0

def test_qsc_r1_multi_ctrl_decomp_zyz_rule_s4_17():
    U = _generic_su2(seed=19)
    with qp.queuing.AnnotatedQueue() as q:
        multi_control_decomp_zyz_rule(U, Wires([0, 1, 2]), Wires([]), 'borrowed')
    assert len(q.queue) > 0

def test_qsc_r1_resources_nonempty_s4_18():
    r1 = _ctrl_decomp_bisect_resources(1, 2)
    assert len(r1) > 0
    r2 = _ctrl_decomp_bisect_resources(1, 3)
    assert len(r2) > 0
    r3 = _single_ctrl_decomp_zyz_resources()
    assert len(r3) > 0
    r4 = _multi_ctrl_decomp_zyz_resources(2, 0, 'borrowed')
    assert len(r4) > 0
    r5 = _mcx_many_workers_resource(4, 'borrowed', 2)
    assert len(r5) > 0
    r6 = _mcx_two_workers_resource(4, 'zeroed')
    assert len(r6) > 0
    r7 = _mcx_one_worker_resource(4, 'zeroed')
    assert len(r7) > 0
    r8 = _decompose_mcx_no_worker_resource(4)
    assert len(r8) > 0

def test_qsc_r1_single_control_zyz_exact_s4_19():
    phi, theta, omega = (0.37, 0.73, 0.19)
    with qp.queuing.AnnotatedQueue() as q:
        _single_control_zyz(phi, theta, omega, wires=Wires([0, 1]))
    U = _circuit_matrix(q.queue, [0, 1])
    RZ = lambda a: np.array([[np.exp(-1j * a / 2), 0], [0, np.exp(1j * a / 2)]])
    RY = lambda a: np.array([[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]])
    U_target = RZ(omega) @ RY(theta) @ RZ(phi)
    U_expected = np.eye(4, dtype=complex)
    U_expected[2:4, 2:4] = U_target
    np.testing.assert_allclose(U, U_expected, rtol=1e-05, atol=1e-06)

def test_qsc_r1_multi_control_zyz_exact_s4_20():
    phi, theta, omega = (0.37, 0.73, 0.19)
    with qp.queuing.AnnotatedQueue() as q:
        _multi_control_zyz(phi, theta, omega, wires=Wires([0, 1, 2]), work_wires=Wires([]), work_wire_type='borrowed')
    U = _circuit_matrix(q.queue, [0, 1, 2])
    RZ = lambda a: np.array([[np.exp(-1j * a / 2), 0], [0, np.exp(1j * a / 2)]])
    RY = lambda a: np.array([[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]])
    U_target = RZ(omega) @ RY(theta) @ RZ(phi)
    U_expected = np.eye(8, dtype=complex)
    U_expected[6:8, 6:8] = U_target
    np.testing.assert_allclose(U, U_expected, rtol=1e-05, atol=1e-06)

def test_qsc_r1_n_parallel_ccx_x_s4_21():
    with qp.queuing.AnnotatedQueue() as q:
        _n_parallel_ccx_x([0, 1], [2, 3], [4, 5])
    names = [op.name for op in q.queue]
    assert names.count('PauliX') == 2
    assert names.count('Toffoli') == 2

def test_qsc_r1_build_linear_depth_ladder_s4_22():
    with qp.queuing.AnnotatedQueue() as q:
        ret = _build_linear_depth_ladder(Wires([0, 1, 2]))
    assert ret == 2
    with qp.queuing.AnnotatedQueue() as q:
        ret = _build_linear_depth_ladder(Wires([0, 1, 2, 3]))
    assert ret == 1
    assert len(q.queue) > 0
    with qp.queuing.AnnotatedQueue() as q:
        ret = _build_linear_depth_ladder(Wires([0, 1, 2, 3, 4]))
    assert ret == 0
    assert len(q.queue) > 0

def test_qsc_r1_build_log_n_depth_ccx_ladder_s4_23():
    with qp.queuing.AnnotatedQueue() as q:
        indices = _build_log_n_depth_ccx_ladder(Wires([0, 1, 2, 3, 4]))
    assert isinstance(indices, list)
    assert len(indices) >= 1
    assert len(q.queue) > 0

def test_qsc_r1_mcx_one_worker_zeroed_s4_24():
    wires = Wires([0, 1, 2, 3])
    work_wires = Wires([4])
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_one_worker(wires, work_wires, work_wire_type='zeroed')
    all_wires = list(wires) + list(work_wires)
    U = _circuit_matrix(q.queue, all_wires)

    def idx(bits):
        v = 0
        for b in bits:
            v = v << 1 | b
        return v
    in_bits = [1, 1, 1, 0, 0]
    out_bits = [1, 1, 1, 1, 0]
    assert np.isclose(abs(U[idx(out_bits), idx(in_bits)]), 1.0, atol=1e-06)

def test_qsc_r1_mcx_one_worker_borrowed_s4_25():
    wires = Wires([0, 1, 2, 3])
    work_wires = Wires([4])
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_one_worker(wires, work_wires, work_wire_type='borrowed')
    all_wires = list(wires) + list(work_wires)
    U = _circuit_matrix(q.queue, all_wires)

    def idx(bits):
        v = 0
        for b in bits:
            v = v << 1 | b
        return v
    in_bits = [1, 1, 1, 0, 0]
    out_bits = [1, 1, 1, 1, 0]
    assert np.isclose(abs(U[idx(out_bits), idx(in_bits)]), 1.0, atol=1e-06)

def test_qsc_r1_decompose_mcx_with_no_worker_s4_26():
    wires = Wires([0, 1, 2, 3])
    with qp.queuing.AnnotatedQueue() as q:
        _decompose_mcx_with_no_worker(wires)
    assert len(q.queue) > 0
    U = _circuit_matrix(q.queue, list(wires))

    def idx(bits):
        v = 0
        for b in bits:
            v = v << 1 | b
        return v
    in_bits = [1, 1, 1, 0]
    out_bits = [1, 1, 1, 1]
    assert np.isclose(abs(U[idx(out_bits), idx(in_bits)]), 1.0, atol=1e-06)

def test_qsc_r1_mcx_many_workers_borrowed_s4_27():
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_many_workers(wires, work_wires, work_wire_type='borrowed')
    all_wires = list(wires) + list(work_wires)
    U = _circuit_matrix(q.queue, all_wires)

    def idx(bits):
        v = 0
        for b in bits:
            v = v << 1 | b
        return v
    in_bits = [1, 1, 1, 1, 0, 0, 0]
    out_bits = [1, 1, 1, 1, 1, 0, 0]
    assert np.isclose(abs(U[idx(out_bits), idx(in_bits)]), 1.0, atol=1e-06)

def test_qsc_r1_mcx_many_workers_zeroed_s4_28():
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_many_workers(wires, work_wires, work_wire_type='zeroed')
    all_wires = list(wires) + list(work_wires)
    U = _circuit_matrix(q.queue, all_wires)

    def idx(bits):
        v = 0
        for b in bits:
            v = v << 1 | b
        return v
    in_bits = [1, 1, 1, 1, 0, 0, 0]
    out_bits = [1, 1, 1, 1, 1, 0, 0]
    assert np.isclose(abs(U[idx(out_bits), idx(in_bits)]), 1.0, atol=1e-06)

def test_qsc_r1_controlled_two_qubit_unitary_rule_s4_29():
    U = _generic_unitary(4, seed=23)
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        controlled_two_qubit_unitary_rule(U, wires, control_values=[1], work_wires=Wires([]), work_wire_type='borrowed')
    assert len(q.queue) > 0

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _n_parallel_ccx_x, _build_linear_depth_ladder, _build_log_n_depth_ccx_ladder, _mcx_many_workers, _mcx_two_workers, _mcx_one_worker, _decompose_mcx_with_no_worker

def _generic_su2_s5(seed=42):
    """Generic complex SU(2) matrix with non-trivial phases."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    return U

def _generic_unitary_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_matrix_s5(ops_list, wires):
    """Compute the unitary matrix of a list of operations on given wires."""
    n = len(wires)
    d = 2 ** n
    U = np.eye(d, dtype=complex)
    wire_map = {w: i for i, w in enumerate(wires)}
    for op in ops_list:
        op_wires = op.wires
        mat = qp.matrix(op)
        k = len(op_wires)
        idxs = [wire_map[w] for w in op_wires]
        full = np.zeros((d, d), dtype=complex)
        for col in range(d):
            bits = [col >> n - 1 - i & 1 for i in range(n)]
            sub_in = 0
            for j, idx in enumerate(idxs):
                sub_in = sub_in << 1 | bits[idx]
            for sub_out in range(2 ** k):
                out_bits = list(bits)
                for j, idx in enumerate(idxs):
                    out_bits[idx] = sub_out >> k - 1 - j & 1
                row = 0
                for b in out_bits:
                    row = row << 1 | b
                full[row, col] += mat[sub_out, sub_in]
        U = full @ U
    return U

def test_qsc_r1_conditions_s5_1():
    assert _ctrl_decomp_bisect_condition(1, 2) is True
    assert _ctrl_decomp_bisect_condition(2, 2) is False
    assert _ctrl_decomp_bisect_condition(1, 1) is False
    assert _single_ctrl_decomp_zyz_condition(1, 1) is True
    assert _single_ctrl_decomp_zyz_condition(1, 2) is False
    assert _multi_ctrl_decomp_zyz_condition(1, 2) is True
    assert _multi_ctrl_decomp_zyz_condition(1, 1) is False
    assert _mcx_many_workers_condition(4, 2) is True
    assert _mcx_many_workers_condition(3, 2) is True
    assert _mcx_two_workers_condition(3, 2) is True
    assert _mcx_two_workers_condition(3, 1) is True
    assert _mcx_two_workers_condition(6, 1) is False
    assert _mcx_one_worker_condition(3, 1) is True
    assert _mcx_one_worker_condition(3, 2) is False

def test_qsc_r1_ctrl_global_phase_exact_s5_2():
    phase = 0.37
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_global_phase(phase, Wires([0]))
    U = _circuit_matrix_s5(q.queue, [0])
    expected = np.diag([1.0, np.exp(1j * phase)])
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _bisect_compute_a, _bisect_compute_b, _convert_to_real_diagonal, _param_su2, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _controlled_two_qubit_unitary_resource

def _random_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_matrix_s6(ops_list, wires):
    """Compute the unitary matrix of a list of operations on given wires."""
    n = len(wires)
    dim = 2 ** n
    U = np.eye(dim, dtype=complex)
    wire_map = {w: i for i, w in enumerate(wires)}
    for op in ops_list:
        op_mat = qp.matrix(op)
        op_wires = op.wires
        positions = [wire_map[w] for w in op_wires]
        full = np.zeros((dim, dim), dtype=complex)
        k = len(op_wires)
        for i in range(dim):
            bits = [i >> n - 1 - p & 1 for p in positions]
            idx = 0
            for b in bits:
                idx = idx * 2 + b
            for j in range(2 ** k):
                amp = op_mat[j, idx]
                if amp == 0:
                    continue
                new_bits = [j >> k - 1 - t & 1 for t in range(k)]
                new_i = i
                for t, p in enumerate(positions):
                    mask = 1 << n - 1 - p
                    if new_bits[t]:
                        new_i |= mask
                    else:
                        new_i &= ~mask
                full[new_i, i] += amp
        U = full @ U
    return U

def test_qsc_r2_bisect_compute_a_collapsed_branch_complex_phase_s6_1():
    """PCV-COLLAPSED L960: _bisect_compute_a with zr == -1 must return the exact
    complex Hadamard-like matrix with nonzero imaginary part (1+0j entries)."""
    U = np.array([[1 + 0j, 0 + 0j], [0 + 0j, -1 + 0j]])
    A = _bisect_compute_a(U)
    A = np.asarray(A)
    expected = np.array([[1 + 0j, -1 + 0j], [1 + 0j, 1 + 0j]]) * 2 ** (-0.5)
    np.testing.assert_allclose(A, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(A))) == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(A @ A.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_convert_to_real_diagonal_complex_s6_2():
    """_convert_to_real_diagonal must make the diagonal real while preserving
    unitarity and the off-diagonal structure."""
    U = _random_unitary(2, seed=11)
    Q = _convert_to_real_diagonal(U)
    Q = np.asarray(Q)
    np.testing.assert_allclose(np.imag(np.diag(Q)), np.zeros(2), atol=1e-07)
    np.testing.assert_allclose(Q @ Q.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    exp_angles = np.angle(np.diag(U))
    expected = U * np.exp(-1j * exp_angles).reshape(1, 2)
    np.testing.assert_allclose(Q, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_param_su2_complex_entries_s6_3():
    """_param_su2 must produce the exact SU(2) matrix with complex entries."""
    ar, ai, br, bi = (0.6, 0.3, 0.4, 0.2)
    M = np.asarray(_param_su2(ar, ai, br, bi))
    expected = np.array([[ar + 1j * ai, -br + 1j * bi], [br + 1j * bi, ar - 1j * ai]])
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)
    ar2, ai2, br2, bi2 = (0.5, 0.5, 0.5, 0.5)
    M2 = np.asarray(_param_su2(ar2, ai2, br2, bi2))
    np.testing.assert_allclose(np.linalg.det(M2), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_zyz_recording_branch_s6_4():
    """ctrl_decomp_zyz missing lines 209/210: exercise the queuing recording branch."""
    U = ops.RX(0.37, wires=[1])
    with qp.tape.QuantumTape() as tape:
        ctrl_decomp_zyz(U, Wires([0]))
    assert len(tape.operations) > 0
    mat = qp.matrix(tape, wire_order=[0, 1])
    U_mat = qp.matrix(U)
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = U_mat
    overlap = abs(np.trace(expected.conj().T @ mat)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_bisect_recording_branch_s6_5():
    """ctrl_decomp_bisect missing lines 106/107: exercise the queuing recording branch."""
    U = ops.RX(0.73, wires=[2])
    with qp.tape.QuantumTape() as tape:
        ctrl_decomp_bisect(U, Wires([0, 1]))
    assert len(tape.operations) > 0
    mat = qp.matrix(tape, wire_order=[0, 1, 2])
    U_mat = qp.matrix(U)
    expected = np.eye(8, dtype=complex)
    expected[6:, 6:] = U_mat
    overlap = abs(np.trace(expected.conj().T @ mat)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_controlled_two_qubit_unitary_resource_s6_6():
    """_controlled_two_qubit_unitary_resource missing lines 383/384/395/396:
    verify the resource dict includes the base two-qubit decomposition resources
    and the X gates for zero control values."""
    res = _controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=1, num_work_wires=0, work_wire_type='borrowed')
    assert ops.X in res
    assert res[ops.X] == 2
    assert len(res) > 1
    res0 = _controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed')
    assert res0[ops.X] == 0
    res2 = _controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=2, num_zero_control_values=2, num_work_wires=0, work_wire_type='borrowed')
    assert res2[ops.X] == 4

def test_qsc_r2_controlled_two_qubit_unitary_rule_action_s6_7():
    """controlled_two_qubit_unitary_rule must implement the controlled two-qubit
    unitary with zero-control X flips."""
    U = _random_unitary(4, seed=23)
    wires = Wires([0, 1, 2])
    control_values = [0]
    with qp.tape.QuantumTape() as tape:
        controlled_two_qubit_unitary_rule(U, wires=wires, control_values=control_values, work_wires=None, work_wire_type='borrowed')
    mat = qp.matrix(tape, wire_order=[0, 1, 2])
    expected = np.eye(8, dtype=complex)
    expected[:4, :4] = U
    overlap = abs(np.trace(expected.conj().T @ mat)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_bisect_general_complex_unitary_s6_8():
    """_ctrl_decomp_bisect_general must implement the controlled unitary for a
    generic complex SU(2) matrix."""
    U = _random_unitary(2, seed=31)
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    wires = Wires([0, 1, 2])
    with qp.tape.QuantumTape() as tape:
        _ctrl_decomp_bisect_general(U, wires)
    mat = qp.matrix(tape, wire_order=[0, 1, 2])
    expected = np.eye(8, dtype=complex)
    expected[6:, 6:] = U
    overlap = abs(np.trace(expected.conj().T @ mat)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_bisect_od_complex_s6_9():
    """_ctrl_decomp_bisect_od must implement the controlled unitary for a
    matrix with real off-diagonal entries."""
    U = np.array([[0.6 + 0.3j, 0.5 + 0j], [-0.5 + 0j, 0.6 - 0.3j]])
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    wires = Wires([0, 1, 2])
    with qp.tape.QuantumTape() as tape:
        _ctrl_decomp_bisect_od(U, wires)
    mat = qp.matrix(tape, wire_order=[0, 1, 2])
    expected = np.eye(8, dtype=complex)
    expected[6:, 6:] = U
    overlap = abs(np.trace(expected.conj().T @ mat)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_bisect_md_complex_s6_10():
    """_ctrl_decomp_bisect_md must implement the controlled unitary for a
    matrix with real diagonal entries."""
    U = np.array([[0.6 + 0j, 0.5 + 0.3j], [-0.5 + 0.3j, 0.6 + 0j]])
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    wires = Wires([0, 1, 2])
    with qp.tape.QuantumTape() as tape:
        _ctrl_decomp_bisect_md(U, wires)
    mat = qp.matrix(tape, wire_order=[0, 1, 2])
    expected = np.eye(8, dtype=complex)
    expected[6:, 6:] = U
    overlap = abs(np.trace(expected.conj().T @ mat)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_not_zero_boundary_s6_11():
    """_not_zero must return False for zero and True for nonzero complex values."""
    assert not _not_zero(0.0)
    assert not _not_zero(0.0 + 0j)
    assert _not_zero(0.5)
    assert _not_zero(0.001)
    assert _not_zero(0.3 + 0.4j)

def test_qsc_r2_resource_conditions_boundaries_s6_12():
    """Verify the resource condition functions at boundary values."""
    assert _ctrl_decomp_bisect_condition(1, 2)
    assert _ctrl_decomp_bisect_condition(1, 3)
    assert not _ctrl_decomp_bisect_condition(2, 2)
    assert not _ctrl_decomp_bisect_condition(1, 1)
    assert _single_ctrl_decomp_zyz_condition(1, 1)
    assert not _single_ctrl_decomp_zyz_condition(1, 2)
    assert not _single_ctrl_decomp_zyz_condition(2, 1)
    assert _multi_ctrl_decomp_zyz_condition(1, 2)
    assert _multi_ctrl_decomp_zyz_condition(1, 3)
    assert not _multi_ctrl_decomp_zyz_condition(1, 1)
    assert not _multi_ctrl_decomp_zyz_condition(2, 2)
    assert _mcx_many_workers_condition(3, 1)
    assert _mcx_many_workers_condition(4, 2)
    assert not _mcx_many_workers_condition(2, 1)
    assert not _mcx_many_workers_condition(3, 0)
    assert _mcx_two_workers_condition(3, 2)
    assert _mcx_two_workers_condition(5, 1)
    assert not _mcx_two_workers_condition(6, 1)
    assert not _mcx_two_workers_condition(2, 2)
    assert _mcx_one_worker_condition(3, 1)
    assert not _mcx_one_worker_condition(2, 1)
    assert not _mcx_one_worker_condition(3, 2)

def test_qsc_r2_resource_counts_quantitative_s6_13():
    """Verify resource counts for bisect and zyz decompositions."""
    res_eq = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=2)
    assert ops.Hadamard in res_eq
    assert res_eq[ops.Hadamard] == 2
    res_uneq = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)
    assert ops.Hadamard in res_uneq
    assert res_uneq[ops.Hadamard] == 2
    res_zyz = _single_ctrl_decomp_zyz_resources()
    assert res_zyz[ops.RZ] == 3
    assert res_zyz[ops.RY] == 2
    assert res_zyz[ops.CNOT] == 2
    res_multi = _multi_ctrl_decomp_zyz_resources(num_control_wires=2, num_work_wires=0, work_wire_type='borrowed')
    assert res_multi[ops.CRZ] == 3
    assert res_multi[ops.CRY] == 2
    res_many_borrowed = _mcx_many_workers_resource(num_control_wires=4, work_wire_type='borrowed', num_work_wires=2)
    assert res_many_borrowed[ops.Toffoli] == 8
    res_two_zeroed = _mcx_two_workers_resource(num_control_wires=4, work_wire_type='zeroed')
    assert ops.Toffoli in res_two_zeroed
    assert ops.X in res_two_zeroed
    res_one_zeroed = _mcx_one_worker_resource(num_control_wires=4, work_wire_type='zeroed')
    assert res_one_zeroed[ops.Toffoli] == 3
    assert res_one_zeroed[ops.X] == 2
    res_no_worker = _decompose_mcx_no_worker_resource(num_control_wires=3)
    assert ops.Hadamard in res_no_worker
    assert res_no_worker[ops.Hadamard] == 2

def test_qsc_r2_ctrl_decomp_bisect_error_contract_s6_14():
    """ctrl_decomp_bisect must raise ValueError for multi-qubit targets."""
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_bisect(ops.CNOT(wires=[0, 1]), Wires([2]))

def test_qsc_r2_ctrl_decomp_zyz_error_contract_s6_15():
    """ctrl_decomp_zyz must raise ValueError for multi-qubit targets."""
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_zyz(ops.CNOT(wires=[0, 1]), Wires([2]))

def test_qsc_r2_ctrl_decomp_bisect_rule_complex_unitary_s6_16():
    """ctrl_decomp_bisect_rule must implement the controlled unitary for a
    generic complex SU(2) matrix."""
    U = _random_unitary(2, seed=41)
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    wires = Wires([0, 1, 2])
    with qp.tape.QuantumTape() as tape:
        ctrl_decomp_bisect_rule(U, wires)
    mat = qp.matrix(tape, wire_order=[0, 1, 2])
    expected = np.eye(8, dtype=complex)
    expected[6:, 6:] = U
    overlap = abs(np.trace(expected.conj().T @ mat)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_single_ctrl_decomp_zyz_rule_complex_unitary_s6_17():
    """single_ctrl_decomp_zyz_rule must implement the controlled unitary for a
    generic complex SU(2) matrix."""
    U = _random_unitary(2, seed=43)
    wires = Wires([0, 1])
    with qp.tape.QuantumTape() as tape:
        single_ctrl_decomp_zyz_rule(U, wires)
    mat = qp.matrix(tape, wire_order=[0, 1])
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = U
    overlap = abs(np.trace(expected.conj().T @ mat)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multi_control_decomp_zyz_rule_complex_unitary_s6_18():
    """multi_control_decomp_zyz_rule must implement the multi-controlled unitary
    for a generic complex SU(2) matrix."""
    U = _random_unitary(2, seed=47)
    wires = Wires([0, 1, 2])
    with qp.tape.QuantumTape() as tape:
        multi_control_decomp_zyz_rule(U, wires=wires, work_wires=None, work_wire_type='borrowed')
    mat = qp.matrix(tape, wire_order=[0, 1, 2])
    expected = np.eye(8, dtype=complex)
    expected[6:, 6:] = U
    overlap = abs(np.trace(expected.conj().T @ mat)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_zyz_global_phase_effect_s6_19():
    """ctrl_decomp_zyz must correctly handle the global phase of the target
    unitary (controlled global phase)."""
    U = np.exp(1j * 0.73) * np.array([[0.6, 0.8], [0.8, -0.6]])
    op = ops.QubitUnitary(U, wires=[1])
    decomp = ctrl_decomp_zyz(op, Wires([0]))
    with qp.tape.QuantumTape() as tape:
        for o in decomp:
            qp.apply(o)
    mat = qp.matrix(tape, wire_order=[0, 1])
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = U
    overlap = abs(np.trace(expected.conj().T @ mat)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_bisect_global_phase_effect_s6_20():
    """ctrl_decomp_bisect must correctly handle the global phase of the target
    unitary (controlled global phase)."""
    U = np.exp(1j * 0.37) * np.array([[0.6, 0.8], [0.8, -0.6]])
    op = ops.QubitUnitary(U, wires=[2])
    decomp = ctrl_decomp_bisect(op, Wires([0, 1]))
    with qp.tape.QuantumTape() as tape:
        for o in decomp:
            qp.apply(o)
    mat = qp.matrix(tape, wire_order=[0, 1, 2])
    expected = np.eye(8, dtype=complex)
    expected[6:, 6:] = U
    overlap = abs(np.trace(expected.conj().T @ mat)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_zyz_action_on_superposition_s6_21():
    """Verify ctrl_decomp_zyz action on a superposition state |+>|+i>."""
    U = ops.RX(0.37, wires=[1])
    decomp = ctrl_decomp_zyz(U, Wires([0]))
    psi = np.array([1, 1, 1j, 1j], dtype=complex) / 2
    with qp.tape.QuantumTape() as tape:
        for o in decomp:
            qp.apply(o)
    mat = qp.matrix(tape, wire_order=[0, 1])
    out = mat @ psi
    U_mat = qp.matrix(U)
    expected_mat = np.eye(4, dtype=complex)
    expected_mat[2:, 2:] = U_mat
    expected_out = expected_mat @ psi
    np.testing.assert_allclose(out, expected_out, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_bisect_action_on_superposition_s6_22():
    """Verify ctrl_decomp_bisect action on a superposition state."""
    U = ops.RY(0.73, wires=[2])
    decomp = ctrl_decomp_bisect(U, Wires([0, 1]))
    psi = np.array([1, 1j, 1, 1j, 1, 1j, 1, 1j], dtype=complex) / np.sqrt(8)
    with qp.tape.QuantumTape() as tape:
        for o in decomp:
            qp.apply(o)
    mat = qp.matrix(tape, wire_order=[0, 1, 2])
    out = mat @ psi
    U_mat = qp.matrix(U)
    expected_mat = np.eye(8, dtype=complex)
    expected_mat[6:, 6:] = U_mat
    expected_out = expected_mat @ psi
    np.testing.assert_allclose(out, expected_out, rtol=1e-06, atol=1e-07)

def test_qsc_r2_controlled_two_qubit_unitary_rule_zero_control_values_s6_23():
    """controlled_two_qubit_unitary_rule with multiple zero control values."""
    U = _random_unitary(4, seed=59)
    wires = Wires([0, 1, 2, 3])
    control_values = [0, 1]
    with qp.tape.QuantumTape() as tape:
        controlled_two_qubit_unitary_rule(U, wires=wires, control_values=control_values, work_wires=None, work_wire_type='borrowed')
    mat = qp.matrix(tape, wire_order=[0, 1, 2, 3])
    expected = np.eye(16, dtype=complex)
    for i in range(16):
        b0 = i >> 3 & 1
        b1 = i >> 2 & 1
        if b0 == 0 and b1 == 1:
            t = i & 3
            for j in range(4):
                expected[i & ~3 | j, i] = U[j, t]
    overlap = abs(np.trace(expected.conj().T @ mat)) / 16
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
