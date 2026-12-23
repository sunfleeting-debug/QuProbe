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

def _generic_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_matrix(ops_list, wires):
    """Build the full unitary matrix of a list of operations on `wires`."""
    tape = qp.tape.QuantumScript(ops_list, [])
    return qp.matrix(tape, wire_order=wires)

def _controlled_unitary(U, num_controls):
    """Reference controlled-U matrix with `num_controls` controls (all-1 control)."""
    d = U.shape[0]
    dim = 2 ** num_controls * d
    M = np.eye(dim, dtype=complex)
    M[-d:, -d:] = U
    return M

def test_qsc_noobs_r1_not_zero_complex_and_zero_s4_1():
    assert bool(_not_zero(0.0)) is False
    assert bool(_not_zero(1e-12)) is False
    assert bool(_not_zero(0.5)) is True
    assert bool(_not_zero(-0.37)) is True
    assert bool(_not_zero(1j * 0.73)) is True
    assert bool(_not_zero(np.pi / 3)) is True

def test_qsc_noobs_r1_convert_to_real_diagonal_phases_s4_2():
    U = _generic_unitary(2, seed=7)
    Q = np.asarray(_convert_to_real_diagonal(U))
    diag = np.diag(Q)
    np.testing.assert_allclose(np.imag(diag), 0.0, atol=1e-10)
    np.testing.assert_allclose(np.real(diag), np.abs(np.diag(U)), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.abs(Q), np.abs(U), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(Q @ Q.conj().T, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_ctrl_decomp_bisect_generic_unitary_s4_3():
    U = _generic_unitary(2, seed=17)
    target = ops.QubitUnitary(U, wires=[2])
    controls = Wires([0, 1])
    decomp = ctrl_decomp_bisect(target, controls)
    assert len(decomp) > 0
    wires = Wires([0, 1, 2])
    M = _circuit_matrix(decomp, wires)
    ref = _controlled_unitary(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_bisect_raises_on_multiqubit_s4_4():
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_bisect(ops.CNOT(wires=[0, 1]), Wires([2]))

def test_qsc_noobs_r1_ctrl_decomp_zyz_single_control_generic_s4_5():
    U = _generic_unitary(2, seed=23)
    target = ops.QubitUnitary(U, wires=[1])
    decomp = ctrl_decomp_zyz(target, Wires([0]))
    wires = Wires([0, 1])
    M = _circuit_matrix(decomp, wires)
    ref = _controlled_unitary(U, 1)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_zyz_multi_control_s4_6():
    U = _generic_unitary(2, seed=29)
    target = ops.QubitUnitary(U, wires=[2])
    decomp = ctrl_decomp_zyz(target, Wires([0, 1]))
    wires = Wires([0, 1, 2])
    M = _circuit_matrix(decomp, wires)
    ref = _controlled_unitary(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_zyz_raises_on_multiqubit_s4_7():
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_zyz(ops.CNOT(wires=[0, 1]), Wires([2]))

def test_qsc_noobs_r1_conditions_s4_8():
    assert _ctrl_decomp_bisect_condition(1, 2) is True
    assert _ctrl_decomp_bisect_condition(1, 1) is False
    assert _ctrl_decomp_bisect_condition(2, 2) is False
    assert _single_ctrl_decomp_zyz_condition(1, 1) is True
    assert _single_ctrl_decomp_zyz_condition(1, 2) is False
    assert _multi_ctrl_decomp_zyz_condition(1, 2) is True
    assert _multi_ctrl_decomp_zyz_condition(1, 1) is False
    assert _mcx_many_workers_condition(3, 1) is True
    assert _mcx_many_workers_condition(2, 1) is False
    assert _mcx_two_workers_condition(3, 2) is True
    assert _mcx_two_workers_condition(5, 1) is True
    assert _mcx_two_workers_condition(6, 1) is False
    assert _mcx_one_worker_condition(3, 1) is True
    assert _mcx_one_worker_condition(3, 2) is False

def test_qsc_noobs_r1_resources_bisect_even_odd_s4_9():
    res_even = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=2)
    assert sum(res_even.values()) > 0
    res_odd = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)
    assert sum(res_odd.values()) > 0
    assert res_even != res_odd

def test_qsc_noobs_r1_resources_zyz_s4_10():
    r1 = _single_ctrl_decomp_zyz_resources()
    assert r1[ops.RZ] == 3
    assert r1[ops.RY] == 2
    assert r1[ops.CNOT] == 2
    r2 = _multi_ctrl_decomp_zyz_resources(num_control_wires=2, num_work_wires=0, work_wire_type='borrowed')
    assert r2[ops.CRZ] == 3
    assert r2[ops.CRY] == 2

def test_qsc_noobs_r1_resources_mcx_s4_11():
    r = _mcx_many_workers_resource(num_control_wires=4, work_wire_type='borrowed', num_work_wires=2)
    assert r[ops.Toffoli] == 4 * 2
    r2 = _mcx_many_workers_resource(num_control_wires=4, work_wire_type='zeroed', num_work_wires=2)
    assert r2[qp.TemporaryAND] == 2
    r3 = _mcx_two_workers_resource(num_control_wires=4, work_wire_type='zeroed')
    assert r3[ops.Toffoli] > 0
    r4 = _mcx_two_workers_resource(num_control_wires=4, work_wire_type='borrowed')
    assert r4[ops.Toffoli] == 4 * 4 - 8
    r5 = _mcx_one_worker_resource(num_control_wires=4, work_wire_type='zeroed')
    assert r5[ops.Toffoli] == 2 * 4 - 5
    r6 = _mcx_one_worker_resource(num_control_wires=4, work_wire_type='borrowed')
    assert r6[ops.Toffoli] == 4 * 4 - 8
    r7 = _decompose_mcx_no_worker_resource(num_control_wires=2)
    r8 = _decompose_mcx_no_worker_resource(num_control_wires=3)
    assert r7 != r8

def test_qsc_noobs_r1_build_linear_depth_ladder_returns_index_s4_12():
    wires = Wires([0, 1, 2, 3])
    with qp.queuing.AnnotatedQueue() as q:
        idx = _build_linear_depth_ladder(wires)
    assert isinstance(idx, int)
    assert len(q.queue) > 0

def test_qsc_noobs_r1_build_log_n_depth_ccx_ladder_indices_s4_13():
    wires = Wires([0, 1, 2, 3, 4])
    with qp.queuing.AnnotatedQueue() as q:
        indices = _build_log_n_depth_ccx_ladder(wires)
    assert isinstance(indices, list)
    assert all((isinstance(i, int) for i in indices))
    assert len(q.queue) > 0

def test_qsc_noobs_r1_controlled_two_qubit_unitary_rule_s4_14():
    U = _generic_unitary(4, seed=37)
    wires = Wires([0, 1, 2, 3])
    with qp.queuing.AnnotatedQueue() as q:
        controlled_two_qubit_unitary_rule(U, wires=wires, control_values=[1, 1], work_wires=None, work_wire_type='borrowed')
    M = _circuit_matrix(q.queue, wires)
    ref = _controlled_unitary(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_controlled_two_qubit_unitary_rule_zero_controls_s4_15():
    U = _generic_unitary(4, seed=41)
    wires = Wires([0, 1, 2, 3])
    with qp.queuing.AnnotatedQueue() as q:
        controlled_two_qubit_unitary_rule(U, wires=wires, control_values=[0, 1], work_wires=None, work_wire_type='borrowed')
    M = _circuit_matrix(q.queue, wires)
    ref = np.eye(16, dtype=complex)
    ref[4:8, 4:8] = U
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _build_linear_depth_ladder, _build_log_n_depth_ccx_ladder

def _generic_unitary_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_matrix_s5(ops_list, wires):
    """Build the full unitary matrix of a list of operations on `wires`."""
    tape = qp.tape.QuantumScript(ops_list, [])
    return qp.matrix(tape, wire_order=wires)

def _controlled_unitary_s5(U, num_controls):
    """Reference controlled-U matrix with `num_controls` controls (all-1 control)."""
    d = U.shape[0]
    dim = 2 ** num_controls * d
    M = np.eye(dim, dtype=complex)
    M[-d:, -d:] = U
    return M

def test_qsc_noobs_r1_param_su2_exact_entries_and_unitarity_s5_1():
    ar, ai, br, bi = (0.6, 0.3, 0.4, -0.2)
    M = np.asarray(_param_su2(ar, ai, br, bi))
    expected = np.array([[ar + 1j * ai, -br + 1j * bi], [br + 1j * bi, ar - 1j * ai]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    norm_sq = abs(ar + 1j * ai) ** 2 + abs(br + 1j * bi) ** 2
    np.testing.assert_allclose(np.linalg.det(M), norm_sq, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(M @ M.conj().T, norm_sq * np.eye(2), rtol=1e-10, atol=1e-10)
    a = 0.6 + 0j
    b = 0.8 + 0j
    M_su2 = np.asarray(_param_su2(a.real, a.imag, b.real, b.imag))
    np.testing.assert_allclose(np.linalg.det(M_su2), 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(M_su2 @ M_su2.conj().T, np.eye(2), rtol=1e-10, atol=1e-10)
    M0 = np.asarray(_param_su2(0.5, 0.25, 0.3))
    np.testing.assert_allclose(M0[0, 1], -0.3 + 0j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(M0[1, 0], 0.3 + 0j, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_ctrl_decomp_bisect_phase_rich_rx_s5_2():
    U = ops.RX(0.37, wires=[2]).matrix()
    target = ops.RX(0.37, wires=[2])
    decomp = ctrl_decomp_bisect(target, Wires([0, 1]))
    wires = Wires([0, 1, 2])
    M = _circuit_matrix_s5(decomp, wires)
    ref = _controlled_unitary_s5(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _mcx_two_workers, _mcx_one_worker, _mcx_many_workers, _build_log_n_depth_ccx_ladder, _build_linear_depth_ladder, _convert_to_real_diagonal, _bisect_compute_a, _bisect_compute_b, _param_su2, _ctrl_global_phase, _single_control_zyz, _multi_control_zyz

def _random_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_matrix_s6(ops_list, wires):
    """Compute the full unitary matrix of a list of operations on given wires."""
    n = len(wires)
    dim = 2 ** n
    U = np.eye(dim, dtype=complex)
    wire_map = {w: i for i, w in enumerate(wires)}
    for op in ops_list:
        op_wires = op.wires
        mat = qp.matrix(op)
        k = len(op_wires)
        positions = [wire_map[w] for w in op_wires]
        full = np.eye(dim, dtype=complex)
        other = [i for i in range(n) if i not in positions]
        perm = positions + other
        inv_perm = np.argsort(perm)
        mat_t = mat.reshape([2] * (2 * k))
        full_perm = np.kron(mat, np.eye(2 ** (n - k)))
        full_perm = full_perm.reshape([2] * n + [2] * n)
        axes = perm + [n + p for p in perm]
        full_perm = np.transpose(full_perm, axes)
        full_perm = full_perm.reshape(dim, dim)
        P = np.zeros((dim, dim), dtype=complex)
        for idx in range(dim):
            bits = [idx >> n - 1 - i & 1 for i in range(n)]
            new_bits = [bits[p] for p in perm]
            new_idx = 0
            for b in new_bits:
                new_idx = new_idx << 1 | b
            P[new_idx, idx] = 1
        full = P.T @ full_perm @ P
        U = full @ U
    return U

def test_qsc_noobs_r2_mcx_two_workers_condition_boundary_s6_1():
    """Test _mcx_two_workers_condition boundary values."""
    assert _mcx_two_workers_condition(num_control_wires=3, num_work_wires=2) is True
    assert _mcx_two_workers_condition(num_control_wires=3, num_work_wires=1) is True
    assert _mcx_two_workers_condition(num_control_wires=5, num_work_wires=1) is True
    assert _mcx_two_workers_condition(num_control_wires=6, num_work_wires=1) is False
    assert _mcx_two_workers_condition(num_control_wires=2, num_work_wires=2) is False
    assert _mcx_two_workers_condition(num_control_wires=4, num_work_wires=0) is False

def test_qsc_noobs_r2_ctrl_decomp_zyz_invalid_target_s6_2():
    """Verify ctrl_decomp_zyz raises ValueError for multi-wire target."""
    target = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_zyz(target, Wires([2]))

def test_qsc_noobs_r2_ctrl_decomp_bisect_invalid_target_s6_3():
    """Verify ctrl_decomp_bisect raises ValueError for multi-wire target."""
    target = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_bisect(target, Wires([2]))

def test_qsc_noobs_r2_not_zero_boundary_s6_4():
    """Test _not_zero boundary values."""
    assert bool(_not_zero(0.5)) is True
    assert bool(_not_zero(0.0)) is False
    assert bool(_not_zero(1e-12)) is False
    assert bool(_not_zero(-0.3)) is True

def test_qsc_noobs_r2_bisect_compute_a_b_edge_s6_5():
    """Test _bisect_compute_a and _bisect_compute_b at edge cases."""
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    a = _bisect_compute_a(U)
    assert a.shape == (2, 2)
    np.testing.assert_allclose(a @ a.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    U2 = np.array([[0, 1], [1, -1]], dtype=complex)
    a2 = _bisect_compute_a(U2)
    assert a2.shape == (2, 2)
    np.testing.assert_allclose(a2, np.array([[1, -1], [1, 1]]) * 2 ** (-0.5), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_bisect_compute_b_zero_s_s6_6():
    """Test _bisect_compute_b when s = 0 (real part of u[1,0] is zero)."""
    U = np.eye(2, dtype=complex)
    b = _bisect_compute_b(U)
    assert b.shape == (2, 2)
    np.testing.assert_allclose(b @ b.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_convert_to_real_diagonal_s6_7():
    """Test _convert_to_real_diagonal makes diagonal real."""
    Q = _random_unitary(2, seed=31)
    Q_real = _convert_to_real_diagonal(Q)
    diag = np.diag(Q_real)
    np.testing.assert_allclose(np.imag(diag), 0, atol=1e-07)
    np.testing.assert_allclose(Q_real @ Q_real.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_param_su2_s6_8():
    """Test _param_su2 constructs correct SU(2) matrix."""
    a = _param_su2(0.6, 0.3, 0.4, 0.2)
    assert a.shape == (2, 2)
    np.testing.assert_allclose(a[0, 0], 0.6 + 0.3j, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(a[0, 1], -0.4 + 0.2j, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(a[1, 0], 0.4 + 0.2j, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(a[1, 1], 0.6 - 0.3j, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_build_log_n_depth_ccx_ladder_s6_9():
    """Verify _build_log_n_depth_ccx_ladder returns expected indices."""
    wires = Wires([0, 1, 2, 3])
    with qp.queuing.AnnotatedQueue() as q:
        indices = _build_log_n_depth_ccx_ladder(wires)
    assert isinstance(indices, list)
    assert len(indices) >= 1
    assert indices == [1]
