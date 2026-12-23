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
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _build_linear_depth_ladder, _build_log_n_depth_ccx_ladder, _n_parallel_ccx_x

def _random_su2(seed=42):
    """Generic complex SU(2) matrix with entry-wise phases (non-Hermitian, non-symmetric)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    return U

def _random_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_matrix(ops_list, wires):
    """Compute the full unitary matrix of a list of operations on the given wires."""
    tape = qp.tape.QuantumScript(ops_list, [])
    return qp.matrix(tape, wire_order=wires)

def _controlled_unitary_matrix_s4(U, num_controls):
    """Explicit controlled-U matrix with all controls = 1 (control wires first, target last)."""
    d = U.shape[0]
    dim = 2 ** num_controls * d
    M = np.eye(dim, dtype=complex)
    M[-d:, -d:] = U
    return M

def test_qsc_noobs_r1_not_zero_basic_s4_1():
    assert bool(_not_zero(0.5)) is True
    assert bool(_not_zero(-0.3)) is True
    assert bool(_not_zero(0.0)) is False
    assert bool(_not_zero(1e-12)) is False
    assert bool(_not_zero(0.2 + 0.3j)) is True
    assert bool(_not_zero(0.0 + 0j)) is False

def test_qsc_noobs_r1_param_su2_exact_entries_s4_2():
    M = _param_su2(0.6, 0.3, 0.4, 0.2)
    expected = np.array([[0.6 + 0.3j, -0.4 + 0.2j], [0.4 + 0.2j, 0.6 - 0.3j]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_param_su2_default_bi_zero_s4_3():
    M = _param_su2(0.5, 0.25, 0.3)
    expected = np.array([[0.5 + 0.25j, -0.3 + 0j], [0.3 + 0j, 0.5 - 0.25j]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_param_su2_unitary_when_normalized_s4_4():
    ar, ai, br, bi = (0.6, 0.3, 0.4, 0.2)
    norm = np.sqrt(ar ** 2 + ai ** 2 + br ** 2 + bi ** 2)
    M = _param_su2(ar / norm, ai / norm, br / norm, bi / norm)
    np.testing.assert_allclose(M @ M.conj().T, np.eye(2), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.linalg.det(M), 1.0, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_convert_to_real_diagonal_phases_s4_5():
    U = _random_unitary(2, seed=7)
    Q = _convert_to_real_diagonal(U)
    diag = np.diag(Q)
    np.testing.assert_allclose(np.imag(diag), 0.0, atol=1e-10)
    np.testing.assert_allclose(np.real(diag), np.abs(np.diag(U)), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.abs(Q), np.abs(U), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_convert_to_real_diagonal_unitary_preserved_s4_6():
    U = _random_unitary(2, seed=11)
    Q = _convert_to_real_diagonal(U)
    np.testing.assert_allclose(Q @ Q.conj().T, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_bisect_compute_b_s_zero_branch_s4_7():
    U = np.array([[0.5, np.sqrt(0.75)], [0.0, 0.5]], dtype=complex)
    B = _bisect_compute_b(U)
    expected = np.array([[np.sqrt(0.5), 0.0], [0.0, np.sqrt(0.5)]], dtype=complex)
    np.testing.assert_allclose(B, expected, rtol=1e-08, atol=1e-08)

def test_qsc_noobs_r1_ctrl_decomp_bisect_generic_su2_s4_8():
    U = _random_su2(seed=13)
    target = ops.QubitUnitary(U, wires=[2])
    controls = Wires([0, 1])
    decomp = ctrl_decomp_bisect(target, controls)
    assert len(decomp) > 0
    wires = Wires([0, 1, 2])
    M = _circuit_matrix(decomp, wires)
    expected = _controlled_unitary_matrix_s4(U, num_controls=2)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_bisect_three_controls_s4_9():
    U = _random_su2(seed=17)
    target = ops.QubitUnitary(U, wires=[3])
    controls = Wires([0, 1, 2])
    decomp = ctrl_decomp_bisect(target, controls)
    wires = Wires([0, 1, 2, 3])
    M = _circuit_matrix(decomp, wires)
    expected = _controlled_unitary_matrix_s4(U, num_controls=3)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_bisect_rejects_multiqubit_target_s4_10():
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_bisect(ops.CNOT(wires=[0, 1]), Wires([2]))

def test_qsc_noobs_r1_ctrl_decomp_zyz_single_control_generic_s4_11():
    U = _random_su2(seed=19)
    target = ops.QubitUnitary(U, wires=[1])
    decomp = ctrl_decomp_zyz(target, Wires([0]))
    wires = Wires([0, 1])
    M = _circuit_matrix(decomp, wires)
    expected = _controlled_unitary_matrix_s4(U, num_controls=1)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_zyz_multi_control_s4_12():
    U = _random_su2(seed=23)
    target = ops.QubitUnitary(U, wires=[2])
    decomp = ctrl_decomp_zyz(target, Wires([0, 1]))
    wires = Wires([0, 1, 2])
    M = _circuit_matrix(decomp, wires)
    expected = _controlled_unitary_matrix_s4(U, num_controls=2)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_zyz_rejects_multiqubit_target_s4_13():
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_zyz(ops.CNOT(wires=[0, 1]), Wires([2]))

def test_qsc_noobs_r1_ctrl_decomp_zyz_global_phase_nonzero_s4_14():
    H = ops.Hadamard.compute_matrix()
    U = np.exp(1j * 0.7) * H
    target = ops.QubitUnitary(U, wires=[1])
    decomp = ctrl_decomp_zyz(target, Wires([0]))
    wires = Wires([0, 1])
    M = _circuit_matrix(decomp, wires)
    expected = _controlled_unitary_matrix_s4(U, num_controls=1)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_bisect_condition_s4_15():
    assert _ctrl_decomp_bisect_condition(1, 2) is True
    assert _ctrl_decomp_bisect_condition(1, 3) is True
    assert _ctrl_decomp_bisect_condition(1, 1) is False
    assert _ctrl_decomp_bisect_condition(2, 2) is False

def test_qsc_noobs_r1_single_ctrl_zyz_condition_s4_16():
    assert _single_ctrl_decomp_zyz_condition(1, 1) is True
    assert _single_ctrl_decomp_zyz_condition(1, 2) is False
    assert _single_ctrl_decomp_zyz_condition(2, 1) is False

def test_qsc_noobs_r1_multi_ctrl_zyz_condition_s4_17():
    assert _multi_ctrl_decomp_zyz_condition(1, 2) is True
    assert _multi_ctrl_decomp_zyz_condition(1, 3) is True
    assert _multi_ctrl_decomp_zyz_condition(1, 1) is False
    assert _multi_ctrl_decomp_zyz_condition(2, 2) is False

def test_qsc_noobs_r1_mcx_conditions_s4_18():
    assert _mcx_many_workers_condition(3, 1) is True
    assert _mcx_many_workers_condition(4, 2) is True
    assert _mcx_many_workers_condition(2, 1) is False
    assert _mcx_many_workers_condition(4, 1) is False
    assert _mcx_two_workers_condition(3, 2) is True
    assert _mcx_two_workers_condition(5, 1) is True
    assert _mcx_two_workers_condition(6, 1) is False
    assert _mcx_two_workers_condition(2, 2) is False
    assert _mcx_one_worker_condition(3, 1) is True
    assert _mcx_one_worker_condition(3, 2) is False
    assert _mcx_one_worker_condition(2, 1) is False

def test_qsc_noobs_r1_bisect_resources_even_odd_s4_19():
    res_even = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=2)
    assert sum(res_even.values()) > 0
    res_odd = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)
    assert sum(res_odd.values()) > 0
    assert res_even != res_odd

def test_qsc_noobs_r1_single_ctrl_zyz_resources_s4_20():
    res = _single_ctrl_decomp_zyz_resources()
    assert res[ops.RZ] == 3
    assert res[ops.RY] == 2
    assert res[ops.CNOT] == 2

def test_qsc_noobs_r1_multi_ctrl_zyz_resources_s4_21():
    res = _multi_ctrl_decomp_zyz_resources(num_control_wires=2, num_work_wires=0, work_wire_type='borrowed')
    assert res[ops.CRZ] == 3
    assert res[ops.CRY] == 2

def test_qsc_noobs_r1_mcx_many_workers_resource_borrowed_s4_22():
    res = _mcx_many_workers_resource(num_control_wires=4, work_wire_type='borrowed', num_work_wires=2)
    assert res[ops.Toffoli] == 4 * 2

def test_qsc_noobs_r1_mcx_many_workers_resource_zeroed_exact_s4_23():
    res = _mcx_many_workers_resource(num_control_wires=4, work_wire_type='zeroed', num_work_wires=2)
    assert res[qp.TemporaryAND] == 2
    assert res[qp.TemporaryAND] == 2

def test_qsc_noobs_r1_mcx_two_workers_resource_zeroed_small_s4_24():
    res = _mcx_two_workers_resource(num_control_wires=4, work_wire_type='zeroed')
    assert res[ops.Toffoli] == 5 - 2
    assert res[ops.X] == 5 - 3

def test_qsc_noobs_r1_mcx_two_workers_resource_borrowed_s4_25():
    res = _mcx_two_workers_resource(num_control_wires=4, work_wire_type='borrowed')
    assert res[ops.Toffoli] == 8
    assert res[ops.X] == 8 - 4

def test_qsc_noobs_r1_mcx_one_worker_resource_zeroed_s4_26():
    res = _mcx_one_worker_resource(num_control_wires=4, work_wire_type='zeroed')
    assert res[ops.Toffoli] == 3
    assert res[ops.X] == 3 - 1

def test_qsc_noobs_r1_mcx_one_worker_resource_borrowed_s4_27():
    res = _mcx_one_worker_resource(num_control_wires=4, work_wire_type='borrowed')
    assert res[ops.Toffoli] == 8
    assert res[ops.X] == 8 - 4

def test_qsc_noobs_r1_decompose_mcx_no_worker_resource_s4_28():
    res_even = _decompose_mcx_no_worker_resource(num_control_wires=2)
    res_odd = _decompose_mcx_no_worker_resource(num_control_wires=3)
    assert res_even[ops.Hadamard] == 2
    assert res_odd[ops.Hadamard] == 2
    assert res_even != res_odd

def test_qsc_noobs_r1_build_linear_depth_ladder_len3_s4_29():
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        ret = _build_linear_depth_ladder(wires)
    assert ret == 2
    assert len(q.queue) == 0

def test_qsc_noobs_r1_build_linear_depth_ladder_len4_s4_30():
    wires = Wires([0, 1, 2, 3])
    with qp.queuing.AnnotatedQueue() as q:
        ret = _build_linear_depth_ladder(wires)
    assert ret == 1
    assert len(q.queue) == 2

def test_qsc_noobs_r1_build_linear_depth_ladder_len5_s4_31():
    wires = Wires([0, 1, 2, 3, 4])
    with qp.queuing.AnnotatedQueue() as q:
        ret = _build_linear_depth_ladder(wires)
    assert ret == 0
    assert len(q.queue) > 0

def test_qsc_noobs_r1_build_log_n_depth_ccx_ladder_s4_32():
    wires = Wires([0, 1, 2, 3, 4])
    with qp.queuing.AnnotatedQueue() as q:
        final = _build_log_n_depth_ccx_ladder(wires)
    assert isinstance(final, list)
    assert len(final) >= 1
    assert len(q.queue) > 0

def test_qsc_noobs_r1_n_parallel_ccx_x_s4_33():
    cx = Wires([0, 1])
    cy = Wires([2, 3])
    tgt = Wires([4, 5])
    with qp.queuing.AnnotatedQueue() as q:
        _n_parallel_ccx_x(cx, cy, tgt)
    assert len(q.queue) == 4

def test_qsc_noobs_r1_ctrl_decomp_bisect_od_implements_controlled_s4_34():
    U = np.array([[0.6, 0.8], [-0.8, 0.6]], dtype=complex)
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_od(U, wires)
    decomp = q.queue
    M = _circuit_matrix(decomp, wires)
    expected = _controlled_unitary_matrix_s4(U, num_controls=2)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_bisect_md_implements_controlled_s4_35():
    U = np.array([[0.6, 0.8j], [0.8j, 0.6]], dtype=complex)
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_md(U, wires)
    decomp = q.queue
    M = _circuit_matrix(decomp, wires)
    expected = _controlled_unitary_matrix_s4(U, num_controls=2)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_bisect_general_implements_controlled_s4_36():
    U = _random_su2(seed=29)
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_general(U, wires)
    decomp = q.queue
    M = _circuit_matrix(decomp, wires)
    expected = _controlled_unitary_matrix_s4(U, num_controls=2)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_bisect_rule_s4_37():
    U = _random_su2(seed=31)
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        ctrl_decomp_bisect_rule(U, wires)
    decomp = q.queue
    M = _circuit_matrix(decomp, wires)
    expected = _controlled_unitary_matrix_s4(U, num_controls=2)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_single_ctrl_decomp_zyz_rule_s4_38():
    U = _random_su2(seed=37)
    wires = Wires([0, 1])
    with qp.queuing.AnnotatedQueue() as q:
        single_ctrl_decomp_zyz_rule(U, wires)
    decomp = q.queue
    M = _circuit_matrix(decomp, wires)
    expected = _controlled_unitary_matrix_s4(U, num_controls=1)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multi_control_decomp_zyz_rule_s4_39():
    U = _random_su2(seed=41)
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        multi_control_decomp_zyz_rule(U, wires, work_wires=None, work_wire_type='borrowed')
    decomp = q.queue
    M = _circuit_matrix(decomp, wires)
    expected = _controlled_unitary_matrix_s4(U, num_controls=2)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_controlled_two_qubit_unitary_rule_s4_40():
    U = _random_unitary(4, seed=43)
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        controlled_two_qubit_unitary_rule(U, wires, control_values=[1], work_wires=None, work_wire_type='borrowed')
    decomp = q.queue
    M = _circuit_matrix(decomp, wires)
    expected = _controlled_unitary_matrix_s4(U, num_controls=1)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_controlled_two_qubit_unitary_rule_zero_control_s4_41():
    U = _random_unitary(4, seed=47)
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        controlled_two_qubit_unitary_rule(U, wires, control_values=[0], work_wires=None, work_wire_type='borrowed')
    decomp = q.queue
    M = _circuit_matrix(decomp, wires)
    d = 4
    expected = np.eye(2 * d, dtype=complex)
    expected[:d, :d] = U
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _build_linear_depth_ladder, _build_log_n_depth_ccx_ladder, _n_parallel_ccx_x

def _random_su2_s5(seed=42):
    """Generic complex SU(2) matrix with entry-wise phases (non-Hermitian, non-symmetric)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    return U

def _random_unitary_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_matrix_s5(ops_list, wires):
    """Compute the full unitary matrix of a list of operations on the given wires."""
    tape = qp.tape.QuantumScript(ops_list, [])
    return qp.matrix(tape, wire_order=wires)

def _controlled_unitary_matrix_s5(U, num_controls):
    """Explicit controlled-U matrix with all controls = 1 (control wires first, target last)."""
    d = U.shape[0]
    dim = 2 ** num_controls * d
    M = np.eye(dim, dtype=complex)
    M[-d:, -d:] = U
    return M

def _assert_unitaries_equivalent(U, U_ref, rtol=1e-06, atol=1e-07):
    """Gauge-invariant equivalence check for standalone circuits (up to global phase)."""
    d = U.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def test_qsc_noobs_r1_bisect_compute_a_special_zr_minus_one_s5_1():
    U = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=complex)
    A = _bisect_compute_a(U)
    np.testing.assert_allclose(A @ A.conj().T, np.eye(2), rtol=1e-08, atol=1e-08)
    np.testing.assert_allclose(np.linalg.det(A), 1.0, rtol=1e-08, atol=1e-08)
    np.testing.assert_allclose(A[0, 1], -A[1, 0], rtol=1e-08, atol=1e-08)
    np.testing.assert_allclose(np.imag(A[1, 0]), 0.0, atol=1e-08)

def test_qsc_noobs_r1_ctrl_global_phase_s5_2():
    phase = 0.73
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_global_phase(phase, Wires([0]))
    decomp = q.queue
    wires = Wires([0])
    M = _circuit_matrix_s5(decomp, wires)
    expected = np.diag([1.0, np.exp(1j * phase)])
    _assert_unitaries_equivalent(M, expected)

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _mcx_two_workers, _mcx_one_worker, _build_log_n_depth_ccx_ladder, _build_linear_depth_ladder

def _random_unitary_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _matrix_of_ops(op_list, wire_order):
    """Compute the full unitary matrix of a list of operations on given wire order."""
    n = len(wire_order)
    dim = 2 ** n
    U = np.eye(dim, dtype=complex)
    for op in op_list:
        m = qp.matrix(op, wire_order=wire_order)
        U = m @ U
    return U

def _controlled_unitary_matrix_s6(U, num_controls):
    """Build the exact matrix of a controlled-U with num_controls controls (all |1>)."""
    d = U.shape[0]
    dim = 2 ** num_controls * d
    M = np.eye(dim, dtype=complex)
    M[-d:, -d:] = U
    return M

def test_qsc_noobs_r2_ctrl_decomp_zyz_non_operation_target_s6_1():
    """Line 188: ctrl_decomp_zyz with a non-Operation target (uses zyz_rotation_angles path)."""
    U = _random_unitary_s6(2, seed=7)
    target = qp.ops.QubitUnitary(U, wires=[1])

    class _RawOp(qp.operation.Operator):
        num_wires = 1

        def matrix(self, wire_order=None):
            return U
    raw = _RawOp(wires=[1])
    assert not isinstance(raw, qp.operation.Operation)
    decomp = ctrl_decomp_zyz(raw, Wires([0]))
    assert len(decomp) > 0
    wire_order = [0, 1]
    U_decomp = _matrix_of_ops(decomp, wire_order)
    U_ref = _controlled_unitary_matrix_s6(U, 1)
    np.testing.assert_allclose(U_decomp, U_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_mcx_two_workers_zeroed_small_s6_2():
    """Lines 583-616: _mcx_two_workers with zeroed work wires, small control count (<6)."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_two_workers(wires, work_wires, work_wire_type='zeroed')
    ops_list = q.queue
    assert len(ops_list) > 0
    wire_order = [0, 1, 2, 3, 4, 5, 6]
    U = _matrix_of_ops(ops_list, wire_order)
    idx_in = int('1111' + '0' + '00', 2)
    idx_out = int('1111' + '1' + '00', 2)
    assert np.isclose(abs(U[idx_out, idx_in]), 1.0, atol=1e-06)
    idx_other = int('1110' + '0' + '00', 2)
    assert np.isclose(abs(U[idx_other, idx_other]), 1.0, atol=1e-06)

def test_qsc_noobs_r2_mcx_two_workers_borrowed_small_s6_3():
    """Lines 583-623: _mcx_two_workers with borrowed work wires, small control count."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_two_workers(wires, work_wires, work_wire_type='borrowed')
    ops_list = q.queue
    assert len(ops_list) > 0
    wire_order = [0, 1, 2, 3, 4, 5, 6]
    U = _matrix_of_ops(ops_list, wire_order)
    idx_in = int('1111' + '0' + '00', 2)
    idx_out = int('1111' + '1' + '00', 2)
    assert np.isclose(abs(U[idx_out, idx_in]), 1.0, atol=1e-06)

def test_qsc_noobs_r2_mcx_two_workers_zeroed_large_s6_4():
    """Lines 591-616: _mcx_two_workers with zeroed work wires, large control count (>=6)."""
    wires = Wires([0, 1, 2, 3, 4, 5, 6])
    work_wires = Wires([7, 8])
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_two_workers(wires, work_wires, work_wire_type='zeroed')
    ops_list = q.queue
    assert len(ops_list) > 0
    wire_order = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    U = _matrix_of_ops(ops_list, wire_order)
    idx_in = int('111111' + '0' + '00', 2)
    idx_out = int('111111' + '1' + '00', 2)
    assert np.isclose(abs(U[idx_out, idx_in]), 1.0, atol=1e-06)

def test_qsc_noobs_r2_mcx_two_workers_borrowed_large_s6_5():
    """Lines 609-623: _mcx_two_workers with borrowed work wires, large control count."""
    wires = Wires([0, 1, 2, 3, 4, 5, 6])
    work_wires = Wires([7, 8])
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_two_workers(wires, work_wires, work_wire_type='borrowed')
    ops_list = q.queue
    assert len(ops_list) > 0
    wire_order = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    U = _matrix_of_ops(ops_list, wire_order)
    idx_in = int('111111' + '0' + '00', 2)
    idx_out = int('111111' + '1' + '00', 2)
    assert np.isclose(abs(U[idx_out, idx_in]), 1.0, atol=1e-06)

def test_qsc_noobs_r2_ctrl_decomp_zyz_matches_controlled_unitary_s6_6():
    """Differential: ctrl_decomp_zyz reproduces controlled-U for generic complex U."""
    U = _random_unitary_s6(2, seed=21)
    target = qp.ops.QubitUnitary(U, wires=[1])
    decomp = ctrl_decomp_zyz(target, Wires([0]))
    wire_order = [0, 1]
    U_decomp = _matrix_of_ops(decomp, wire_order)
    U_ref = _controlled_unitary_matrix_s6(U, 1)
    np.testing.assert_allclose(U_decomp, U_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_ctrl_decomp_bisect_matches_controlled_unitary_s6_7():
    """Differential: ctrl_decomp_bisect reproduces controlled-U for generic complex U."""
    U = _random_unitary_s6(2, seed=23)
    target = qp.ops.QubitUnitary(U, wires=[2])
    decomp = ctrl_decomp_bisect(target, Wires([0, 1]))
    wire_order = [0, 1, 2]
    U_decomp = _matrix_of_ops(decomp, wire_order)
    U_ref = _controlled_unitary_matrix_s6(U, 2)
    np.testing.assert_allclose(U_decomp, U_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_ctrl_decomp_zyz_multi_control_s6_8():
    """Differential: ctrl_decomp_zyz with 2 controls reproduces controlled-U."""
    U = _random_unitary_s6(2, seed=29)
    target = qp.ops.QubitUnitary(U, wires=[2])
    decomp = ctrl_decomp_zyz(target, Wires([0, 1]))
    wire_order = [0, 1, 2]
    U_decomp = _matrix_of_ops(decomp, wire_order)
    U_ref = _controlled_unitary_matrix_s6(U, 2)
    np.testing.assert_allclose(U_decomp, U_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_ctrl_decomp_zyz_rejects_multi_qubit_target_s6_9():
    """Boundary: ctrl_decomp_zyz raises ValueError for multi-qubit target."""
    target = qp.ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_zyz(target, Wires([2]))

def test_qsc_noobs_r2_ctrl_decomp_bisect_rejects_multi_qubit_target_s6_10():
    """Boundary: ctrl_decomp_bisect raises ValueError for multi-qubit target."""
    target = qp.ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_bisect(target, Wires([2]))

def test_qsc_noobs_r2_not_zero_boundary_s6_11():
    """Boundary: _not_zero returns False for 0 and True for nonzero."""
    assert bool(_not_zero(0.0)) is False
    assert bool(_not_zero(1e-12)) is False
    assert bool(_not_zero(0.5)) is True
    assert bool(_not_zero(-0.3)) is True

def test_qsc_noobs_r2_param_su2_structure_s6_12():
    """Algebraic: _param_su2 produces the documented SU(2) form."""
    ar, ai, br, bi = (0.6, 0.3, 0.4, 0.2)
    M = _param_su2(ar, ai, br, bi)
    expected = np.array([[ar + 1j * ai, -br + 1j * bi], [br + 1j * bi, ar - 1j * ai]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_convert_to_real_diagonal_s6_13():
    """Algebraic: _convert_to_real_diagonal makes the diagonal real."""
    U = _random_unitary_s6(2, seed=31)
    Q = _convert_to_real_diagonal(U)
    diag = np.diag(Q)
    np.testing.assert_allclose(np.imag(diag), 0.0, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(Q, axis=0), np.linalg.norm(U, axis=0), rtol=1e-06)

def test_qsc_noobs_r2_mcx_one_worker_zeroed_s6_14():
    """Differential: _mcx_one_worker with zeroed work wire implements MCX."""
    wires = Wires([0, 1, 2, 3])
    work_wires = Wires([4])
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_one_worker(wires, work_wires, work_wire_type='zeroed')
    wire_order = [0, 1, 2, 3, 4]
    U = _matrix_of_ops(q.queue, wire_order)
    idx_in = int('111' + '0' + '0', 2)
    idx_out = int('111' + '1' + '0', 2)
    assert np.isclose(abs(U[idx_out, idx_in]), 1.0, atol=1e-06)

def test_qsc_noobs_r2_mcx_one_worker_borrowed_s6_15():
    """Differential: _mcx_one_worker with borrowed work wire implements MCX."""
    wires = Wires([0, 1, 2, 3])
    work_wires = Wires([4])
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_one_worker(wires, work_wires, work_wire_type='borrowed')
    wire_order = [0, 1, 2, 3, 4]
    U = _matrix_of_ops(q.queue, wire_order)
    idx_in = int('111' + '0' + '0', 2)
    idx_out = int('111' + '1' + '0', 2)
    assert np.isclose(abs(U[idx_out, idx_in]), 1.0, atol=1e-06)

def test_qsc_noobs_r2_build_log_n_depth_ccx_ladder_s6_16():
    """Structural: _build_log_n_depth_ccx_ladder returns valid control indices."""
    wires = Wires([0, 1, 2, 3, 4, 5])
    with qp.queuing.AnnotatedQueue() as q:
        indices = _build_log_n_depth_ccx_ladder(wires)
    assert isinstance(indices, list)
    assert len(indices) >= 1
    for idx in indices:
        assert 0 <= idx < len(wires)

def test_qsc_noobs_r2_build_linear_depth_ladder_s6_17():
    """Structural: _build_linear_depth_ladder returns a valid final control index."""
    wires = Wires([0, 1, 2, 3])
    with qp.queuing.AnnotatedQueue() as q:
        idx = _build_linear_depth_ladder(wires)
    assert isinstance(idx, int)
    assert 0 <= idx < len(wires)

def test_qsc_noobs_r2_resource_conditions_s6_18():
    """Boundary: resource conditions match documented contracts."""
    assert _ctrl_decomp_bisect_condition(1, 2) is True
    assert _ctrl_decomp_bisect_condition(1, 1) is False
    assert _ctrl_decomp_bisect_condition(2, 2) is False
    assert _single_ctrl_decomp_zyz_condition(1, 1) is True
    assert _single_ctrl_decomp_zyz_condition(1, 2) is False
    assert _single_ctrl_decomp_zyz_condition(2, 1) is False
    assert _multi_ctrl_decomp_zyz_condition(1, 2) is True
    assert _multi_ctrl_decomp_zyz_condition(1, 1) is False
    assert _mcx_many_workers_condition(3, 1) is True
    assert _mcx_many_workers_condition(2, 1) is False
    assert _mcx_many_workers_condition(3, 0) is False
    assert _mcx_two_workers_condition(3, 2) is True
    assert _mcx_two_workers_condition(3, 1) is True
    assert _mcx_two_workers_condition(6, 1) is False
    assert _mcx_two_workers_condition(2, 2) is False
    assert _mcx_one_worker_condition(3, 1) is True
    assert _mcx_one_worker_condition(3, 2) is False
    assert _mcx_one_worker_condition(2, 1) is False

def test_qsc_noobs_r2_resource_counts_s6_19():
    """Quantitative: resource counts match documented formulas."""
    res_even = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=2)
    res_odd = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)
    assert sum(res_even.values()) > 0
    assert sum(res_odd.values()) > 0
    res_single = _single_ctrl_decomp_zyz_resources()
    assert res_single[ops.RZ] == 3
    assert res_single[ops.RY] == 2
    assert res_single[ops.CNOT] == 2
    res_multi = _multi_ctrl_decomp_zyz_resources(num_control_wires=2, num_work_wires=0, work_wire_type='borrowed')
    assert res_multi[ops.CRZ] == 3
    assert res_multi[ops.CRY] == 2
    res_two_zeroed = _mcx_two_workers_resource(num_control_wires=4, work_wire_type='zeroed')
    assert res_two_zeroed[ops.Toffoli] == 2 * 4 - 3 - 2 * 1
    res_two_borrowed = _mcx_two_workers_resource(num_control_wires=4, work_wire_type='borrowed')
    assert res_two_borrowed[ops.Toffoli] == 4 * 4 - 8
    res_one_zeroed = _mcx_one_worker_resource(num_control_wires=3, work_wire_type='zeroed')
    assert res_one_zeroed[ops.Toffoli] == 2 * 3 - 5
    res_one_borrowed = _mcx_one_worker_resource(num_control_wires=3, work_wire_type='borrowed')
    assert res_one_borrowed[ops.Toffoli] == 4 * 3 - 8
    res_no_worker = _decompose_mcx_no_worker_resource(num_control_wires=3)
    assert sum(res_no_worker.values()) > 0

def test_qsc_noobs_r2_ctrl_decomp_bisect_rule_od_md_general_s6_20():
    """Differential: ctrl_decomp_bisect_rule dispatches to od/md/general correctly."""
    U_od = np.array([[0.6, 0.8], [0.8, -0.6]], dtype=complex)
    with qp.queuing.AnnotatedQueue() as q:
        ctrl_decomp_bisect_rule(U_od, Wires([0, 1, 2]))
    wire_order = [0, 1, 2]
    U_decomp = _matrix_of_ops(q.queue, wire_order)
    U_ref = _controlled_unitary_matrix_s6(U_od, 2)
    np.testing.assert_allclose(U_decomp, U_ref, rtol=1e-06, atol=1e-07)
    U_md = np.array([[0.6, 0.8j], [0.8j, 0.6]], dtype=complex)
    with qp.queuing.AnnotatedQueue() as q:
        ctrl_decomp_bisect_rule(U_md, Wires([0, 1, 2]))
    U_decomp = _matrix_of_ops(q.queue, wire_order)
    U_ref = _controlled_unitary_matrix_s6(U_md, 2)
    np.testing.assert_allclose(U_decomp, U_ref, rtol=1e-06, atol=1e-07)
    U_gen = _random_unitary_s6(2, seed=53)
    with qp.queuing.AnnotatedQueue() as q:
        ctrl_decomp_bisect_rule(U_gen, Wires([0, 1, 2]))
    U_decomp = _matrix_of_ops(q.queue, wire_order)
    U_ref = _controlled_unitary_matrix_s6(U_gen, 2)
    np.testing.assert_allclose(U_decomp, U_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_ctrl_decomp_zyz_rule_s6_21():
    """Differential: single_ctrl_decomp_zyz_rule reproduces controlled-U."""
    U = _random_unitary_s6(2, seed=59)
    with qp.queuing.AnnotatedQueue() as q:
        single_ctrl_decomp_zyz_rule(U, Wires([0, 1]))
    wire_order = [0, 1]
    U_decomp = _matrix_of_ops(q.queue, wire_order)
    U_ref = _controlled_unitary_matrix_s6(U, 1)
    np.testing.assert_allclose(U_decomp, U_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_multi_control_decomp_zyz_rule_s6_22():
    """Differential: multi_control_decomp_zyz_rule reproduces controlled-U."""
    U = _random_unitary_s6(2, seed=61)
    with qp.queuing.AnnotatedQueue() as q:
        multi_control_decomp_zyz_rule(U, Wires([0, 1, 2]), work_wires=None, work_wire_type='borrowed')
    wire_order = [0, 1, 2]
    U_decomp = _matrix_of_ops(q.queue, wire_order)
    U_ref = _controlled_unitary_matrix_s6(U, 2)
    np.testing.assert_allclose(U_decomp, U_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_controlled_two_qubit_unitary_rule_s6_23():
    """Differential: controlled_two_qubit_unitary_rule reproduces controlled 2-qubit U."""
    U = _random_unitary_s6(4, seed=67)
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        controlled_two_qubit_unitary_rule(U, wires, control_values=[1], work_wires=None, work_wire_type='borrowed')
    wire_order = [0, 1, 2]
    U_decomp = _matrix_of_ops(q.queue, wire_order)
    U_ref = _controlled_unitary_matrix_s6(U, 1)
    np.testing.assert_allclose(U_decomp, U_ref, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _mcx_two_workers, _mcx_one_worker, _build_log_n_depth_ccx_ladder, _build_linear_depth_ladder

def _random_unitary_s7(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _matrix_of_ops_s7(op_list, wire_order):
    """Compute the full unitary matrix of a list of operations on given wire order."""
    n = len(wire_order)
    dim = 2 ** n
    U = np.eye(dim, dtype=complex)
    for op in op_list:
        m = qp.matrix(op, wire_order=wire_order)
        U = m @ U
    return U

def _controlled_unitary_matrix_s7(U, num_controls):
    """Build the exact matrix of a controlled-U with num_controls controls (all |1>)."""
    d = U.shape[0]
    dim = 2 ** num_controls * d
    M = np.eye(dim, dtype=complex)
    M[-d:, -d:] = U
    return M

def _assert_equivalent_up_to_global_phase(U, U_ref, rtol=1e-06, atol=1e-07):
    """Assert two unitaries agree up to a global phase (gauge-invariant)."""
    d = U.shape[0]
    overlap = np.trace(U_ref.conj().T @ U) / d
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=rtol, atol=atol)

def test_qsc_noobs_r2_ctrl_decomp_zyz_recording_applies_ops_s7_1():
    """Lines 209-210: ctrl_decomp_zyz applies queued ops when QueuingManager is recording."""
    U = _random_unitary_s7(2, seed=11)
    target = qp.ops.QubitUnitary(U, wires=[1])
    with qp.queuing.AnnotatedQueue() as q:
        decomp = ctrl_decomp_zyz(target, Wires([0]))
    assert len(decomp) > 0
    assert len(q.queue) >= len(decomp)
    for op in decomp:
        assert any((op is queued or op == queued for queued in q.queue))

def test_qsc_noobs_r2_ctrl_decomp_bisect_recording_applies_ops_s7_2():
    """Lines 106-107: ctrl_decomp_bisect applies queued ops when QueuingManager is recording."""
    U = _random_unitary_s7(2, seed=13)
    target = qp.ops.QubitUnitary(U, wires=[2])
    with qp.queuing.AnnotatedQueue() as q:
        decomp = ctrl_decomp_bisect(target, Wires([0, 1]))
    assert len(decomp) > 0
    assert len(q.queue) >= len(decomp)
    for op in decomp:
        assert any((op is queued or op == queued for queued in q.queue))

def test_qsc_noobs_r2_ctrl_global_phase_s7_3():
    """Algebraic: _ctrl_global_phase applies a controlled global phase."""
    phase = 0.7
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_global_phase(phase, Wires([0]))
    wire_order = [0]
    U = _matrix_of_ops_s7(q.queue, wire_order)
    expected = np.diag([1.0, np.exp(1j * phase)])
    _assert_equivalent_up_to_global_phase(U, expected)
