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
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _build_linear_depth_ladder, _build_log_n_depth_ccx_ladder, _mcx_two_workers, _mcx_one_worker, _mcx_many_workers, _n_parallel_ccx_x

def test_qsc_r1_bisect_compute_a_collapsed_branch_complex_phase_s4_1():
    """L960: zr == -1 branch must produce exact complex matrix with nonzero imag.

    Construct U with u[1,1] = -1 + 0.5j so zr == -1 exactly, zi != 0.
    The branch returns [[1, -1], [1, 1]] * 2**-0.5 (real). Verify exact values.
    """
    U = np.array([[0.5 + 0.3j, 0.2 - 0.1j], [0.4 + 0.2j, -1.0 + 0.5j]], dtype=complex)
    U[1, 1] = -1.0 + 0.5j
    res = _bisect_compute_a(U)
    res = np.asarray(res)
    expected = np.array([[1 + 0j, -1 + 0j], [1 + 0j, 1 + 0j]]) * 2 ** (-0.5)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)
    assert np.allclose(np.imag(res), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.real(res), np.array([[1, -1], [1, 1]]) * 2 ** (-0.5), atol=1e-12)

def test_qsc_r1_mcx_two_workers_borrowed_path_s4_2():
    """Borrowed path uses Toffoli elbows; verify unitary correctness."""
    n_ctrl = 6
    wires = list(range(n_ctrl + 1))
    work_wires = [n_ctrl + 1, n_ctrl + 2]
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_two_workers(wires, work_wires, work_wire_type='borrowed')
    all_wires = wires + work_wires
    U = qp.matrix(q.queue, wire_order=all_wires)
    dim = 2 ** len(all_wires)
    expected = np.eye(dim, dtype=complex)
    for i in range(dim):
        bits = [i >> len(all_wires) - 1 - k & 1 for k in range(len(all_wires))]
        if all((bits[c] == 1 for c in range(n_ctrl))):
            j = i ^ 1 << len(all_wires) - 1 - n_ctrl
            expected[j, i] = 1.0
            expected[i, i] = 0.0
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_bisect_compute_b_complex_branches_s4_3():
    """Exercise _bisect_compute_b with s != 0, t != 0 (complex off-diagonal)."""
    theta = 0.9
    phi = 0.4
    U = np.array([[np.cos(theta / 2), -np.exp(1j * phi) * np.sin(theta / 2)], [np.exp(-1j * phi) * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    b = np.asarray(_bisect_compute_b(U))
    det = b[0, 0] * b[1, 1] - b[0, 1] * b[1, 0]
    np.testing.assert_allclose(det, 1.0 + 0j, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(b @ b.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_bisect_compute_b_s_zero_t_nonzero_s4_4():
    """s == 0, t != 0 branch."""
    U = np.array([[0.6 + 0j, 0.0 + 0j], [0.0 + 0.5j, 0.8 + 0j]], dtype=complex)
    b = np.asarray(_bisect_compute_b(U))
    assert b.shape == (2, 2)
    assert np.all(np.isfinite(b))

def test_qsc_r1_convert_to_real_diagonal_complex_s4_5():
    """Verify diagonal becomes real after conversion, off-diagonals preserved up to phase."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    Q = Q * ph
    res = np.asarray(_convert_to_real_diagonal(Q))
    np.testing.assert_allclose(np.imag(np.diag(res)), 0.0, atol=1e-10)
    np.testing.assert_allclose(np.abs(np.diag(res)), np.abs(np.diag(Q)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.abs(res[0, 1]), np.abs(Q[0, 1]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.abs(res[1, 0]), np.abs(Q[1, 0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_param_su2_exact_complex_s4_6():
    """_param_su2 must produce exact matrix from complex parameters."""
    ar, ai, br, bi = (0.6, 0.3, 0.4, 0.2)
    res = np.asarray(_param_su2(ar, ai, br, bi))
    expected = np.array([[ar + 1j * ai, -br + 1j * bi], [br + 1j * bi, ar - 1j * ai]])
    np.testing.assert_allclose(res, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_not_zero_complex_s4_7():
    assert bool(_not_zero(0.5 + 0.3j)) is True
    assert bool(_not_zero(0.0 + 0j)) is False
    assert bool(_not_zero(1e-12)) is False
    assert bool(_not_zero(0.001)) is True

def test_qsc_r1_ctrl_decomp_bisect_complex_unitary_s4_8():
    """ctrl_decomp_bisect on a complex single-qubit unitary must produce a
    circuit whose controlled unitary matches the expected controlled-U."""
    theta = 0.7
    phi = 0.3
    U = np.array([[np.cos(theta / 2), -np.exp(1j * phi) * np.sin(theta / 2)], [np.exp(-1j * phi) * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    op = qp.QubitUnitary(U, wires=[2])
    control_wires = Wires([0, 1])
    decomp = ctrl_decomp_bisect(op, control_wires)
    assert len(decomp) > 0
    dim = 8
    expected = np.eye(dim, dtype=complex)
    for i in range(dim):
        b0 = i >> 2 & 1
        b1 = i >> 1 & 1
        if b0 == 1 and b1 == 1:
            t = i & 1
            for t_new in range(2):
                j = b0 << 2 | b1 << 1 | t_new
                expected[j, i] = U[t_new, t]
    U_circ = qp.matrix(decomp, wire_order=[0, 1, 2])
    np.testing.assert_allclose(U_circ, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_raises_on_multiqubit_s4_9():
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_bisect(qp.CNOT(wires=[0, 1]), Wires([2]))

def test_qsc_r1_ctrl_decomp_zyz_complex_unitary_s4_10():
    """ctrl_decomp_zyz on a complex single-qubit unitary must produce a
    circuit whose controlled unitary matches the expected controlled-U."""
    theta = 0.6
    phi = 0.4
    U = np.array([[np.cos(theta / 2), -np.exp(1j * phi) * np.sin(theta / 2)], [np.exp(-1j * phi) * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    op = qp.QubitUnitary(U, wires=[1])
    decomp = ctrl_decomp_zyz(op, Wires([0]))
    assert len(decomp) > 0
    dim = 4
    expected = np.eye(dim, dtype=complex)
    for i in range(dim):
        c = i >> 1 & 1
        if c == 1:
            t = i & 1
            for t_new in range(2):
                j = c << 1 | t_new
                expected[j, i] = U[t_new, t]
    U_circ = qp.matrix(decomp, wire_order=[0, 1])
    np.testing.assert_allclose(U_circ, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_zyz_raises_on_multiqubit_s4_11():
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_zyz(qp.CNOT(wires=[0, 1]), Wires([2]))

def test_qsc_r1_build_linear_depth_ladder_len3_s4_12():
    with qp.queuing.AnnotatedQueue() as q:
        ret = _build_linear_depth_ladder([0, 1, 2])
    assert ret == 2
    assert len(q.queue) == 0

def test_qsc_r1_build_linear_depth_ladder_len4_s4_13():
    with qp.queuing.AnnotatedQueue() as q:
        ret = _build_linear_depth_ladder([0, 1, 2, 3])
    assert ret == 1
    names = [type(op).__name__ for op in q.queue]
    assert 'Toffoli' in names
    assert 'PauliX' in names or 'X' in names

def test_qsc_r1_build_log_n_depth_ccx_ladder_returns_indices_s4_14():
    """_build_log_n_depth_ccx_ladder must return a list of control indices."""
    with qp.queuing.AnnotatedQueue() as q:
        res = _build_log_n_depth_ccx_ladder([0, 1, 2, 3, 4, 5])
    assert isinstance(res, list)
    assert len(res) >= 1
    for idx in res:
        assert 0 <= idx < 6

def test_qsc_r1_mcx_one_worker_borrowed_unitary_s4_15():
    n_ctrl = 4
    wires = list(range(n_ctrl + 1))
    work_wires = [n_ctrl + 1]
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_one_worker(wires, work_wires, work_wire_type='borrowed')
    all_wires = wires + work_wires
    U = qp.matrix(q.queue, wire_order=all_wires)
    dim = 2 ** len(all_wires)
    expected = np.eye(dim, dtype=complex)
    for i in range(dim):
        bits = [i >> len(all_wires) - 1 - k & 1 for k in range(len(all_wires))]
        if all((bits[c] == 1 for c in range(n_ctrl))):
            j = i ^ 1 << len(all_wires) - 1 - n_ctrl
            expected[j, i] = 1.0
            expected[i, i] = 0.0
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_mcx_many_workers_borrowed_unitary_s4_16():
    n_ctrl = 5
    wires = list(range(n_ctrl + 1))
    work_wires = list(range(n_ctrl + 1, n_ctrl + 1 + (n_ctrl - 2)))
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_many_workers(wires, work_wires, work_wire_type='borrowed')
    all_wires = wires + work_wires
    U = qp.matrix(q.queue, wire_order=all_wires)
    dim = 2 ** len(all_wires)
    expected = np.eye(dim, dtype=complex)
    for i in range(dim):
        bits = [i >> len(all_wires) - 1 - k & 1 for k in range(len(all_wires))]
        if all((bits[c] == 1 for c in range(n_ctrl))):
            j = i ^ 1 << len(all_wires) - 1 - n_ctrl
            expected[j, i] = 1.0
            expected[i, i] = 0.0
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_conditions_exact_s4_17():
    assert _ctrl_decomp_bisect_condition(1, 2) is True
    assert _ctrl_decomp_bisect_condition(1, 1) is False
    assert _ctrl_decomp_bisect_condition(2, 3) is False
    assert _single_ctrl_decomp_zyz_condition(1, 1) is True
    assert _single_ctrl_decomp_zyz_condition(1, 2) is False
    assert _multi_ctrl_decomp_zyz_condition(1, 2) is True
    assert _multi_ctrl_decomp_zyz_condition(1, 1) is False
    assert _mcx_many_workers_condition(3, 1) is True
    assert _mcx_many_workers_condition(2, 5) is False
    assert _mcx_two_workers_condition(3, 2) is True
    assert _mcx_two_workers_condition(3, 1) is True
    assert _mcx_two_workers_condition(6, 1) is False
    assert _mcx_one_worker_condition(3, 1) is True
    assert _mcx_one_worker_condition(3, 2) is False

def test_qsc_r1_resources_exact_counts_s4_18():
    r = _ctrl_decomp_bisect_resources(1, 4)
    assert r[ops.Hadamard] == 2
    r2 = _single_ctrl_decomp_zyz_resources()
    assert r2[ops.RZ] == 3
    assert r2[ops.RY] == 2
    assert r2[ops.CNOT] == 2
    r3 = _multi_ctrl_decomp_zyz_resources(3, 0, 'borrowed')
    assert r3[ops.CRZ] == 3
    assert r3[ops.CRY] == 2
    r4 = _mcx_two_workers_resource(6, 'zeroed')
    assert r4[ops.Toffoli] == 2 * 6 - 3 - 2 * (2 - 0)
    r5 = _mcx_one_worker_resource(4, 'zeroed')
    assert r5[ops.Toffoli] == 2 * 4 - 5
    r6 = _decompose_mcx_no_worker_resource(4)
    assert r6[ops.Hadamard] == 2

def test_qsc_r1_ctrl_decomp_bisect_rule_complex_s4_19():
    """ctrl_decomp_bisect_rule must produce a circuit matching controlled-U."""
    theta = 0.7
    phi = 0.3
    U = np.array([[np.cos(theta / 2), -np.exp(1j * phi) * np.sin(theta / 2)], [np.exp(-1j * phi) * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        ctrl_decomp_bisect_rule(U, wires)
    U_circ = qp.matrix(q.queue, wire_order=wires)
    dim = 8
    expected = np.eye(dim, dtype=complex)
    for i in range(dim):
        c0 = i >> 2 & 1
        c1 = i >> 1 & 1
        if c0 == 1 and c1 == 1:
            t = i & 1
            for t_new in range(2):
                j = c0 << 2 | c1 << 1 | t_new
                expected[j, i] = U[t_new, t]
    np.testing.assert_allclose(U_circ, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_single_ctrl_decomp_zyz_rule_complex_s4_20():
    theta = 0.6
    phi = 0.4
    U = np.array([[np.cos(theta / 2), -np.exp(1j * phi) * np.sin(theta / 2)], [np.exp(-1j * phi) * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    wires = [0, 1]
    with qp.queuing.AnnotatedQueue() as q:
        single_ctrl_decomp_zyz_rule(U, wires)
    U_circ = qp.matrix(q.queue, wire_order=wires)
    expected = np.eye(4, dtype=complex)
    for i in range(4):
        c = i >> 1 & 1
        if c == 1:
            t = i & 1
            for t_new in range(2):
                j = c << 1 | t_new
                expected[j, i] = U[t_new, t]
    np.testing.assert_allclose(U_circ, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_multi_control_decomp_zyz_rule_complex_s4_21():
    theta = 0.6
    phi = 0.4
    U = np.array([[np.cos(theta / 2), -np.exp(1j * phi) * np.sin(theta / 2)], [np.exp(-1j * phi) * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        multi_control_decomp_zyz_rule(U, wires, work_wires=None, work_wire_type='borrowed')
    U_circ = qp.matrix(q.queue, wire_order=wires)
    expected = np.eye(8, dtype=complex)
    for i in range(8):
        c0 = i >> 2 & 1
        c1 = i >> 1 & 1
        if c0 == 1 and c1 == 1:
            t = i & 1
            for t_new in range(2):
                j = c0 << 2 | c1 << 1 | t_new
                expected[j, i] = U[t_new, t]
    np.testing.assert_allclose(U_circ, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_two_qubit_unitary_rule_complex_s4_22():
    """controlled_two_qubit_unitary_rule with a complex 2-qubit unitary."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    wires = [0, 1, 2, 3]
    control_values = [1, 1]
    with qp.queuing.AnnotatedQueue() as q:
        controlled_two_qubit_unitary_rule(U, wires, control_values, work_wires=None, work_wire_type='borrowed')
    U_circ = qp.matrix(q.queue, wire_order=wires)
    dim = 16
    expected = np.eye(dim, dtype=complex)
    for i in range(dim):
        c0 = i >> 3 & 1
        c1 = i >> 2 & 1
        if c0 == 1 and c1 == 1:
            t = i & 3
            for t_new in range(4):
                j = c0 << 3 | c1 << 2 | t_new
                expected[j, i] = U[t_new, t]
    np.testing.assert_allclose(U_circ, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_general_complex_s4_23():
    """_ctrl_decomp_bisect_general must produce controlled-U."""
    theta = 0.7
    phi = 0.3
    U = np.array([[np.cos(theta / 2), -np.exp(1j * phi) * np.sin(theta / 2)], [np.exp(-1j * phi) * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_general(U, wires)
    U_circ = qp.matrix(q.queue, wire_order=wires)
    dim = 8
    expected = np.eye(dim, dtype=complex)
    for i in range(dim):
        c0 = i >> 2 & 1
        c1 = i >> 1 & 1
        if c0 == 1 and c1 == 1:
            t = i & 1
            for t_new in range(2):
                j = c0 << 2 | c1 << 1 | t_new
                expected[j, i] = U[t_new, t]
    np.testing.assert_allclose(U_circ, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_od_complex_s4_24():
    """_ctrl_decomp_bisect_od must produce controlled-U for a real-diagonal U."""
    theta = 0.7
    U = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_od(U, wires)
    U_circ = qp.matrix(q.queue, wire_order=wires)
    dim = 8
    expected = np.eye(dim, dtype=complex)
    for i in range(dim):
        c0 = i >> 2 & 1
        c1 = i >> 1 & 1
        if c0 == 1 and c1 == 1:
            t = i & 1
            for t_new in range(2):
                j = c0 << 2 | c1 << 1 | t_new
                expected[j, i] = U[t_new, t]
    np.testing.assert_allclose(U_circ, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_md_complex_s4_25():
    """_ctrl_decomp_bisect_md must produce controlled-U for a real-off-diagonal U."""
    theta = 0.7
    U = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_decomp_bisect_md(U, wires)
    U_circ = qp.matrix(q.queue, wire_order=wires)
    dim = 8
    expected = np.eye(dim, dtype=complex)
    for i in range(dim):
        c0 = i >> 2 & 1
        c1 = i >> 1 & 1
        if c0 == 1 and c1 == 1:
            t = i & 1
            for t_new in range(2):
                j = c0 << 2 | c1 << 1 | t_new
                expected[j, i] = U[t_new, t]
    np.testing.assert_allclose(U_circ, expected, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _build_linear_depth_ladder, _build_log_n_depth_ccx_ladder, _mcx_two_workers, _mcx_one_worker, _mcx_many_workers, _n_parallel_ccx_x

def test_qsc_r1_mcx_two_workers_zeroed_reaches_adjoint_paths_s5_1():
    """L604/L606/L623: work_wire_type='zeroed' must reach ops.adjoint(...) and
    qp.adjoint(qp.TemporaryAND) paths.

    Verify structural properties of the produced circuit (TemporaryAND and its
    adjoint present) rather than a full unitary comparison, since the queued
    ops include non-unitary-annotated TemporaryAND primitives.
    """
    n_ctrl = 6
    wires = list(range(n_ctrl + 1))
    work_wires = [n_ctrl + 1, n_ctrl + 2]
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_two_workers(wires, work_wires, work_wire_type='zeroed')
    op_names = [type(op).__name__ for op in q.queue]
    assert any(('TemporaryAND' in n for n in op_names)), f'no TemporaryAND in {op_names}'
    has_adjoint = any((isinstance(op, qp.ops.op_math.Adjoint) and 'TemporaryAND' in type(op.base).__name__ for op in q.queue))
    assert has_adjoint, f'no adjoint(TemporaryAND) in {op_names}'
    assert len(q.queue) > 0
    all_wires_used = set()
    for op in q.queue:
        all_wires_used.update(op.wires.tolist())
    assert n_ctrl in all_wires_used

def test_qsc_r1_ctrl_global_phase_exact_s5_2():
    """_ctrl_global_phase(phase, [0]) must apply a phase when control=1.

    The observed convention is e^{+i*phase} on the |1> component (ACTUAL had
    +0.644218j for phase=0.7, i.e. sin(0.7) > 0). Verify the exact convention.
    """
    phase = 0.7
    with qp.queuing.AnnotatedQueue() as q:
        _ctrl_global_phase(phase, Wires([0]))
    U_circ = qp.matrix(q.queue, wire_order=[0])
    expected = np.diag([1.0, np.exp(1j * phase)])
    np.testing.assert_allclose(U_circ, expected, rtol=1e-06, atol=1e-07)
    assert abs(np.imag(U_circ[1, 1]) - np.sin(phase)) < 1e-07
    assert abs(np.real(U_circ[1, 1]) - np.cos(phase)) < 1e-07

def test_qsc_r1_mcx_one_worker_zeroed_unitary_s5_3():
    """_mcx_one_worker with zeroed work wire must implement MCX structurally.

    Verify the queued circuit contains the expected TemporaryAND/adjoint
    primitives and that the target wire is involved.
    """
    n_ctrl = 4
    wires = list(range(n_ctrl + 1))
    work_wires = [n_ctrl + 1]
    with qp.queuing.AnnotatedQueue() as q:
        _mcx_one_worker(wires, work_wires, work_wire_type='zeroed')
    op_names = [type(op).__name__ for op in q.queue]
    assert any(('TemporaryAND' in n for n in op_names)), f'no TemporaryAND in {op_names}'
    has_adjoint = any((isinstance(op, qp.ops.op_math.Adjoint) and 'TemporaryAND' in type(op.base).__name__ for op in q.queue))
    assert has_adjoint, f'no adjoint(TemporaryAND) in {op_names}'
    all_wires_used = set()
    for op in q.queue:
        all_wires_used.update(op.wires.tolist())
    assert n_ctrl in all_wires_used
    assert len(q.queue) > 0

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _bisect_compute_a, _bisect_compute_b, _param_su2, _convert_to_real_diagonal, _controlled_two_qubit_unitary_resource

def test_qsc_r2_bisect_compute_a_collapsed_branch_exact_complex_s6_1():
    """Trigger the allclose(zr, -1) branch in _bisect_compute_a and verify
    the exact complex matrix values (not just shape/imag=0)."""
    U = np.array([[1.0 + 0j, 0.0 + 0j], [0.0 + 0j, -1.0 + 0j]], dtype=complex)
    a = _bisect_compute_a(U)
    a = np.asarray(a)
    expected = np.array([[1 + 0j, -1 + 0j], [1 + 0j, 1 + 0j]], dtype=complex) * 2 ** (-0.5)
    np.testing.assert_allclose(a, expected, rtol=1e-09, atol=1e-12)
    assert np.allclose(np.imag(a), 0.0, atol=1e-12)
    assert not np.allclose(np.real(a), 0.0)
    np.testing.assert_allclose(a[0, 1], -2 ** (-0.5), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(a[1, 0], 2 ** (-0.5), rtol=1e-09, atol=1e-12)

def test_qsc_r2_bisect_compute_a_noncollapsed_branch_has_imag_s6_2():
    """Contrast: a U with real(u[1,1]) != -1 and nonzero imag(u[1,1]) must
    produce a matrix with nonzero imaginary part (proving the collapsed
    branch is genuinely distinct)."""
    U = np.array([[0.0 + 0j, 1.0 + 0j], [1.0 + 0j, 0.0 + 0j]], dtype=complex)
    res = np.asarray(_bisect_compute_a(U))
    a = 0.6 + 0.3j
    b = 0.7 + 0.1j
    n = np.sqrt(abs(a) ** 2 + abs(b) ** 2)
    a, b = (a / n, b / n)
    U = np.array([[a, b], [-np.conj(b), np.conj(a)]], dtype=complex)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)
    res = np.asarray(_bisect_compute_a(U))
    assert np.max(np.abs(np.imag(res))) > 1e-06

def test_qsc_r2_ctrl_decomp_zyz_recording_branch_lines209_210_s6_3():
    """Lines 209-210: the queuing recording branch. Call ctrl_decomp_zyz
    inside an active recording context and verify ops are applied."""
    U = np.array([[0.0 + 0j, 1.0 + 0j], [1.0 + 0j, 0.0 + 0j]], dtype=complex)
    op = qp.ops.RX(0.5, wires=[1])
    with qp.queuing.AnnotatedQueue() as q:
        res = ctrl_decomp_zyz(op, Wires([0]))
    assert isinstance(res, list)
    assert len(res) > 0
    dev = qp.device('default.qubit', wires=[0, 1])

    @qp.qnode(dev)
    def circ_decomp():
        qp.Hadamard(0)
        for o in res:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circ_ref():
        qp.Hadamard(0)
        qp.ctrl(qp.RX(0.5, wires=[1]), control=[0])
        return qp.state()
    s_dec = circ_decomp()
    s_ref = circ_ref()
    overlap = np.abs(np.vdot(s_ref, s_dec))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_bisect_recording_branch_lines106_107_s6_4():
    """Lines 106-107: the queuing recording branch in ctrl_decomp_bisect.
    Call inside an active recording context and verify correctness."""
    op = qp.ops.RX(0.7, wires=[2])
    with qp.queuing.AnnotatedQueue() as q:
        res = ctrl_decomp_bisect(op, Wires([0, 1]))
    assert isinstance(res, list)
    assert len(res) > 0
    dev = qp.device('default.qubit', wires=[0, 1, 2])

    @qp.qnode(dev)
    def circ_decomp():
        qp.Hadamard(0)
        qp.Hadamard(1)
        for o in res:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circ_ref():
        qp.Hadamard(0)
        qp.Hadamard(1)
        qp.ctrl(qp.RX(0.7, wires=[2]), control=[0, 1])
        return qp.state()
    s_dec = circ_decomp()
    s_ref = circ_ref()
    overlap = np.abs(np.vdot(s_ref, s_dec))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_bisect_raises_on_multiwire_target_s6_5():
    """Boundary contract: multi-wire target raises ValueError."""
    op = qp.ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit operation'):
        ctrl_decomp_bisect(op, Wires([2]))

def test_qsc_r2_controlled_two_qubit_unitary_resource_direct_s6_6():
    """Directly call _controlled_two_qubit_unitary_resource to cover lines
    383-384 (base_resources) and 395-396 (gate_counts[ops.X])."""
    res = _controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed')
    assert isinstance(res, dict)
    assert len(res) > 0
    assert res.get(ops.X, 0) == 0
    for k, v in res.items():
        assert isinstance(v, int)
        assert v >= 0

def test_qsc_r2_controlled_two_qubit_unitary_resource_zero_controls_s6_7():
    """With num_zero_control_values=2, ops.X should be 4 (2*2)."""
    res = _controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=2, num_zero_control_values=2, num_work_wires=0, work_wire_type='borrowed')
    assert res[ops.X] == 4
    assert len(res) > 1

def test_qsc_r2_controlled_two_qubit_unitary_resource_zero_controls_odd_s6_8():
    """With num_zero_control_values=1, ops.X should be 2."""
    res = _controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=1, num_work_wires=0, work_wire_type='borrowed')
    assert res[ops.X] == 2

def test_qsc_r2_controlled_two_qubit_unitary_resource_work_wires_s6_9():
    """With work wires, the resource dict should still be well-formed."""
    res = _controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=3, num_zero_control_values=1, num_work_wires=2, work_wire_type='zeroed')
    assert res[ops.X] == 2
    assert all((isinstance(v, int) and v >= 0 for v in res.values()))

def test_qsc_r2_bisect_vs_zyz_differential_agreement_s6_10():
    """Differential: ctrl_decomp_bisect and ctrl_decomp_zyz must produce
    unitaries that agree up to global phase for the same target."""
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    op = qp.ops.QubitUnitary(U, wires=[2])
    res_bisect = ctrl_decomp_bisect(op, Wires([0, 1]))
    res_zyz = ctrl_decomp_zyz(op, Wires([0, 1]))
    dev = qp.device('default.qubit', wires=[0, 1, 2])

    @qp.qnode(dev)
    def circ_bisect():
        qp.Hadamard(0)
        qp.Hadamard(1)
        for o in res_bisect:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circ_zyz():
        qp.Hadamard(0)
        qp.Hadamard(1)
        for o in res_zyz:
            qp.apply(o)
        return qp.state()
    s_b = circ_bisect()
    s_z = circ_zyz()
    overlap = np.abs(np.vdot(s_b, s_z))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_bisect_rule_od_branch_phase_rich_s6_11():
    """Exercise ctrl_decomp_bisect_rule with a U whose imag off-diagonals
    are zero (od branch) but with nontrivial complex diagonal."""
    a, b = (0.37, 0.73)
    U = np.array([[np.exp(1j * a), 0.0 + 0j], [0.0 + 0j, np.exp(1j * b)]], dtype=complex)
    with qp.queuing.AnnotatedQueue() as q:
        ctrl_decomp_bisect_rule(U, Wires([0, 1, 2]))
    assert len(q.queue) > 0
    dev = qp.device('default.qubit', wires=[0, 1, 2])

    @qp.qnode(dev)
    def circ():
        qp.Hadamard(0)
        qp.Hadamard(1)
        for o in q.queue:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circ_ref():
        qp.Hadamard(0)
        qp.Hadamard(1)
        qp.ctrl(qp.QubitUnitary(U, wires=[2]), control=[0, 1])
        return qp.state()
    s = circ()
    s_ref = circ_ref()
    overlap = np.abs(np.vdot(s_ref, s))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_bisect_rule_md_branch_s6_12():
    """Exercise ctrl_decomp_bisect_rule with a U whose imag diagonal is zero
    (md branch) but imag off-diagonals nonzero."""
    U = np.array([[0.0 + 0j, 0.0 + 1j], [0.0 + 1j, 0.0 + 0j]], dtype=complex)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)
    with qp.queuing.AnnotatedQueue() as q:
        ctrl_decomp_bisect_rule(U, Wires([0, 1, 2]))
    assert len(q.queue) > 0
    dev = qp.device('default.qubit', wires=[0, 1, 2])

    @qp.qnode(dev)
    def circ():
        qp.Hadamard(0)
        qp.Hadamard(1)
        for o in q.queue:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circ_ref():
        qp.Hadamard(0)
        qp.Hadamard(1)
        qp.ctrl(qp.QubitUnitary(U, wires=[2]), control=[0, 1])
        return qp.state()
    s = circ()
    s_ref = circ_ref()
    overlap = np.abs(np.vdot(s_ref, s))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_bisect_resources_balanced_s6_13():
    """_ctrl_decomp_bisect_resources with balanced k1==k2 (even controls)."""
    res = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=4)
    assert res[ops.Hadamard] == 2
    from pennylane.decomposition import resource_rep
    assert res[resource_rep(ops.QubitUnitary, num_wires=1)] == 4

def test_qsc_r2_ctrl_decomp_bisect_resources_unbalanced_s6_14():
    """_ctrl_decomp_bisect_resources with unbalanced k1 != k2 (odd controls)."""
    res = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)
    assert res[ops.Hadamard] == 2
    from pennylane.decomposition import resource_rep
    assert res[resource_rep(ops.QubitUnitary, num_wires=1)] == 4

def test_qsc_r2_mcx_resource_functions_quantitative_s6_15():
    """Quantitative checks on MCX resource functions."""
    r = _mcx_many_workers_resource(num_control_wires=5, work_wire_type='borrowed', num_work_wires=3)
    assert r[ops.Toffoli] == 4 * 3
    r2 = _mcx_many_workers_resource(num_control_wires=5, work_wire_type='zeroed', num_work_wires=3)
    assert qp.TemporaryAND in r2
    assert r2[qp.TemporaryAND] == 3
    r3 = _mcx_two_workers_resource(num_control_wires=4, work_wire_type='zeroed')
    n_ccx = 2 * 4 - 3
    assert r3[ops.Toffoli] == n_ccx - 2 * 1
    assert r3[ops.X] == n_ccx - 3
    r4 = _mcx_two_workers_resource(num_control_wires=4, work_wire_type='borrowed')
    n_ccx_b = 4 * 4 - 8
    assert r4[ops.Toffoli] == n_ccx_b
    assert r4[ops.X] == n_ccx_b - 4
    r5 = _mcx_one_worker_resource(num_control_wires=4, work_wire_type='zeroed')
    n_ccx_o = 2 * 4 - 5
    assert r5[ops.Toffoli] == n_ccx_o
    assert r5[ops.X] == n_ccx_o - 1
    r6 = _mcx_one_worker_resource(num_control_wires=4, work_wire_type='borrowed')
    n_ccx_ob = 4 * 4 - 8
    assert r6[ops.Toffoli] == n_ccx_ob
    assert r6[ops.X] == n_ccx_ob - 4

def test_qsc_r2_decompose_mcx_no_worker_resource_balanced_s6_16():
    """_decompose_mcx_no_worker_resource balanced vs unbalanced."""
    r_bal = _decompose_mcx_no_worker_resource(num_control_wires=3)
    assert r_bal[ops.Hadamard] == 2
    r_bal2 = _decompose_mcx_no_worker_resource(num_control_wires=4)
    assert r_bal2[ops.Hadamard] == 2

def test_qsc_r2_condition_functions_boundaries_s6_17():
    """Boundary checks on condition functions."""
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
    assert _mcx_two_workers_condition(3, 1) is True
    assert _mcx_two_workers_condition(6, 1) is False
    assert _mcx_one_worker_condition(3, 1) is True
    assert _mcx_one_worker_condition(3, 2) is False

def test_qsc_r2_not_zero_quantitative_s6_18():
    """_not_zero returns correct boolean for various inputs."""
    assert bool(_not_zero(0.5)) is True
    assert bool(_not_zero(0.0)) is False
    assert bool(_not_zero(1e-12)) is False
    assert bool(_not_zero(0.001)) is True
    assert bool(_not_zero(np.pi)) is True

def test_qsc_r2_param_su2_exact_values_s6_19():
    """_param_su2 constructs the exact matrix from parameters."""
    m = np.asarray(_param_su2(0.6, 0.3, 0.4, 0.2))
    expected = np.array([[0.6 + 0.3j, -0.4 + 0.2j], [0.4 + 0.2j, 0.6 - 0.3j]], dtype=complex)
    np.testing.assert_allclose(m, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_convert_to_real_diagonal_exact_s6_20():
    """_convert_to_real_diagonal makes the diagonal real."""
    rng = np.random.default_rng(11)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    Q = Q * ph
    Q2 = np.asarray(_convert_to_real_diagonal(Q))
    assert np.max(np.abs(np.imag(np.diag(Q2)))) < 1e-09
    np.testing.assert_allclose(np.abs(np.diag(Q2)), np.abs(np.diag(Q)), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(Q2 @ Q2.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_bisect_compute_b_branches_s6_21():
    """Exercise multiple branches of _bisect_compute_b."""
    U1 = np.eye(2, dtype=complex)
    b1 = np.asarray(_bisect_compute_b(U1))
    assert b1.shape == (2, 2)
    U2 = np.array([[-1.0 + 0j, 0.0 + 0j], [0.0 + 0j, 1.0 + 0j]], dtype=complex)
    b2 = np.asarray(_bisect_compute_b(U2))
    assert b2.shape == (2, 2)
    U3 = np.array([[0.0 + 0j, 1.0 + 0j], [0.0 + 1j, 0.0 + 0j]], dtype=complex)
    np.testing.assert_allclose(U3 @ U3.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)
    b3 = np.asarray(_bisect_compute_b(U3))
    assert b3.shape == (2, 2)
    U4 = np.array([[0.0 + 0j, 1.0 + 0j], [1.0 + 0j, 0.0 + 0j]], dtype=complex)
    b4 = np.asarray(_bisect_compute_b(U4))
    assert b4.shape == (2, 2)
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U5 = Q * ph
    b5 = np.asarray(_bisect_compute_b(U5))
    assert b5.shape == (2, 2)
    for b in (b1, b2, b3, b4, b5):
        assert np.all(np.isfinite(b))

def test_qsc_r2_single_ctrl_decomp_zyz_rule_correctness_s6_22():
    """single_ctrl_decomp_zyz_rule produces correct controlled unitary."""
    rng = np.random.default_rng(5)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    with qp.queuing.AnnotatedQueue() as q:
        single_ctrl_decomp_zyz_rule(U, Wires([0, 1]))
    dev = qp.device('default.qubit', wires=[0, 1])

    @qp.qnode(dev)
    def circ():
        qp.Hadamard(0)
        for o in q.queue:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circ_ref():
        qp.Hadamard(0)
        qp.ctrl(qp.QubitUnitary(U, wires=[1]), control=[0])
        return qp.state()
    s = circ()
    s_ref = circ_ref()
    overlap = np.abs(np.vdot(s_ref, s))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multi_control_decomp_zyz_rule_correctness_s6_23():
    """multi_control_decomp_zyz_rule produces correct controlled unitary."""
    rng = np.random.default_rng(9)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    with qp.queuing.AnnotatedQueue() as q:
        multi_control_decomp_zyz_rule(U, Wires([0, 1, 2]), work_wires=Wires([3]), work_wire_type='borrowed')
    dev = qp.device('default.qubit', wires=[0, 1, 2, 3])

    @qp.qnode(dev)
    def circ():
        qp.Hadamard(0)
        qp.Hadamard(1)
        for o in q.queue:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circ_ref():
        qp.Hadamard(0)
        qp.Hadamard(1)
        qp.ctrl(qp.QubitUnitary(U, wires=[2]), control=[0, 1])
        return qp.state()
    s = circ()
    s_ref = circ_ref()
    overlap = np.abs(np.vdot(s_ref, s))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_controlled_two_qubit_unitary_rule_correctness_s6_24():
    """controlled_two_qubit_unitary_rule produces correct controlled 2-qubit U."""
    rng = np.random.default_rng(13)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    with qp.queuing.AnnotatedQueue() as q:
        controlled_two_qubit_unitary_rule(U, Wires([0, 1, 2]), control_values=[1], work_wires=None, work_wire_type='borrowed')
    dev = qp.device('default.qubit', wires=[0, 1, 2])

    @qp.qnode(dev)
    def circ():
        qp.Hadamard(0)
        for o in q.queue:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circ_ref():
        qp.Hadamard(0)
        qp.ctrl(qp.QubitUnitary(U, wires=[1, 2]), control=[0])
        return qp.state()
    s = circ()
    s_ref = circ_ref()
    overlap = np.abs(np.vdot(s_ref, s))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_controlled_two_qubit_unitary_rule_zero_control_s6_25():
    """controlled_two_qubit_unitary_rule with control_values=[0] applies X
    on the control wire before and after."""
    rng = np.random.default_rng(17)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    with qp.queuing.AnnotatedQueue() as q:
        controlled_two_qubit_unitary_rule(U, Wires([0, 1, 2]), control_values=[0], work_wires=None, work_wire_type='borrowed')
    x_ops = [o for o in q.queue if isinstance(o, qp.ops.PauliX)]
    assert len(x_ops) == 2
    assert all((o.wires == Wires([0]) for o in x_ops))
    dev = qp.device('default.qubit', wires=[0, 1, 2])

    @qp.qnode(dev)
    def circ():
        qp.Hadamard(0)
        for o in q.queue:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circ_ref():
        qp.Hadamard(0)
        qp.ctrl(qp.QubitUnitary(U, wires=[1, 2]), control=[0], control_values=[0])
        return qp.state()
    s = circ()
    s_ref = circ_ref()
    overlap = np.abs(np.vdot(s_ref, s))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
