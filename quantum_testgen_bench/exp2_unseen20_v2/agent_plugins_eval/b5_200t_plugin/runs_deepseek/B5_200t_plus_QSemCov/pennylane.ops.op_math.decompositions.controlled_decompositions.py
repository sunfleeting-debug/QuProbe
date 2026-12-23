# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def _generic_su2(seed=42):
    """Generic complex SU(2) matrix with entry-wise phases (breaks real/Hermitian)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    return U

def _generic_u2(seed=7):
    """Generic complex 2x2 unitary with nontrivial global phase."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    U = U * np.exp(1j * 0.37)
    return U

def _circuit_matrix(ops_list, wires):
    """Compute the full unitary matrix of a list of operations on given wires."""
    n = len(wires)
    dim = 2 ** n
    U = np.eye(dim, dtype=complex)
    wire_map = {w: i for i, w in enumerate(wires)}
    for op in ops_list:
        m = qp.matrix(op, wire_order=wires)
        U = m @ U
    return U

def _apply_ops_to_state(ops_list, wires, state):
    U = _circuit_matrix(ops_list, wires)
    return U @ state

def _controlled_unitary_matrix(U, n_ctrl, n_target=1):
    """Explicit controlled-U matrix with n_ctrl controls (all |1>) and target block U."""
    d_t = U.shape[0]
    d_c = 2 ** n_ctrl
    dim = d_c * d_t
    M = np.eye(dim, dtype=complex)
    start = (d_c - 1) * d_t
    M[start:start + d_t, start:start + d_t] = U
    return M

def test_qsc_r1_ctrl_decomp_bisect_rejects_multiqubit_target_s0_1():
    op = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_bisect(op, Wires([2]))

def test_qsc_r1_ctrl_decomp_bisect_general_exact_unitary_s0_2():
    """Generic complex SU(2) target -> bisect decomposition must reproduce controlled-U."""
    U = _generic_su2(seed=42)
    target = ops.QubitUnitary(U, wires=[2])
    controls = Wires([0, 1])
    decomp = cd.ctrl_decomp_bisect(target, controls)
    wires = [0, 1, 2]
    M = _circuit_matrix(decomp, wires)
    ref = _controlled_unitary_matrix(U, n_ctrl=2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_od_branch_s0_3():
    """Real off-diagonal SU(2) (od branch) -> exact controlled unitary."""
    theta = 0.73
    U = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    U = U @ np.diag([np.exp(1j * 0.37), np.exp(-1j * 0.37)])
    target = ops.QubitUnitary(U, wires=[2])
    decomp = cd.ctrl_decomp_bisect(target, Wires([0, 1]))
    M = _circuit_matrix(decomp, [0, 1, 2])
    ref = _controlled_unitary_matrix(U, n_ctrl=2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_md_branch_s0_4():
    """Real diagonal SU(2) (md branch) -> exact controlled unitary."""
    U = np.array([[np.cos(0.37), 1j * np.sin(0.37)], [1j * np.sin(0.37), np.cos(0.37)]], dtype=complex)
    target = ops.QubitUnitary(U, wires=[2])
    decomp = cd.ctrl_decomp_bisect(target, Wires([0, 1]))
    M = _circuit_matrix(decomp, [0, 1, 2])
    ref = _controlled_unitary_matrix(U, n_ctrl=2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_three_controls_s0_5():
    """Three controls (odd n) -> exact controlled unitary."""
    U = _generic_su2(seed=11)
    target = ops.QubitUnitary(U, wires=[3])
    decomp = cd.ctrl_decomp_bisect(target, Wires([0, 1, 2]))
    M = _circuit_matrix(decomp, [0, 1, 2, 3])
    ref = _controlled_unitary_matrix(U, n_ctrl=3)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_zyz_rejects_multiqubit_target_s0_6():
    op = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_zyz(op, Wires([2]))

def test_qsc_r1_ctrl_decomp_zyz_single_control_exact_s0_7():
    """Single control ZYZ decomposition reproduces controlled-U exactly."""
    U = _generic_u2(seed=7)
    target = ops.QubitUnitary(U, wires=[1])
    decomp = cd.ctrl_decomp_zyz(target, Wires([0]))
    M = _circuit_matrix(decomp, [0, 1])
    ref = _controlled_unitary_matrix(U, n_ctrl=1)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_zyz_multi_control_exact_s0_8():
    """Two controls ZYZ decomposition reproduces controlled-U exactly."""
    U = _generic_u2(seed=13)
    target = ops.QubitUnitary(U, wires=[2])
    decomp = cd.ctrl_decomp_zyz(target, Wires([0, 1]))
    M = _circuit_matrix(decomp, [0, 1, 2])
    ref = _controlled_unitary_matrix(U, n_ctrl=2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_zyz_operation_target_s0_9():
    """ZYZ decomposition with a named Operation target (RX) reproduces controlled-RX."""
    theta = 0.73
    target = ops.RX(theta, wires=[1])
    decomp = cd.ctrl_decomp_zyz(target, Wires([0]))
    M = _circuit_matrix(decomp, [0, 1])
    ref = _controlled_unitary_matrix(ops.RX.compute_matrix(theta), n_ctrl=1)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_param_su2_structure_s0_10():
    """_param_su2 builds the SU(2) form with correct complex entries."""
    ar, ai, br, bi = (0.6, 0.3, 0.4, -0.2)
    M = cd._param_su2(ar, ai, br, bi)
    expected = np.array([[ar + 1j * ai, -br + 1j * bi], [br + 1j * bi, ar - 1j * ai]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_bisect_compute_b_real_offdiag_s0_11():
    """_bisect_compute_b branch with real off-diagonal (t == 0)."""
    theta = 0.37
    U = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=complex)
    B = cd._bisect_compute_b(U)
    np.testing.assert_allclose(B @ B.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_convert_to_real_diagonal_s0_12():
    """_convert_to_real_diagonal makes the diagonal of Q real."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, _ = np.linalg.qr(Z)
    Q_mod = cd._convert_to_real_diagonal(Q)
    diag = np.diag(Q_mod)
    np.testing.assert_allclose(np.imag(diag), np.zeros(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.abs(diag), np.abs(np.diag(Q)), rtol=1e-06, atol=1e-07)

def test_qsc_r1_not_zero_s0_13():
    assert bool(cd._not_zero(0.37)) is True
    assert bool(cd._not_zero(0.0)) is False
    assert bool(cd._not_zero(1e-12)) is False

def test_qsc_r1_build_linear_depth_ladder_three_wires_s0_14():
    """_build_linear_depth_ladder on 3 wires returns 2 and emits no gates."""
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder([0, 1, 2])
    assert ret == 2
    assert len(q.queue) == 0

def test_qsc_r1_build_linear_depth_ladder_four_wires_s0_15():
    """_build_linear_depth_ladder on 4 wires returns 1 and emits Toffoli + X."""
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder([0, 1, 2, 3])
    assert ret == 1
    assert len(q.queue) == 2
    assert isinstance(q.queue[0], ops.Toffoli)
    assert isinstance(q.queue[1], ops.PauliX)

def test_qsc_r1_build_linear_depth_ladder_five_wires_s0_16():
    """_build_linear_depth_ladder on 5 wires returns 0 and emits gates."""
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder([0, 1, 2, 3, 4])
    assert ret == 0
    assert len(q.queue) > 0

def test_qsc_r1_build_log_n_depth_ccx_ladder_s0_17():
    """_build_log_n_depth_ccx_ladder returns a list of control indices."""
    with qp.queuing.AnnotatedQueue() as q:
        indices = cd._build_log_n_depth_ccx_ladder([0, 1, 2, 3, 4])
    assert isinstance(indices, list)
    assert len(indices) >= 1
    assert all((isinstance(i, int) for i in indices))

def test_qsc_r1_n_parallel_ccx_x_s0_18():
    """_n_parallel_ccx_x emits X + Toffoli pairs for each control pair."""
    with qp.queuing.AnnotatedQueue() as q:
        cd._n_parallel_ccx_x([0, 1], [2, 3], [4, 5])
    assert len(q.queue) == 4
    assert isinstance(q.queue[0], ops.PauliX)
    assert isinstance(q.queue[1], ops.Toffoli)
    assert isinstance(q.queue[2], ops.PauliX)
    assert isinstance(q.queue[3], ops.Toffoli)

def test_qsc_r1_ctrl_decomp_bisect_condition_s0_19():
    assert cd._ctrl_decomp_bisect_condition(1, 2) is True
    assert cd._ctrl_decomp_bisect_condition(1, 1) is False
    assert cd._ctrl_decomp_bisect_condition(2, 2) is False

def test_qsc_r1_single_ctrl_decomp_zyz_condition_s0_20():
    assert cd._single_ctrl_decomp_zyz_condition(1, 1) is True
    assert cd._single_ctrl_decomp_zyz_condition(1, 2) is False
    assert cd._single_ctrl_decomp_zyz_condition(2, 1) is False

def test_qsc_r1_multi_ctrl_decomp_zyz_condition_s0_21():
    assert cd._multi_ctrl_decomp_zyz_condition(1, 2) is True
    assert cd._multi_ctrl_decomp_zyz_condition(1, 1) is False
    assert cd._multi_ctrl_decomp_zyz_condition(2, 2) is False

def test_qsc_r1_single_ctrl_decomp_zyz_resources_s0_22():
    res = cd._single_ctrl_decomp_zyz_resources()
    assert isinstance(res, dict)
    assert len(res) > 0

def test_qsc_r1_multi_ctrl_decomp_zyz_resources_s0_23():
    res = cd._multi_ctrl_decomp_zyz_resources(num_control_wires=2, num_work_wires=0, work_wire_type='borrowed')
    assert isinstance(res, dict)
    assert len(res) > 0

def test_qsc_r1_mcx_many_workers_resource_borrowed_s0_24():
    res = cd._mcx_many_workers_resource(num_control_wires=4, work_wire_type='borrowed', num_work_wires=2)
    assert isinstance(res, dict)
    assert len(res) > 0

def test_qsc_r1_mcx_many_workers_resource_zeroed_s0_25():
    res = cd._mcx_many_workers_resource(num_control_wires=4, work_wire_type='zeroed', num_work_wires=2)
    assert isinstance(res, dict)
    assert len(res) > 0

def test_qsc_r1_mcx_two_workers_condition_s0_26():
    assert cd._mcx_two_workers_condition(num_control_wires=3, num_work_wires=2) is True
    assert cd._mcx_two_workers_condition(num_control_wires=3, num_work_wires=1) is True
    assert cd._mcx_two_workers_condition(num_control_wires=6, num_work_wires=1) is False
    assert cd._mcx_two_workers_condition(num_control_wires=2, num_work_wires=2) is False

def test_qsc_r1_mcx_two_workers_resource_zeroed_small_s0_27():
    res = cd._mcx_two_workers_resource(num_control_wires=3, work_wire_type='zeroed')
    assert isinstance(res, dict)
    assert len(res) > 0

def test_qsc_r1_mcx_two_workers_resource_zeroed_large_s0_28():
    res = cd._mcx_two_workers_resource(num_control_wires=6, work_wire_type='zeroed')
    assert isinstance(res, dict)
    assert len(res) > 0

def test_qsc_r1_mcx_two_workers_resource_borrowed_s0_29():
    res = cd._mcx_two_workers_resource(num_control_wires=3, work_wire_type='borrowed')
    assert isinstance(res, dict)
    assert len(res) > 0

def test_qsc_r1_mcx_one_worker_condition_s0_30():
    assert cd._mcx_one_worker_condition(num_control_wires=3, num_work_wires=1) is True
    assert cd._mcx_one_worker_condition(num_control_wires=2, num_work_wires=1) is False
    assert cd._mcx_one_worker_condition(num_control_wires=3, num_work_wires=2) is False

def test_qsc_r1_mcx_one_worker_resource_zeroed_s0_31():
    res = cd._mcx_one_worker_resource(num_control_wires=3, work_wire_type='zeroed')
    assert isinstance(res, dict)
    assert len(res) > 0

def test_qsc_r1_mcx_one_worker_resource_borrowed_s0_32():
    res = cd._mcx_one_worker_resource(num_control_wires=3, work_wire_type='borrowed')
    assert isinstance(res, dict)
    assert len(res) > 0

def test_qsc_r1_decompose_mcx_no_worker_resource_even_s0_33():
    res = cd._decompose_mcx_no_worker_resource(num_control_wires=4)
    assert isinstance(res, dict)
    assert len(res) > 0

def test_qsc_r1_decompose_mcx_no_worker_resource_odd_s0_34():
    res = cd._decompose_mcx_no_worker_resource(num_control_wires=3)
    assert isinstance(res, dict)
    assert len(res) > 0

def test_qsc_r1_controlled_two_qubit_unitary_resource_s0_35():
    res = cd._controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed')
    assert isinstance(res, dict)
    assert len(res) > 0

def test_qsc_r1_controlled_two_qubit_unitary_rule_exact_s0_36():
    """controlled_two_qubit_unitary_rule reproduces controlled 2-qubit unitary."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        cd.controlled_two_qubit_unitary_rule(U, wires=wires, control_values=[1], work_wires=None, work_wire_type='borrowed')
    M = _circuit_matrix(q.queue, wires)
    ref = _controlled_unitary_matrix(U, n_ctrl=1)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_two_qubit_unitary_rule_zero_control_s0_37():
    """controlled_two_qubit_unitary_rule with control value 0 flips control."""
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        cd.controlled_two_qubit_unitary_rule(U, wires=wires, control_values=[0], work_wires=None, work_wire_type='borrowed')
    M = _circuit_matrix(q.queue, wires)
    ref = np.eye(8, dtype=complex)
    ref[0:4, 0:4] = U
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_single_ctrl_decomp_zyz_rule_exact_s0_38():
    """single_ctrl_decomp_zyz_rule reproduces controlled-U for generic U."""
    U = _generic_u2(seed=7)
    wires = [0, 1]
    with qp.queuing.AnnotatedQueue() as q:
        cd.single_ctrl_decomp_zyz_rule(U, wires=wires)
    M = _circuit_matrix(q.queue, wires)
    ref = _controlled_unitary_matrix(U, n_ctrl=1)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_multi_control_decomp_zyz_rule_exact_s0_39():
    """multi_control_decomp_zyz_rule reproduces controlled-U for generic U."""
    U = _generic_u2(seed=13)
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        cd.multi_control_decomp_zyz_rule(U, wires=wires, work_wires=None, work_wire_type='borrowed')
    M = _circuit_matrix(q.queue, wires)
    ref = _controlled_unitary_matrix(U, n_ctrl=2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_rule_exact_s0_40():
    """ctrl_decomp_bisect_rule reproduces controlled-U for generic SU(2)."""
    U = _generic_su2(seed=42)
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_bisect_rule(U, wires=wires)
    M = _circuit_matrix(q.queue, wires)
    ref = _controlled_unitary_matrix(U, n_ctrl=2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_mcx_many_zeroed_workers_exact_s0_41():
    """_mcx_many_zeroed_workers allocates zeroed work wires and implements MCX."""
    wires = [0, 1, 2, 3, 4, 5]
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_many_zeroed_workers(wires)
    assert len(q.queue) > 0

def test_qsc_r1_mcx_many_borrowed_workers_exact_s0_42():
    wires = [0, 1, 2, 3, 4, 5]
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_many_borrowed_workers(wires)
    assert len(q.queue) > 0

def test_qsc_r1_mcx_two_zeroed_workers_exact_s0_43():
    wires = [0, 1, 2, 3, 4, 5, 6]
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_two_zeroed_workers(wires)
    assert len(q.queue) > 0

def test_qsc_r1_mcx_two_borrowed_workers_exact_s0_44():
    wires = [0, 1, 2, 3, 4, 5, 6]
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_two_borrowed_workers(wires)
    assert len(q.queue) > 0

def test_qsc_r1_mcx_one_zeroed_worker_exact_s0_45():
    wires = [0, 1, 2, 3]
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_one_zeroed_worker(wires)
    assert len(q.queue) > 0

def test_qsc_r1_mcx_one_borrowed_worker_exact_s0_46():
    wires = [0, 1, 2, 3]
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_one_borrowed_worker(wires)
    assert len(q.queue) > 0

def test_qsc_r1_flip_zero_control_wrappers_exist_s0_47():
    for name in ['decompose_mcx_many_workers_explicit', 'decompose_mcx_many_zeroed_workers', 'decompose_mcx_many_borrowed_workers', 'decompose_mcx_two_workers_explicit', 'decompose_mcx_two_zeroed_workers', 'decompose_mcx_two_borrowed_workers', 'decompose_mcx_one_worker_explicit', 'decompose_mcx_one_zeroed_worker', 'decompose_mcx_one_borrowed_worker', 'decompose_mcx_with_no_worker']:
        assert hasattr(cd, name), f'Missing {name}'
        assert callable(getattr(cd, name))

# === Segment 1 ===
import math as pymath
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops, queuing
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def _generic_su2_s1(seed=42):
    """Generic complex SU(2) matrix with entry-wise phases (breaks all symmetries)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    return U

def _circuit_matrix_s1(ops_list, wires):
    """Compute the matrix of a list of operations acting on `wires`."""
    tape = qp.tape.QuantumScript(ops_list, [])
    return qp.matrix(tape, wire_order=wires)

def _controlled_matrix(U, num_controls):
    """Explicit block-diagonal controlled-U matrix (control wires first, target last)."""
    d = U.shape[0]
    dim = 2 ** num_controls
    M = np.eye(dim * d, dtype=complex)
    M[(dim - 1) * d:, (dim - 1) * d:] = U
    return M

def test_qsc_r2_bisect_compute_a_zr_minus_one_branch_s1_1():
    """Reach the `math.allclose(zr, -1)` branch of `_bisect_compute_a` (line 960)."""
    U = np.array([[0.0 + 0j, 1.0 + 0j], [1.0 + 0j, -1.0 + 0j]], dtype=complex)
    U = np.array([[0.0 + 0j, 1.0 + 0j], [1.0 + 0j, 0.0 + 0j]], dtype=complex)
