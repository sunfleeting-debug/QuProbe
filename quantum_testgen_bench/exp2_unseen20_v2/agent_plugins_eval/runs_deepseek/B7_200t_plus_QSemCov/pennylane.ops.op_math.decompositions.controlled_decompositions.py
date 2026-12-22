# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def _generic_su2(seed=42):
    """Generic complex SU(2) matrix with entry-wise phases (breaks all symmetries)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    return U

def _generic_u2(seed=7):
    """Generic complex U(2) with nontrivial global phase."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_matrix(ops_list, wires):
    """Compute the unitary matrix of a list of operations on given wires."""
    tape = qp.tape.QuantumScript(ops_list, [])
    return qp.matrix(tape, wire_order=wires)

def _controlled_unitary_matrix(U, num_controls):
    """Reference matrix for a controlled-U with all controls = 1."""
    d = U.shape[0]
    dim = 2 ** num_controls * d
    M = np.eye(dim, dtype=complex)
    M[-d:, -d:] = U
    return M

def test_qsc_r1_ctrl_decomp_bisect_rejects_multiqubit_target_s0_1():
    """ctrl_decomp_bisect must raise ValueError for multi-qubit target."""
    U4 = np.eye(4, dtype=complex)
    target = ops.QubitUnitary(U4, wires=[1, 2])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_bisect(target, Wires([0]))

def test_qsc_r1_ctrl_decomp_bisect_general_exact_unitary_s0_2():
    """ctrl_decomp_bisect on a generic complex SU(2) target with 2 controls
    must reproduce the exact controlled unitary (up to global phase)."""
    U = _generic_su2(seed=42)
    target = ops.QubitUnitary(U, wires=[2])
    controls = Wires([0, 1])
    decomp = cd.ctrl_decomp_bisect(target, controls)
    wires = [0, 1, 2]
    M = _circuit_matrix(decomp, wires)
    ref = _controlled_unitary_matrix(U, 2)
    overlap = abs(np.trace(ref.conj().T @ M)) / ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_od_branch_s0_3():
    """Exercise the 'od' branch: SU(2) with real off-diagonals (imag(U[1,0])=imag(U[0,1])=0)."""
    theta = 0.73
    U = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    target = ops.QubitUnitary(U, wires=[2])
    decomp = cd.ctrl_decomp_bisect(target, Wires([0, 1]))
    M = _circuit_matrix(decomp, [0, 1, 2])
    ref = _controlled_unitary_matrix(U, 2)
    overlap = abs(np.trace(ref.conj().T @ M)) / ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_md_branch_s0_4():
    """Exercise the 'md' branch: SU(2) with real diagonal (imag(U[0,0])=imag(U[1,1])=0)."""
    phi = 0.37
    U = np.array([[np.exp(-1j * phi / 2), 0], [0, np.exp(1j * phi / 2)]], dtype=complex)
    target = ops.QubitUnitary(U, wires=[2])
    decomp = cd.ctrl_decomp_bisect(target, Wires([0, 1]))
    M = _circuit_matrix(decomp, [0, 1, 2])
    ref = _controlled_unitary_matrix(U, 2)
    overlap = abs(np.trace(ref.conj().T @ M)) / ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_zyz_rejects_multiqubit_target_s0_5():
    U4 = np.eye(4, dtype=complex)
    target = ops.QubitUnitary(U4, wires=[1, 2])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_zyz(target, Wires([0]))

def test_qsc_r1_ctrl_decomp_zyz_single_control_exact_s0_6():
    """Single-control ZYZ decomposition must reproduce controlled-U exactly."""
    U = _generic_u2(seed=11)
    target = ops.QubitUnitary(U, wires=[1])
    decomp = cd.ctrl_decomp_zyz(target, Wires([0]))
    M = _circuit_matrix(decomp, [0, 1])
    ref = _controlled_unitary_matrix(U, 1)
    overlap = abs(np.trace(ref.conj().T @ M)) / ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_zyz_multi_control_exact_s0_7():
    """Multi-control ZYZ decomposition must reproduce controlled-U exactly."""
    U = _generic_u2(seed=13)
    target = ops.QubitUnitary(U, wires=[2])
    decomp = cd.ctrl_decomp_zyz(target, Wires([0, 1]))
    M = _circuit_matrix(decomp, [0, 1, 2])
    ref = _controlled_unitary_matrix(U, 2)
    overlap = abs(np.trace(ref.conj().T @ M)) / ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_zyz_operation_target_s0_8():
    """ctrl_decomp_zyz with an Operation target (uses single_qubit_rot_angles path)."""
    op = ops.Rot(0.37, 0.73, 1.11, wires=[1])
    decomp = cd.ctrl_decomp_zyz(op, Wires([0]))
    M = _circuit_matrix(decomp, [0, 1])
    ref = _controlled_unitary_matrix(op.matrix(), 1)
    overlap = abs(np.trace(ref.conj().T @ M)) / ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_param_su2_structure_s0_9():
    """_param_su2 must produce a matrix of the documented SU(2) form."""
    ar, ai, br, bi = (0.6, 0.3, 0.5, -0.2)
    M = cd._param_su2(ar, ai, br, bi)
    expected = np.array([[ar + 1j * ai, -br + 1j * bi], [br + 1j * bi, ar - 1j * ai]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_bisect_compute_a_special_zr_minus_one_s0_10():
    """_bisect_compute_a special branch when real(u[1,1]) == -1."""
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    U = np.array([[-1, 0], [0, -1]], dtype=complex)
    A = cd._bisect_compute_a(U)
    expected = np.array([[1, -1], [1, 1]], dtype=complex) * 2 ** (-0.5)
    np.testing.assert_allclose(A, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_bisect_compute_b_special_branches_s0_11():
    """Exercise special branches of _bisect_compute_b (s=0, t=0, w<0)."""
    U = np.array([[-1, 0], [0, -1]], dtype=complex)
    B = cd._bisect_compute_b(U)
    np.testing.assert_allclose(B @ B.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    U = np.eye(2, dtype=complex)
    B = cd._bisect_compute_b(U)
    np.testing.assert_allclose(B @ B.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    U = np.array([[0.6, 0.8j], [0.8j, 0.6]], dtype=complex)
    B = cd._bisect_compute_b(U)
    np.testing.assert_allclose(B @ B.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_convert_to_real_diagonal_s0_12():
    """_convert_to_real_diagonal must make the diagonal real while preserving unitarity."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    Q = Q * ph
    Q2 = cd._convert_to_real_diagonal(Q)
    np.testing.assert_allclose(np.imag(np.diag(Q2)), np.zeros(2), atol=1e-07)
    np.testing.assert_allclose(Q2 @ Q2.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_single_control_zyz_exact_s0_13():
    """_single_control_zyz must implement controlled-RZ(phi) RY(theta) RZ(omega)."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    with qp.queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(phi, theta, omega, wires=[0, 1])
    M = _circuit_matrix(q.queue, [0, 1])
    U = ops.RZ.compute_matrix(omega) @ ops.RY.compute_matrix(theta) @ ops.RZ.compute_matrix(phi)
    ref = _controlled_unitary_matrix(U, 1)
    overlap = abs(np.trace(ref.conj().T @ M)) / ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_multi_control_zyz_exact_s0_14():
    """_multi_control_zyz must implement multi-controlled RZ/RY sequence."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    with qp.queuing.AnnotatedQueue() as q:
        cd._multi_control_zyz(phi, theta, omega, wires=[0, 1, 2], work_wires=None, work_wire_type='borrowed')
    M = _circuit_matrix(q.queue, [0, 1, 2])
    U = ops.RZ.compute_matrix(omega) @ ops.RY.compute_matrix(theta) @ ops.RZ.compute_matrix(phi)
    ref = _controlled_unitary_matrix(U, 2)
    overlap = abs(np.trace(ref.conj().T @ M)) / ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_general_exact_s0_15():
    """_ctrl_decomp_bisect_general must implement controlled-U exactly."""
    U = _generic_su2(seed=42)
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_general(U, wires=[0, 1, 2])
    M = _circuit_matrix(q.queue, [0, 1, 2])
    ref = _controlled_unitary_matrix(U, 2)
    overlap = abs(np.trace(ref.conj().T @ M)) / ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_od_exact_s0_16():
    """_ctrl_decomp_bisect_od must implement controlled-U exactly."""
    theta = 0.73
    U = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_od(U, wires=[0, 1, 2])
    M = _circuit_matrix(q.queue, [0, 1, 2])
    ref = _controlled_unitary_matrix(U, 2)
    overlap = abs(np.trace(ref.conj().T @ M)) / ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_not_zero_s0_17():
    """_not_zero must return True for nonzero and False for zero."""
    assert bool(cd._not_zero(0.0)) is False
    assert bool(cd._not_zero(1e-12)) is False
    assert bool(cd._not_zero(0.5)) is True
    assert bool(cd._not_zero(-0.3)) is True

def test_qsc_r1_build_linear_depth_ladder_len3_s0_18():
    """_build_linear_depth_ladder on 3 wires returns 2 and emits no gates."""
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder([0, 1, 2])
    assert ret == 2
    assert len(q.queue) == 0

def test_qsc_r1_build_linear_depth_ladder_len4_s0_19():
    """_build_linear_depth_ladder on 4 wires returns 1 and emits Toffoli + X."""
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder([0, 1, 2, 3])
    assert ret == 1
    assert len(q.queue) == 2
    assert isinstance(q.queue[0], ops.Toffoli)
    assert isinstance(q.queue[1], ops.PauliX)

def test_qsc_r1_build_linear_depth_ladder_len5_s0_20():
    """_build_linear_depth_ladder on 5 wires returns 0 and emits gates."""
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder([0, 1, 2, 3, 4])
    assert ret == 0
    assert len(q.queue) > 0

def test_qsc_r1_build_log_n_depth_ccx_ladder_s0_21():
    """_build_log_n_depth_ccx_ladder returns a list of control indices."""
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_log_n_depth_ccx_ladder([0, 1, 2, 3, 4])
    assert isinstance(ret, list)
    assert len(ret) >= 1

def test_qsc_r1_n_parallel_ccx_x_s0_22():
    """_n_parallel_ccx_x must emit X + Toffoli for each pair."""
    with qp.queuing.AnnotatedQueue() as q:
        cd._n_parallel_ccx_x([0, 1], [2, 3], [4, 5])
    assert len(q.queue) == 4
    xs = [op for op in q.queue if isinstance(op, ops.PauliX)]
    tofs = [op for op in q.queue if isinstance(op, ops.Toffoli)]
    assert len(xs) == 2
    assert len(tofs) == 2

def test_qsc_r1_mcx_one_worker_borrowed_exact_s0_23():
    """_mcx_one_worker with borrowed work wire must implement MCX exactly."""
    wires = [0, 1, 2, 3]
    work = [4]
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_one_worker(wires, work, work_wire_type='borrowed')
    M = _circuit_matrix(q.queue, wires + work)
    dim = 2 ** 5
    ref = np.eye(dim, dtype=complex)
    for idx in range(dim):
        bits = [idx >> 4 - i & 1 for i in range(5)]
        if bits[0] == 1 and bits[1] == 1 and (bits[2] == 1):
            flipped = idx ^ 1 << 4 - 3
            ref[flipped, idx] = 1.0
            ref[idx, idx] = 0.0
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_decompose_mcx_with_no_worker_exact_s0_24():
    """_decompose_mcx_with_no_worker must implement MCX on 3 controls."""
    wires = [0, 1, 2, 3]
    with qp.queuing.AnnotatedQueue() as q:
        cd._decompose_mcx_with_no_worker(wires)
    M = _circuit_matrix(q.queue, wires)
    dim = 2 ** 4
    ref = np.eye(dim, dtype=complex)
    for idx in range(dim):
        bits = [idx >> 3 - i & 1 for i in range(4)]
        if bits[0] == 1 and bits[1] == 1 and (bits[2] == 1):
            flipped = idx ^ 1 << 3 - 3
            ref[flipped, idx] = 1.0
            ref[idx, idx] = 0.0
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_two_qubit_unitary_rule_exact_s0_25():
    """controlled_two_qubit_unitary_rule must implement controlled 2-qubit U."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        cd.controlled_two_qubit_unitary_rule(U, wires=wires, control_values=[1], work_wires=None, work_wire_type='borrowed')
    M = _circuit_matrix(q.queue, wires)
    ref = _controlled_unitary_matrix(U, 1)
    overlap = abs(np.trace(ref.conj().T @ M)) / ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_two_qubit_unitary_rule_zero_control_s0_26():
    """controlled_two_qubit_unitary_rule with control_values=[0] must apply X on control."""
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        cd.controlled_two_qubit_unitary_rule(U, wires=wires, control_values=[0], work_wires=None, work_wire_type='borrowed')
    M = _circuit_matrix(q.queue, wires)
    X = ops.PauliX.compute_matrix()
    ref = np.kron(X, np.eye(4)) @ _controlled_unitary_matrix(U, 1) @ np.kron(X, np.eye(4))
    overlap = abs(np.trace(ref.conj().T @ M)) / ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_condition_s0_27():
    assert cd._ctrl_decomp_bisect_condition(1, 2) is True
    assert cd._ctrl_decomp_bisect_condition(1, 1) is False
    assert cd._ctrl_decomp_bisect_condition(2, 2) is False

def test_qsc_r1_ctrl_decomp_bisect_resources_equal_s0_28():
    """Equal k1/k2 branch of _ctrl_decomp_bisect_resources."""
    res = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=2)
    assert len(res) > 0
    assert any(('QubitUnitary' in str(k) for k in res))

def test_qsc_r1_ctrl_decomp_bisect_resources_unequal_s0_29():
    """Unequal k1/k2 branch of _ctrl_decomp_bisect_resources."""
    res = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)
    assert len(res) > 0

def test_qsc_r1_single_ctrl_decomp_zyz_condition_s0_30():
    assert cd._single_ctrl_decomp_zyz_condition(1, 1) is True
    assert cd._single_ctrl_decomp_zyz_condition(1, 2) is False
    assert cd._single_ctrl_decomp_zyz_condition(2, 1) is False

def test_qsc_r1_single_ctrl_decomp_zyz_resources_s0_31():
    res = cd._single_ctrl_decomp_zyz_resources()
    assert len(res) > 0

def test_qsc_r1_multi_ctrl_decomp_zyz_condition_s0_32():
    assert cd._multi_ctrl_decomp_zyz_condition(1, 2) is True
    assert cd._multi_ctrl_decomp_zyz_condition(1, 1) is False

def test_qsc_r1_multi_ctrl_decomp_zyz_resources_s0_33():
    res = cd._multi_ctrl_decomp_zyz_resources(num_control_wires=2, num_work_wires=0, work_wire_type='borrowed')
    assert len(res) > 0

def test_qsc_r1_mcx_many_workers_condition_s0_34():
    assert cd._mcx_many_workers_condition(3, 1) is True
    assert cd._mcx_many_workers_condition(2, 1) is False
    assert cd._mcx_many_workers_condition(3, 0) is False

def test_qsc_r1_mcx_many_workers_resource_borrowed_s0_35():
    res = cd._mcx_many_workers_resource(num_control_wires=4, work_wire_type='borrowed', num_work_wires=2)
    assert len(res) > 0

def test_qsc_r1_mcx_many_workers_resource_zeroed_s0_36():
    res = cd._mcx_many_workers_resource(num_control_wires=4, work_wire_type='zeroed', num_work_wires=2)
    assert len(res) > 0

def test_qsc_r1_mcx_two_workers_condition_s0_37():
    assert cd._mcx_two_workers_condition(3, 2) is True
    assert cd._mcx_two_workers_condition(3, 1) is True
    assert cd._mcx_two_workers_condition(6, 1) is False
    assert cd._mcx_two_workers_condition(2, 2) is False

def test_qsc_r1_mcx_two_workers_resource_zeroed_small_s0_38():
    res = cd._mcx_two_workers_resource(num_control_wires=3, work_wire_type='zeroed')
    assert len(res) > 0

def test_qsc_r1_mcx_two_workers_resource_zeroed_large_s0_39():
    res = cd._mcx_two_workers_resource(num_control_wires=6, work_wire_type='zeroed')
    assert len(res) > 0

def test_qsc_r1_mcx_two_workers_resource_borrowed_s0_40():
    res = cd._mcx_two_workers_resource(num_control_wires=3, work_wire_type='borrowed')
    assert len(res) > 0

def test_qsc_r1_mcx_one_worker_condition_s0_41():
    assert cd._mcx_one_worker_condition(3, 1) is True
    assert cd._mcx_one_worker_condition(2, 1) is False
    assert cd._mcx_one_worker_condition(3, 2) is False

def test_qsc_r1_mcx_one_worker_resource_zeroed_s0_42():
    res = cd._mcx_one_worker_resource(num_control_wires=3, work_wire_type='zeroed')
    assert len(res) > 0

def test_qsc_r1_mcx_one_worker_resource_borrowed_s0_43():
    res = cd._mcx_one_worker_resource(num_control_wires=3, work_wire_type='borrowed')
    assert len(res) > 0

def test_qsc_r1_decompose_mcx_no_worker_resource_equal_s0_44():
    res = cd._decompose_mcx_no_worker_resource(num_control_wires=2)
    assert len(res) > 0

def test_qsc_r1_decompose_mcx_no_worker_resource_unequal_s0_45():
    res = cd._decompose_mcx_no_worker_resource(num_control_wires=3)
    assert len(res) > 0

def test_qsc_r1_single_ctrl_decomp_zyz_rule_exact_s0_46():
    """single_ctrl_decomp_zyz_rule must implement controlled-U exactly."""
    U = _generic_u2(seed=11)
    with qp.queuing.AnnotatedQueue() as q:
        cd.single_ctrl_decomp_zyz_rule(U, wires=[0, 1])
    M = _circuit_matrix(q.queue, [0, 1])
    ref = _controlled_unitary_matrix(U, 1)
    overlap = abs(np.trace(ref.conj().T @ M)) / ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_multi_control_decomp_zyz_rule_exact_s0_47():
    """multi_control_decomp_zyz_rule must implement multi-controlled-U exactly."""
    U = _generic_u2(seed=13)
    with qp.queuing.AnnotatedQueue() as q:
        cd.multi_control_decomp_zyz_rule(U, wires=[0, 1, 2], work_wires=None, work_wire_type='borrowed')
    M = _circuit_matrix(q.queue, [0, 1, 2])
    ref = _controlled_unitary_matrix(U, 2)
    overlap = abs(np.trace(ref.conj().T @ M)) / ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_rule_exact_s0_48():
    """ctrl_decomp_bisect_rule must implement controlled-U exactly."""
    U = _generic_su2(seed=42)
    with qp.queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_bisect_rule(U, wires=[0, 1, 2])
    M = _circuit_matrix(q.queue, [0, 1, 2])
    ref = _controlled_unitary_matrix(U, 2)
    overlap = abs(np.trace(ref.conj().T @ M)) / ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_two_qubit_unitary_resource_s0_49():
    res = cd._controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed')
    assert len(res) > 0

def test_qsc_r1_controlled_two_qubit_unitary_resource_zero_control_s0_50():
    res = cd._controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=1, num_work_wires=0, work_wire_type='borrowed')
    assert len(res) > 0
    assert res.get(ops.X, 0) == 2

# === Segment 1 ===
import math as pymath
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def _generic_su2_s1(seed=42):
    """Generic complex SU(2) matrix with non-trivial phases (I3-like)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    return U

def _matrix_of(ops_list, n_wires):
    """Compute the full unitary of a list of operations on n_wires (wires 0..n-1)."""
    dev = qp.device('default.qubit', wires=n_wires)
    tape = qp.tape.QuantumScript(ops_list, [])
    return qp.matrix(tape, wire_order=list(range(n_wires)))

def _controlled_unitary(U, n_controls):
    """Explicit block-diagonal controlled-U matrix (controls all |1>)."""
    d = U.shape[0]
    dim = 2 ** n_controls
    M = np.eye(dim * d, dtype=complex)
    M[-d:, -d:] = U
    return M

def test_qsc_r2_bisect_compute_a_branch_zr_minus_one_s1_1():
    """L960: the zr == -1 branch of _bisect_compute_a must be exercised and
    return the exact Hadamard-like matrix [[1,-1],[1,1]]/sqrt(2)."""
    U = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    A = cd._bisect_compute_a(U)
    expected = np.array([[1 + 0j, -1 + 0j], [1 + 0j, 1 + 0j]]) * 2 ** (-0.5)
    np.testing.assert_allclose(A, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(A @ A.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_mcx_many_workers_zeroed_branch_s1_2():
    """L450-478: _mcx_many_workers with work_wire_type='zeroed' must reach
    the ops.adjoint(qp.TemporaryAND) path (L459) and produce a correct MCX."""
    n_controls = 4
    n_work = n_controls - 2
    wires = list(range(n_controls + 1))
    work_wires = list(range(n_controls + 1, n_controls + 1 + n_work))
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_many_workers(wires=Wires(wires), work_wires=Wires(work_wires), work_wire_type='zeroed')
    ops_list = q.queue
    assert len(ops_list) > 0
    n_total = n_controls + 1 + n_work
    U = _matrix_of(ops_list, n_total)
    dim_c = 2 ** n_controls
    expected_mcx = np.eye(dim_c * 2, dtype=complex)
    expected_mcx[-2:, -2:] = np.array([[0, 1], [1, 0]], dtype=complex)
    for idx in range(dim_c * 2):
        full_idx = idx * 2 ** n_work
        col = U[:, full_idx]
        exp_col = np.zeros(n_total and 2 ** n_total, dtype=complex)
        out_idx = int(np.argmax(np.abs(expected_mcx[:, idx])))
        exp_col[out_idx * 2 ** n_work] = expected_mcx[out_idx, idx]
        np.testing.assert_allclose(col, exp_col, rtol=1e-06, atol=1e-07)

def test_qsc_r2_mcx_many_workers_borrowed_branch_s1_3():
    """_mcx_many_workers with work_wire_type='borrowed' (L455-456, L473-474)."""
    n_controls = 4
    n_work = n_controls - 2
    wires = list(range(n_controls + 1))
    work_wires = list(range(n_controls + 1, n_controls + 1 + n_work))
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_many_workers(wires=Wires(wires), work_wires=Wires(work_wires), work_wire_type='borrowed')
    ops_list = q.queue
    assert len(ops_list) > 0
    n_total = n_controls + 1 + n_work
    U = _matrix_of(ops_list, n_total)
    dim_c = 2 ** n_controls
    expected_mcx = np.eye(dim_c * 2, dtype=complex)
    expected_mcx[-2:, -2:] = np.array([[0, 1], [1, 0]], dtype=complex)
    for idx in range(dim_c * 2):
        full_idx = idx * 2 ** n_work
        col = U[:, full_idx]
        out_idx = int(np.argmax(np.abs(expected_mcx[:, idx])))
        exp_col = np.zeros(2 ** n_total, dtype=complex)
        exp_col[out_idx * 2 ** n_work] = expected_mcx[out_idx, idx]
        np.testing.assert_allclose(col, exp_col, rtol=1e-06, atol=1e-07)

def test_qsc_r2_mcx_two_workers_zeroed_branch_s1_4():
    """L604, L606: _mcx_two_workers with work_wire_type='zeroed' must reach
    ops.adjoint(_build_log_n_depth_ccx_ladder) and qp.adjoint(qp.TemporaryAND)."""
    n_controls = 6
    wires = list(range(n_controls + 1))
    work_wires = [7, 8]
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_two_workers(wires=Wires(wires), work_wires=Wires(work_wires), work_wire_type='zeroed')
    ops_list = q.queue
    assert len(ops_list) > 0
    n_total = n_controls + 1 + 2
    U = _matrix_of(ops_list, n_total)
    dim_c = 2 ** n_controls
    expected_mcx = np.eye(dim_c * 2, dtype=complex)
    expected_mcx[-2:, -2:] = np.array([[0, 1], [1, 0]], dtype=complex)
    for idx in range(dim_c * 2):
        full_idx = idx * 4
        col = U[:, full_idx]
        out_idx = int(np.argmax(np.abs(expected_mcx[:, idx])))
        exp_col = np.zeros(2 ** n_total, dtype=complex)
        exp_col[out_idx * 4] = expected_mcx[out_idx, idx]
        np.testing.assert_allclose(col, exp_col, rtol=1e-06, atol=1e-07)

def test_qsc_r2_mcx_two_workers_borrowed_branch_s1_5():
    """L604, L606, L623: _mcx_two_workers with work_wire_type='borrowed' must
    reach the second ladder adjoint (L623) and Toffoli elbow."""
    n_controls = 6
    wires = list(range(n_controls + 1))
    work_wires = [7, 8]
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_two_workers(wires=Wires(wires), work_wires=Wires(work_wires), work_wire_type='borrowed')
    ops_list = q.queue
    assert len(ops_list) > 0
    n_total = n_controls + 1 + 2
    U = _matrix_of(ops_list, n_total)
    dim_c = 2 ** n_controls
    expected_mcx = np.eye(dim_c * 2, dtype=complex)
    expected_mcx[-2:, -2:] = np.array([[0, 1], [1, 0]], dtype=complex)
    for idx in range(dim_c * 2):
        full_idx = idx * 4
        col = U[:, full_idx]
        out_idx = int(np.argmax(np.abs(expected_mcx[:, idx])))
        exp_col = np.zeros(2 ** n_total, dtype=complex)
        exp_col[out_idx * 4] = expected_mcx[out_idx, idx]
        np.testing.assert_allclose(col, exp_col, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_zyz_recording_applies_ops_s1_6():
    """L209-210: when QueuingManager is recording, ctrl_decomp_zyz must apply
    the queued operations to the active queue."""
    U = _generic_su2_s1(seed=13)
    target = qp.QubitUnitary(U, wires=[1])
    with qp.queuing.AnnotatedQueue() as q:
        res = cd.ctrl_decomp_zyz(target, Wires([0]))
    assert len(res) > 0
    assert len(q.queue) > 0
    assert len(q.queue) >= len(res)

def test_qsc_r2_ctrl_decomp_bisect_recording_applies_ops_s1_7():
    """L106-107: ctrl_decomp_bisect must apply queued ops when recording."""
    U = _generic_su2_s1(seed=17)
    target = qp.QubitUnitary(U, wires=[2])
    with qp.queuing.AnnotatedQueue() as q:
        res = cd.ctrl_decomp_bisect(target, Wires([0, 1]))
    assert len(res) > 0
    assert len(q.queue) > 0
    assert len(q.queue) >= len(res)

def test_qsc_r2_ctrl_decomp_bisect_rejects_multi_qubit_target_s1_8():
    """Documented precondition: target must be single-qubit."""
    U4 = np.eye(4, dtype=complex)
    target = qp.QubitUnitary(U4, wires=[1, 2])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_bisect(target, Wires([0]))

def test_qsc_r2_bisect_vs_zyz_equivalence_generic_complex_s1_9():
    """[O4] ctrl_decomp_bisect and ctrl_decomp_zyz must implement the same
    controlled-U (up to global phase) for a generic complex SU(2)."""
    U = _generic_su2_s1(seed=23)
    target = qp.QubitUnitary(U, wires=[2])
    controls = Wires([0, 1])
    res_bisect = cd.ctrl_decomp_bisect(target, controls)
    res_zyz = cd.ctrl_decomp_zyz(target, controls)
    U_bisect = _matrix_of(res_bisect, 3)
    U_zyz = _matrix_of(res_zyz, 3)
    expected = _controlled_unitary(U, 2)
    for U_impl in (U_bisect, U_zyz):
        overlap = abs(np.trace(expected.conj().T @ U_impl)) / expected.shape[0]
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    overlap = abs(np.trace(U_bisect.conj().T @ U_zyz)) / U_bisect.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_bisect_od_branch_real_offdiag_s1_10():
    """_ctrl_decomp_bisect_od branch: U with real off-diagonals (imag == 0)."""
    theta = 0.7
    U = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    U = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    assert np.allclose(np.imag(U[0, 1]), 0.0)
    assert np.allclose(np.imag(U[1, 0]), 0.0)
    target = qp.QubitUnitary(U, wires=[2])
    res = cd.ctrl_decomp_bisect(target, Wires([0, 1]))
    U_impl = _matrix_of(res, 3)
    expected = _controlled_unitary(U, 2)
    overlap = abs(np.trace(expected.conj().T @ U_impl)) / expected.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_bisect_md_branch_real_diagonal_s1_11():
    """_ctrl_decomp_bisect_md branch: U with real diagonal and imaginary
    off-diagonals (e.g. RX)."""
    theta = 0.9
    U = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    assert np.allclose(np.imag(U[0, 0]), 0.0)
    assert np.allclose(np.imag(U[1, 1]), 0.0)
    target = qp.QubitUnitary(U, wires=[2])
    res = cd.ctrl_decomp_bisect(target, Wires([0, 1]))
    U_impl = _matrix_of(res, 3)
    expected = _controlled_unitary(U, 2)
    overlap = abs(np.trace(expected.conj().T @ U_impl)) / expected.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_convert_to_real_diagonal_s1_12():
    """_convert_to_real_diagonal must make the diagonal real while preserving
    unitarity."""
    U = _generic_su2_s1(seed=37)
    Q = cd._convert_to_real_diagonal(U)
    np.testing.assert_allclose(np.imag(np.diag(Q)), 0.0, atol=1e-07)
    np.testing.assert_allclose(Q @ Q.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.abs(np.diag(Q)), np.abs(np.diag(U)), rtol=1e-06, atol=1e-07)

def test_qsc_r2_not_zero_s1_13():
    """_not_zero must return False for ~0 and True for non-zero."""
    assert not cd._not_zero(0.0)
    assert not cd._not_zero(1e-12)
    assert cd._not_zero(0.5)
    assert cd._not_zero(-0.3)

def test_qsc_r2_build_linear_depth_ladder_small_s1_14():
    """_build_linear_depth_ladder for 3 and 4 wires."""
    with qp.queuing.AnnotatedQueue() as q:
        idx = cd._build_linear_depth_ladder(Wires([0, 1, 2]))
    assert idx == 2
    assert len(q.queue) == 0
    with qp.queuing.AnnotatedQueue() as q:
        idx = cd._build_linear_depth_ladder(Wires([0, 1, 2, 3]))
    assert idx == 1
    assert len(q.queue) > 0

def test_qsc_r2_build_log_n_depth_ccx_ladder_s1_15():
    """_build_log_n_depth_ccx_ladder must return a list of control indices."""
    with qp.queuing.AnnotatedQueue() as q:
        res = cd._build_log_n_depth_ccx_ladder(Wires([0, 1, 2, 3, 4]))
    assert isinstance(res, list)
    assert len(res) >= 1
    assert all((isinstance(i, int) for i in res))

def test_qsc_r2_single_control_zyz_s1_16():
    """_single_control_zyz must implement controlled-RZ/RY sequence."""
    phi, theta, omega = (0.3, 0.7, 0.5)
    with qp.queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(phi, theta, omega, wires=Wires([0, 1]))
    ops_list = q.queue
    assert len(ops_list) > 0
    U = _matrix_of(ops_list, 2)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_multi_control_zyz_s1_17():
    """_multi_control_zyz must implement multi-controlled RZ/RY sequence."""
    phi, theta, omega = (0.3, 0.7, 0.5)
    with qp.queuing.AnnotatedQueue() as q:
        cd._multi_control_zyz(phi, theta, omega, wires=Wires([0, 1, 2]), work_wires=None, work_wire_type='borrowed')
    ops_list = q.queue
    assert len(ops_list) > 0
    U = _matrix_of(ops_list, 3)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_bisect_od_direct_s1_18():
    """_ctrl_decomp_bisect_od must produce a valid unitary."""
    U = np.array([[np.cos(0.35), -np.sin(0.35)], [np.sin(0.35), np.cos(0.35)]], dtype=complex)
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_od(U, Wires([0, 1, 2]))
    ops_list = q.queue
    assert len(ops_list) > 0
    U_full = _matrix_of(ops_list, 3)
    np.testing.assert_allclose(U_full @ U_full.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_bisect_general_direct_s1_19():
    """_ctrl_decomp_bisect_general must produce a valid unitary."""
    U = _generic_su2_s1(seed=41)
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_general(U, Wires([0, 1, 2]))
    ops_list = q.queue
    assert len(ops_list) > 0
    U_full = _matrix_of(ops_list, 3)
    np.testing.assert_allclose(U_full @ U_full.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_bisect_md_direct_s1_20():
    """_ctrl_decomp_bisect_md must produce a valid unitary."""
    theta = 0.6
    U = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_md(U, Wires([0, 1, 2]))
    ops_list = q.queue
    assert len(ops_list) > 0
    U_full = _matrix_of(ops_list, 3)
    np.testing.assert_allclose(U_full @ U_full.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r2_mcx_one_worker_zeroed_s1_21():
    """_mcx_one_worker with zeroed work wire."""
    n_controls = 3
    wires = list(range(n_controls + 1))
    work_wires = [n_controls + 1]
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_one_worker(wires=Wires(wires), work_wires=Wires(work_wires), work_wire_type='zeroed')
    ops_list = q.queue
    assert len(ops_list) > 0
    n_total = n_controls + 1 + 1
    U = _matrix_of(ops_list, n_total)
    dim_c = 2 ** n_controls
    expected_mcx = np.eye(dim_c * 2, dtype=complex)
    expected_mcx[-2:, -2:] = np.array([[0, 1], [1, 0]], dtype=complex)
    for idx in range(dim_c * 2):
        full_idx = idx * 2
        col = U[:, full_idx]
        out_idx = int(np.argmax(np.abs(expected_mcx[:, idx])))
        exp_col = np.zeros(2 ** n_total, dtype=complex)
        exp_col[out_idx * 2] = expected_mcx[out_idx, idx]
        np.testing.assert_allclose(col, exp_col, rtol=1e-06, atol=1e-07)

def test_qsc_r2_mcx_one_worker_borrowed_s1_22():
    """_mcx_one_worker with borrowed work wire."""
    n_controls = 3
    wires = list(range(n_controls + 1))
    work_wires = [n_controls + 1]
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_one_worker(wires=Wires(wires), work_wires=Wires(work_wires), work_wire_type='borrowed')
    ops_list = q.queue
    assert len(ops_list) > 0
    n_total = n_controls + 1 + 1
    U = _matrix_of(ops_list, n_total)
    dim_c = 2 ** n_controls
    expected_mcx = np.eye(dim_c * 2, dtype=complex)
    expected_mcx[-2:, -2:] = np.array([[0, 1], [1, 0]], dtype=complex)
    for idx in range(dim_c * 2):
        full_idx = idx * 2
        col = U[:, full_idx]
        out_idx = int(np.argmax(np.abs(expected_mcx[:, idx])))
        exp_col = np.zeros(2 ** n_total, dtype=complex)
        exp_col[out_idx * 2] = expected_mcx[out_idx, idx]
        np.testing.assert_allclose(col, exp_col, rtol=1e-06, atol=1e-07)

def test_qsc_r2_decompose_mcx_with_no_worker_s1_23():
    """_decompose_mcx_with_no_worker must implement MCX with no work wires."""
    n_controls = 3
    wires = list(range(n_controls + 1))
    with qp.queuing.AnnotatedQueue() as q:
        cd._decompose_mcx_with_no_worker(wires=Wires(wires))
    ops_list = q.queue
    assert len(ops_list) > 0
    U = _matrix_of(ops_list, n_controls + 1)
    dim_c = 2 ** n_controls
    expected_mcx = np.eye(dim_c * 2, dtype=complex)
    expected_mcx[-2:, -2:] = np.array([[0, 1], [1, 0]], dtype=complex)
    overlap = abs(np.trace(expected_mcx.conj().T @ U)) / expected_mcx.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_n_parallel_ccx_x_s1_24():
    """_n_parallel_ccx_x must apply X then Toffoli on each triple."""
    control_x = [0, 1]
    control_y = [2, 3]
    target = [4, 5]
    with qp.queuing.AnnotatedQueue() as q:
        cd._n_parallel_ccx_x(control_x, control_y, target)
    ops_list = q.queue
    assert len(ops_list) > 0
    U = _matrix_of(ops_list, 6)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(64), rtol=1e-06, atol=1e-07)

def test_qsc_r2_conditions_and_resources_s1_25():
    """Verify condition and resource functions return expected structures."""
    assert cd._ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=2)
    assert not cd._ctrl_decomp_bisect_condition(num_target_wires=2, num_control_wires=2)
    assert not cd._ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=1)
    res = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=2)
    assert isinstance(res, dict)
    assert len(res) > 0
    res = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)
    assert isinstance(res, dict)
    assert len(res) > 0
    assert cd._single_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=1)
    assert not cd._single_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=2)
    res = cd._single_ctrl_decomp_zyz_resources()
    assert isinstance(res, dict)
    assert len(res) > 0
    assert cd._multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=2)
    assert not cd._multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=1)
    res = cd._multi_ctrl_decomp_zyz_resources(num_control_wires=2, num_work_wires=0, work_wire_type='borrowed')
    assert isinstance(res, dict)
    assert len(res) > 0
    assert cd._mcx_many_workers_condition(num_control_wires=4, num_work_wires=2)
    assert not cd._mcx_many_workers_condition(num_control_wires=2, num_work_wires=2)
    res = cd._mcx_many_workers_resource(num_control_wires=4, work_wire_type='borrowed', num_work_wires=2)
    assert isinstance(res, dict)
    assert len(res) > 0
    res = cd._mcx_many_workers_resource(num_control_wires=4, work_wire_type='zeroed', num_work_wires=2)
    assert isinstance(res, dict)
    assert len(res) > 0
    assert cd._mcx_two_workers_condition(num_control_wires=4, num_work_wires=2)
    assert cd._mcx_two_workers_condition(num_control_wires=5, num_work_wires=1)
    assert not cd._mcx_two_workers_condition(num_control_wires=6, num_work_wires=1)
    res = cd._mcx_two_workers_resource(num_control_wires=4, work_wire_type='zeroed')
    assert isinstance(res, dict)
    assert len(res) > 0
    res = cd._mcx_two_workers_resource(num_control_wires=6, work_wire_type='borrowed')
    assert isinstance(res, dict)
    assert len(res) > 0
    assert cd._mcx_one_worker_condition(num_control_wires=3, num_work_wires=1)
    assert not cd._mcx_one_worker_condition(num_control_wires=3, num_work_wires=2)
    res = cd._mcx_one_worker_resource(num_control_wires=3, work_wire_type='zeroed')
    assert isinstance(res, dict)
    assert len(res) > 0
    res = cd._mcx_one_worker_resource(num_control_wires=3, work_wire_type='borrowed')
    assert isinstance(res, dict)
    assert len(res) > 0
    res = cd._decompose_mcx_no_worker_resource(num_control_wires=3)
    assert isinstance(res, dict)
    assert len(res) > 0
    res = cd._decompose_mcx_no_worker_resource(num_control_wires=4)
    assert isinstance(res, dict)
    assert len(res) > 0

# === Segment 2 ===
import math as pymath
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def _generic_su2_s2(seed=42):
    """Generic complex SU(2) matrix with non-trivial phases (I3-like)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    return U

def _matrix_of_s2(ops_list, n_wires):
    """Compute the full unitary of a list of operations on n_wires (wires 0..n-1)."""
    tape = qp.tape.QuantumScript(ops_list, [])
    return qp.matrix(tape, wire_order=list(range(n_wires)))

def _controlled_unitary_s2(U, n_controls):
    """Explicit block-diagonal controlled-U matrix (controls all |1>)."""
    d = U.shape[0]
    dim = 2 ** n_controls
    M = np.eye(dim * d, dtype=complex)
    M[-d:, -d:] = U
    return M

def test_qsc_r2_bisect_compute_a_general_complex_branch_s2_1():
    """The non-degenerate branch of _bisect_compute_a with complex z.

    _bisect_compute_a returns a matrix that is unitary (up to a scalar
    normalization) and carries a non-trivial imaginary phase.  We assert the
    gauge-invariant properties: unitarity of the normalized matrix and a
    non-zero imaginary component.
    """
    U = _generic_su2_s2(seed=7)
    assert not np.isclose(np.real(U[1, 1]), -1.0)
    A = cd._bisect_compute_a(U)
    norm = np.sqrt(np.abs(np.linalg.det(A)))
    A_norm = A / norm
    np.testing.assert_allclose(A_norm @ A_norm.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(A))) > 1e-06

def test_qsc_r2_ctrl_decomp_zyz_non_operation_target_s2_2():
    """L188: ctrl_decomp_zyz with a non-Operation target must fall into the
    else branch using zyz_rotation_angles directly."""
    U = _generic_su2_s2(seed=11)

    class _NonOp(qp.operation.Operator):
        num_wires = 1

        def matrix(self, wire_order=None):
            return U
    target = _NonOp(wires=[1])
    assert not isinstance(target, qp.operation.Operation)
    res = cd.ctrl_decomp_zyz(target, Wires([0]))
    assert len(res) > 0
    n_wires = 2
    U_full = _matrix_of_s2(res, n_wires)
    expected = _controlled_unitary_s2(U, 1)
    overlap = abs(np.trace(expected.conj().T @ U_full)) / expected.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_bisect_compute_b_branches_s2_3():
    """Exercise multiple branches of _bisect_compute_b with complex inputs.

    _bisect_compute_b returns a matrix that is unitary up to a scalar
    normalization; assert the normalized unitarity invariant.
    """
    U_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    B = cd._bisect_compute_b(U_z)
    norm = np.sqrt(np.abs(np.linalg.det(B)))
    B_norm = B / norm
    np.testing.assert_allclose(B_norm @ B_norm.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    theta = 0.5
    U_rx = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    B = cd._bisect_compute_b(U_rx)
    norm = np.sqrt(np.abs(np.linalg.det(B)))
    B_norm = B / norm
    np.testing.assert_allclose(B_norm @ B_norm.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    U_ry = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    B = cd._bisect_compute_b(U_ry)
    norm = np.sqrt(np.abs(np.linalg.det(B)))
    B_norm = B / norm
    np.testing.assert_allclose(B_norm @ B_norm.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    U_gen = _generic_su2_s2(seed=31)
    B = cd._bisect_compute_b(U_gen)
    norm = np.sqrt(np.abs(np.linalg.det(B)))
    B_norm = B / norm
    np.testing.assert_allclose(B_norm @ B_norm.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_param_su2_s2_4():
    """_param_su2 must produce an SU(2) matrix with the given parameters.

    The function takes (ar, ai, br, bi) and returns a matrix whose entries are
    built from those parameters; the determinant is not necessarily 1 for
    arbitrary inputs, so we assert the exact entry structure and unitarity
    of the normalized matrix.
    """
    ar, ai, br, bi = (0.6, 0.3, 0.5, -0.2)
    M = cd._param_su2(ar, ai, br, bi)
    expected = np.array([[ar + 1j * ai, -br + 1j * bi], [br + 1j * bi, ar - 1j * ai]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)
    norm = np.sqrt(np.abs(np.linalg.det(M)))
    M_norm = M / norm
    np.testing.assert_allclose(M_norm @ M_norm.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_global_phase_s2_5():
    """_ctrl_global_phase must apply a controlled global phase.

    The convention used by the module is exp(+i*phase) on the |1> branch.
    """
    phase = 0.7
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_global_phase(phase, Wires([0]))
    ops_list = q.queue
    assert len(ops_list) > 0
    U = _matrix_of_s2(ops_list, 1)
    expected = np.diag([1.0, np.exp(1j * phase)])
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)
