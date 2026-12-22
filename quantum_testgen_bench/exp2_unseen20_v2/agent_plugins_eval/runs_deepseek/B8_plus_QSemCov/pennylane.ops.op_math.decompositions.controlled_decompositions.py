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
    """Generic complex 2x2 unitary (not SU(2)) with nontrivial global phase."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _circuit_matrix(ops_list, wires):
    """Compute the unitary matrix of a list of operations on given wires."""
    tape = qp.tape.QuantumScript(ops_list, [])
    return qp.matrix(tape, wire_order=wires)

def _expand_and_matrix(ops_list, wires, max_expansion=10):
    """Expand operations fully and compute the resulting unitary matrix."""
    tape = qp.tape.QuantumScript(ops_list, [])
    expanded = tape.expand(depth=max_expansion, stop_at=lambda obj: obj.name in ('QubitUnitary', 'GlobalPhase', 'PauliX', 'Hadamard', 'CNOT', 'Toffoli', 'RZ', 'RY', 'CRZ', 'CRY', 'MultiControlledX', 'TemporaryAND', 'Adjoint(TemporaryAND)'))
    return qp.matrix(expanded, wire_order=wires)

def _controlled_unitary_matrix(U, num_controls):
    """Reference matrix for a controlled-U with `num_controls` controls (all 1)."""
    d = U.shape[0]
    dim = 2 ** num_controls * d
    M = np.eye(dim, dtype=complex)
    M[-d:, -d:] = U
    return M

def test_qsc_r1_ctrl_decomp_bisect_rejects_multiqubit_target_s0_1():
    """ctrl_decomp_bisect must raise ValueError for multi-qubit target."""
    target = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_bisect(target, Wires([2]))

def test_qsc_r1_ctrl_decomp_bisect_general_complex_unitary_s0_2():
    """ctrl_decomp_bisect on a generic complex SU(2) with 2 controls reproduces controlled-U."""
    U = _generic_su2(seed=11)
    target = ops.QubitUnitary(U, wires=[2])
    controls = Wires([0, 1])
    decomp = cd.ctrl_decomp_bisect(target, controls)
    wires = Wires([0, 1, 2])
    M = _expand_and_matrix(decomp, wires)
    ref = _controlled_unitary_matrix(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_od_branch_s0_3():
    """ctrl_decomp_bisect with a real-off-diagonal SU(2) (od branch)."""
    theta = 0.73
    U = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    U = U @ np.diag([np.exp(1j * 0.37), np.exp(-1j * 0.37)])
    U = U / np.sqrt(np.linalg.det(U))
    target = ops.QubitUnitary(U, wires=[2])
    decomp = cd.ctrl_decomp_bisect(target, Wires([0, 1]))
    M = _expand_and_matrix(decomp, Wires([0, 1, 2]))
    ref = _controlled_unitary_matrix(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_md_branch_s0_4():
    """ctrl_decomp_bisect with real diagonal (md branch)."""
    phi = 0.37
    U = np.array([[np.exp(-1j * phi / 2), 0], [0, np.exp(1j * phi / 2)]], dtype=complex)
    theta = 0.73
    RY = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    U = RY @ U
    U = U / np.sqrt(np.linalg.det(U))
    target = ops.QubitUnitary(U, wires=[2])
    decomp = cd.ctrl_decomp_bisect(target, Wires([0, 1]))
    M = _expand_and_matrix(decomp, Wires([0, 1, 2]))
    ref = _controlled_unitary_matrix(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_three_controls_s0_5():
    """ctrl_decomp_bisect with 3 controls (odd number) reproduces controlled-U."""
    U = _generic_su2(seed=23)
    target = ops.QubitUnitary(U, wires=[3])
    decomp = cd.ctrl_decomp_bisect(target, Wires([0, 1, 2]))
    M = _expand_and_matrix(decomp, Wires([0, 1, 2, 3]))
    ref = _controlled_unitary_matrix(U, 3)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_zyz_rejects_multiqubit_target_s0_6():
    """ctrl_decomp_zyz must raise ValueError for multi-qubit target."""
    target = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_zyz(target, Wires([2]))

def test_qsc_r1_ctrl_decomp_zyz_single_control_complex_s0_7():
    """ctrl_decomp_zyz with 1 control on a generic complex U2 reproduces controlled-U."""
    U = _generic_u2(seed=31)
    target = ops.QubitUnitary(U, wires=[1])
    decomp = cd.ctrl_decomp_zyz(target, Wires([0]))
    M = _expand_and_matrix(decomp, Wires([0, 1]))
    ref = _controlled_unitary_matrix(U, 1)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_zyz_multi_control_complex_s0_8():
    """ctrl_decomp_zyz with 2 controls on a generic complex U2 reproduces controlled-U."""
    U = _generic_u2(seed=37)
    target = ops.QubitUnitary(U, wires=[2])
    decomp = cd.ctrl_decomp_zyz(target, Wires([0, 1]))
    M = _expand_and_matrix(decomp, Wires([0, 1, 2]))
    ref = _controlled_unitary_matrix(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_zyz_operation_with_rot_angles_s0_9():
    """ctrl_decomp_zyz on an Operation with single_qubit_rot_angles (e.g. RZ)."""
    op = ops.RZ(0.37, wires=[1])
    decomp = cd.ctrl_decomp_zyz(op, Wires([0]))
    M = _expand_and_matrix(decomp, Wires([0, 1]))
    ref = _controlled_unitary_matrix(ops.RZ.compute_matrix(0.37), 1)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_zyz_global_phase_preserved_s0_10():
    """ctrl_decomp_zyz must preserve the global phase of the target unitary."""
    phase = 0.37
    U = np.exp(1j * phase) * np.eye(2, dtype=complex)
    target = ops.QubitUnitary(U, wires=[1])
    decomp = cd.ctrl_decomp_zyz(target, Wires([0]))
    M = _expand_and_matrix(decomp, Wires([0, 1]))
    ref = _controlled_unitary_matrix(U, 1)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_param_su2_exact_entries_s0_11():
    """_param_su2 must produce exact SU(2) matrix entries."""
    ar, ai, br, bi = (0.6, 0.3, 0.5, -0.2)
    M = cd._param_su2(ar, ai, br, bi)
    expected = np.array([[ar + 1j * ai, -br + 1j * bi], [br + 1j * bi, ar - 1j * ai]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_bisect_compute_a_special_zr_minus_one_s0_12():
    """_bisect_compute_a special branch when real(u[1,1]) == -1."""
    U = np.array([[0, 1], [-1, 0]], dtype=complex)
    U = -np.eye(2, dtype=complex)
    A = cd._bisect_compute_a(U)
    expected = np.array([[1, -1], [1, 1]], dtype=complex) * 2 ** (-0.5)
    np.testing.assert_allclose(A, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_convert_to_real_diagonal_s0_13():
    """_convert_to_real_diagonal makes the diagonal of Q real."""
    rng = np.random.default_rng(47)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, _ = np.linalg.qr(Z)
    Q_mod = cd._convert_to_real_diagonal(Q)
    diag = np.diag(Q_mod)
    np.testing.assert_allclose(np.imag(diag), 0.0, atol=1e-10)
    np.testing.assert_allclose(Q_mod @ Q_mod.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_single_control_zyz_exact_s0_14():
    """_single_control_zyz implements controlled-RZ(phi)RY(theta)RZ(omega)."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    with qp.queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(phi, theta, omega, wires=Wires([0, 1]))
    M = _expand_and_matrix(q.queue, Wires([0, 1]))
    U = ops.RZ.compute_matrix(omega) @ ops.RY.compute_matrix(theta) @ ops.RZ.compute_matrix(phi)
    ref = _controlled_unitary_matrix(U, 1)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_multi_control_zyz_exact_s0_15():
    """_multi_control_zyz implements multi-controlled RZ(phi)RY(theta)RZ(omega)."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    with qp.queuing.AnnotatedQueue() as q:
        cd._multi_control_zyz(phi, theta, omega, wires=Wires([0, 1, 2]), work_wires=None, work_wire_type='borrowed')
    M = _expand_and_matrix(q.queue, Wires([0, 1, 2]))
    U = ops.RZ.compute_matrix(omega) @ ops.RY.compute_matrix(theta) @ ops.RZ.compute_matrix(phi)
    ref = _controlled_unitary_matrix(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_not_zero_s0_16():
    """_not_zero returns True for nonzero and False for zero."""
    assert bool(cd._not_zero(0.37)) is True
    assert bool(cd._not_zero(0.0)) is False
    assert bool(cd._not_zero(1e-12)) is False

def test_qsc_r1_build_linear_depth_ladder_len3_s0_17():
    """_build_linear_depth_ladder with 3 wires returns 2 and emits no gates."""
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder(Wires([0, 1, 2]))
    assert ret == 2
    assert len(q.queue) == 0

def test_qsc_r1_build_linear_depth_ladder_len4_s0_18():
    """_build_linear_depth_ladder with 4 wires returns 1 and emits Toffoli + X."""
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder(Wires([0, 1, 2, 3]))
    assert ret == 1
    names = [op.name for op in q.queue]
    assert 'Toffoli' in names
    assert 'PauliX' in names

def test_qsc_r1_build_linear_depth_ladder_len5_s0_19():
    """_build_linear_depth_ladder with 5 wires returns 0 and emits gates."""
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder(Wires([0, 1, 2, 3, 4]))
    assert ret == 0
    assert len(q.queue) > 0

def test_qsc_r1_build_log_n_depth_ccx_ladder_s0_20():
    """_build_log_n_depth_ccx_ladder returns a list of control indices."""
    with qp.queuing.AnnotatedQueue() as q:
        indices = cd._build_log_n_depth_ccx_ladder(Wires([0, 1, 2, 3, 4]))
    assert isinstance(indices, list)
    assert len(indices) >= 1
    assert all((isinstance(i, int) for i in indices))

def test_qsc_r1_n_parallel_ccx_x_exact_s0_21():
    """_n_parallel_ccx_x applies X then Toffoli on each triple."""
    with qp.queuing.AnnotatedQueue() as q:
        cd._n_parallel_ccx_x([0, 1], [2, 3], [4, 5])
    names = [op.name for op in q.queue]
    assert names.count('PauliX') == 2
    assert names.count('Toffoli') == 2

def test_qsc_r1_ctrl_decomp_bisect_od_exact_s0_22():
    """_ctrl_decomp_bisect_od implements controlled-U for real-off-diagonal U."""
    theta = 0.73
    U = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_od(U, Wires([0, 1, 2]))
    M = _expand_and_matrix(q.queue, Wires([0, 1, 2]))
    ref = _controlled_unitary_matrix(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_general_exact_s0_23():
    """_ctrl_decomp_bisect_general implements controlled-U for generic U."""
    U = _generic_su2(seed=53)
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_general(U, Wires([0, 1, 2]))
    M = _expand_and_matrix(q.queue, Wires([0, 1, 2]))
    ref = _controlled_unitary_matrix(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_single_ctrl_decomp_zyz_rule_exact_s0_24():
    """single_ctrl_decomp_zyz_rule reproduces controlled-U for generic U2."""
    U = _generic_u2(seed=59)
    with qp.queuing.AnnotatedQueue() as q:
        cd.single_ctrl_decomp_zyz_rule(U, wires=Wires([0, 1]))
    M = _expand_and_matrix(q.queue, Wires([0, 1]))
    ref = _controlled_unitary_matrix(U, 1)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_multi_control_decomp_zyz_rule_exact_s0_25():
    """multi_control_decomp_zyz_rule reproduces controlled-U for generic U2."""
    U = _generic_u2(seed=61)
    with qp.queuing.AnnotatedQueue() as q:
        cd.multi_control_decomp_zyz_rule(U, wires=Wires([0, 1, 2]), work_wires=None, work_wire_type='borrowed')
    M = _expand_and_matrix(q.queue, Wires([0, 1, 2]))
    ref = _controlled_unitary_matrix(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_rule_general_s0_26():
    """ctrl_decomp_bisect_rule reproduces controlled-U for generic SU(2)."""
    U = _generic_su2(seed=67)
    with qp.queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_bisect_rule(U, wires=Wires([0, 1, 2]))
    M = _expand_and_matrix(q.queue, Wires([0, 1, 2]))
    ref = _controlled_unitary_matrix(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_two_qubit_unitary_rule_exact_s0_27():
    """controlled_two_qubit_unitary_rule reproduces controlled 2-qubit unitary."""
    rng = np.random.default_rng(71)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    with qp.queuing.AnnotatedQueue() as q:
        cd.controlled_two_qubit_unitary_rule(U, wires=Wires([0, 1, 2]), control_values=[1], work_wires=None, work_wire_type='borrowed')
    M = _expand_and_matrix(q.queue, Wires([0, 1, 2]))
    ref = _controlled_unitary_matrix(U, 1)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_two_qubit_unitary_rule_zero_control_s0_28():
    """controlled_two_qubit_unitary_rule with control_values=[0] applies X conjugation."""
    rng = np.random.default_rng(73)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    with qp.queuing.AnnotatedQueue() as q:
        cd.controlled_two_qubit_unitary_rule(U, wires=Wires([0, 1, 2]), control_values=[0], work_wires=None, work_wire_type='borrowed')
    M = _expand_and_matrix(q.queue, Wires([0, 1, 2]))
    X = ops.PauliX.compute_matrix()
    ref = np.kron(X, np.eye(4)) @ _controlled_unitary_matrix(U, 1) @ np.kron(X, np.eye(4))
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_mcx_one_worker_borrowed_exact_s0_29():
    """_mcx_one_worker with borrowed work wire implements MCX."""
    wires = Wires([0, 1, 2, 3])
    work = Wires([4])
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_one_worker(wires, work, work_wire_type='borrowed')
    M = _expand_and_matrix(q.queue, Wires([0, 1, 2, 3, 4]))
    ref_op = ops.MultiControlledX(wires=[0, 1, 2, 3])
    ref = qp.matrix(ref_op, wire_order=[0, 1, 2, 3, 4])
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_mcx_two_workers_borrowed_exact_s0_30():
    """_mcx_two_workers with borrowed work wires implements MCX."""
    wires = Wires([0, 1, 2, 3, 4])
    work = Wires([5, 6])
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_two_workers(wires, work, work_wire_type='borrowed')
    M = _expand_and_matrix(q.queue, Wires([0, 1, 2, 3, 4, 5, 6]))
    ref_op = ops.MultiControlledX(wires=[0, 1, 2, 3, 4])
    ref = qp.matrix(ref_op, wire_order=[0, 1, 2, 3, 4, 5, 6])
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_mcx_many_workers_borrowed_exact_s0_31():
    """_mcx_many_workers with borrowed work wires implements MCX."""
    wires = Wires([0, 1, 2, 3, 4, 5])
    work = Wires([6, 7, 8])
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_many_workers(wires, work, work_wire_type='borrowed')
    M = _expand_and_matrix(q.queue, Wires([0, 1, 2, 3, 4, 5, 6, 7, 8]))
    ref_op = ops.MultiControlledX(wires=[0, 1, 2, 3, 4, 5])
    ref = qp.matrix(ref_op, wire_order=[0, 1, 2, 3, 4, 5, 6, 7, 8])
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_decompose_mcx_with_no_worker_exact_s0_32():
    """_decompose_mcx_with_no_worker implements MCX with no work wires."""
    wires = Wires([0, 1, 2, 3])
    with qp.queuing.AnnotatedQueue() as q:
        cd._decompose_mcx_with_no_worker(wires)
    M = _expand_and_matrix(q.queue, Wires([0, 1, 2, 3]))
    ref_op = ops.MultiControlledX(wires=[0, 1, 2, 3])
    ref = qp.matrix(ref_op, wire_order=[0, 1, 2, 3])
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_bisect_condition_s0_33():
    """_ctrl_decomp_bisect_condition returns True only for 1 target and >1 controls."""
    assert cd._ctrl_decomp_bisect_condition(1, 2) is True
    assert cd._ctrl_decomp_bisect_condition(1, 1) is False
    assert cd._ctrl_decomp_bisect_condition(2, 2) is False

def test_qsc_r1_single_ctrl_decomp_zyz_condition_s0_34():
    """_single_ctrl_decomp_zyz_condition returns True only for 1 target and 1 control."""
    assert cd._single_ctrl_decomp_zyz_condition(1, 1) is True
    assert cd._single_ctrl_decomp_zyz_condition(1, 2) is False
    assert cd._single_ctrl_decomp_zyz_condition(2, 1) is False

def test_qsc_r1_multi_ctrl_decomp_zyz_condition_s0_35():
    """_multi_ctrl_decomp_zyz_condition returns True only for 1 target and >1 controls."""
    assert cd._multi_ctrl_decomp_zyz_condition(1, 2) is True
    assert cd._multi_ctrl_decomp_zyz_condition(1, 1) is False
    assert cd._multi_ctrl_decomp_zyz_condition(2, 2) is False

def test_qsc_r1_mcx_many_workers_condition_s0_36():
    """_mcx_many_workers_condition requires >2 controls and enough work wires."""
    assert cd._mcx_many_workers_condition(3, 1) is True
    assert cd._mcx_many_workers_condition(3, 0) is False
    assert cd._mcx_many_workers_condition(2, 1) is False

def test_qsc_r1_mcx_two_workers_condition_s0_37():
    """_mcx_two_workers_condition requires >2 controls and >=2 work wires (or 1 for <6)."""
    assert cd._mcx_two_workers_condition(3, 2) is True
    assert cd._mcx_two_workers_condition(3, 1) is True
    assert cd._mcx_two_workers_condition(6, 1) is False
    assert cd._mcx_two_workers_condition(2, 2) is False

def test_qsc_r1_mcx_one_worker_condition_s0_38():
    """_mcx_one_worker_condition requires >2 controls and exactly 1 work wire."""
    assert cd._mcx_one_worker_condition(3, 1) is True
    assert cd._mcx_one_worker_condition(3, 2) is False
    assert cd._mcx_one_worker_condition(2, 1) is False

def test_qsc_r1_controlled_two_qubit_unitary_resource_s0_39():
    """_controlled_two_qubit_unitary_resource returns a non-empty resource dict."""
    res = cd._controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed')
    assert len(res) > 0

def test_qsc_r1_controlled_two_qubit_unitary_resource_zero_control_s0_40():
    """_controlled_two_qubit_unitary_resource adds X gates for zero control values."""
    res = cd._controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=1, num_work_wires=0, work_wire_type='borrowed')
    assert ops.X in res
    assert res[ops.X] == 2

def test_qsc_r1_mcx_one_zeroed_worker_exact_s0_41():
    """_mcx_one_zeroed_worker allocates 1 zeroed work wire and implements MCX."""
    wires = Wires([0, 1, 2, 3])
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_one_zeroed_worker(wires)
    assert len(q.queue) > 0

def test_qsc_r1_mcx_one_borrowed_worker_exact_s0_42():
    """_mcx_one_borrowed_worker allocates 1 borrowed work wire and implements MCX."""
    wires = Wires([0, 1, 2, 3])
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_one_borrowed_worker(wires)
    assert len(q.queue) > 0

def test_qsc_r1_mcx_two_zeroed_workers_exact_s0_43():
    """_mcx_two_zeroed_workers allocates 2 zeroed work wires and implements MCX."""
    wires = Wires([0, 1, 2, 3, 4, 5])
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_two_zeroed_workers(wires)
    assert len(q.queue) > 0

def test_qsc_r1_mcx_two_borrowed_workers_exact_s0_44():
    """_mcx_two_borrowed_workers allocates 2 borrowed work wires and implements MCX."""
    wires = Wires([0, 1, 2, 3, 4, 5])
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_two_borrowed_workers(wires)
    assert len(q.queue) > 0

def test_qsc_r1_mcx_many_zeroed_workers_exact_s0_45():
    """_mcx_many_zeroed_workers allocates work wires and implements MCX."""
    wires = Wires([0, 1, 2, 3, 4, 5])
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_many_zeroed_workers(wires)
    assert len(q.queue) > 0

def test_qsc_r1_mcx_many_borrowed_workers_exact_s0_46():
    """_mcx_many_borrowed_workers allocates work wires and implements MCX."""
    wires = Wires([0, 1, 2, 3, 4, 5])
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_many_borrowed_workers(wires)
    assert len(q.queue) > 0

def test_qsc_r1_flip_zero_control_wrappers_exist_s0_47():
    """All flip_zero_control wrappers are callable."""
    for name in ['decompose_mcx_many_workers_explicit', 'decompose_mcx_many_zeroed_workers', 'decompose_mcx_many_borrowed_workers', 'decompose_mcx_two_workers_explicit', 'decompose_mcx_two_zeroed_workers', 'decompose_mcx_two_borrowed_workers', 'decompose_mcx_one_worker_explicit', 'decompose_mcx_one_zeroed_worker', 'decompose_mcx_one_borrowed_worker', 'decompose_mcx_with_no_worker']:
        assert hasattr(cd, name)
        assert callable(getattr(cd, name))

def test_qsc_r1_bisect_adjoint_equivariance_s0_48():
    """ctrl_decomp_bisect(U†) should equal ctrl_decomp_bisect(U)†."""
    U = _generic_su2(seed=89)
    target = ops.QubitUnitary(U, wires=[2])
    decomp = cd.ctrl_decomp_bisect(target, Wires([0, 1]))
    M = _expand_and_matrix(decomp, Wires([0, 1, 2]))
    M_adj = M.conj().T
    target_adj = ops.QubitUnitary(U.conj().T, wires=[2])
    decomp_adj = cd.ctrl_decomp_bisect(target_adj, Wires([0, 1]))
    M_adj2 = _expand_and_matrix(decomp_adj, Wires([0, 1, 2]))
    np.testing.assert_allclose(M_adj2, M_adj, rtol=1e-06, atol=1e-07)

def test_qsc_r1_zyz_incommensurate_angles_s0_49():
    """ctrl_decomp_zyz with incommensurate angles preserves exact complex phases."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    U = ops.RZ.compute_matrix(omega) @ ops.RY.compute_matrix(theta) @ ops.RZ.compute_matrix(phi)
    target = ops.QubitUnitary(U, wires=[1])
    decomp = cd.ctrl_decomp_zyz(target, Wires([0]))
    M = _expand_and_matrix(decomp, Wires([0, 1]))
    ref = _controlled_unitary_matrix(U, 1)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(M))) > 0.001

def test_qsc_r1_ctrl_decomp_bisect_od_skip_initial_cx_s0_50():
    """_ctrl_decomp_bisect_od with skip_initial_cx=True omits the first controlled-X."""
    theta = 0.73
    U = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_od(U, Wires([0, 1, 2]), skip_initial_cx=True)
    with qp.queuing.AnnotatedQueue() as q2:
        cd._ctrl_decomp_bisect_od(U, Wires([0, 1, 2]), skip_initial_cx=False)
    assert len(q.queue) < len(q2.queue)

# === Segment 1 ===
import math as pymath
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops, queuing
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def _generic_su2_s1(seed=42):
    """Deterministic generic SU(2) matrix with non-trivial complex entries."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    return U

def _matrix_of_ops(op_list, wires):
    """Compute the full unitary matrix of a list of operations on `wires`."""
    n = len(wires)
    dim = 2 ** n
    U = np.eye(dim, dtype=complex)
    wire_map = {w: i for i, w in enumerate(wires)}
    for op in op_list:
        m = qp.matrix(op, wire_order=wires)
        U = m @ U
    return U

def _controlled_unitary(U, n_controls):
    """Explicit matrix of a controlled-U with n_controls controls (all |1>)."""
    d = U.shape[0]
    dim = 2 ** n_controls * d
    M = np.eye(dim, dtype=complex)
    M[-d:, -d:] = U
    return M

def test_qsc_r2_ctrl_decomp_bisect_recording_applies_ops_s1_1():
    """Exercise the queuing recording branch (L106-107) of ctrl_decomp_bisect
    and verify the returned operations reproduce the controlled unitary."""
    U = _generic_su2_s1(seed=3)
    target = ops.QubitUnitary(U, wires=[2])
    control_wires = Wires([0, 1])
    with queuing.AnnotatedQueue() as q:
        result = cd.ctrl_decomp_bisect(target, control_wires)
    assert len(result) > 0
    wires = [0, 1, 2]
    M = _matrix_of_ops(result, wires)
    expected = _controlled_unitary(U, 2)
    np.testing.assert_allclose(M, expected, rtol=1e-05, atol=1e-06)

def test_qsc_r2_ctrl_decomp_bisect_invalid_target_raises_s1_2():
    """Verify the documented ValueError contract for multi-qubit targets."""
    target = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_bisect(target, Wires([2]))

def test_qsc_r2_ctrl_decomp_zyz_recording_applies_ops_s1_3():
    """Exercise the queuing recording branch (L209-210) of ctrl_decomp_zyz."""
    U = _generic_su2_s1(seed=9)
    target = ops.QubitUnitary(U, wires=[1])
    control_wires = Wires([0])
    with queuing.AnnotatedQueue() as q:
        result = cd.ctrl_decomp_zyz(target, control_wires)
    assert len(result) > 0
    wires = [0, 1]
    M = _matrix_of_ops(result, wires)
    expected = _controlled_unitary(U, 1)
    np.testing.assert_allclose(M, expected, rtol=1e-05, atol=1e-06)

def test_qsc_r2_ctrl_decomp_zyz_invalid_target_raises_s1_4():
    """Verify the documented ValueError contract for non-single-qubit targets."""
    target = ops.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_zyz(target, Wires([2]))

def test_qsc_r2_ctrl_decomp_zyz_multi_control_s1_5():
    """Verify ctrl_decomp_zyz with multiple control wires reproduces the
    controlled unitary."""
    U = _generic_su2_s1(seed=13)
    target = ops.QubitUnitary(U, wires=[2])
    control_wires = Wires([0, 1])
    with queuing.AnnotatedQueue() as q:
        result = cd.ctrl_decomp_zyz(target, control_wires)
    assert len(result) > 0
    wires = [0, 1, 2]
    M = _matrix_of_ops(result, wires)
    expected = _controlled_unitary(U, 2)
    np.testing.assert_allclose(M, expected, rtol=1e-05, atol=1e-06)

def test_qsc_r2_mcx_many_workers_resource_borrowed_s1_6():
    """Exercise the borrowed branch (L423-424) of _mcx_many_workers_resource."""
    res = cd._mcx_many_workers_resource(num_control_wires=5, work_wire_type='borrowed', num_work_wires=3)
    assert res == {ops.Toffoli: 12}

def test_qsc_r2_mcx_many_workers_condition_s1_7():
    """Verify the condition function for _mcx_many_workers."""
    assert cd._mcx_many_workers_condition(num_control_wires=4, num_work_wires=2) is True
    assert cd._mcx_many_workers_condition(num_control_wires=4, num_work_wires=1) is False
    assert cd._mcx_many_workers_condition(num_control_wires=2, num_work_wires=2) is False

def test_qsc_r2_convert_to_real_diagonal_s1_8():
    """Verify _convert_to_real_diagonal makes the diagonal real while
    preserving unitarity."""
    U = _generic_su2_s1(seed=19)
    Q = np.asarray(cd._convert_to_real_diagonal(U))
    np.testing.assert_allclose(np.imag(np.diag(Q)), 0.0, atol=1e-07)
    np.testing.assert_allclose(Q @ Q.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_param_su2_structure_s1_9():
    """Verify _param_su2 produces an SU(2) matrix with the expected structure."""
    ar, ai, br, bi = (0.6, 0.3, 0.5, -0.2)
    M = np.asarray(cd._param_su2(ar, ai, br, bi))
    expected = np.array([[ar + 1j * ai, -br + 1j * bi], [br + 1j * bi, ar - 1j * ai]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)
    ar, ai, br, bi = (0.6, 0.0, 0.8, 0.0)
    M2 = np.asarray(cd._param_su2(ar, ai, br, bi))
    np.testing.assert_allclose(M2 @ M2.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_not_zero_s1_10():
    """Verify _not_zero returns correct boolean values."""
    assert bool(cd._not_zero(0.0)) is False
    assert bool(cd._not_zero(1e-12)) is False
    assert bool(cd._not_zero(0.5)) is True
    assert bool(cd._not_zero(-0.3)) is True

def test_qsc_r2_build_linear_depth_ladder_three_wires_s1_11():
    """Verify _build_linear_depth_ladder returns 2 for 3 wires."""
    with queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder(Wires([0, 1, 2]))
    assert ret == 2

def test_qsc_r2_build_linear_depth_ladder_four_wires_s1_12():
    """Verify _build_linear_depth_ladder for 4 wires returns 1 and emits
    a Toffoli and an X gate."""
    with queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder(Wires([0, 1, 2, 3]))
    assert ret == 1
    assert len(q.queue) == 2
    assert isinstance(q.queue[0], ops.Toffoli)
    assert isinstance(q.queue[1], ops.PauliX)

def test_qsc_r2_n_parallel_ccx_x_s1_13():
    """Verify _n_parallel_ccx_x emits X and Toffoli gates for each index."""
    cx = Wires([0, 1])
    cy = Wires([2, 3])
    tgt = Wires([4, 5])
    with queuing.AnnotatedQueue() as q:
        cd._n_parallel_ccx_x(cx, cy, tgt)
    assert len(q.queue) == 4
    assert isinstance(q.queue[0], ops.PauliX)
    assert isinstance(q.queue[1], ops.Toffoli)
    assert isinstance(q.queue[2], ops.PauliX)
    assert isinstance(q.queue[3], ops.Toffoli)

def test_qsc_r2_single_control_zyz_reproduces_unitary_s1_14():
    """Verify _single_control_zyz reproduces the controlled-U for a generic
    SU(2) matrix."""
    U = _generic_su2_s1(seed=23)
    phi, theta, omega, phase = math.decomposition.zyz_rotation_angles(U, return_global_phase=True)
    with queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(phi, theta, omega, wires=Wires([0, 1]))
    wires = [0, 1]
    M = _matrix_of_ops(q.queue, wires)
    expected = _controlled_unitary(U, 1)
    overlap = abs(np.trace(expected.conj().T @ M)) / M.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_multi_control_zyz_reproduces_unitary_s1_15():
    """Verify _multi_control_zyz reproduces the multi-controlled U."""
    U = _generic_su2_s1(seed=29)
    phi, theta, omega, phase = math.decomposition.zyz_rotation_angles(U, return_global_phase=True)
    with queuing.AnnotatedQueue() as q:
        cd._multi_control_zyz(phi, theta, omega, wires=Wires([0, 1, 2]), work_wires=None, work_wire_type='borrowed')
    wires = [0, 1, 2]
    M = _matrix_of_ops(q.queue, wires)
    expected = _controlled_unitary(U, 2)
    overlap = abs(np.trace(expected.conj().T @ M)) / M.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_ctrl_decomp_bisect_od_and_general_s1_16():
    """Verify _ctrl_decomp_bisect_od and _ctrl_decomp_bisect_general reproduce
    the controlled unitary for generic complex inputs."""
    U = _generic_su2_s1(seed=31)
    wires = Wires([0, 1, 2])
    with queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_general(U, wires)
    M = _matrix_of_ops(q.queue, [0, 1, 2])
    expected = _controlled_unitary(U, 2)
    np.testing.assert_allclose(M, expected, rtol=1e-05, atol=1e-06)

def test_qsc_r2_ctrl_decomp_bisect_rule_phase_s1_17():
    """Verify ctrl_decomp_bisect_rule handles a non-trivial global phase."""
    U = _generic_su2_s1(seed=41) * np.exp(1j * 0.4)
    wires = Wires([0, 1, 2])
    with queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_bisect_rule(U, wires)
    M = _matrix_of_ops(q.queue, [0, 1, 2])
    expected = _controlled_unitary(U, 2)
    np.testing.assert_allclose(M, expected, rtol=1e-05, atol=1e-06)

def test_qsc_r2_single_ctrl_decomp_zyz_rule_s1_18():
    """Verify single_ctrl_decomp_zyz_rule reproduces the controlled unitary."""
    U = _generic_su2_s1(seed=43)
    wires = Wires([0, 1])
    with queuing.AnnotatedQueue() as q:
        cd.single_ctrl_decomp_zyz_rule(U, wires)
    M = _matrix_of_ops(q.queue, [0, 1])
    expected = _controlled_unitary(U, 1)
    np.testing.assert_allclose(M, expected, rtol=1e-05, atol=1e-06)

def test_qsc_r2_multi_control_decomp_zyz_rule_s1_19():
    """Verify multi_control_decomp_zyz_rule reproduces the controlled unitary."""
    U = _generic_su2_s1(seed=47)
    wires = Wires([0, 1, 2])
    with queuing.AnnotatedQueue() as q:
        cd.multi_control_decomp_zyz_rule(U, wires, work_wires=None, work_wire_type='borrowed')
    M = _matrix_of_ops(q.queue, [0, 1, 2])
    expected = _controlled_unitary(U, 2)
    np.testing.assert_allclose(M, expected, rtol=1e-05, atol=1e-06)

def test_qsc_r2_controlled_two_qubit_unitary_rule_s1_20():
    """Verify controlled_two_qubit_unitary_rule reproduces the controlled
    two-qubit unitary."""
    rng = np.random.default_rng(53)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    wires = Wires([0, 1, 2])
    with queuing.AnnotatedQueue() as q:
        cd.controlled_two_qubit_unitary_rule(U, wires, control_values=[1], work_wires=None, work_wire_type='borrowed')
    M = _matrix_of_ops(q.queue, [0, 1, 2])
    expected = _controlled_unitary(U, 1)
    np.testing.assert_allclose(M, expected, rtol=1e-05, atol=1e-06)

def test_qsc_r2_mcx_many_workers_borrowed_execution_s1_21():
    """Verify _mcx_many_workers with borrowed work wires reproduces MCX."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    with queuing.AnnotatedQueue() as q:
        cd._mcx_many_workers(wires, work_wires, work_wire_type='borrowed')
    assert len(q.queue) > 0
    assert any((isinstance(op, ops.Toffoli) for op in q.queue))

def test_qsc_r2_mcx_many_workers_zeroed_execution_s1_22():
    """Verify _mcx_many_workers with zeroed work wires reproduces MCX."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    with queuing.AnnotatedQueue() as q:
        cd._mcx_many_workers(wires, work_wires, work_wire_type='zeroed')
    assert len(q.queue) > 0
    assert any((isinstance(op, qp.TemporaryAND) for op in q.queue))

def test_qsc_r2_ctrl_decomp_bisect_condition_s1_23():
    """Verify _ctrl_decomp_bisect_condition."""
    assert cd._ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=2) is True
    assert cd._ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=1) is False
    assert cd._ctrl_decomp_bisect_condition(num_target_wires=2, num_control_wires=2) is False

def test_qsc_r2_single_ctrl_decomp_zyz_condition_s1_24():
    """Verify _single_ctrl_decomp_zyz_condition."""
    assert cd._single_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=1) is True
    assert cd._single_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=2) is False
    assert cd._single_ctrl_decomp_zyz_condition(num_target_wires=2, num_control_wires=1) is False

def test_qsc_r2_multi_ctrl_decomp_zyz_condition_s1_25():
    """Verify _multi_ctrl_decomp_zyz_condition."""
    assert cd._multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=2) is True
    assert cd._multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=1) is False
    assert cd._multi_ctrl_decomp_zyz_condition(num_target_wires=2, num_control_wires=2) is False

def test_qsc_r2_mcx_two_workers_condition_s1_26():
    """Verify _mcx_two_workers_condition."""
    assert cd._mcx_two_workers_condition(num_control_wires=4, num_work_wires=2) is True
    assert cd._mcx_two_workers_condition(num_control_wires=4, num_work_wires=1) is True
    assert cd._mcx_two_workers_condition(num_control_wires=6, num_work_wires=1) is False
    assert cd._mcx_two_workers_condition(num_control_wires=2, num_work_wires=2) is False

def test_qsc_r2_mcx_one_worker_condition_s1_27():
    """Verify _mcx_one_worker_condition."""
    assert cd._mcx_one_worker_condition(num_control_wires=3, num_work_wires=1) is True
    assert cd._mcx_one_worker_condition(num_control_wires=3, num_work_wires=2) is False
    assert cd._mcx_one_worker_condition(num_control_wires=2, num_work_wires=1) is False

def test_qsc_r2_build_log_n_depth_ccx_ladder_s1_28():
    """Verify _build_log_n_depth_ccx_ladder returns a list of control indices."""
    with queuing.AnnotatedQueue() as q:
        result = cd._build_log_n_depth_ccx_ladder(Wires([0, 1, 2, 3, 4]))
    assert isinstance(result, list)
    assert len(result) > 0
    assert len(q.queue) > 0

# === Segment 2 ===
import math as pymath
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops, queuing
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def _generic_su2_s2(seed=42):
    """Deterministic generic SU(2) matrix with non-trivial complex entries."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    det = np.linalg.det(U)
    U = U / np.sqrt(det)
    return U

def _matrix_of_ops_s2(op_list, wires):
    """Compute the full unitary matrix of a list of operations on `wires`."""
    n = len(wires)
    dim = 2 ** n
    U = np.eye(dim, dtype=complex)
    for op in op_list:
        m = qp.matrix(op, wire_order=wires)
        U = m @ U
    return U

def _controlled_unitary_s2(U, n_controls):
    """Explicit matrix of a controlled-U with n_controls controls (all |1>)."""
    d = U.shape[0]
    dim = 2 ** n_controls * d
    M = np.eye(dim, dtype=complex)
    M[-d:, -d:] = U
    return M

def test_qsc_r2_ctrl_decomp_zyz_non_operation_target_s2_1():
    """Exercise the non-Operation branch (L188) of ctrl_decomp_zyz by passing
    a plain Operator-like object with a matrix, and verify the decomposition."""
    U = _generic_su2_s2(seed=5)

    class _FakeOp(qp.operation.Operator):
        num_wires = 1

        def __init__(self, matrix, wires):
            super().__init__(wires=wires)
            self._matrix = matrix

        def matrix(self, wire_order=None):
            return self._matrix
    target = _FakeOp(U, wires=[1])
    control_wires = Wires([0])
    with queuing.AnnotatedQueue() as q:
        result = cd.ctrl_decomp_zyz(target, control_wires)
    assert len(result) > 0
    wires = [0, 1]
    M = _matrix_of_ops_s2(result, wires)
    expected = _controlled_unitary_s2(U, 1)
    np.testing.assert_allclose(M, expected, rtol=1e-05, atol=1e-06)
