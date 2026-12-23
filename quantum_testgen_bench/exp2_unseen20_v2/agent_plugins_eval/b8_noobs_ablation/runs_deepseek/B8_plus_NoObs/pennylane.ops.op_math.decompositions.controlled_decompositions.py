# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

def _random_su2(seed=42):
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

def _circuit_matrix(ops_list, n_wires):
    """Compute the full unitary matrix of a list of operations on n_wires."""
    tape = qp.tape.QuantumScript(ops_list)
    return qp.matrix(tape, wire_order=list(range(n_wires)))

def _controlled_unitary(U, n_control):
    """Reference controlled-U matrix with n_control controls (all-ones control)."""
    d = U.shape[0]
    dim = 2 ** n_control * d
    M = np.eye(dim, dtype=complex)
    M[-d:, -d:] = U
    return M

def test_qsc_noobs_r1_ctrl_decomp_bisect_general_su2_s0_1():
    """ctrl_decomp_bisect on a generic complex SU(2) target with 2 controls."""
    U = _random_su2(seed=7)
    target = ops.QubitUnitary(U, wires=[2])
    controls = Wires([0, 1])
    decomp = cd.ctrl_decomp_bisect(target, controls)
    assert len(decomp) > 0
    M = _circuit_matrix(decomp, 3)
    ref = _controlled_unitary(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_bisect_od_branch_s0_2():
    """ctrl_decomp_bisect with a real off-diagonal SU(2) (od branch)."""
    theta = 0.73
    U = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    target = ops.QubitUnitary(U, wires=[2])
    decomp = cd.ctrl_decomp_bisect(target, Wires([0, 1]))
    M = _circuit_matrix(decomp, 3)
    ref = _controlled_unitary(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_bisect_md_branch_s0_3():
    """ctrl_decomp_bisect with a real-diagonal SU(2) (md branch)."""
    phi = 0.37
    U = np.array([[np.exp(-1j * phi / 2), 0], [0, np.exp(1j * phi / 2)]], dtype=complex)
    target = ops.QubitUnitary(U, wires=[2])
    decomp = cd.ctrl_decomp_bisect(target, Wires([0, 1]))
    M = _circuit_matrix(decomp, 3)
    ref = _controlled_unitary(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_bisect_rejects_multiqubit_s0_4():
    """ctrl_decomp_bisect raises ValueError for multi-qubit target."""
    U = _random_unitary(4, seed=3)
    target = ops.QubitUnitary(U, wires=[1, 2])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_bisect(target, Wires([0]))

def test_qsc_noobs_r1_ctrl_decomp_zyz_single_control_s0_5():
    """ctrl_decomp_zyz with a single control reproduces controlled-U."""
    U = _random_su2(seed=11)
    target = ops.QubitUnitary(U, wires=[1])
    decomp = cd.ctrl_decomp_zyz(target, Wires([0]))
    M = _circuit_matrix(decomp, 2)
    ref = _controlled_unitary(U, 1)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_zyz_multi_control_s0_6():
    """ctrl_decomp_zyz with two controls reproduces controlled-U."""
    U = _random_su2(seed=13)
    target = ops.QubitUnitary(U, wires=[2])
    decomp = cd.ctrl_decomp_zyz(target, Wires([0, 1]))
    M = _circuit_matrix(decomp, 3)
    ref = _controlled_unitary(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_zyz_global_phase_s0_7():
    """ctrl_decomp_zyz handles a target with nontrivial global phase."""
    U = _random_su2(seed=17) * np.exp(1j * 0.61)
    target = ops.QubitUnitary(U, wires=[1])
    decomp = cd.ctrl_decomp_zyz(target, Wires([0]))
    M = _circuit_matrix(decomp, 2)
    ref = _controlled_unitary(U, 1)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_zyz_rejects_multiqubit_s0_8():
    """ctrl_decomp_zyz raises ValueError for multi-qubit target."""
    U = _random_unitary(4, seed=5)
    target = ops.QubitUnitary(U, wires=[1, 2])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_zyz(target, Wires([0]))

def test_qsc_noobs_r1_single_control_zyz_matrix_s0_9():
    """_single_control_zyz implements the controlled ZYZ decomposition."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    with qp.queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(phi, theta, omega, wires=Wires([0, 1]))
    M = _circuit_matrix(q.queue, 2)
    RZ = lambda a: np.array([[np.exp(-1j * a / 2), 0], [0, np.exp(1j * a / 2)]], dtype=complex)
    RY = lambda a: np.array([[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]], dtype=complex)
    U = RZ(omega) @ RY(theta) @ RZ(phi)
    ref = _controlled_unitary(U, 1)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multi_control_zyz_matrix_s0_10():
    """_multi_control_zyz implements the multi-controlled ZYZ decomposition."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    with qp.queuing.AnnotatedQueue() as q:
        cd._multi_control_zyz(phi, theta, omega, wires=Wires([0, 1, 2]), work_wires=None, work_wire_type='borrowed')
    M = _circuit_matrix(q.queue, 3)
    RZ = lambda a: np.array([[np.exp(-1j * a / 2), 0], [0, np.exp(1j * a / 2)]], dtype=complex)
    RY = lambda a: np.array([[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]], dtype=complex)
    U = RZ(omega) @ RY(theta) @ RZ(phi)
    ref = _controlled_unitary(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_not_zero_s0_11():
    """_not_zero returns True for nonzero and False for zero."""
    assert bool(cd._not_zero(0.37)) is True
    assert bool(cd._not_zero(0.0)) is False
    assert bool(cd._not_zero(1e-12)) is False

def test_qsc_noobs_r1_convert_to_real_diagonal_s0_12():
    """_convert_to_real_diagonal makes the diagonal real while preserving unitarity."""
    U = _random_su2(seed=23)
    q = math.array(U)
    q_mod = cd._convert_to_real_diagonal(q)
    diag = np.diag(np.array(q_mod))
    np.testing.assert_allclose(np.imag(diag), 0.0, atol=1e-07)
    qm = np.array(q_mod)
    np.testing.assert_allclose(qm @ qm.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_bisect_compute_a_special_zr_minus_one_s0_13():
    """_bisect_compute_a handles the zr == -1 special case."""
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    U = np.array([[1j, 0], [0, -1j]], dtype=complex)
    U = np.array([[-1, 0], [0, -1]], dtype=complex)
    A = np.array(cd._bisect_compute_a(math.array(U)))
    ref = np.array([[1, -1], [1, 1]], dtype=complex) * 2 ** (-0.5)
    np.testing.assert_allclose(A, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_bisect_general_matrix_s0_14():
    """_ctrl_decomp_bisect_general reproduces controlled-U for generic SU(2)."""
    U = _random_su2(seed=37)
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_general(math.array(U), Wires([0, 1, 2]))
    M = _circuit_matrix(q.queue, 3)
    ref = _controlled_unitary(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_bisect_od_matrix_s0_15():
    """_ctrl_decomp_bisect_od reproduces controlled-U for real off-diagonal SU(2)."""
    theta = 0.73
    U = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_od(math.array(U), Wires([0, 1, 2]))
    M = _circuit_matrix(q.queue, 3)
    ref = _controlled_unitary(U, 2)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_build_linear_depth_ladder_3_s0_16():
    """_build_linear_depth_ladder on 3 wires returns 2 and emits no gates."""
    with qp.queuing.AnnotatedQueue() as q:
        idx = cd._build_linear_depth_ladder(Wires([0, 1, 2]))
    assert idx == 2
    assert len(q.queue) == 0

def test_qsc_noobs_r1_build_linear_depth_ladder_4_s0_17():
    """_build_linear_depth_ladder on 4 wires returns 1 and emits Toffoli + X."""
    with qp.queuing.AnnotatedQueue() as q:
        idx = cd._build_linear_depth_ladder(Wires([0, 1, 2, 3]))
    assert idx == 1
    assert len(q.queue) == 2
    assert isinstance(q.queue[0], ops.Toffoli)
    assert isinstance(q.queue[1], ops.PauliX)

def test_qsc_noobs_r1_build_linear_depth_ladder_5_s0_18():
    """_build_linear_depth_ladder on 5 wires returns 0 and emits gates."""
    with qp.queuing.AnnotatedQueue() as q:
        idx = cd._build_linear_depth_ladder(Wires([0, 1, 2, 3, 4]))
    assert idx == 0
    assert len(q.queue) > 0

def test_qsc_noobs_r1_build_log_n_depth_ccx_ladder_s0_19():
    """_build_log_n_depth_ccx_ladder returns a list of control indices."""
    with qp.queuing.AnnotatedQueue() as q:
        result = cd._build_log_n_depth_ccx_ladder(Wires([0, 1, 2, 3, 4]))
    assert isinstance(result, list)
    assert len(result) >= 1
    assert all((isinstance(i, int) for i in result))

def test_qsc_noobs_r1_n_parallel_ccx_x_s0_20():
    """_n_parallel_ccx_x emits X and Toffoli gates for each parallel pair."""
    with qp.queuing.AnnotatedQueue() as q:
        cd._n_parallel_ccx_x(Wires([0, 1]), Wires([2, 3]), Wires([4, 5]))
    assert len(q.queue) == 4
    assert isinstance(q.queue[0], ops.PauliX)
    assert isinstance(q.queue[1], ops.Toffoli)
    assert isinstance(q.queue[2], ops.PauliX)
    assert isinstance(q.queue[3], ops.Toffoli)

def test_qsc_noobs_r1_controlled_two_qubit_unitary_rule_s0_21():
    """controlled_two_qubit_unitary_rule reproduces controlled 2-qubit unitary."""
    U = _random_unitary(4, seed=41)
    with qp.queuing.AnnotatedQueue() as q:
        cd.controlled_two_qubit_unitary_rule(U, wires=Wires([0, 1, 2]), control_values=[1], work_wires=None, work_wire_type='borrowed')
    M = _circuit_matrix(q.queue, 3)
    ref = _controlled_unitary(U, 1)
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_controlled_two_qubit_unitary_rule_zero_control_s0_22():
    """controlled_two_qubit_unitary_rule with zero control value flips control."""
    U = _random_unitary(4, seed=43)
    with qp.queuing.AnnotatedQueue() as q:
        cd.controlled_two_qubit_unitary_rule(U, wires=Wires([0, 1, 2]), control_values=[0], work_wires=None, work_wire_type='borrowed')
    M = _circuit_matrix(q.queue, 3)
    ref = np.eye(8, dtype=complex)
    ref[:4, :4] = U
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_mcx_one_worker_borrowed_s0_23():
    """_mcx_one_worker with borrowed work wire implements MCX."""
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_one_worker(Wires([0, 1, 2, 3]), work_wires=Wires([4]), work_wire_type='borrowed')
    M = _circuit_matrix(q.queue, 5)
    ref = np.eye(32, dtype=complex)
    for i in range(32):
        bits = [i >> 4 - k & 1 for k in range(5)]
        if bits[0] == 1 and bits[1] == 1 and (bits[2] == 1):
            j = i ^ 1 << 1
            ref[j, i] = 1.0
            ref[i, i] = 0.0
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_decompose_mcx_with_no_worker_s0_24():
    """_decompose_mcx_with_no_worker implements MCX with no work wires."""
    with qp.queuing.AnnotatedQueue() as q:
        cd._decompose_mcx_with_no_worker(Wires([0, 1, 2, 3]))
    M = _circuit_matrix(q.queue, 4)
    ref = np.eye(16, dtype=complex)
    for i in range(16):
        bits = [i >> 3 - k & 1 for k in range(4)]
        if bits[0] == 1 and bits[1] == 1 and (bits[2] == 1):
            j = i ^ 1 << 0
            ref[j, i] = 1.0
            ref[i, i] = 0.0
    np.testing.assert_allclose(M, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_bisect_condition_s0_25():
    """_ctrl_decomp_bisect_condition checks target=1 and controls>1."""
    assert cd._ctrl_decomp_bisect_condition(1, 2) is True
    assert cd._ctrl_decomp_bisect_condition(1, 1) is False
    assert cd._ctrl_decomp_bisect_condition(2, 2) is False

def test_qsc_noobs_r1_single_ctrl_decomp_zyz_condition_s0_26():
    """_single_ctrl_decomp_zyz_condition checks target=1 and controls=1."""
    assert cd._single_ctrl_decomp_zyz_condition(1, 1) is True
    assert cd._single_ctrl_decomp_zyz_condition(1, 2) is False
    assert cd._single_ctrl_decomp_zyz_condition(2, 1) is False

def test_qsc_noobs_r1_multi_ctrl_decomp_zyz_condition_s0_27():
    """_multi_ctrl_decomp_zyz_condition checks target=1 and controls>1."""
    assert cd._multi_ctrl_decomp_zyz_condition(1, 2) is True
    assert cd._multi_ctrl_decomp_zyz_condition(1, 1) is False
    assert cd._multi_ctrl_decomp_zyz_condition(2, 2) is False

def test_qsc_noobs_r1_mcx_many_workers_condition_s0_28():
    """_mcx_many_workers_condition checks controls>2 and enough work wires."""
    assert cd._mcx_many_workers_condition(4, 2) is True
    assert cd._mcx_many_workers_condition(4, 1) is False
    assert cd._mcx_many_workers_condition(2, 2) is False

def test_qsc_noobs_r1_mcx_two_workers_condition_s0_29():
    """_mcx_two_workers_condition checks controls>2 and work wire constraints."""
    assert cd._mcx_two_workers_condition(4, 2) is True
    assert cd._mcx_two_workers_condition(4, 1) is True
    assert cd._mcx_two_workers_condition(6, 1) is False
    assert cd._mcx_two_workers_condition(2, 2) is False

def test_qsc_noobs_r1_mcx_one_worker_condition_s0_30():
    """_mcx_one_worker_condition checks controls>2 and exactly 1 work wire."""
    assert cd._mcx_one_worker_condition(3, 1) is True
    assert cd._mcx_one_worker_condition(3, 2) is False
    assert cd._mcx_one_worker_condition(2, 1) is False

def test_qsc_noobs_r1_ctrl_decomp_bisect_resources_s0_31():
    """_ctrl_decomp_bisect_resources returns expected resource counts."""
    res_even = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=2)
    assert len(res_even) > 0
    res_odd = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)
    assert len(res_odd) > 0
    assert sum(res_even.values()) > 0
    assert sum(res_odd.values()) > 0

def test_qsc_noobs_r1_single_ctrl_decomp_zyz_resources_s0_32():
    """_single_ctrl_decomp_zyz_resources returns expected gate counts."""
    res = cd._single_ctrl_decomp_zyz_resources()
    assert res[ops.RZ] == 3
    assert res[ops.RY] == 2
    assert res[ops.CNOT] == 2

def test_qsc_noobs_r1_multi_ctrl_decomp_zyz_resources_s0_33():
    """_multi_ctrl_decomp_zyz_resources returns expected gate counts."""
    res = cd._multi_ctrl_decomp_zyz_resources(num_control_wires=2, num_work_wires=0, work_wire_type='borrowed')
    assert res[ops.CRZ] == 3
    assert res[ops.CRY] == 2

def test_qsc_noobs_r1_mcx_one_worker_resource_s0_34():
    """_mcx_one_worker_resource returns expected gate counts."""
    res_zeroed = cd._mcx_one_worker_resource(num_control_wires=3, work_wire_type='zeroed')
    assert res_zeroed[ops.Toffoli] == 1
    assert res_zeroed[ops.X] == 0
    res_borrowed = cd._mcx_one_worker_resource(num_control_wires=3, work_wire_type='borrowed')
    assert res_borrowed[ops.Toffoli] == 4
    assert res_borrowed[ops.X] == 0

def test_qsc_noobs_r1_mcx_two_workers_resource_s0_35():
    """_mcx_two_workers_resource returns expected gate counts."""
    res_zeroed = cd._mcx_two_workers_resource(num_control_wires=4, work_wire_type='zeroed')
    assert res_zeroed[ops.Toffoli] == 3
    res_borrowed = cd._mcx_two_workers_resource(num_control_wires=4, work_wire_type='borrowed')
    assert res_borrowed[ops.Toffoli] == 8

def test_qsc_noobs_r1_mcx_many_workers_resource_s0_36():
    """_mcx_many_workers_resource returns expected gate counts."""
    res_borrowed = cd._mcx_many_workers_resource(num_control_wires=4, work_wire_type='borrowed', num_work_wires=2)
    assert res_borrowed[ops.Toffoli] == 8
    res_zeroed = cd._mcx_many_workers_resource(num_control_wires=4, work_wire_type='zeroed', num_work_wires=2)
    assert qp.TemporaryAND in res_zeroed

def test_qsc_noobs_r1_decompose_mcx_no_worker_resource_s0_37():
    """_decompose_mcx_no_worker_resource returns expected gate counts."""
    res_even = cd._decompose_mcx_no_worker_resource(num_control_wires=4)
    assert res_even[ops.Hadamard] == 2
    res_odd = cd._decompose_mcx_no_worker_resource(num_control_wires=3)
    assert res_odd[ops.Hadamard] == 2

def test_qsc_noobs_r1_controlled_two_qubit_unitary_resource_s0_38():
    """_controlled_two_qubit_unitary_resource returns expected gate counts."""
    res = cd._controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed')
    assert len(res) > 0
    res_zero = cd._controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=1, num_work_wires=0, work_wire_type='borrowed')
    assert res_zero[ops.X] == 2

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import math, ops, queuing
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd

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
    """Generic complex 2x2 unitary (not necessarily SU(2))."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _matrix_of_ops(op_list, wires):
    """Compute the full matrix of a list of operations on the given wires."""
    tape = qp.tape.QuantumScript(op_list, [])
    return qp.matrix(tape, wire_order=wires)

def _controlled_unitary_matrix(U, num_controls):
    """Explicit block-diagonal matrix of a multi-controlled U (controls all |1>)."""
    d = U.shape[0]
    dim = 2 ** num_controls
    M = np.eye(dim * d, dtype=complex)
    M[-d:, -d:] = U
    return M

def test_qsc_noobs_r2_ctrl_decomp_zyz_operation_path_s1_1():
    """Line 180: target_operation is an Operation with single_qubit_rot_angles."""
    U = _generic_u2(seed=11)
    target = ops.QubitUnitary(U, wires=[1])
    control_wires = Wires([0])
    decomp = cd.ctrl_decomp_zyz(target, control_wires)
    assert isinstance(decomp, list)
    assert len(decomp) > 0
    wires = Wires([0, 1])
    M = _matrix_of_ops(decomp, wires)
    expected = _controlled_unitary_matrix(U, 1)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_ctrl_decomp_zyz_operation_path_phase_s1_2():
    """Line 180 with a non-trivial global phase (e.g. RZ + global phase)."""
    U = np.exp(1j * 0.37) * _generic_su2(seed=13)
    target = ops.QubitUnitary(U, wires=[1])
    control_wires = Wires([0])
    decomp = cd.ctrl_decomp_zyz(target, control_wires)
    wires = Wires([0, 1])
    M = _matrix_of_ops(decomp, wires)
    expected = _controlled_unitary_matrix(U, 1)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_ctrl_decomp_zyz_non_operation_path_s1_3():
    """Line 188: target_operation is not an Operation (e.g. a plain Operator)."""
    U = _generic_u2(seed=17)
    target = qp.operation.Operator.__new__(qp.operation.Operator)

    class _BareOp(qp.operation.Operator):
        num_wires = 1

        def matrix(self, wire_order=None):
            return U

        @property
        def wires(self):
            return Wires([1])
    target = _BareOp(wires=[1])
    assert not isinstance(target, qp.operation.Operation)
    control_wires = Wires([0])
    decomp = cd.ctrl_decomp_zyz(target, control_wires)
    wires = Wires([0, 1])
    M = _matrix_of_ops(decomp, wires)
    expected = _controlled_unitary_matrix(U, 1)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_ctrl_decomp_zyz_recording_path_s1_4():
    """Lines 209-210: queuing recording path applies ops to the active queue."""
    U = _generic_u2(seed=19)
    target = ops.QubitUnitary(U, wires=[1])
    control_wires = Wires([0])
    with queuing.AnnotatedQueue() as q:
        decomp = cd.ctrl_decomp_zyz(target, control_wires)
    assert len(decomp) > 0
    assert len(q.queue) >= len(decomp)
    wires = Wires([0, 1])
    M = _matrix_of_ops(decomp, wires)
    expected = _controlled_unitary_matrix(U, 1)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_ctrl_decomp_zyz_multi_control_s1_5():
    """Multi-control path of ctrl_decomp_zyz (len(control_wires) > 1)."""
    U = _generic_u2(seed=23)
    target = ops.QubitUnitary(U, wires=[2])
    control_wires = Wires([0, 1])
    decomp = cd.ctrl_decomp_zyz(target, control_wires)
    wires = Wires([0, 1, 2])
    M = _matrix_of_ops(decomp, wires)
    expected = _controlled_unitary_matrix(U, 2)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_ctrl_decomp_zyz_invalid_target_s1_6():
    """Documented exception contract: target must be single-qubit."""
    U2 = np.eye(4, dtype=complex)
    target = ops.QubitUnitary(U2, wires=[1, 2])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_zyz(target, Wires([0]))

def test_qsc_noobs_r2_single_ctrl_decomp_zyz_rule_s1_7():
    """Lines 326-328: single_ctrl_decomp_zyz_rule produces the controlled unitary."""
    U = _generic_u2(seed=29)
    wires = Wires([0, 1])
    with queuing.AnnotatedQueue() as q:
        cd.single_ctrl_decomp_zyz_rule(U, wires)
    ops_list = list(q.queue)
    assert len(ops_list) > 0
    M = _matrix_of_ops(ops_list, wires)
    expected = _controlled_unitary_matrix(U, 1)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_ctrl_decomp_zyz_rule_phase_s1_8():
    """single_ctrl_decomp_zyz_rule with a nontrivial global phase."""
    U = np.exp(1j * 0.61) * _generic_su2(seed=31)
    wires = Wires([0, 1])
    with queuing.AnnotatedQueue() as q:
        cd.single_ctrl_decomp_zyz_rule(U, wires)
    ops_list = list(q.queue)
    M = _matrix_of_ops(ops_list, wires)
    expected = _controlled_unitary_matrix(U, 1)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_single_ctrl_decomp_zyz_rule_identity_s1_9():
    """single_ctrl_decomp_zyz_rule on identity: controlled-I is identity."""
    U = np.eye(2, dtype=complex)
    wires = Wires([0, 1])
    with queuing.AnnotatedQueue() as q:
        cd.single_ctrl_decomp_zyz_rule(U, wires)
    ops_list = list(q.queue)
    M = _matrix_of_ops(ops_list, wires)
    np.testing.assert_allclose(M, np.eye(4, dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_zyz_rule_cross_consistency_single_s1_10():
    """Differential: ctrl_decomp_zyz and single_ctrl_decomp_zyz_rule agree."""
    U = _generic_u2(seed=47)
    wires = Wires([0, 1])
    decomp_api = cd.ctrl_decomp_zyz(ops.QubitUnitary(U, wires=[1]), Wires([0]))
    with queuing.AnnotatedQueue() as q:
        cd.single_ctrl_decomp_zyz_rule(U, wires)
    decomp_rule = list(q.queue)
    M_api = _matrix_of_ops(decomp_api, wires)
    M_rule = _matrix_of_ops(decomp_rule, wires)
    np.testing.assert_allclose(M_api, M_rule, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_zyz_rule_cross_consistency_multi_s1_11():
    """Differential: ctrl_decomp_zyz and multi_control_decomp_zyz_rule agree."""
    U = _generic_u2(seed=53)
    wires = Wires([0, 1, 2])
    work_wires = Wires([3])
    decomp_api = cd.ctrl_decomp_zyz(ops.QubitUnitary(U, wires=[2]), Wires([0, 1]), work_wires=work_wires)
    with queuing.AnnotatedQueue() as q:
        cd.multi_control_decomp_zyz_rule(U, wires, work_wires, 'borrowed')
    decomp_rule = list(q.queue)
    all_wires = Wires([0, 1, 2, 3])
    M_api = _matrix_of_ops(decomp_api, all_wires)
    M_rule = _matrix_of_ops(decomp_rule, all_wires)
    np.testing.assert_allclose(M_api, M_rule, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_zyz_adjoint_equivariance_s1_12():
    """Adjoint equivariance: decomp(U†) == decomp(U)† (as matrices)."""
    U = _generic_u2(seed=59)
    wires = Wires([0, 1])
    decomp_U = cd.ctrl_decomp_zyz(ops.QubitUnitary(U, wires=[1]), Wires([0]))
    decomp_Udag = cd.ctrl_decomp_zyz(ops.QubitUnitary(U.conj().T, wires=[1]), Wires([0]))
    M_U = _matrix_of_ops(decomp_U, wires)
    M_Udag = _matrix_of_ops(decomp_Udag, wires)
    np.testing.assert_allclose(M_Udag, M_U.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_not_zero_boundary_s1_13():
    """_not_zero returns False for ~0 and True for nonzero phases."""
    assert not bool(cd._not_zero(0.0))
    assert not bool(cd._not_zero(2.77556e-17))
    assert bool(cd._not_zero(0.37))
    assert bool(cd._not_zero(-0.73))
    assert bool(cd._not_zero(np.pi / 3))

def test_qsc_noobs_r2_single_control_zyz_direct_s1_14():
    """_single_control_zyz implements the controlled ZYZ rotation."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    wires = Wires([0, 1])
    with queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(phi, theta, omega, wires=wires)
    ops_list = list(q.queue)
    M = _matrix_of_ops(ops_list, wires)
    RZ = lambda a: np.diag([np.exp(-1j * a / 2), np.exp(1j * a / 2)])
    RY = lambda a: np.array([[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]], dtype=complex)
    U = RZ(omega) @ RY(theta) @ RZ(phi)
    expected = _controlled_unitary_matrix(U, 1)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_ctrl_decomp_bisect_invalid_target_s1_15():
    """Documented exception contract: target must be single-qubit."""
    U2 = np.eye(4, dtype=complex)
    target = ops.QubitUnitary(U2, wires=[1, 2])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_bisect(target, Wires([0]))

def test_qsc_noobs_r2_build_linear_depth_ladder_three_wires_s1_16():
    """_build_linear_depth_ladder returns 2 for 3 wires."""
    wires = Wires([0, 1, 2])
    with queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder(wires)
    assert ret == 2
