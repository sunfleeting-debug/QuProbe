# === Segment 0 ===
"""Comprehensive, deterministic pytest suite for

``pennylane.ops.op_math.decompositions.controlled_decompositions``.

All symbols are imported from the *installed* package (never from the local
read-only reference file).
"""
import numpy as np
import pytest
import pennylane as qp
from pennylane.operation import Operation, Operator
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
Y = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
HAD = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / np.sqrt(2.0)
PHASE = np.diag([1.0, 1j]).astype(complex)

def ops_matrix(ops_list, wire_order):
    """Return the unitary implemented by a list of queued operators."""
    with qp.tape.QuantumTape() as tape:
        for op in ops_list:
            qp.apply(op)
        qp.state()
    return qp.matrix(tape, wire_order=list(wire_order))

def controlled_matrix(op, control_wires, wire_order):
    return qp.matrix(qp.ctrl(op, control=Wires(control_wires)), wire_order=list(wire_order))

def assert_global_phase_equal(a, b, atol=1e-08):
    """Assert ``a == exp(i phi) * b`` for some phase ``phi``."""
    a = np.asarray(a)
    b = np.asarray(b)
    assert a.shape == b.shape
    idx = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    ratio = a[idx] / b[idx]
    assert np.allclose(a, ratio * b, atol=atol), 'matrices differ beyond a global phase'

def work_zero_block(matrix, n_work):
    """Block of ``matrix`` with every work wire measured as ``0`` on both sides.

    Assumes the work wires are the least-significant wires in the wire order.
    """
    step = 2 ** n_work
    keep = [i for i in range(matrix.shape[0]) if i % step == 0]
    return matrix[np.ix_(keep, keep)]

def resource_count(resources, op_type):
    """Sum resource counts whose key refers to ``op_type``."""
    return sum((count for key, count in resources.items() if getattr(key, 'op_type', key) is op_type))

def su2(theta, phi):
    """A generic element of SU(2)."""
    return np.array([[np.cos(theta / 2), -np.exp(1j * phi) * np.sin(theta / 2)], [np.exp(-1j * phi) * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
TARGETS = [('T', lambda w: qp.T(w)), ('Hadamard', lambda w: qp.Hadamard(w)), ('S', lambda w: qp.S(w)), ('PauliZ', lambda w: qp.PauliZ(w)), ('RX', lambda w: qp.RX(0.7, w)), ('UnitaryY', lambda w: qp.QubitUnitary(Y, w)), ('UnitaryHadamard', lambda w: qp.QubitUnitary(HAD, w))]
TARGET_IDS = [name for name, _ in TARGETS]

@pytest.mark.parametrize('name,builder', TARGETS, ids=TARGET_IDS)
@pytest.mark.parametrize('n_controls', [2, 3, 4])
def test_ctrl_decomp_bisect_matches_controlled_s0_1(name, builder, n_controls):
    target = builder(n_controls)
    controls = Wires(list(range(n_controls)))
    wire_order = list(range(n_controls + 1))
    decomp = cd.ctrl_decomp_bisect(target, controls)
    assert isinstance(decomp, list)
    assert len(decomp) > 0
    assert all((isinstance(op, Operation) for op in decomp))
    assert np.allclose(ops_matrix(decomp, wire_order), controlled_matrix(target, controls, wire_order), atol=1e-08)

def test_ctrl_decomp_bisect_rejects_multi_qubit_target_s0_2():
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_bisect(qp.CNOT(wires=[0, 1]), Wires([2]))

def test_ctrl_decomp_bisect_is_deterministic_s0_3():
    op = qp.Hadamard(3)
    first = cd.ctrl_decomp_bisect(op, Wires([0, 1, 2]))
    second = cd.ctrl_decomp_bisect(op, Wires([0, 1, 2]))
    assert [type(o).__name__ for o in first] == [type(o).__name__ for o in second]
    assert [list(o.wires) for o in first] == [list(o.wires) for o in second]

def test_ctrl_decomp_bisect_queues_into_active_context_s0_4():
    op = qp.T(2)
    with qp.queuing.AnnotatedQueue() as q:
        result = cd.ctrl_decomp_bisect(op, Wires([0, 1]))
    assert len(q.queue) == len(result) > 0

@pytest.mark.parametrize('name,builder', TARGETS, ids=TARGET_IDS)
def test_ctrl_decomp_zyz_single_control_matches_controlled_s0_5(name, builder):
    target = builder(1)
    controls = Wires([0])
    wire_order = [0, 1]
    decomp = cd.ctrl_decomp_zyz(target, controls)
    assert isinstance(decomp, list)
    assert all((isinstance(op, Operation) for op in decomp))
    assert np.allclose(ops_matrix(decomp, wire_order), controlled_matrix(target, controls, wire_order), atol=1e-08)

@pytest.mark.parametrize('n_controls', [2, 3])
@pytest.mark.parametrize('work_wire_type', ['borrowed', 'zeroed'])
def test_ctrl_decomp_zyz_multi_control_with_work_wires_s0_6(n_controls, work_wire_type):
    target = qp.RX(0.37, n_controls)
    controls = Wires(list(range(n_controls)))
    work_wires = Wires(list(range(n_controls + 1, n_controls + 3)))
    wire_order = list(range(n_controls + 1))
    decomp = cd.ctrl_decomp_zyz(target, controls, work_wires=work_wires, work_wire_type=work_wire_type)
    assert np.allclose(ops_matrix(decomp, wire_order), controlled_matrix(target, controls, wire_order), atol=1e-08)

@pytest.mark.parametrize('n_controls', [2, 4])
def test_ctrl_decomp_zyz_multi_control_no_work_wires_s0_7(n_controls):
    target = qp.Hadamard(n_controls)
    controls = Wires(list(range(n_controls)))
    wire_order = list(range(n_controls + 1))
    decomp = cd.ctrl_decomp_zyz(target, controls)
    assert np.allclose(ops_matrix(decomp, wire_order), controlled_matrix(target, controls, wire_order), atol=1e-08)

def test_ctrl_decomp_zyz_accepts_non_operation_operator_s0_8():
    target = qp.sum(qp.PauliX(1))
    assert isinstance(target, Operator) and (not isinstance(target, Operation))
    controls = Wires([0])
    wire_order = [0, 1]
    decomp = cd.ctrl_decomp_zyz(target, controls)
    assert np.allclose(ops_matrix(decomp, wire_order), controlled_matrix(target, controls, wire_order), atol=1e-08)

def test_ctrl_decomp_zyz_handles_operation_without_rot_angles_s0_9():
    target = qp.QubitUnitary(PHASE, 1)
    with pytest.raises(NotImplementedError):
        target.single_qubit_rot_angles()
    controls = Wires([0])
    wire_order = [0, 1]
    decomp = cd.ctrl_decomp_zyz(target, controls)
    assert np.allclose(ops_matrix(decomp, wire_order), controlled_matrix(qp.QubitUnitary(PHASE, 1), controls, wire_order), atol=1e-08)

def test_ctrl_decomp_zyz_rejects_multi_qubit_target_s0_10():
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_zyz(qp.CNOT(wires=[0, 1]), Wires([2]))

def test_ctrl_decomp_zyz_rejects_zero_wire_target_s0_11():
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_zyz(qp.GlobalPhase(0.3), Wires([0]))

def test_ctrl_decomp_zyz_skips_zero_angle_rotations_s0_12():
    target = qp.QubitUnitary(np.eye(2, dtype=complex), 1)
    decomp = cd.ctrl_decomp_zyz(target, Wires([0]))
    assert [type(o).__name__ for o in decomp] == ['CNOT', 'CNOT']

def test_ctrl_decomp_zyz_is_deterministic_s0_13():
    op = qp.RX(0.123, 2)
    first = cd.ctrl_decomp_zyz(op, Wires([0, 1]))
    second = cd.ctrl_decomp_zyz(op, Wires([0, 1]))
    assert [type(o).__name__ for o in first] == [type(o).__name__ for o in second]
    assert [list(o.wires) for o in first] == [list(o.wires) for o in second]

def test_ctrl_decomp_zyz_queues_into_active_context_s0_14():
    op = qp.Hadamard(1)
    with qp.queuing.AnnotatedQueue() as q:
        result = cd.ctrl_decomp_zyz(op, Wires([0]))
    assert len(q.queue) == len(result) > 0

def test_ctrl_decomp_bisect_condition_s0_15():
    assert cd._ctrl_decomp_bisect_condition(1, 2) is True
    assert cd._ctrl_decomp_bisect_condition(1, 1) is False
    assert cd._ctrl_decomp_bisect_condition(2, 3) is False
    assert cd._ctrl_decomp_bisect_condition(3, 5) is False

def test_single_ctrl_decomp_zyz_condition_s0_16():
    assert cd._single_ctrl_decomp_zyz_condition(1, 1) is True
    assert cd._single_ctrl_decomp_zyz_condition(1, 2) is False
    assert cd._single_ctrl_decomp_zyz_condition(2, 1) is False

def test_multi_ctrl_decomp_zyz_condition_s0_17():
    assert cd._multi_ctrl_decomp_zyz_condition(1, 2) is True
    assert cd._multi_ctrl_decomp_zyz_condition(1, 1) is False
    assert cd._multi_ctrl_decomp_zyz_condition(2, 3) is False

def test_mcx_many_workers_condition_s0_18():
    assert cd._mcx_many_workers_condition(num_control_wires=5, num_work_wires=3) is True
    assert cd._mcx_many_workers_condition(num_control_wires=5, num_work_wires=4) is True
    assert cd._mcx_many_workers_condition(num_control_wires=5, num_work_wires=2) is False
    assert cd._mcx_many_workers_condition(num_control_wires=2, num_work_wires=0) is False

def test_mcx_two_workers_condition_s0_19():
    cond = cd._mcx_two_workers_condition
    assert cond(num_control_wires=4, num_work_wires=2) is True
    assert cond(num_control_wires=5, num_work_wires=1) is True
    assert cond(num_control_wires=5, num_work_wires=0) is False
    assert cond(num_control_wires=6, num_work_wires=1) is False
    assert cond(num_control_wires=2, num_work_wires=2) is False

def test_mcx_one_worker_condition_s0_20():
    cond = cd._mcx_one_worker_condition
    assert cond(num_control_wires=3, num_work_wires=1) is True
    assert cond(num_control_wires=3, num_work_wires=2) is False
    assert cond(num_control_wires=2, num_work_wires=1) is False

@pytest.mark.parametrize('n_controls', [2, 3, 4, 5])
def test_ctrl_decomp_bisect_resources_s0_21(n_controls):
    res = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=n_controls)
    assert resource_count(res, qp.ops.QubitUnitary) == 4
    assert resource_count(res, qp.ops.Hadamard) == 2
    total_x = resource_count(res, qp.ops.CNOT) + resource_count(res, qp.ops.MultiControlledX)
    assert total_x == 6
    assert resource_count(res, qp.ops.op_math.Controlled) == 1

def test_ctrl_decomp_bisect_resources_equal_and_unequal_sizes_s0_22():
    even = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=2)
    odd = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)
    assert len(even) == 5
    assert len(odd) == 6

def test_single_ctrl_decomp_zyz_resources_s0_23():
    res = cd._single_ctrl_decomp_zyz_resources()
    assert resource_count(res, qp.ops.RZ) == 3
    assert resource_count(res, qp.ops.RY) == 2
    assert resource_count(res, qp.ops.CNOT) == 2
    assert len(res) == 4

def test_multi_ctrl_decomp_zyz_resources_s0_24():
    res = cd._multi_ctrl_decomp_zyz_resources(num_control_wires=3, num_work_wires=1, work_wire_type='borrowed')
    assert resource_count(res, qp.ops.CRZ) == 3
    assert resource_count(res, qp.ops.CRY) == 2
    total_x = resource_count(res, qp.ops.CNOT) + resource_count(res, qp.ops.MultiControlledX)
    assert total_x == 2
    assert resource_count(res, qp.ops.op_math.Controlled) == 1
    assert len(res) == 4

@pytest.mark.parametrize('n_controls', [3, 4])
def test_mcx_many_workers_resource_s0_25(n_controls):
    borrowed = cd._mcx_many_workers_resource(num_control_wires=n_controls, work_wire_type='borrowed', num_work_wires=n_controls - 2)
    assert resource_count(borrowed, qp.ops.Toffoli) == 4 * (n_controls - 2)
    exact = cd._mcx_many_workers_resource(num_control_wires=n_controls, work_wire_type='zeroed', num_work_wires=n_controls - 2)
    assert resource_count(exact, qp.TemporaryAND) == n_controls - 2
    assert resource_count(exact, qp.ops.Toffoli) == 1
    extra = cd._mcx_many_workers_resource(num_control_wires=n_controls, work_wire_type='zeroed', num_work_wires=n_controls + 2)
    assert resource_count(extra, qp.TemporaryAND) == n_controls - 2
    assert resource_count(extra, qp.ops.MultiControlledX) == 1

@pytest.mark.parametrize('n_controls', [4, 6])
def test_mcx_two_workers_resource_s0_26(n_controls):
    is_small = n_controls < 6
    zeroed = cd._mcx_two_workers_resource(n_controls, 'zeroed')
    n_ccx = 2 * n_controls - 3
    n_pairs = 2 - is_small
    assert resource_count(zeroed, qp.ops.Toffoli) == n_ccx - 2 * n_pairs
    assert resource_count(zeroed, qp.TemporaryAND) == n_pairs
    assert resource_count(zeroed, qp.ops.X) == (n_ccx - 3 if is_small else n_ccx - 5)
    borrowed = cd._mcx_two_workers_resource(n_controls, 'borrowed')
    n_ccx = 4 * n_controls - 8
    assert resource_count(borrowed, qp.ops.Toffoli) == n_ccx
    assert resource_count(borrowed, qp.ops.X) == (n_ccx - 4 if is_small else n_ccx - 8)

@pytest.mark.parametrize('n_controls', [3, 4, 6])
def test_mcx_one_worker_resource_s0_27(n_controls):
    zeroed = cd._mcx_one_worker_resource(n_controls, 'zeroed')
    n_ccx = 2 * n_controls - 5
    assert resource_count(zeroed, qp.ops.Toffoli) == n_ccx
    assert resource_count(zeroed, qp.TemporaryAND) == 1
    assert resource_count(zeroed, qp.ops.X) == n_ccx - 1
    borrowed = cd._mcx_one_worker_resource(n_controls, 'borrowed')
    n_ccx = 4 * n_controls - 8
    assert resource_count(borrowed, qp.ops.Toffoli) == n_ccx
    assert resource_count(borrowed, qp.ops.X) == n_ccx - 4

@pytest.mark.parametrize('n_controls', [3, 4, 5, 6])
def test_decompose_mcx_no_worker_resource_s0_28(n_controls):
    res = cd._decompose_mcx_no_worker_resource(num_control_wires=n_controls)
    assert resource_count(res, qp.ops.Hadamard) == 2
    assert resource_count(res, qp.ops.QubitUnitary) == 2
    total_x = resource_count(res, qp.ops.CNOT) + resource_count(res, qp.ops.MultiControlledX)
    assert total_x == 4

def test_not_zero_s0_29():
    assert cd._not_zero(0) is np.False_ or not cd._not_zero(0)
    assert not cd._not_zero(0)
    assert not cd._not_zero(1e-12)
    assert cd._not_zero(1)
    assert cd._not_zero(-0.5)
    assert isinstance(cd._not_zero(0.5), np.bool_)

def test_param_su2_builds_expected_matrix_s0_30():
    matrix = cd._param_su2(0.3, 0.4, 0.5, 0.6)
    expected = np.array([[0.3 + 0.4j, -0.5 + 0.6j], [0.5 + 0.6j, 0.3 - 0.4j]], dtype=complex)
    assert np.allclose(matrix, expected)

def test_param_su2_is_su2_for_normalised_parameters_s0_31():
    a, b = (0.6, 0.8)
    matrix = cd._param_su2(a, 0.0, b, 0.0)
    assert np.allclose(matrix @ matrix.conj().T, np.eye(2))
    assert np.isclose(np.linalg.det(matrix), 1.0)

def test_convert_to_real_diagonal_makes_diagonal_real_and_preserves_unitarity_s0_32():
    q = np.array([[1j, 0.0], [0.0, np.exp(0.3j)]], dtype=complex)
    result = cd._convert_to_real_diagonal(q)
    assert np.allclose(np.diag(result).imag, 0.0, atol=1e-10)
    assert np.allclose(result @ result.conj().T, np.eye(2))

def test_convert_to_real_diagonal_changes_column_phases_s0_33():
    q = np.diag([1j, -1j]).astype(complex)
    result = cd._convert_to_real_diagonal(q)
    assert np.allclose(result, np.eye(2))

@pytest.mark.parametrize('theta,phi', [(0.7, 0.0), (2.3, np.pi), (1.1, 0.0)])
def test_bisect_compute_a_reconstructs_real_offdiagonal_unitary_s0_34(theta, phi):
    u = su2(theta, phi)
    a = cd._bisect_compute_a(u)
    at = a.conj().T
    reconstructed = at @ X @ a @ X @ at @ X @ a @ X
    assert np.allclose(a @ a.conj().T, np.eye(2), atol=1e-08)
    assert np.allclose(reconstructed, u, atol=1e-08)

def test_bisect_compute_a_special_zr_minus_one_branch_s0_35():
    a = cd._bisect_compute_a(np.diag([1.0, -1.0]).astype(complex))
    expected = np.array([[1.0, -1.0], [1.0, 1.0]], dtype=complex) / np.sqrt(2)
    assert np.allclose(a, expected)

@pytest.mark.parametrize('theta,phi', [(0.7, 0.3), (0.7, 1.1), (2.3, 0.4)])
def test_bisect_compute_b_reconstructs_unitary_s0_36(theta, phi):
    u = su2(theta, phi)
    b = cd._bisect_compute_b(u)
    bt = b.conj().T
    reconstructed = HAD @ bt @ X @ b @ X @ HAD
    assert np.allclose(b @ b.conj().T, np.eye(2), atol=1e-08)
    assert np.allclose(reconstructed, u, atol=1e-08)

@pytest.mark.parametrize('u', [np.diag([1.0, -1.0]).astype(complex), np.diag([-1.0, 1.0]).astype(complex), np.array([[1.0, 0.0], [0.0, 1j]], dtype=complex), np.array([[0.0, 1j], [1j, 0.0]], dtype=complex)])
def test_bisect_compute_b_branches_return_unitary_s0_37(u):
    b = cd._bisect_compute_b(u)
    assert b.shape == (2, 2)
    assert np.allclose(b @ b.conj().T, np.eye(2), atol=1e-08)

def test_single_control_zyz_generic_sequences_s0_38():
    with qp.queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(0.3, 0.5, 0.7, wires=[0, 1])
    assert [type(op).__name__ for op in q.queue] == ['RZ', 'RY', 'CNOT', 'RY', 'RZ', 'CNOT', 'RZ']

def test_single_control_zyz_zero_angles_s0_39():
    with qp.queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(0.0, 0.0, 0.0, wires=[0, 1])
    assert [type(op).__name__ for op in q.queue] == ['CNOT', 'CNOT']

@pytest.mark.parametrize('angles,expected', [((0.3, 0.0, 0.0), ['RZ', 'CNOT', 'RZ', 'CNOT', 'RZ']), ((0.0, 0.5, 0.0), ['RY', 'CNOT', 'RY', 'CNOT']), ((0.0, 0.0, 0.7), ['CNOT', 'RZ', 'CNOT', 'RZ'])])
def test_single_control_zyz_partial_zero_angles_s0_40(angles, expected):
    with qp.queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(*angles, wires=[0, 1])
    assert [type(op).__name__ for op in q.queue] == expected

def test_multi_control_zyz_sequences_s0_41():
    with qp.queuing.AnnotatedQueue() as q:
        cd._multi_control_zyz(0.3, 0.5, 0.7, wires=Wires([0, 1, 2]), work_wires=None, work_wire_type='borrowed')
    assert [type(op).__name__ for op in q.queue] == ['CRZ', 'CRY', 'CNOT', 'CRY', 'CRZ', 'CNOT', 'CRZ']
    with qp.queuing.AnnotatedQueue() as q:
        cd._multi_control_zyz(0.0, 0.0, 0.0, wires=Wires([0, 1, 2]), work_wires=None, work_wire_type='borrowed')
    assert [type(op).__name__ for op in q.queue] == ['CNOT', 'CNOT']

def test_ctrl_global_phase_matrix_and_wires_s0_42():
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_global_phase(0.4, Wires([0, 1]))
    assert len(q.queue) == 1
    op = q.queue[0]
    assert isinstance(op, Operation)
    expected = np.diag([1.0, 1.0, 1.0, np.exp(0.4j)])
    assert np.allclose(qp.matrix(op, wire_order=[0, 1]), expected)

def test_ctrl_global_phase_with_work_wires_s0_43():
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_global_phase(0.25, Wires([0, 1]), work_wires=Wires([2]), work_wire_type='borrowed')
    assert len(q.queue) == 1

@pytest.mark.parametrize('n_wires,expected_ret,expected_queue', [(3, 2, []), (4, 1, ['Toffoli', 'PauliX'])])
def test_build_linear_depth_ladder_small_s0_44(n_wires, expected_ret, expected_queue):
    wires = list(range(n_wires))
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder(wires)
    assert ret == expected_ret
    assert [type(op).__name__ for op in q.queue] == expected_queue

@pytest.mark.parametrize('n_wires', [5, 6, 7, 8, 9])
def test_build_linear_depth_ladder_large_s0_45(n_wires):
    wires = list(range(n_wires))
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder(wires)
    assert ret == 0
    assert len(q.queue) == 2 * (n_wires - 3)
    names = [type(op).__name__ for op in q.queue]
    assert names[0::2] == ['Toffoli'] * (n_wires - 3)
    assert names[1::2] == ['PauliX'] * (n_wires - 3)

@pytest.mark.parametrize('n_wires,expected', [(3, [2]), (4, [1]), (5, [0]), (6, [0, 5]), (7, [0, 4]), (8, [0, 3]), (9, [0, 2]), (10, [0, 1]), (11, [0, 1, 10])])
def test_build_log_n_depth_ccx_ladder_expected_s0_46(n_wires, expected):
    result = cd._build_log_n_depth_ccx_ladder(list(range(n_wires)))
    assert result == expected

@pytest.mark.parametrize('n_wires', range(4, 14))
def test_build_log_n_depth_ccx_ladder_indices_are_valid_s0_47(n_wires):
    wires = list(range(n_wires))
    result = cd._build_log_n_depth_ccx_ladder(wires)
    assert isinstance(result, list)
    assert result == sorted(result)
    assert len(set(result)) == len(result)
    assert all((0 <= idx <= n_wires - 1 for idx in result))

def test_n_parallel_ccx_x_queue_s0_48():
    with qp.queuing.AnnotatedQueue() as q:
        cd._n_parallel_ccx_x([0, 1], [2, 3], [4, 5])
    assert [type(op).__name__ for op in q.queue] == ['PauliX', 'Toffoli', 'PauliX', 'Toffoli']
    assert q.queue[1].wires == Wires([0, 2, 4])
    assert q.queue[3].wires == Wires([1, 3, 5])

@pytest.mark.parametrize('u', [su2(0.7, 0.0), su2(0.7, np.pi), su2(0.7, 1.1), HAD, Y], ids=['od', 'od_pi', 'general', 'hadamard', 'pauli_y'])
def test_ctrl_decomp_bisect_rule_matches_controlled_s0_49(u):
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_bisect_rule._impl(u, wires)
    expected = qp.matrix(qp.ctrl(qp.QubitUnitary(u, wires=wires[-1]), control=wires[:-1]), wire_order=wires)
    assert np.allclose(ops_matrix(q.queue, wires), expected, atol=1e-08)

def test_ctrl_decomp_bisect_rule_is_applicable_s0_50():
    rule = cd.ctrl_decomp_bisect_rule
    assert rule.is_applicable(num_target_wires=1, num_control_wires=2) is True
    assert rule.is_applicable(num_target_wires=1, num_control_wires=1) is False

def test_single_ctrl_decomp_zyz_rule_matches_controlled_s0_51():
    u = su2(0.7, 0.3)
    wires = [0, 1]
    with qp.queuing.AnnotatedQueue() as q:
        cd.single_ctrl_decomp_zyz_rule._impl(u, wires)
    expected = qp.matrix(qp.ctrl(qp.QubitUnitary(u, wires=wires[-1]), control=wires[:-1]), wire_order=wires)
    assert np.allclose(ops_matrix(q.queue, wires), expected, atol=1e-08)

def test_multi_control_decomp_zyz_rule_matches_controlled_s0_52():
    u = su2(0.7, 0.3)
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        cd.multi_control_decomp_zyz_rule._impl(u, wires, work_wires=None, work_wire_type='borrowed')
    expected = qp.matrix(qp.ctrl(qp.QubitUnitary(u, wires=wires[-1]), control=wires[:-1]), wire_order=wires)
    assert np.allclose(ops_matrix(q.queue, wires), expected, atol=1e-08)

def test_controlled_two_qubit_unitary_rule_matches_controlled_s0_53():
    rng = np.random.default_rng(1234)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u, _ = np.linalg.qr(raw)
    for n_controls in (1, 2):
        wires = list(range(n_controls + 2))
        with qp.queuing.AnnotatedQueue() as q:
            cd.controlled_two_qubit_unitary_rule._impl(u, wires, [True] * n_controls, Wires([]), 'borrowed')
        expected = qp.matrix(qp.ctrl(qp.QubitUnitary(u, wires=wires[-2:]), control=wires[:-2]), wire_order=wires)
        assert np.allclose(ops_matrix(q.queue, wires), expected, atol=1e-08)

def test_controlled_two_qubit_unitary_rule_zero_control_values_s0_54():
    rng = np.random.default_rng(99)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u, _ = np.linalg.qr(raw)
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        cd.controlled_two_qubit_unitary_rule._impl(u, wires, [False], Wires([]), 'borrowed')
    names = [type(op).__name__ for op in q.queue]
    assert names[0] == 'PauliX'
    assert names[-1] == 'PauliX'
    assert any((isinstance(op, qp.ops.op_math.Controlled) for op in q.queue))

def _mcx_rule_matrix(rule_impl, n_controls, work_wires, work_wire_type):
    wires = list(range(n_controls + 1))
    all_wires = wires + list(work_wires)
    with qp.queuing.AnnotatedQueue() as q:
        rule_impl(wires, work_wires, work_wire_type=work_wire_type)
    return (wires, all_wires, ops_matrix(q.queue, all_wires))

def _assert_mcx(rule_impl, n_controls, work_wires, work_wire_type):
    wires, all_wires, matrix = _mcx_rule_matrix(rule_impl, n_controls, work_wires, work_wire_type)
    expected = qp.matrix(qp.MultiControlledX(wires=wires[:-1] + [wires[-1]]), wire_order=wires)
    if work_wires:
        matrix = work_zero_block(matrix, len(work_wires))
    assert_global_phase_equal(matrix, expected)

def test_mcx_one_worker_borrowed_matrix_s0_55():
    _assert_mcx(cd._mcx_one_worker._impl, 4, [5], 'borrowed')

def test_mcx_one_worker_zeroed_matrix_on_work_zero_subspace_s0_56():
    _assert_mcx(cd._mcx_one_worker._impl, 4, [5], 'zeroed')

def test_mcx_two_workers_borrowed_matrix_s0_57():
    _assert_mcx(cd._mcx_two_workers._impl, 4, [5, 6], 'borrowed')
    _assert_mcx(cd._mcx_two_workers._impl, 6, [7, 8], 'borrowed')

def test_mcx_two_workers_zeroed_matrix_on_work_zero_subspace_s0_58():
    _assert_mcx(cd._mcx_two_workers._impl, 4, [5, 6], 'zeroed')
    _assert_mcx(cd._mcx_two_workers._impl, 6, [7, 8], 'zeroed')

def test_mcx_two_workers_small_single_work_wire_s0_59():
    _assert_mcx(cd._mcx_two_workers._impl, 4, [5], 'borrowed')

def test_mcx_many_workers_borrowed_matrix_s0_60():
    _assert_mcx(cd._mcx_many_workers._impl, 5, [6, 7, 8], 'borrowed')

def test_mcx_many_workers_zeroed_matrix_on_work_zero_subspace_s0_61():
    _assert_mcx(cd._mcx_many_workers._impl, 5, [6, 7, 8], 'zeroed')

def test_mcx_many_workers_extra_work_wires_branch_s0_62():
    _assert_mcx(cd._mcx_many_workers._impl, 5, [6, 7, 8, 9], 'zeroed')

def test_decompose_mcx_with_no_worker_matrix_s0_63():
    for n_controls in (3, 4):
        wires = list(range(n_controls + 1))
        with qp.queuing.AnnotatedQueue() as q:
            cd._decompose_mcx_with_no_worker._impl(wires)
        expected = qp.matrix(qp.MultiControlledX(wires=wires[:-1] + [wires[-1]]), wire_order=wires)
        assert np.allclose(ops_matrix(q.queue, wires), expected, atol=1e-08)

@pytest.mark.parametrize('rule,n_controls', [(cd._mcx_one_zeroed_worker, 4), (cd._mcx_one_borrowed_worker, 4), (cd._mcx_two_zeroed_workers, 6), (cd._mcx_two_borrowed_workers, 6), (cd._mcx_many_zeroed_workers, 5), (cd._mcx_many_borrowed_workers, 5)])
def test_allocation_mcx_rules_queue_allocate_s0_64(rule, n_controls):
    wires = list(range(n_controls + 1))
    with qp.queuing.AnnotatedQueue() as q:
        rule(wires)
    assert len(q.queue) > 0
    assert type(q.queue[0]).__name__ == 'Allocate'

def test_allocation_mcx_rules_resource_counts_s0_65():
    zeroed_one = cd._mcx_one_zeroed_worker.compute_resources(num_control_wires=4, num_work_wires=0)
    assert resource_count(zeroed_one.gate_counts, qp.ops.Toffoli) == 3
    assert resource_count(zeroed_one.gate_counts, qp.TemporaryAND) == 1
    borrowed_one = cd._mcx_one_borrowed_worker.compute_resources(num_control_wires=4, num_work_wires=0)
    assert resource_count(borrowed_one.gate_counts, qp.ops.Toffoli) == 8
    zeroed_two = cd._mcx_two_zeroed_workers.compute_resources(num_control_wires=6, num_work_wires=0)
    assert resource_count(zeroed_two.gate_counts, qp.ops.Toffoli) == 5
    assert resource_count(zeroed_two.gate_counts, qp.TemporaryAND) == 2
    many_zeroed = cd._mcx_many_zeroed_workers.compute_resources(num_control_wires=5, num_work_wires=0)
    assert resource_count(many_zeroed.gate_counts, qp.TemporaryAND) == 3
    many_borrowed = cd._mcx_many_borrowed_workers.compute_resources(num_control_wires=5, num_work_wires=0)
    assert resource_count(many_borrowed.gate_counts, qp.ops.Toffoli) == 12

def test_flip_zero_control_wrapper_names_s0_66():
    assert cd.decompose_mcx_with_no_worker.name == 'no_workers'
    assert cd.decompose_mcx_one_worker_explicit.name == 'one_explicit_worker'
    assert cd.decompose_mcx_one_zeroed_worker.name == 'one_zeroed_worker'
    assert cd.decompose_mcx_one_borrowed_worker.name == 'one_borrowed_worker'
    assert cd.decompose_mcx_two_workers_explicit.name == 'two_explicit_workers'
    assert cd.decompose_mcx_two_zeroed_workers.name == 'two_zeroed_workers'
    assert cd.decompose_mcx_two_borrowed_workers.name == 'two_borrowed_workers'
    assert cd.decompose_mcx_many_workers_explicit.name == 'many_explicit_workers'
    assert cd.decompose_mcx_many_zeroed_workers.name == 'many_zeroed_workers'
    assert cd.decompose_mcx_many_borrowed_workers.name == 'many_borrowed_workers'

@pytest.mark.parametrize('rule,num_control_wires,num_work_wires,expected', [(cd.decompose_mcx_with_no_worker, 3, 0, True), (cd.decompose_mcx_with_no_worker, 2, 0, False), (cd.decompose_mcx_one_worker_explicit, 4, 1, True), (cd.decompose_mcx_one_worker_explicit, 4, 2, False), (cd.decompose_mcx_two_workers_explicit, 5, 2, True), (cd.decompose_mcx_two_workers_explicit, 5, 0, False), (cd.decompose_mcx_many_workers_explicit, 5, 3, True), (cd.decompose_mcx_many_workers_explicit, 5, 2, False)])
def test_mcx_rules_is_applicable_s0_67(rule, num_control_wires, num_work_wires, expected):
    assert rule.is_applicable(num_control_wires=num_control_wires, num_work_wires=num_work_wires) is expected

def test_decompositions_registered_for_mcx_s0_68():
    names = {rule.name for rule in qp.decomposition.list_decomps(qp.MultiControlledX)}
    assert {'one_explicit_worker', 'one_zeroed_worker', 'one_borrowed_worker', 'two_explicit_workers', 'two_zeroed_workers', 'two_borrowed_workers', 'many_explicit_workers', 'many_zeroed_workers', 'many_borrowed_workers', 'no_workers'}.issubset(names)

def test_decompositions_registered_for_controlled_qubit_unitary_s0_69():
    names = {rule.name for rule in qp.decomposition.list_decomps(qp.ControlledQubitUnitary)}
    assert any(('ctrl_decomp_bisect_rule' in name for name in names))
    assert any(('single_ctrl_decomp_zyz_rule' in name for name in names))
    assert any(('multi_control_decomp_zyz_rule' in name for name in names))

@pytest.mark.parametrize('n_controls', [1, 2, 3])
def test_controlled_qubit_unitary_decomposition_matches_controlled_s0_70(n_controls):
    op = qp.ControlledQubitUnitary(HAD, wires=list(range(n_controls + 1)))
    wire_order = list(range(n_controls + 1))
    decomp = op.decomposition()
    assert np.allclose(ops_matrix(decomp, wire_order), qp.matrix(op, wire_order=wire_order), atol=1e-08)

@pytest.mark.parametrize('n_controls', [3, 4])
def test_multicontrolled_x_decomposition_matches_mcx_s0_71(n_controls):
    wires = list(range(n_controls + 1))
    op = qp.MultiControlledX(wires=wires)
    decomp = op.decomposition()
    assert np.allclose(ops_matrix(decomp, wires), qp.matrix(op, wire_order=wires), atol=1e-08)

def test_multicontrolled_x_decomposition_with_zero_control_values_s0_72():
    op = qp.MultiControlledX(wires=[0, 1, 2, 3], control_values=[0, 1, 1])
    wires = [0, 1, 2, 3]
    decomp = op.decomposition()
    assert np.allclose(ops_matrix(decomp, wires), qp.matrix(op, wire_order=wires), atol=1e-08)

def _su2_imag_offdiag(c=0.6, s=0.8):
    """An SU(2) matrix with a real main diagonal and imaginary off-diagonal."""
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

@pytest.mark.parametrize('n_controls', [2, 3, 4])
def test_ctrl_decomp_bisect_od_direct_matrix_s0_73(n_controls):
    u = su2(0.7, 0.0)
    wires = list(range(n_controls + 1))
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_od(u, wires)
    expected = qp.matrix(qp.ctrl(qp.QubitUnitary(u, wires=wires[-1]), control=wires[:-1]), wire_order=wires)
    assert_global_phase_equal(ops_matrix(q.queue, wires), expected)

def test_ctrl_decomp_bisect_od_skip_initial_cx_reduces_gate_count_s0_74():
    u = su2(0.7, 0.0)
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as full:
        cd._ctrl_decomp_bisect_od(u, wires, skip_initial_cx=False)
    with qp.queuing.AnnotatedQueue() as skipped:
        cd._ctrl_decomp_bisect_od(u, wires, skip_initial_cx=True)
    assert len(skipped.queue) == len(full.queue) - 1

@pytest.mark.parametrize('n_controls', [2, 3, 4])
def test_ctrl_decomp_bisect_md_direct_matrix_s0_75(n_controls):
    u = _su2_imag_offdiag()
    wires = list(range(n_controls + 1))
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_md(u, wires)
    expected = qp.matrix(qp.ctrl(qp.QubitUnitary(u, wires=wires[-1]), control=wires[:-1]), wire_order=wires)
    assert_global_phase_equal(ops_matrix(q.queue, wires), expected)

@pytest.mark.parametrize('n_controls', [2, 3])
def test_ctrl_decomp_bisect_general_direct_matrix_s0_76(n_controls):
    raw = qp.matrix(qp.RZ(0.4, 0)) @ su2(0.7, 0.3)
    u, _ = qp.math.convert_to_su2(raw, return_global_phase=True)
    imag = np.imag(u)
    assert not np.allclose(imag[0, 1], 0)
    assert not np.allclose(imag[1, 0], 0)
    assert not np.allclose(imag[0, 0], 0)
    wires = list(range(n_controls + 1))
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_decomp_bisect_general(u, wires)
    expected = qp.matrix(qp.ctrl(qp.QubitUnitary(u, wires=wires[-1]), control=wires[:-1]), wire_order=wires)
    assert_global_phase_equal(ops_matrix(q.queue, wires), expected)

@pytest.mark.parametrize('u,expected_first', [(HAD, 'QubitUnitary'), (_su2_imag_offdiag(), 'Hadamard'), (qp.matrix(qp.RZ(0.4, 0)) @ su2(0.7, 0.3), 'QubitUnitary')], ids=['od', 'md', 'general'])
def test_ctrl_decomp_bisect_rule_all_branches_matrix_s0_77(u, expected_first):
    wires = [0, 1, 2]
    with qp.queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_bisect_rule._impl(u, wires)
    assert type(q.queue[0]).__name__ == expected_first
    expected = qp.matrix(qp.ctrl(qp.QubitUnitary(u, wires=wires[-1]), control=wires[:-1]), wire_order=wires)
    assert_global_phase_equal(ops_matrix(q.queue, wires), expected)

def test_single_control_zyz_matches_controlled_rotation_s0_78():
    u = su2(0.7, 0.3)
    phi, theta, omega, _ = qp.math.decomposition.zyz_rotation_angles(u, return_global_phase=True)
    with qp.queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(phi, theta, omega, wires=[0, 1])
    expected = qp.matrix(qp.ctrl(qp.QubitUnitary(u, wires=1), control=[0]), wire_order=[0, 1])
    assert_global_phase_equal(ops_matrix(q.queue, [0, 1]), expected)

def test_multi_control_zyz_matches_controlled_rotation_s0_79():
    u = su2(0.7, 0.3)
    phi, theta, omega, _ = qp.math.decomposition.zyz_rotation_angles(u, return_global_phase=True)
    with qp.queuing.AnnotatedQueue() as q:
        cd._multi_control_zyz(phi, theta, omega, wires=Wires([0, 1, 2]), work_wires=None, work_wire_type='borrowed')
    expected = qp.matrix(qp.ctrl(qp.QubitUnitary(u, wires=2), control=[0, 1]), wire_order=[0, 1, 2])
    assert_global_phase_equal(ops_matrix(q.queue, [0, 1, 2]), expected)

@pytest.mark.parametrize('control_values', [[0, 1], [0, 0], [1, 0]])
def test_controlled_qubit_unitary_multi_ctrl_zero_values_s0_80(control_values):
    op = qp.ControlledQubitUnitary(HAD, wires=[0, 1, 2], control_values=control_values)
    wires = [0, 1, 2]
    decomp = op.decomposition()
    assert np.allclose(ops_matrix(decomp, wires), qp.matrix(op, wire_order=wires), atol=1e-08)

def test_controlled_qubit_unitary_single_ctrl_zero_value_s0_81():
    op = qp.ControlledQubitUnitary(HAD, wires=[0, 1], control_values=[0])
    decomp = op.decomposition()
    assert np.allclose(ops_matrix(decomp, [0, 1]), qp.matrix(op, wire_order=[0, 1]), atol=1e-08)

@pytest.mark.parametrize('control_values', [[0, 1, 1], [0, 0, 0]])
def test_multicontrolled_x_zero_control_values_s0_82(control_values):
    op = qp.MultiControlledX(wires=[0, 1, 2, 3], control_values=control_values)
    wires = [0, 1, 2, 3]
    decomp = op.decomposition()
    assert np.allclose(ops_matrix(decomp, wires), qp.matrix(op, wire_order=wires), atol=1e-08)

def test_mcx_one_worker_skip_toggle_detection_s0_83():
    wires = list(range(5))
    work = [5]
    with qp.queuing.AnnotatedQueue() as full:
        cd._mcx_one_worker(wires, work, work_wire_type='borrowed', _skip_toggle_detection=False)
    with qp.queuing.AnnotatedQueue() as skipped:
        cd._mcx_one_worker(wires, work, work_wire_type='borrowed', _skip_toggle_detection=True)
    assert len(skipped.queue) < len(full.queue)

def test_mcx_two_workers_zeroed_single_work_wire_s0_84():
    _assert_mcx(cd._mcx_two_workers._impl, 4, [5], 'zeroed')

def test_mcx_one_worker_many_controls_s0_85():
    _assert_mcx(cd._mcx_one_worker._impl, 6, [7], 'borrowed')
    _assert_mcx(cd._mcx_one_worker._impl, 6, [7], 'zeroed')

def test_controlled_two_qubit_unitary_resource_zero_controls_s0_86():
    res = cd._controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=2, num_work_wires=0, work_wire_type='borrowed')
    assert resource_count(res, qp.ops.X) == 4

def test_not_zero_array_input_s0_87():
    assert not cd._not_zero(np.zeros(3))
    assert cd._not_zero(np.array([0.0, 1.0]))
    assert not cd._not_zero(np.array([0.0, 1e-12]))

def test_build_log_n_depth_ccx_ladder_queues_gates_s0_88():
    with qp.queuing.AnnotatedQueue() as q:
        cd._build_log_n_depth_ccx_ladder(list(range(8)))
    assert len(q.queue) > 0
    assert all((type(op).__name__ in ('Toffoli', 'PauliX') for op in q.queue))

def test_build_log_n_depth_ccx_ladder_base_case_queues_nothing_s0_89():
    with qp.queuing.AnnotatedQueue() as q:
        result = cd._build_log_n_depth_ccx_ladder(list(range(3)))
    assert result == [2]
    assert len(q.queue) == 0

def test_n_parallel_ccx_x_single_branch_s0_90():
    with qp.queuing.AnnotatedQueue() as q:
        cd._n_parallel_ccx_x([0], [2], [4])
    assert [type(op).__name__ for op in q.queue] == ['PauliX', 'Toffoli']
    assert q.queue[1].wires == Wires([0, 2, 4])

def test_ctrl_decomp_zyz_with_work_wires_and_zero_angle_target_s0_91():
    target = qp.QubitUnitary(np.eye(2, dtype=complex), 2)
    work_wires = Wires([3, 4])
    with qp.queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_zyz(target, Wires([0, 1]), work_wires=work_wires)
    assert np.allclose(ops_matrix(q.queue, [0, 1, 2]), controlled_matrix(target, Wires([0, 1]), [0, 1, 2]), atol=1e-08)

def test_convert_to_real_diagonal_is_idempotent_on_diagonal_of_real_phases_s0_92():
    q = np.diag([1.0, 1.0]).astype(complex)
    assert np.allclose(cd._convert_to_real_diagonal(q), q)

def test_param_su2_default_bi_is_zero_s0_93():
    matrix = cd._param_su2(0.5, 0.5, 0.5)
    assert matrix[0, 1].imag == 0
    assert matrix[1, 0].imag == 0

def test_ctrl_decomp_bisect_accepts_list_control_wires_s0_94():
    op = qp.Hadamard(3)
    dec = cd.ctrl_decomp_bisect(op, [0, 1, 2])
    expected = qp.matrix(qp.ctrl(op, control=[0, 1, 2]), wire_order=[0, 1, 2, 3])
    assert_global_phase_equal(ops_matrix(dec, [0, 1, 2, 3]), expected)

def test_ctrl_decomp_zyz_list_control_and_work_wires_s0_95():
    op = qp.RX(0.321, 4)
    wires = [0, 1, 4, 5, 6]
    dec = cd.ctrl_decomp_zyz(op, [0, 1], work_wires=[5, 6])
    expected = qp.matrix(qp.ctrl(op, control=[0, 1]), wire_order=[0, 1, 4])
    assert_global_phase_equal(work_zero_block(ops_matrix(dec, wires), 2), expected)
    used = {w for o in dec for w in o.wires}
    assert used <= set(wires)

def test_multi_ctrl_decomp_zyz_rule_with_work_wires_matrix_s0_96():
    u = su2(0.4, 0.2)
    wires = [0, 1, 2]
    all_wires = wires + [3]
    with qp.queuing.AnnotatedQueue() as q:
        cd.multi_control_decomp_zyz_rule._impl(u, wires, work_wires=Wires([3]), work_wire_type='borrowed')
    expected = qp.matrix(qp.ctrl(qp.QubitUnitary(u, wires=2), control=[0, 1]), wire_order=wires)
    full = ops_matrix(q.queue, all_wires)
    assert np.allclose(full, np.kron(expected, np.eye(2)), atol=1e-08)

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.operation import Operation, Operator
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd

def test_qsc_r1_bisect_compute_a_collapsed_branch_exact_complex_s1_1():
    """L960 fallback: zr == -1 branch must return exact [[1,-1],[1,1]]/sqrt(2).

    Construct U with u[1,1] = -1 + 0.5j so zr == -1 exactly (allclose) and
    the imaginary part is nonzero. The fallback branch ignores zi entirely,
    so the returned A must be exactly the fixed matrix.
    """
    U = np.array([[0.0 + 0j, 0.0 + 0j], [0.0 + 0j, -1.0 + 0.5j]], dtype=complex)
    A = cd._bisect_compute_a(U)
    A = np.asarray(A)
    expected = np.array([[1 + 0j, -1 + 0j], [1 + 0j, 1 + 0j]]) * 2 ** (-0.5)
    np.testing.assert_allclose(A, expected, rtol=1e-12, atol=1e-12)
    assert np.all(A.imag == 0.0)
    np.testing.assert_allclose(A.real, expected.real, rtol=1e-12, atol=1e-12)

def test_qsc_r1_bisect_compute_a_collapsed_branch_ignores_imag_s1_2():
    """The fallback branch must be independent of the imaginary part of u[1,1]."""
    U1 = np.array([[0j, 0j], [0j, -1.0 + 0j]], dtype=complex)
    U2 = np.array([[0j, 0j], [0j, -1.0 + 0.9j]], dtype=complex)
    A1 = np.asarray(cd._bisect_compute_a(U1))
    A2 = np.asarray(cd._bisect_compute_a(U2))
    np.testing.assert_allclose(A1, A2, rtol=1e-12, atol=1e-12)
    expected = np.array([[1 + 0j, -1 + 0j], [1 + 0j, 1 + 0j]]) * 2 ** (-0.5)
    np.testing.assert_allclose(A1, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(A2, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_bisect_compute_b_s_zero_t_zero_w_negative_s1_3():
    """_bisect_compute_b with s == 0, t == 0, w < 0 branch."""
    w = -0.5
    a = w + 0j
    b_val = 0.0 + 0j
    b_val = np.sqrt(0.75) + 0j
    U = np.array([[a, -np.conj(b_val)], [b_val, np.conj(a)]], dtype=complex)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-10, atol=1e-10)
    B = np.asarray(cd._bisect_compute_b(U))
    np.testing.assert_allclose(B @ B.conj().T, np.eye(2), rtol=1e-08, atol=1e-08)
    np.testing.assert_allclose(np.linalg.det(B), 1.0, rtol=1e-08, atol=1e-08)

def test_qsc_r1_bisect_compute_b_s_zero_t_zero_w_positive_s1_4():
    """_bisect_compute_b with s == 0, t == 0, w >= 0 branch."""
    w = 0.5
    a = w + 0j
    b_val = np.sqrt(0.75) + 0j
    U = np.array([[a, -np.conj(b_val)], [b_val, np.conj(a)]], dtype=complex)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-10, atol=1e-10)
    B = np.asarray(cd._bisect_compute_b(U))
    np.testing.assert_allclose(B @ B.conj().T, np.eye(2), rtol=1e-08, atol=1e-08)
    np.testing.assert_allclose(np.linalg.det(B), 1.0, rtol=1e-08, atol=1e-08)

def test_qsc_r1_param_su2_exact_complex_entries_s1_5():
    """_param_su2 must produce exact complex entries with nonzero imaginary parts."""
    ar, ai, br, bi = (0.6, 0.3, 0.5, 0.2)
    M = np.asarray(cd._param_su2(ar, ai, br, bi))
    expected = np.array([[ar + 1j * ai, -br + 1j * bi], [br + 1j * bi, ar - 1j * ai]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert abs(M[0, 0].imag) > 1e-06
    assert abs(M[0, 1].imag) > 1e-06
    assert abs(M[1, 0].imag) > 1e-06
    assert abs(M[1, 1].imag) > 1e-06

def test_qsc_r1_convert_to_real_diagonal_complex_s1_6():
    """_convert_to_real_diagonal must make the diagonal real while preserving unitarity."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    Q = Q * ph
    Q_new = np.asarray(cd._convert_to_real_diagonal(Q))
    assert abs(Q_new[0, 0].imag) < 1e-10
    assert abs(Q_new[1, 1].imag) < 1e-10
    np.testing.assert_allclose(Q_new @ Q_new.conj().T, np.eye(2), rtol=1e-10, atol=1e-10)
    for j in range(2):
        phase = Q_new[:, j] / Q[:, j]
        np.testing.assert_allclose(phase[0], phase[1], rtol=1e-10, atol=1e-10)
        assert abs(abs(phase[0]) - 1.0) < 1e-10

def test_qsc_r1_not_zero_complex_s1_7():
    """_not_zero must return True for nonzero complex and False for zero."""
    assert bool(cd._not_zero(0.0)) is False
    assert bool(cd._not_zero(0.0 + 0j)) is False
    assert bool(cd._not_zero(0.5)) is True
    assert bool(cd._not_zero(0.0 + 0.5j)) is True
    assert bool(cd._not_zero(-0.3 + 0.4j)) is True

def test_qsc_r1_ctrl_decomp_zyz_single_control_complex_s1_8():
    """ctrl_decomp_zyz must produce a circuit equivalent to controlled-U."""
    op = qp.Rot(0.37, 0.73, 1.11, wires=1)
    U = qp.matrix(op)
    ctrl_U = np.eye(4, dtype=complex)
    ctrl_U[2:, 2:] = U
    decomp = cd.ctrl_decomp_zyz(op, Wires([0]))
    tape = qp.tape.QuantumScript(decomp, [])
    mat = qp.matrix(tape, wire_order=[0, 1])
    overlap = abs(np.trace(ctrl_U.conj().T @ mat)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_zyz_multi_control_complex_s1_9():
    """ctrl_decomp_zyz with 2 controls must produce controlled-U."""
    op = qp.Rot(0.37, 0.73, 1.11, wires=2)
    U = qp.matrix(op)
    ctrl_U = np.eye(8, dtype=complex)
    ctrl_U[6:, 6:] = U
    decomp = cd.ctrl_decomp_zyz(op, Wires([0, 1]))
    tape = qp.tape.QuantumScript(decomp, [])
    mat = qp.matrix(tape, wire_order=[0, 1, 2])
    overlap = abs(np.trace(ctrl_U.conj().T @ mat)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ctrl_decomp_zyz_raises_on_multi_qubit_s1_10():
    """ctrl_decomp_zyz must raise ValueError for multi-qubit target."""
    op = qp.CNOT(wires=[1, 2])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_zyz(op, Wires([0]))

def test_qsc_r1_ctrl_decomp_bisect_raises_on_multi_qubit_s1_11():
    """ctrl_decomp_bisect must raise ValueError for multi-qubit target."""
    op = qp.CNOT(wires=[1, 2])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_bisect(op, Wires([0]))

def test_qsc_r1_build_linear_depth_ladder_len3_s1_12():
    """_build_linear_depth_ladder with 3 wires returns 2 and emits no ops."""
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder(Wires([0, 1, 2]))
    assert ret == 2
    assert len(q.queue) == 0

def test_qsc_r1_build_linear_depth_ladder_len4_s1_13():
    """_build_linear_depth_ladder with 4 wires returns 1 and emits Toffoli+X."""
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder(Wires([0, 1, 2, 3]))
    assert ret == 1
    ops_list = q.queue
    assert len(ops_list) == 2
    assert isinstance(ops_list[0], qp.Toffoli)
    assert isinstance(ops_list[1], qp.PauliX)

def test_qsc_r1_build_linear_depth_ladder_len5_s1_14():
    """_build_linear_depth_ladder with 5 wires returns 0 and emits ops."""
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_linear_depth_ladder(Wires([0, 1, 2, 3, 4]))
    assert ret == 0
    assert len(q.queue) > 0

def test_qsc_r1_build_log_n_depth_ccx_ladder_returns_indices_s1_15():
    """_build_log_n_depth_ccx_ladder must return a list of control indices."""
    with qp.queuing.AnnotatedQueue() as q:
        ret = cd._build_log_n_depth_ccx_ladder(Wires([0, 1, 2, 3, 4, 5]))
    assert isinstance(ret, list)
    assert all((isinstance(i, int) for i in ret))
    assert len(ret) >= 1

def test_qsc_r1_n_parallel_ccx_x_exact_s1_16():
    """_n_parallel_ccx_x must emit X then Toffoli for each triple."""
    ctrl_x = Wires([0, 1])
    ctrl_y = Wires([2, 3])
    targets = Wires([4, 5])
    with qp.queuing.AnnotatedQueue() as q:
        cd._n_parallel_ccx_x(ctrl_x, ctrl_y, targets)
    ops_list = q.queue
    assert len(ops_list) == 4
    assert isinstance(ops_list[0], qp.PauliX)
    assert ops_list[0].wires == Wires([4])
    assert isinstance(ops_list[1], qp.Toffoli)
    assert ops_list[1].wires == Wires([0, 2, 4])
    assert isinstance(ops_list[2], qp.PauliX)
    assert ops_list[2].wires == Wires([5])
    assert isinstance(ops_list[3], qp.Toffoli)
    assert ops_list[3].wires == Wires([1, 3, 5])

def test_qsc_r1_mcx_one_worker_borrowed_exact_s1_17():
    """_mcx_one_worker with borrowed work wire must implement MCX."""
    wires = Wires([0, 1, 2, 3])
    work = Wires([4])
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_one_worker(wires, work, work_wire_type='borrowed')
    tape = qp.tape.QuantumScript.from_queue(q)
    mat = qp.matrix(tape, wire_order=[0, 1, 2, 3, 4])
    expected = np.eye(32, dtype=complex)
    for i in range(32):
        bits = [i >> 4 - k & 1 for k in range(5)]
        if bits[0] == 1 and bits[1] == 1 and (bits[2] == 1):
            j = i ^ 1 << 4 - 3
            expected[j, i] = 1.0
            expected[i, i] = 0.0
    np.testing.assert_allclose(mat, expected, rtol=1e-08, atol=1e-08)

def test_qsc_r1_mcx_two_workers_borrowed_exact_s1_18():
    """_mcx_two_workers with borrowed work wires must implement MCX."""
    wires = Wires([0, 1, 2, 3, 4])
    work = Wires([5, 6])
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_two_workers(wires, work, work_wire_type='borrowed')
    tape = qp.tape.QuantumScript.from_queue(q)
    mat = qp.matrix(tape, wire_order=[0, 1, 2, 3, 4, 5, 6])
    expected = np.eye(128, dtype=complex)
    for i in range(128):
        bits = [i >> 6 - k & 1 for k in range(7)]
        if all((bits[k] == 1 for k in range(4))):
            j = i ^ 1 << 6 - 4
            expected[j, i] = 1.0
            expected[i, i] = 0.0
    np.testing.assert_allclose(mat, expected, rtol=1e-08, atol=1e-08)

def test_qsc_r1_mcx_many_workers_borrowed_exact_s1_19():
    """_mcx_many_workers with borrowed work wires must implement MCX."""
    wires = Wires([0, 1, 2, 3, 4])
    work = Wires([5, 6])
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_many_workers(wires, work, work_wire_type='borrowed')
    tape = qp.tape.QuantumScript.from_queue(q)
    mat = qp.matrix(tape, wire_order=[0, 1, 2, 3, 4, 5, 6])
    expected = np.eye(128, dtype=complex)
    for i in range(128):
        bits = [i >> 6 - k & 1 for k in range(7)]
        if all((bits[k] == 1 for k in range(4))):
            j = i ^ 1 << 6 - 4
            expected[j, i] = 1.0
            expected[i, i] = 0.0
    np.testing.assert_allclose(mat, expected, rtol=1e-08, atol=1e-08)

def test_qsc_r1_decompose_mcx_with_no_worker_exact_s1_20():
    """_decompose_mcx_with_no_worker must implement MCX on 3 controls."""
    wires = Wires([0, 1, 2, 3])
    with qp.queuing.AnnotatedQueue() as q:
        cd._decompose_mcx_with_no_worker(wires)
    tape = qp.tape.QuantumScript.from_queue(q)
    mat = qp.matrix(tape, wire_order=[0, 1, 2, 3])
    expected = np.eye(16, dtype=complex)
    for i in range(16):
        bits = [i >> 3 - k & 1 for k in range(4)]
        if bits[0] == 1 and bits[1] == 1 and (bits[2] == 1):
            j = i ^ 1 << 3 - 3
            expected[j, i] = 1.0
            expected[i, i] = 0.0
    np.testing.assert_allclose(mat, expected, rtol=1e-08, atol=1e-08)

def test_qsc_r1_single_ctrl_decomp_zyz_resources_exact_s1_21():
    """_single_ctrl_decomp_zyz_resources must return exact gate counts."""
    res = cd._single_ctrl_decomp_zyz_resources()
    assert res[qp.RZ] == 3
    assert res[qp.RY] == 2
    assert res[qp.CNOT] == 2

def test_qsc_r1_multi_ctrl_decomp_zyz_resources_exact_s1_22():
    """_multi_ctrl_decomp_zyz_resources must return exact gate counts."""
    res = cd._multi_ctrl_decomp_zyz_resources(num_control_wires=3, num_work_wires=1, work_wire_type='borrowed')
    assert res[qp.CRZ] == 3
    assert res[qp.CRY] == 2

def test_qsc_r1_mcx_one_worker_resource_borrowed_s1_23():
    """_mcx_one_worker_resource with borrowed work wire."""
    res = cd._mcx_one_worker_resource(num_control_wires=4, work_wire_type='borrowed')
    n_ccx = 4 * 4 - 8
    assert res[qp.Toffoli] == n_ccx
    assert res[qp.PauliX] == n_ccx - 4

def test_qsc_r1_mcx_two_workers_resource_borrowed_s1_24():
    """_mcx_two_workers_resource with borrowed work wire."""
    res = cd._mcx_two_workers_resource(num_control_wires=6, work_wire_type='borrowed')
    n_ccx = 4 * 6 - 8
    assert res[qp.Toffoli] == n_ccx
    assert res[qp.PauliX] == n_ccx - 8

def test_qsc_r1_mcx_many_workers_resource_borrowed_s1_25():
    """_mcx_many_workers_resource with borrowed work wire."""
    res = cd._mcx_many_workers_resource(num_control_wires=5, work_wire_type='borrowed', num_work_wires=3)
    num_used = 5 - 2
    assert res[qp.Toffoli] == 4 * num_used

def test_qsc_r1_conditions_exact_s1_26():
    """Verify all condition functions return exact booleans."""
    assert cd._ctrl_decomp_bisect_condition(1, 2) is True
    assert cd._ctrl_decomp_bisect_condition(1, 1) is False
    assert cd._ctrl_decomp_bisect_condition(2, 2) is False
    assert cd._single_ctrl_decomp_zyz_condition(1, 1) is True
    assert cd._single_ctrl_decomp_zyz_condition(1, 2) is False
    assert cd._single_ctrl_decomp_zyz_condition(2, 1) is False
    assert cd._multi_ctrl_decomp_zyz_condition(1, 2) is True
    assert cd._multi_ctrl_decomp_zyz_condition(1, 1) is False
    assert cd._mcx_many_workers_condition(3, 1) is True
    assert cd._mcx_many_workers_condition(2, 1) is False
    assert cd._mcx_many_workers_condition(3, 0) is False
    assert cd._mcx_two_workers_condition(3, 2) is True
    assert cd._mcx_two_workers_condition(3, 1) is True
    assert cd._mcx_two_workers_condition(6, 1) is False
    assert cd._mcx_two_workers_condition(2, 2) is False
    assert cd._mcx_one_worker_condition(3, 1) is True
    assert cd._mcx_one_worker_condition(3, 2) is False
    assert cd._mcx_one_worker_condition(2, 1) is False

def test_qsc_r1_controlled_two_qubit_unitary_resource_zero_controls_s1_27():
    """_controlled_two_qubit_unitary_resource with zero control values adds X gates."""
    res = cd._controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=1, num_work_wires=0, work_wire_type='borrowed')
    assert res[qp.PauliX] == 2

def test_qsc_r1_controlled_two_qubit_unitary_resource_no_zero_controls_s1_28():
    """_controlled_two_qubit_unitary_resource with no zero control values."""
    res = cd._controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed')
    assert res[qp.PauliX] == 0

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.operation import Operation, Operator
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd

def test_qsc_r1_bisect_compute_b_s_zero_t_nonzero_s2_1():
    """_bisect_compute_b with s == 0, t != 0 branch."""
    t = 0.5
    b_val = 0.0 + 1j * t
    w = 0.5
    a_imag = np.sqrt(max(1.0 - w * w - t * t, 0.0))
    a = w + 1j * a_imag
    U = np.array([[a, -np.conj(b_val)], [b_val, np.conj(a)]], dtype=complex)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-10, atol=1e-10)
    B = np.asarray(cd._bisect_compute_b(U))
    assert B.shape == (2, 2)
    M = B @ B.conj().T
    c = np.real(M[0, 0])
    assert c > 0
    np.testing.assert_allclose(M, c * np.eye(2), rtol=1e-08, atol=1e-08)

def test_qsc_r1_bisect_compute_b_s_nonzero_t_zero_s2_2():
    """_bisect_compute_b with s != 0, t == 0 branch."""
    s = 0.5
    b_val = s + 0j
    w = 0.5
    a_imag = np.sqrt(max(1.0 - w * w - s * s, 0.0))
    a = w + 1j * a_imag
    U = np.array([[a, -np.conj(b_val)], [b_val, np.conj(a)]], dtype=complex)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-10, atol=1e-10)
    B = np.asarray(cd._bisect_compute_b(U))
    assert B.shape == (2, 2)
    M = B @ B.conj().T
    c = np.real(M[0, 0])
    assert c > 0
    np.testing.assert_allclose(M, c * np.eye(2), rtol=1e-08, atol=1e-08)

def test_qsc_r1_ctrl_global_phase_exact_s2_3():
    """_ctrl_global_phase must apply a controlled GlobalPhase(-phase).

    The function queues a Controlled(GlobalPhase(-phase)) op on the control wires.
    """
    phase = 0.37
    with qp.queuing.AnnotatedQueue() as q:
        cd._ctrl_global_phase(phase, Wires([0]))
    ops_list = q.queue
    assert len(ops_list) == 1
    op = ops_list[0]

    def _find_global_phases(o):
        found = []
        if isinstance(o, qp.GlobalPhase):
            found.append(o)
        for sub in getattr(o, 'operands', []):
            found.extend(_find_global_phases(sub))
        base = getattr(o, 'base', None)
        if base is not None and base is not o:
            found.extend(_find_global_phases(base))
        return found
    gps = _find_global_phases(op)
    assert len(gps) >= 1, 'GlobalPhase not found in controlled op'
    vals = [float(np.real(gp.data[0])) for gp in gps]
    assert any((np.isclose((v - -phase) % (2 * np.pi), 0.0, atol=1e-09) or np.isclose((v - -phase) % (2 * np.pi), 2 * np.pi, atol=1e-09) for v in vals)), f'Expected GlobalPhase(-{phase}), got {vals}'

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.operation import Operation, Operator
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd

def test_qsc_r2_bisect_compute_a_zr_minus_one_nonzero_imag_s3_1():
    """L960 branch: zr == -1 must be hit with NONZERO imaginary part.

    The collapsed branch returns the fixed matrix [[1,-1],[1,1]]/sqrt(2).
    We verify the exact complex entries (including imaginary parts) and
    that the branch is genuinely taken (not the _compute_a path).
    """
    u = np.array([[0.3 + 0.2j, 0.5 - 0.1j], [0.4 + 0.3j, -1.0 + 0.5j]], dtype=complex)
    assert np.isclose(np.real(u[1, 1]), -1.0)
    assert not np.isclose(np.imag(u[1, 1]), 0.0)
    a = cd._bisect_compute_a(u)
    a = np.asarray(a)
    expected = np.array([[1 + 0j, -1 + 0j], [1 + 0j, 1 + 0j]]) * 2 ** (-0.5)
    np.testing.assert_allclose(a, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(a))) == 0.0
    np.testing.assert_allclose(a @ a.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.det(a), 1.0 + 0j, rtol=1e-06, atol=1e-07)

def test_qsc_r2_bisect_compute_a_non_collapsed_branch_s3_2():
    """Differential cross-path: when zr != -1, the _compute_a branch is used.

    We verify the returned matrix is a valid SU(2) matrix (det=1, unitary)
    and matches the explicit _param_su2 formula computed independently.
    """
    theta = 0.7
    u = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=complex)
    assert not np.isclose(np.real(u[1, 1]), -1.0)
    a = np.asarray(cd._bisect_compute_a(u))
    np.testing.assert_allclose(a @ a.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.det(a), 1.0 + 0j, rtol=1e-06, atol=1e-07)
    x = np.real(u[0, 1])
    zr = np.real(u[1, 1])
    zi = np.imag(u[1, 1])
    ar = np.sqrt((np.sqrt((zr + 1) / 2) + 1) / 2)
    mul = 1 / (2 * np.sqrt((zr + 1) * (np.sqrt((zr + 1) / 2) + 1)))
    ai = zi * mul
    br = x * mul
    ref = cd._param_su2(ar, ai, br, 0)
    np.testing.assert_allclose(a, np.asarray(ref), rtol=1e-06, atol=1e-07)

def test_qsc_r2_convert_to_real_diagonal_s3_3():
    """_convert_to_real_diagonal must make the main diagonal real while
    preserving unitarity (column-phase multiplication)."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    Q2 = np.asarray(cd._convert_to_real_diagonal(U))
    assert np.max(np.abs(np.imag(np.diag(Q2)))) < 1e-07
    np.testing.assert_allclose(Q2 @ Q2.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_param_su2_exact_entries_s3_4():
    """_param_su2 must produce the exact documented matrix entries."""
    ar, ai, br, bi = (0.6, 0.3, 0.4, -0.2)
    m = np.asarray(cd._param_su2(ar, ai, br, bi))
    expected = np.array([[ar + 1j * ai, -br + 1j * bi], [br + 1j * bi, ar - 1j * ai]], dtype=complex)
    np.testing.assert_allclose(m, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_not_zero_s3_5():
    """_not_zero: exact boolean contract."""
    assert cd._not_zero(0) is False or cd._not_zero(0) == False
    assert cd._not_zero(0.0) == False
    assert cd._not_zero(1e-12) == False
    assert cd._not_zero(0.5) == True
    assert cd._not_zero(1.0 + 0.5j) == True

def test_qsc_r2_build_linear_depth_ladder_small_s3_6():
    """_build_linear_depth_ladder: exact return values for len 3 and 4."""
    with qp.queuing.AnnotatedQueue() as q:
        r3 = cd._build_linear_depth_ladder(Wires([0, 1, 2]))
    assert r3 == 2
    with qp.queuing.AnnotatedQueue() as q:
        r4 = cd._build_linear_depth_ladder(Wires([0, 1, 2, 3]))
    assert r4 == 1
    toffoli_ops = [op for op in q.queue if isinstance(op, qp.Toffoli)]
    x_ops = [op for op in q.queue if isinstance(op, qp.X)]
    assert len(toffoli_ops) == 1
    assert len(x_ops) == 1

def test_qsc_r2_build_log_n_depth_ccx_ladder_s3_7():
    """_build_log_n_depth_ccx_ladder returns a list of control indices."""
    with qp.queuing.AnnotatedQueue() as q:
        result = cd._build_log_n_depth_ccx_ladder(Wires([0, 1, 2, 3, 4]))
    assert isinstance(result, list)
    for idx in result:
        assert 0 <= idx < 5

def test_qsc_r2_ctrl_decomp_zyz_single_control_s3_8():
    """ctrl_decomp_zyz on a single-qubit target with one control wire
    produces a non-empty decomposition whose matrix matches the controlled U."""
    target = qp.Rot(0.37, 0.73, 0.11, wires=[1])
    decomp = cd.ctrl_decomp_zyz(target, Wires([0]))
    assert len(decomp) > 0
    U_target = qp.matrix(target)
    ctrl_U = np.eye(4, dtype=complex)
    ctrl_U[2:, 2:] = U_target
    decomp_matrix = qp.matrix(qp.tape.QuantumScript(decomp), wire_order=[0, 1])
    np.testing.assert_allclose(decomp_matrix, ctrl_U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_zyz_rejects_multiqubit_s3_9():
    """Boundary contract: ctrl_decomp_zyz raises ValueError for multi-qubit target."""
    cnot = qp.CNOT(wires=[1, 2])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_zyz(cnot, Wires([0]))

def test_qsc_r2_ctrl_decomp_bisect_rejects_multiqubit_s3_10():
    """Boundary contract: ctrl_decomp_bisect raises ValueError for multi-qubit target."""
    cnot = qp.CNOT(wires=[1, 2])
    with pytest.raises(ValueError, match='single-qubit'):
        cd.ctrl_decomp_bisect(cnot, Wires([0]))

def test_qsc_r2_mcx_one_worker_matrix_s3_11():
    """_mcx_one_worker: verify the decomposition matrix equals the
    multi-controlled X for 3 controls with 1 work wire."""
    wires = Wires([0, 1, 2, 3])
    work_wires = Wires([4])
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_one_worker(wires, work_wires, work_wire_type='borrowed')
    decomp = list(q.queue)
    assert len(decomp) > 0
    decomp_matrix = qp.matrix(qp.tape.QuantumScript(decomp), wire_order=[0, 1, 2, 3, 4])
    expected = np.eye(32, dtype=complex)
    for i in range(32):
        bits = [i >> 4 - j & 1 for j in range(5)]
        if bits[0] == 1 and bits[1] == 1 and (bits[2] == 1):
            j = i ^ 1 << 1
            expected[j, i] = 1.0
            expected[i, i] = 0.0
    np.testing.assert_allclose(decomp_matrix, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_mcx_two_workers_matrix_s3_12():
    """_mcx_two_workers: verify the decomposition matrix equals the
    multi-controlled X for 4 controls with 2 work wires."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_two_workers(wires, work_wires, work_wire_type='borrowed')
    decomp = list(q.queue)
    assert len(decomp) > 0
    decomp_matrix = qp.matrix(qp.tape.QuantumScript(decomp), wire_order=[0, 1, 2, 3, 4, 5, 6])
    expected = np.eye(128, dtype=complex)
    for i in range(128):
        bits = [i >> 6 - j & 1 for j in range(7)]
        if all((bits[k] == 1 for k in range(4))):
            j = i ^ 1 << 2
            expected[j, i] = 1.0
            expected[i, i] = 0.0
    np.testing.assert_allclose(decomp_matrix, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_decompose_mcx_with_no_worker_matrix_s3_13():
    """_decompose_mcx_with_no_worker: verify the decomposition matrix equals
    the multi-controlled X for 3 controls with no work wires."""
    wires = Wires([0, 1, 2, 3])
    with qp.queuing.AnnotatedQueue() as q:
        cd._decompose_mcx_with_no_worker(wires)
    decomp = list(q.queue)
    assert len(decomp) > 0
    decomp_matrix = qp.matrix(qp.tape.QuantumScript(decomp), wire_order=[0, 1, 2, 3])
    expected = np.eye(16, dtype=complex)
    for i in range(16):
        bits = [i >> 3 - j & 1 for j in range(4)]
        if bits[0] == 1 and bits[1] == 1 and (bits[2] == 1):
            j = i ^ 1 << 0
            expected[j, i] = 1.0
            expected[i, i] = 0.0
    np.testing.assert_allclose(decomp_matrix, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_mcx_many_workers_matrix_s3_14():
    """_mcx_many_workers: verify the decomposition matrix equals the
    multi-controlled X for 4 controls with 2 work wires (borrowed)."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_many_workers(wires, work_wires, work_wire_type='borrowed')
    decomp = list(q.queue)
    decomp_matrix = qp.matrix(qp.tape.QuantumScript(decomp), wire_order=[0, 1, 2, 3, 4, 5, 6])
    expected = np.eye(128, dtype=complex)
    for i in range(128):
        bits = [i >> 6 - j & 1 for j in range(7)]
        if all((bits[k] == 1 for k in range(4))):
            j = i ^ 1 << 2
            expected[j, i] = 1.0
            expected[i, i] = 0.0
    np.testing.assert_allclose(decomp_matrix, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_mcx_many_workers_extra_work_wires_s3_15():
    """_mcx_many_workers with extra work wires beyond num_control_wires-2:
    exercises the MultiControlledX branch (line 484)."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6, 7, 8])
    with qp.queuing.AnnotatedQueue() as q:
        cd._mcx_many_workers(wires, work_wires, work_wire_type='zeroed')
    decomp = list(q.queue)
    assert len(decomp) > 0
    mcx_ops = [op for op in q.queue if isinstance(op, qp.MultiControlledX)]
    assert len(mcx_ops) >= 1

def test_qsc_r2_mcx_many_workers_condition_s3_16():
    """_mcx_many_workers_condition: exact boolean contract."""
    assert cd._mcx_many_workers_condition(num_control_wires=4, num_work_wires=2) == True
    assert cd._mcx_many_workers_condition(num_control_wires=4, num_work_wires=3) == True
    assert cd._mcx_many_workers_condition(num_control_wires=4, num_work_wires=1) == False
    assert cd._mcx_many_workers_condition(num_control_wires=2, num_work_wires=5) == False

def test_qsc_r2_mcx_two_workers_condition_s3_17():
    """_mcx_two_workers_condition: exact boolean contract."""
    assert cd._mcx_two_workers_condition(num_control_wires=3, num_work_wires=2) == True
    assert cd._mcx_two_workers_condition(num_control_wires=5, num_work_wires=1) == True
    assert cd._mcx_two_workers_condition(num_control_wires=6, num_work_wires=1) == False
    assert cd._mcx_two_workers_condition(num_control_wires=2, num_work_wires=2) == False

def test_qsc_r2_mcx_one_worker_condition_s3_18():
    """_mcx_one_worker_condition: exact boolean contract."""
    assert cd._mcx_one_worker_condition(num_control_wires=3, num_work_wires=1) == True
    assert cd._mcx_one_worker_condition(num_control_wires=3, num_work_wires=2) == False
    assert cd._mcx_one_worker_condition(num_control_wires=2, num_work_wires=1) == False

def test_qsc_r2_ctrl_decomp_bisect_condition_s3_19():
    """_ctrl_decomp_bisect_condition: exact boolean contract."""
    assert cd._ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=2) == True
    assert cd._ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=1) == False
    assert cd._ctrl_decomp_bisect_condition(num_target_wires=2, num_control_wires=3) == False

def test_qsc_r2_single_ctrl_decomp_zyz_condition_s3_20():
    """_single_ctrl_decomp_zyz_condition: exact boolean contract."""
    assert cd._single_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=1) == True
    assert cd._single_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=2) == False
    assert cd._single_ctrl_decomp_zyz_condition(num_target_wires=2, num_control_wires=1) == False

def test_qsc_r2_multi_ctrl_decomp_zyz_condition_s3_21():
    """_multi_ctrl_decomp_zyz_condition: exact boolean contract."""
    assert cd._multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=2) == True
    assert cd._multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=1) == False
    assert cd._multi_ctrl_decomp_zyz_condition(num_target_wires=2, num_control_wires=3) == False

def test_qsc_r2_ctrl_decomp_bisect_resources_s3_22():
    """_ctrl_decomp_bisect_resources: verify resource counts for even/odd splits."""
    res_even = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=4)
    assert res_even[qp.Hadamard] == 2
    res_odd = cd._ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)
    assert res_odd[qp.Hadamard] == 2

def test_qsc_r2_mcx_many_workers_resource_s3_23():
    """_mcx_many_workers_resource: verify resource counts for borrowed/zeroed."""
    res_borrowed = cd._mcx_many_workers_resource(num_control_wires=4, work_wire_type='borrowed', num_work_wires=2)
    assert res_borrowed[qp.Toffoli] == 4 * 2
    res_zeroed = cd._mcx_many_workers_resource(num_control_wires=4, work_wire_type='zeroed', num_work_wires=2)
    assert qp.TemporaryAND in res_zeroed
    assert res_zeroed[qp.TemporaryAND] == 2

def test_qsc_r2_mcx_two_workers_resource_s3_24():
    """_mcx_two_workers_resource: verify resource counts."""
    res_zeroed = cd._mcx_two_workers_resource(num_control_wires=4, work_wire_type='zeroed')
    assert res_zeroed[qp.Toffoli] == 5 - 2 * 1
    assert res_zeroed[qp.X] == 5 - 3
    res_borrowed = cd._mcx_two_workers_resource(num_control_wires=4, work_wire_type='borrowed')
    assert res_borrowed[qp.Toffoli] == 8
    assert res_borrowed[qp.X] == 8 - 4

def test_qsc_r2_mcx_one_worker_resource_s3_25():
    """_mcx_one_worker_resource: verify resource counts."""
    res_zeroed = cd._mcx_one_worker_resource(num_control_wires=3, work_wire_type='zeroed')
    assert res_zeroed[qp.Toffoli] == 1
    assert res_zeroed[qp.X] == 0
    res_borrowed = cd._mcx_one_worker_resource(num_control_wires=3, work_wire_type='borrowed')
    assert res_borrowed[qp.Toffoli] == 4
    assert res_borrowed[qp.X] == 0

def test_qsc_r2_decompose_mcx_no_worker_resource_s3_26():
    """_decompose_mcx_no_worker_resource: verify resource counts for even/odd."""
    res_even = cd._decompose_mcx_no_worker_resource(num_control_wires=4)
    assert res_even[qp.Hadamard] == 2
    res_odd = cd._decompose_mcx_no_worker_resource(num_control_wires=3)
    assert res_odd[qp.Hadamard] == 2

def test_qsc_r2_controlled_two_qubit_unitary_resource_s3_27():
    """_controlled_two_qubit_unitary_resource: verify X count for zero controls."""
    res = cd._controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=1, num_work_wires=0, work_wire_type='borrowed')
    assert res[qp.X] == 2

def test_qsc_r2_controlled_two_qubit_unitary_rule_s3_28():
    """controlled_two_qubit_unitary_rule: verify decomposition matrix equals
    controlled two-qubit unitary."""
    rng = np.random.default_rng(23)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        cd.controlled_two_qubit_unitary_rule(U, wires=wires, control_values=[1], work_wires=None, work_wire_type='borrowed')
    decomp = list(q.queue)
    assert len(decomp) > 0
    decomp_matrix = qp.matrix(qp.tape.QuantumScript(decomp), wire_order=[0, 1, 2])
    ctrl_U = np.eye(8, dtype=complex)
    ctrl_U[4:, 4:] = U
    np.testing.assert_allclose(decomp_matrix, ctrl_U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_controlled_two_qubit_unitary_rule_zero_control_s3_29():
    """controlled_two_qubit_unitary_rule with zero control value:
    exercises the PauliX sandwich (lines 404-406, 413-414)."""
    rng = np.random.default_rng(29)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        cd.controlled_two_qubit_unitary_rule(U, wires=wires, control_values=[0], work_wires=None, work_wire_type='borrowed')
    decomp = list(q.queue)
    x_ops = [op for op in q.queue if isinstance(op, qp.PauliX)]
    assert len(x_ops) == 2
    decomp_matrix = qp.matrix(qp.tape.QuantumScript(decomp), wire_order=[0, 1, 2])
    ctrl_U = np.eye(8, dtype=complex)
    ctrl_U[:4, :4] = U
    np.testing.assert_allclose(decomp_matrix, ctrl_U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_bisect_rule_od_branch_s3_30():
    """ctrl_decomp_bisect_rule: exercise the OD branch (imag off-diagonal zero)."""
    theta = 0.7
    U = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=complex)
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_bisect_rule(U, wires)
    decomp = list(q.queue)
    assert len(decomp) > 0
    decomp_matrix = qp.matrix(qp.tape.QuantumScript(decomp), wire_order=[0, 1, 2])
    ctrl_U = np.eye(8, dtype=complex)
    ctrl_U[6:, 6:] = U
    overlap = np.abs(np.trace(ctrl_U.conj().T @ decomp_matrix)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_bisect_rule_md_branch_s3_31():
    """ctrl_decomp_bisect_rule: exercise the MD branch (imag diagonal zero)."""
    U = np.array([[0.6, 0.8j], [0.8j, 0.6]], dtype=complex)
    U = U / np.sqrt(2) * np.sqrt(2)
    U = U @ U.conj().T
    U = np.array([[0.6, 0.8j], [0.8j, 0.6]], dtype=complex)
    assert np.allclose(U @ U.conj().T, np.eye(2))
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_bisect_rule(U, wires)
    decomp = list(q.queue)
    assert len(decomp) > 0
    decomp_matrix = qp.matrix(qp.tape.QuantumScript(decomp), wire_order=[0, 1, 2])
    ctrl_U = np.eye(8, dtype=complex)
    ctrl_U[6:, 6:] = U
    overlap = np.abs(np.trace(ctrl_U.conj().T @ decomp_matrix)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_bisect_rule_general_branch_s3_32():
    """ctrl_decomp_bisect_rule: exercise the general branch (both imag nonzero)."""
    rng = np.random.default_rng(31)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_bisect_rule(U, wires)
    decomp = list(q.queue)
    assert len(decomp) > 0
    decomp_matrix = qp.matrix(qp.tape.QuantumScript(decomp), wire_order=[0, 1, 2])
    ctrl_U = np.eye(8, dtype=complex)
    ctrl_U[6:, 6:] = U
    overlap = np.abs(np.trace(ctrl_U.conj().T @ decomp_matrix)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_single_ctrl_decomp_zyz_rule_s3_33():
    """single_ctrl_decomp_zyz_rule: verify decomposition matrix equals
    controlled target up to global phase."""
    rng = np.random.default_rng(37)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    wires = Wires([0, 1])
    with qp.queuing.AnnotatedQueue() as q:
        cd.single_ctrl_decomp_zyz_rule(U, wires)
    decomp = list(q.queue)
    decomp_matrix = qp.matrix(qp.tape.QuantumScript(decomp), wire_order=[0, 1])
    ctrl_U = np.eye(4, dtype=complex)
    ctrl_U[2:, 2:] = U
    overlap = np.abs(np.trace(ctrl_U.conj().T @ decomp_matrix)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multi_control_decomp_zyz_rule_s3_34():
    """multi_control_decomp_zyz_rule: verify decomposition matrix equals
    controlled target up to global phase."""
    rng = np.random.default_rng(41)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    wires = Wires([0, 1, 2])
    with qp.queuing.AnnotatedQueue() as q:
        cd.multi_control_decomp_zyz_rule(U, wires=wires, work_wires=None, work_wire_type='borrowed')
    decomp = list(q.queue)
    decomp_matrix = qp.matrix(qp.tape.QuantumScript(decomp), wire_order=[0, 1, 2])
    ctrl_U = np.eye(8, dtype=complex)
    ctrl_U[6:, 6:] = U
    overlap = np.abs(np.trace(ctrl_U.conj().T @ decomp_matrix)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_bisect_full_s3_35():
    """ctrl_decomp_bisect: end-to-end decomposition of a single-qubit target
    with 2 control wires; verify matrix equals controlled target."""
    rng = np.random.default_rng(43)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    target = qp.QubitUnitary(U, wires=[2])
    decomp = cd.ctrl_decomp_bisect(target, Wires([0, 1]))
    assert len(decomp) > 0
    decomp_matrix = qp.matrix(qp.tape.QuantumScript(decomp), wire_order=[0, 1, 2])
    ctrl_U = np.eye(8, dtype=complex)
    ctrl_U[6:, 6:] = U
    overlap = np.abs(np.trace(ctrl_U.conj().T @ decomp_matrix)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_zyz_multi_control_s3_36():
    """ctrl_decomp_zyz with 2 control wires: exercises _multi_control_zyz path."""
    target = qp.Rot(0.37, 0.73, 0.11, wires=[2])
    decomp = cd.ctrl_decomp_zyz(target, Wires([0, 1]))
    assert len(decomp) > 0
    U_target = qp.matrix(target)
    ctrl_U = np.eye(8, dtype=complex)
    ctrl_U[6:, 6:] = U_target
    decomp_matrix = qp.matrix(qp.tape.QuantumScript(decomp), wire_order=[0, 1, 2])
    overlap = np.abs(np.trace(ctrl_U.conj().T @ decomp_matrix)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ctrl_decomp_zyz_global_phase_s3_37():
    """ctrl_decomp_zyz with a target having nonzero global phase:
    exercises the _ctrl_global_phase conditional path."""
    U = np.exp(1j * 0.5) * np.array([[1, 0], [0, 1]], dtype=complex)
    target = qp.QubitUnitary(U, wires=[1])
    decomp = cd.ctrl_decomp_zyz(target, Wires([0]))
    assert len(decomp) > 0
    ctrl_U = np.eye(4, dtype=complex)
    ctrl_U[2:, 2:] = U
    decomp_matrix = qp.matrix(qp.tape.QuantumScript(decomp), wire_order=[0, 1])
    overlap = np.abs(np.trace(ctrl_U.conj().T @ decomp_matrix)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_bisect_compute_a_zr_minus_one_imag_ratio_s3_38():
    """Quantitative: verify the collapsed branch output has imag_ratio == 0
    even when the input has a large imaginary component at u[1,1]."""
    u = np.array([[0.1 + 0.9j, 0.2 - 0.8j], [0.3 + 0.7j, -1.0 + 2.5j]], dtype=complex)
    a = np.asarray(cd._bisect_compute_a(u))
    imag_ratio = np.max(np.abs(np.imag(a))) / np.max(np.abs(a))
    assert imag_ratio == 0.0
    expected = np.array([[1 + 0j, -1 + 0j], [1 + 0j, 1 + 0j]]) * 2 ** (-0.5)
    np.testing.assert_allclose(a, expected, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.operation import Operation, Operator
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd

def _enable_capture():
    """Helper: enable capture if the API supports it, else no-op."""
    try:
        cm = qp.capture.enabled()
        if hasattr(cm, '__enter__'):
            return cm
    except TypeError:
        pass
    qp.capture.enabled = True
    return None

def _disable_capture():
    try:
        qp.capture.enabled = False
    except Exception:
        pass

def test_qsc_r2_bisect_compute_b_branches_s4_1():
    """Differential: exercise the s==0 and t==0 branches of _bisect_compute_b
    and verify the returned matrix is a positive scalar multiple of a unitary
    (i.e. b @ b.conj().T is a positive real multiple of identity)."""
    u1 = np.array([[0.5 + 0.1j, 0.3 - 0.2j], [0.4 + 0.3j, 0.6 + 0.2j]], dtype=complex)
    b1 = np.asarray(cd._bisect_compute_b(u1))
    g1 = b1 @ b1.conj().T
    np.testing.assert_allclose(g1, np.eye(2) * np.real(g1[0, 0]), rtol=1e-06, atol=1e-07)
    assert np.real(g1[0, 0]) > 0
    u2 = np.array([[0.5 + 0.1j, 0.3 - 0.2j], [0.0 + 0.3j, 0.6 + 0.2j]], dtype=complex)
    b2 = np.asarray(cd._bisect_compute_b(u2))
    g2 = b2 @ b2.conj().T
    np.testing.assert_allclose(g2, np.eye(2) * np.real(g2[0, 0]), rtol=1e-06, atol=1e-07)
    assert np.real(g2[0, 0]) > 0
    u3 = np.array([[0.5 + 0.1j, 0.3 - 0.2j], [0.0 + 0j, 0.6 + 0.2j]], dtype=complex)
    b3 = np.asarray(cd._bisect_compute_b(u3))
    g3 = b3 @ b3.conj().T
    np.testing.assert_allclose(g3, np.eye(2) * np.real(g3[0, 0]), rtol=1e-06, atol=1e-07)
    assert np.real(g3[0, 0]) > 0
