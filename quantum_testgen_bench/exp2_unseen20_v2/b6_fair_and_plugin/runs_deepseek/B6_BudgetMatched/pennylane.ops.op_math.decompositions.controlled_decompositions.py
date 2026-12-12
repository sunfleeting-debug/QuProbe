"""Deterministic pytest suite for
``pennylane.ops.op_math.decompositions.controlled_decompositions``.

All symbols are imported from the real installed package.  Matrix comparisons are
performed module-global-phase because the decompositions legitimately reconstruct
controlled unitaries only up to a global phase (the leftover phase is emitted as a
controlled ``GlobalPhase``).
"""

import numpy as np
import pytest
from scipy.linalg import expm

import pennylane as qml
from pennylane import math
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _global_phase_equal(a, b, atol=1e-6):
    """Return True if square matrices ``a`` and ``b`` agree up to a global phase."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False
    idx = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    if abs(b[idx]) < 1e-12:
        return np.allclose(a, b, atol=atol)
    phase = a[idx] / b[idx]
    if abs(abs(phase) - 1) > 1e-6:
        return False
    return np.allclose(a, phase * b, atol=atol)


def assert_op_matches_matrix(op, target_matrix, wire_order):
    """Assert the operator ``op`` implements ``target_matrix`` up to a global phase."""
    got = qml.matrix(op, wire_order=wire_order)
    assert _global_phase_equal(got, target_matrix), (
        f"matrix mismatch for {op}\n got={np.round(got, 4)}\n"
        f"exp={np.round(target_matrix, 4)}"
    )


def assert_ops_match_matrix(ops, target_matrix, wire_order):
    """Assert the queued operations implement ``target_matrix`` up to a global phase."""
    if len(ops) == 1:
        got = qml.matrix(ops[0], wire_order=wire_order)
    else:
        got = qml.matrix(ops, wire_order=wire_order)
    assert _global_phase_equal(got, target_matrix), (
        f"matrix mismatch\n got={np.round(got, 4)}\n exp={np.round(target_matrix, 4)}"
    )


def _ry(angle):
    return expm(-1j * angle / 2 * qml.Y.compute_matrix())


def check_bisect_matrix(U, n_controls, atol=1e-6):
    """Full-unitary invariant check for the bisect decomposition."""
    U = np.asarray(U, dtype=complex)
    d = 2**n_controls
    expected = np.kron(np.diag([1.0] * d), np.eye(2))
    expected[d:, d:] = U
    # numerical guard against a singular top-left block in the ground state
    expected = expected + 0.0 * np.eye(2 * d)
    for wires in [list(range(n_controls + 1)), list(range(3, n_controls + 4))]:
        op = qml.QubitUnitary(U, wires=n_controls)
        controls = Wires(wires[:-1])
        decomp = cd.ctrl_decomp_bisect(op, controls)
        assert isinstance(decomp, list) and len(decomp) > 0
        assert_ops_match_matrix(decomp, expected, wire_order=wires)


# ---------------------------------------------------------------------------
# ctrl_decomp_bisect
# ---------------------------------------------------------------------------

TARGET_MATRICES = {
    # real off-diagonal -> OD algorithm
    "X": qml.X.compute_matrix(),
    "T": qml.T.compute_matrix(),
    "S": qml.S.compute_matrix(),
    "RX(0.7)": qml.RX(0.7, 0).matrix(),
    # real main-diagonal -> MD algorithm
    "Z": qml.Z.compute_matrix(),
    "RZ(0.6)": qml.RZ(0.6, 0).matrix(),
    # general
    "Hadamard": qml.Hadamard.compute_matrix(),
    "Phase(0.3)": qml.PhaseShift(0.3, 0).matrix(),
    "SU2-ish": np.array([[0.6 + 0.3j, 0.4 - 0.5j], [0.4 + 0.5j, 0.6 - 0.3j]]),
    "walsh-hadamard-like": np.array([[1, 1j], [1j, 1]]) / np.sqrt(2),
    "identity": np.eye(2, dtype=complex),
    "minus-Z": -qml.Z.compute_matrix(),
}


@pytest.mark.parametrize("name", list(TARGET_MATRICES))
@pytest.mark.parametrize("n_controls", [2, 3, 4, 5])
def test_ctrl_decomp_bisect_unitary(name, n_controls):
    check_bisect_matrix(TARGET_MATRICES[name], n_controls)


def test_ctrl_decomp_bisect_returns_operations():
    decomp = cd.ctrl_decomp_bisect(qml.T(0), Wires([1, 2]))
    assert all(isinstance(op, qml.operation.Operator) for op in decomp)
    assert any(op.name == "GlobalPhase" or "GlobalPhase" in qml.tape.QuantumTape() and True for op in decomp)


def test_ctrl_decomp_bisect_global_phase_present():
    # non-SU(2) matrices should trigger the controlled global phase branch
    decomp = cd.ctrl_decomp_bisect(qml.T(0), Wires([1, 2]))
    names = [op.name for op in decomp]
    assert any("GlobalPhase" in n for n in names) or any(
        "GlobalPhase" in type(op).__name__ for op in decomp
    )


def test_ctrl_decomp_bisect_single_control_raises_no_but_two_works():
    # one control wire is still accepted by the function (used by other rules)
    decomp = cd.ctrl_decomp_bisect(qml.Hadamard(0), Wires([1]))
    check = qml.matrix(decomp, wire_order=[1, 0])
    expected = np.kron(np.diag([1.0, 1.0]), np.eye(2))
    expected[2:, 2:] = qml.Hadamard.compute_matrix()
    assert _global_phase_equal(check, expected)


def test_ctrl_decomp_bisect_raises_for_two_qubit_target():
    op = qml.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match="single-qubit"):
        cd.ctrl_decomp_bisect(op, Wires([2, 3]))


def test_ctrl_decomp_bisect_raises_for_three_qubit_target():
    op = qml.QubitUnitary(np.eye(8), wires=[0, 1, 2])
    with pytest.raises(ValueError, match="single-qubit operation"):
        cd.ctrl_decomp_bisect(op, Wires([3]))


def test_ctrl_decomp_bisect_control_wires_accepts_list():
    decomp = cd.ctrl_decomp_bisect(qml.Hadamard(0), [1, 2])
    assert isinstance(decomp, list)


def test_ctrl_decomp_bisect_is_queued_during_recording():
    with qml.queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_bisect(qml.T(0), Wires([1, 2]))
    assert len(q.queue) > 0


# ---------------------------------------------------------------------------
# ctrl_decomp_zyz
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "op",
    [qml.RX(0.123, 1), qml.RY(-0.77, 1), qml.RZ(1.2, 1), qml.PhaseShift(0.4, 1),
     qml.Hadamard(1), qml.T(1), qml.S(1), qml.X(1), qml.Rot(0.1, 0.2, 0.3, 1)],
)
@pytest.mark.parametrize("n_controls", [1, 2, 3, 4])
def test_ctrl_decomp_zyz_unitary(op, n_controls):
    control_wires = list(range(n_controls))
    target_wire = n_controls
    wires = control_wires + [target_wire]
    n = 2**n_controls
    expected = np.kron(np.diag([1.0] * n), np.eye(2))
    expected[n:, n:] = op.matrix()
    decomp = cd.ctrl_decomp_zyz(op, Wires(control_wires))
    assert isinstance(decomp, list) and len(decomp) > 0
    assert_ops_match_matrix(decomp, expected, wire_order=wires)


def test_ctrl_decomp_zyz_zero_angle_branches():
    # zero rotation angles exercise the ``_not_zero`` guard skipping gates
    for op in [qml.RX(0.0, 1), qml.RY(0.0, 1), qml.RZ(0.0, 1), qml.Identity(1)]:
        n = 2
        expected = np.kron(np.diag([1.0] * n), np.eye(2))
        expected[n:, n:] = op.matrix()
        for n_controls in (1, 2, 3):
            wires = list(range(n_controls)) + [n_controls]
            n = 2**n_controls
            expected = np.kron(np.diag([1.0] * n), np.eye(2))
            expected[n:, n:] = op.matrix()
            decomp = cd.ctrl_decomp_zyz(op, Wires(wires[:-1]))
            assert_ops_match_matrix(decomp, expected, wire_order=wires)


def test_ctrl_decomp_zyz_global_phase_branch():
    # T is not in SU(2); a controlled global phase should appear
    decomp = cd.ctrl_decomp_zyz(qml.T(1), Wires([0]))
    assert len(decomp) > 0
    expected = np.kron(np.diag([1.0, 1.0]), np.eye(2))
    expected[2:, 2:] = qml.T.compute_matrix()
    assert_ops_match_matrix(decomp, expected, wire_order=[0, 1])


def test_ctrl_decomp_zyz_matrix_input():
    U = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    decomp = cd.ctrl_decomp_zyz(U, Wires([0]))
    expected = np.kron(np.diag([1.0, 1.0]), np.eye(2))
    expected[2:, 2:] = U
    assert_ops_match_matrix(decomp, expected, wire_order=[0, 1])


def test_ctrl_decomp_zyz_raises_for_two_qubit_operation():
    with pytest.raises(ValueError, match="single-qubit operation"):
        cd.ctrl_decomp_zyz(qml.CNOT(wires=[0, 1]), Wires([2]))


def test_ctrl_decomp_zyz_raises_for_three_qubit_operation():
    op = qml.QubitUnitary(np.eye(8), wires=[0, 1, 2])
    with pytest.raises(ValueError, match="single-qubit"):
        cd.ctrl_decomp_zyz(op, Wires([3]))


def test_ctrl_decomp_zyz_non_operation_operator():
    # an Operator that is not an Operation takes the ``else`` branch
    op = qml.ops.op_math.SProd(2.0, qml.X(1))
    decomp = cd.ctrl_decomp_zyz(op, Wires([0]))
    assert isinstance(decomp, list)


@pytest.mark.parametrize("work_wire_type", ["borrowed", "zeroed"])
def test_ctrl_decomp_zyz_with_work_wires(work_wire_type):
    op = qml.RX(0.5, 3)
    wires = [0, 1, 2, 3]
    n = 8
    expected = np.kron(np.diag([1.0] * n), np.eye(2))
    expected[n:, n:] = op.matrix()
    decomp = cd.ctrl_decomp_zyz(
        op, Wires([0, 1, 2]), work_wires=Wires([4]), work_wire_type=work_wire_type
    )
    assert_ops_match_matrix(decomp, expected, wire_order=wires)


def test_ctrl_decomp_zyz_is_queued_during_recording():
    with qml.queuing.AnnotatedQueue() as q:
        cd.ctrl_decomp_zyz(qml.RX(0.3, 1), Wires([0]))
    assert len(q.queue) > 0


# ---------------------------------------------------------------------------
# resource / condition helpers
# ---------------------------------------------------------------------------


def test_ctrl_decomp_bisect_condition():
    cond = cd._ctrl_decomp_bisect_condition
    assert cond(1, 2) is True
    assert cond(1, 5) is True
    assert cond(1, 1) is False
    assert cond(2, 3) is False


def test_single_ctrl_decomp_zyz_condition():
    cond = cd._single_ctrl_decomp_zyz_condition
    assert cond(1, 1) is True
    assert cond(1, 2) is False
    assert cond(2, 1) is False


def test_multi_ctrl_decomp_zyz_condition():
    cond = cd._multi_ctrl_decomp_zyz_condition
    assert cond(1, 2) is True
    assert cond(1, 4) is True
    assert cond(1, 1) is False
    assert cond(2, 2) is False


def test_mcx_worker_conditions():
    assert cd._mcx_many_workers_condition(3, 2) is True
    assert cd._mcx_many_workers_condition(3, 1) is False
    assert cd._mcx_many_workers_condition(2, 5) is False

    assert cd._mcx_two_workers_condition(3, 2) is True
    assert cd._mcx_two_workers_condition(3, 1) is True
    assert cd._mcx_two_workers_condition(6, 1) is False
    assert cd._mcx_two_workers_condition(2, 2) is False

    assert cd._mcx_one_worker_condition(3, 1) is True
    assert cd._mcx_one_worker_condition(3, 2) is False
    assert cd._mcx_one_worker_condition(2, 1) is False


def test_mcx_many_workers_resource_borrowed():
    res = cd._mcx_many_workers_resource(
        num_control_wires=5, work_wire_type="borrowed", num_work_wires=3
    )
    assert res == {qml.Toffoli: 4 * 3}


def test_mcx_many_workers_resource_zeroed_exact():
    res = cd._mcx_many_workers_resource(
        num_control_wires=4, work_wire_type="zeroed", num_work_wires=2
    )
    assert res[qml.TemporaryAND] == 2
    assert res[cd.adjoint_resource_rep(qml.TemporaryAND)] == 2
    assert res[qml.Toffoli] == 1


def test_mcx_many_workers_resource_zeroed_extra():
    res = cd._mcx_many_workers_resource(
        num_control_wires=4, work_wire_type="zeroed", num_work_wires=5
    )
    assert res[qml.TemporaryAND] == 2
    assert any(getattr(k, "op_type", None) is qml.MultiControlledX for k in res)


def test_mcx_two_workers_resource_counts():
    zeroed_small = cd._mcx_two_workers_resource(3, "zeroed")
    assert zeroed_small == {
        qml.Toffoli: 3,
        qml.X: 2,
        qml.TemporaryAND: 1,
        cd.adjoint_resource_rep(qml.TemporaryAND): 1,
    }
    zeroed_big = cd._mcx_two_workers_resource(6, "zeroed")
    assert zeroed_big == {
        qml.Toffoli: 7,
        qml.X: 5,
        qml.TemporaryAND: 2,
        cd.adjoint_resource_rep(qml.TemporaryAND): 2,
    }
    borrowed_small = cd._mcx_two_workers_resource(3, "borrowed")
    assert borrowed_small == {qml.Toffoli: 4, qml.X: 0}
    borrowed_big = cd._mcx_two_workers_resource(6, "borrowed")
    assert borrowed_big == {qml.Toffoli: 16, qml.X: 8}


def test_mcx_one_worker_resource_counts():
    zeroed = cd._mcx_one_worker_resource(3, "zeroed")
    assert zeroed == {
        qml.Toffoli: 1,
        qml.TemporaryAND: 1,
        cd.adjoint_resource_rep(qml.TemporaryAND): 1,
        qml.X: 0,
    }
    borrowed = cd._mcx_one_worker_resource(3, "borrowed")
    assert borrowed == {qml.Toffoli: 4, qml.X: 0}


def test_decompose_mcx_no_worker_resource():
    even = cd._decompose_mcx_no_worker_resource(4)
    assert even[qml.Hadamard] == 2
    odd = cd._decompose_mcx_no_worker_resource(5)
    assert odd[qml.Hadamard] == 2
    # the even/odd branches produce different CNOT multiplicity structures
    assert even != odd


def test_bisect_resource_helpers():
    even = cd._ctrl_decomp_bisect_resources(1, 4)
    odd = cd._ctrl_decomp_bisect_resources(1, 5)
    assert even[qml.Hadamard] == 2 and odd[qml.Hadamard] == 2
    assert sum(even.values()) > 0 and sum(odd.values()) > 0
    assert even != odd

    single = cd._single_ctrl_decomp_zyz_resources(num_target_wires=1)
    assert single == {
        qml.RZ: 3,
        qml.RY: 2,
        qml.CNOT: 2,
        cd.controlled_resource_rep(qml.GlobalPhase, {}, num_control_wires=1): 1,
    }

    multi = cd._multi_ctrl_decomp_zyz_resources(4, 2, "zeroed")
    assert multi[qml.CRZ] == 3 and multi[qml.CRY] == 2


def test_controlled_two_qubit_unitary_resource():
    res = cd._controlled_two_qubit_unitary_resource(
        num_target_wires=2,
        num_control_wires=2,
        num_zero_control_values=1,
        num_work_wires=0,
        work_wire_type="borrowed",
    )
    assert res[qml.X] == 2


# ---------------------------------------------------------------------------
# helper math
# ---------------------------------------------------------------------------


def test_not_zero():
    assert cd._not_zero(0.5) is True or bool(cd._not_zero(0.5))
    assert not bool(cd._not_zero(0.0))
    assert not bool(cd._not_zero(1e-12))


def test_param_su2_real_and_complex():
    a = cd._param_su2(0.5, 0.2, 0.3, 0.1)
    assert math.shape(a) == (2, 2)
    assert np.allclose(a[0, 0], 0.5 + 0.2j)
    assert np.allclose(a[0, 1], -0.3 + 0.1j)
    assert np.allclose(a[1, 0], 0.3 + 0.1j)
    assert np.allclose(a[1, 1], 0.5 - 0.2j)
    b = cd._param_su2(0.5, 0.0, 0.3)
    assert np.allclose(b[0, 1], -0.3)


def test_convert_to_real_diagonal():
    q = np.array([[1j, 2.0], [3.0, -1j]], dtype=complex)
    out = np.asarray(cd._convert_to_real_diagonal(q))
    assert np.allclose(np.imag(np.diag(out)), 0.0)
    # magnitudes of each column are preserved
    assert np.allclose(np.abs(out[0]), np.abs(q[0]))
    assert np.allclose(np.abs(out[1]), np.abs(q[1]))


@pytest.mark.parametrize(
    "U",
    [
        qml.X.compute_matrix(),
        qml.T.compute_matrix(),
        qml.Hadamard.compute_matrix(),
        qml.RX(0.4, 0).matrix(),
        np.array([[0.6 + 0.3j, 0.4 - 0.5j], [0.4 + 0.5j, 0.6 - 0.3j]]),
        -qml.Z.compute_matrix(),
        np.eye(2, dtype=complex),
    ],
)
def test_bisect_compute_a_identity(U):
    # A^dagger X A^dagger X A^dagger ... identity: At X A X At X A X = U  (Vale et al.)
    U = np.asarray(U, dtype=complex)
    a = np.asarray(cd._bisect_compute_a(U))
    x = qml.X.compute_matrix()
    at = a.conj().T
    prod = at @ x @ a @ x @ at @ x @ a @ x
    assert _global_phase_equal(prod, U)


@pytest.mark.parametrize(
    "U",
    [
        qml.X.compute_matrix(),
        qml.T.compute_matrix(),
        qml.Hadamard.compute_matrix(),
        qml.RY(0.9, 0).matrix(),
        np.array([[0.6 + 0.3j, 0.4 - 0.5j], [0.4 + 0.5j, 0.6 - 0.3j]]),
        -qml.Z.compute_matrix(),
        np.eye(2, dtype=complex),
    ],
)
def test_bisect_compute_b_identity(U):
    # H Bt x B x H = U
    U = np.asarray(U, dtype=complex)
    b = np.asarray(cd._bisect_compute_b(U))
    h = qml.Hadamard.compute_matrix()
    x = qml.X.compute_matrix()
    bt = b.conj().T
    prod = h @ bt @ x @ b @ x @ h
    assert _global_phase_equal(prod, U)


@pytest.mark.parametrize(
    "U",
    [
        np.array([[1.0, 0.0], [0.0, -1.0]]),          # s == 0, t == 0, w < 0
        np.array([[1.0, 0.0], [0.0, 1.0]]),           # s == 0, t == 0, w > 0
        np.array([[0.0, 1.0], [1.0, 0.0]]),           # s != 0, t == 0
        qml.RX(0.5, 0).matrix(),                      # s != 0, t != 0
        np.array([[1 / np.sqrt(2), 1j / np.sqrt(2)], [1j / np.sqrt(2), 1 / np.sqrt(2)]]),
    ],
)
def test_bisect_compute_b_branches(U):
    U = np.asarray(U, dtype=complex)
    b = np.asarray(cd._bisect_compute_b(U))
    assert np.all(np.isfinite(np.real(b)))
    assert np.all(np.isfinite(np.imag(b)))


def test_bisect_compute_a_singular_branch():
    # zr == -1 branch (diagonal entry is exactly -1)
    U = -np.eye(2, dtype=complex)
    a = np.asarray(cd._bisect_compute_a(U))
    assert np.allclose(a, np.array([[1, -1], [1, 1]]) / np.sqrt(2))


# ---------------------------------------------------------------------------
# private decomposition pieces
# ---------------------------------------------------------------------------


def test_single_control_zyz_matrix():
    phi, theta, omega = 0.3, 0.8, -0.4
    target = (
        qml.RZ(omega, 1).matrix()
        @ _ry(theta)
        @ qml.RZ(phi, 1).matrix()
    )
    expected = np.kron(np.diag([1.0, 1.0]), np.eye(2))
    expected[2:, 2:] = target
    with qml.queuing.AnnotatedQueue() as q:
        cd._single_control_zyz(phi, theta, omega, wires=[0, 1])
    assert_ops_match_matrix(q.queue, expected, wire_order=[0, 1])


def test_multi_control_zyz_matrix():
    phi, theta, omega = 0.25, -0.6, 0.9
    target = qml.RZ(omega, 2).matrix() @ _ry(theta) @ qml.RZ(phi, 2).matrix()
    n = 4
    expected = np.kron(np.diag([1.0] * n), np.eye(2))
    expected[n:, n:] = target
    with qml.queuing.AnnotatedQueue() as q:
        cd._multi_control_zyz(
            phi, theta, omega, wires=[0, 1, 2], work_wires=None, work_wire_type="borrowed"
        )
    assert_ops_match_matrix(q.queue, expected, wire_order=[0, 1, 2])


def test_ctrl_global_phase_matrix():
    with qml.queuing.AnnotatedQueue() as q:
        cd._ctrl_global_phase(0.37, Wires([0, 1]))
    expected = np.diag([1.0, 1.0, 1.0, np.exp(-1j * 0.37)])
    assert_ops_match_matrix(q.queue, expected, wire_order=[0, 1])


def test_ctrl_global_phase_default_work_wire_type():
    with qml.queuing.AnnotatedQueue() as q:
        cd._ctrl_global_phase(0.2, Wires([0]))
    assert len(q.queue) == 1


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7, 8])
def test_build_linear_depth_ladder(n):
    wires = list(range(n))
    with qml.queuing.AnnotatedQueue() as q:
        result = cd._build_linear_depth_ladder(wires)
    assert result == 0
    assert len(q.queue) > 0
    for op in q.queue:
        assert op.name in ("Toffoli", "PauliX")


def test_build_linear_depth_ladder_three_wires():
    with qml.queuing.AnnotatedQueue() as q:
        assert cd._build_linear_depth_ladder([0, 1, 2]) == 2
    assert len(q.queue) == 0


def test_build_linear_depth_ladder_four_wires():
    with qml.queuing.AnnotatedQueue() as q:
        assert cd._build_linear_depth_ladder([0, 1, 2, 3]) == 1
    assert [op.name for op in q.queue] == ["Toffoli", "PauliX"]


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8])
def test_build_log_n_depth_ccx_ladder_terminates(n):
    wires = list(range(n))
    result = cd._build_log_n_depth_ccx_ladder(wires)
    assert isinstance(result, list)
    assert all(isinstance(i, int) for i in result)


def test_build_log_n_depth_ccx_ladder_specific():
    assert cd._build_log_n_depth_ccx_ladder([0, 1]) == []
    assert cd._build_log_n_depth_ccx_ladder([0, 1, 2]) == [2]
    assert cd._build_log_n_depth_ccx_ladder([0, 1, 2, 3]) == [3]
    assert len(cd._build_log_n_depth_ccx_ladder(list(range(9)))) > 0


def test_n_parallel_ccx_x_queues_gates():
    with qml.queuing.AnnotatedQueue() as q:
        cd._n_parallel_ccx_x([0, 1], [2, 3], [4, 5])
    assert len(q.queue) == 4
    names = [op.name for op in q.queue]
    assert names.count("PauliX") == 2
    assert names.count("Toffoli") == 2


# ---------------------------------------------------------------------------
# expansion rules (also exercise the MCX worker implementations)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_controls", [3, 4, 5])
def test_mcx_one_worker_expansion(n_controls):
    wires = list(range(n_controls + 1))
    op = qml.MultiControlledX(wires=wires)
    [expanded], _ = qml.transforms.decompose(
        [op], gate_set={cd.decompose_mcx_one_worker_explicit, qml.Toffoli, qml.X}
    )
    assert _global_phase_equal(qml.matrix(expanded, wire_order=wires), op.matrix(wire_order=wires))


@pytest.mark.parametrize("n_controls", [3, 4, 5, 6])
def test_mcx_two_workers_expansion(n_controls):
    wires = list(range(n_controls + 2))
    op = qml.MultiControlledX(wires=wires[:-1], work_wires=wires[-2:])
    [expanded], _ = qml.transforms.decompose(
        [op], gate_set={cd.decompose_mcx_two_workers_explicit, qml.Toffoli, qml.X}
    )
    assert _global_phase_equal(
        qml.matrix(expanded, wire_order=wires), op.matrix(wire_order=wires)
    )


@pytest.mark.parametrize("n_controls", [4, 5, 6])
def test_mcx_many_workers_expansion(n_controls):
    wires = list(range(2 * n_controls))
    controls = wires[:n_controls]
    work = wires[n_controls : 2 * n_controls - 1]
    op = qml.MultiControlledX(
        wires=controls + [wires[-1]], work_wires=work
    )
    [expanded], _ = qml.transforms.decompose(
        [op], gate_set={cd.decompose_mcx_many_workers_explicit, qml.Toffoli, qml.X}
    )
    assert _global_phase_equal(
        qml.matrix(expanded, wire_order=wires), op.matrix(wire_order=wires)
    )


@pytest.mark.parametrize("n_controls", [3, 4])
def test_mcx_no_worker_expansion(n_controls):
    wires = list(range(n_controls + 1))
    op = qml.MultiControlledX(wires=wires)
    [expanded], _ = qml.transforms.decompose(
        [op], gate_set={cd.decompose_mcx_with_no_worker}
    )
    assert _global_phase_equal(qml.matrix(expanded, wire_order=wires), op.matrix(wire_order=wires))


@pytest.mark.parametrize("n_controls", [3, 4, 5])
def test_mcx_one_zeroed_worker_expansion(n_controls):
    wires = list(range(n_controls + 1))
    op = qml.MultiControlledX(wires=wires)
    [expanded], _ = qml.transforms.decompose(
        [op], gate_set={cd.decompose_mcx_one_zeroed_worker, qml.Toffoli, qml.X}
    )
    assert _global_phase_equal(qml.matrix(expanded, wire_order=wires), op.matrix(wire_order=wires))


@pytest.mark.parametrize("n_controls", [6, 7])
def test_mcx_two_zeroed_worker_expansion(n_controls):
    wires = list(range(n_controls + 1))
    op = qml.MultiControlledX(wires=wires)
    [expanded], _ = qml.transforms.decompose(
        [op], gate_set={cd.decompose_mcx_two_zeroed_worker, qml.Toffoli, qml.X}
    )
    assert _global_phase_equal(qml.matrix(expanded, wire_order=wires), op.matrix(wire_order=wires))
