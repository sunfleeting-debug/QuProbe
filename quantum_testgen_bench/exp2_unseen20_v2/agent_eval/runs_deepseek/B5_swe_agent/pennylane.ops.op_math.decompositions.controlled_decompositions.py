"""Deterministic pytest unit tests for
``pennylane.ops.op_math.decompositions.controlled_decompositions``.
"""

import numpy as np
import pytest

import pennylane as qp
from pennylane import math
from pennylane.ops.op_math.decompositions import controlled_decompositions as cd
from pennylane.wires import Wires


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _random_unitary(n, seed):
    """Deterministic random unitary via QR decomposition."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(a)
    d = np.diag(r)
    return q * (d / np.abs(d))


def _state_of(ops_list, n_wires):
    dev = qp.device("default.qubit", wires=range(n_wires))

    @qp.qnode(dev)
    def circuit():
        for op in ops_list:
            qp.apply(op)
        return qp.state()

    return circuit()


def _state_of_controlled(op, control_wires, n_wires):
    dev = qp.device("default.qubit", wires=range(n_wires))

    @qp.qnode(dev)
    def circuit():
        qp.ctrl(op, control_wires)
        return qp.state()

    return circuit()


# ---------------------------------------------------------------------------
# _not_zero
# ---------------------------------------------------------------------------
class TestNotZero:
    def test_zero_is_false(self):
        assert cd._not_zero(0.0) is False or cd._not_zero(0.0) == False  # noqa: E712

    def test_tiny_is_false(self):
        assert not cd._not_zero(1e-12)

    def test_nonzero_is_true(self):
        assert cd._not_zero(0.5)
        assert cd._not_zero(-1.0)

    def test_array_input(self):
        assert not cd._not_zero(np.array([0.0, 0.0]))
        assert cd._not_zero(np.array([0.0, 1.0]))


# ---------------------------------------------------------------------------
# _param_su2
# ---------------------------------------------------------------------------
class TestParamSU2:
    def test_identity(self):
        m = cd._param_su2(1.0, 0.0, 0.0, 0.0)
        assert np.allclose(m, np.eye(2))

    def test_structure(self):
        ar, ai, br, bi = 0.3, 0.4, 0.5, 0.6
        m = cd._param_su2(ar, ai, br, bi)
        assert np.allclose(m[0, 0], ar + 1j * ai)
        assert np.allclose(m[0, 1], -br + 1j * bi)
        assert np.allclose(m[1, 0], br + 1j * bi)
        assert np.allclose(m[1, 1], ar - 1j * ai)

    def test_unitary_when_normalized(self):
        # |a|^2 + |b|^2 = 1 -> SU(2)
        m = cd._param_su2(0.6, 0.0, 0.8, 0.0)
        assert np.allclose(m @ m.conj().T, np.eye(2))
        assert np.allclose(np.linalg.det(m), 1.0)


# ---------------------------------------------------------------------------
# _convert_to_real_diagonal
# ---------------------------------------------------------------------------
class TestConvertToRealDiagonal:
    def test_diagonal_becomes_real(self):
        q = np.diag([1j, np.exp(0.7j)]).astype(complex)
        out = cd._convert_to_real_diagonal(q)
        assert np.allclose(np.imag(np.diag(out)), 0.0, atol=1e-8)

    def test_preserves_magnitudes(self):
        q = np.diag([1j, np.exp(0.7j)]).astype(complex)
        out = cd._convert_to_real_diagonal(q)
        assert np.allclose(np.abs(np.diag(out)), np.abs(np.diag(q)))

    def test_offdiagonal_untouched(self):
        q = np.array([[1j, 0.5], [0.2, 1.0]], dtype=complex)
        out = cd._convert_to_real_diagonal(q)
        assert np.allclose(out[0, 1], q[0, 1])
        assert np.allclose(out[1, 0], q[1, 0])


# ---------------------------------------------------------------------------
# _bisect_compute_a / _bisect_compute_b
# ---------------------------------------------------------------------------
class TestBisectCompute:
    def test_a_is_unitary(self):
        u = qp.RX(0.5, 0).matrix()
        a = cd._bisect_compute_a(u)
        assert np.allclose(a @ a.conj().T, np.eye(2), atol=1e-8)

    def test_a_special_case_zr_minus_one(self):
        # zr == -1 triggers the hard-coded branch
        u = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
        a = cd._bisect_compute_a(u)
        expected = np.array([[1, -1], [1, 1]]) * 2**-0.5
        assert np.allclose(a, expected)

    def test_b_is_unitary(self):
        u = qp.RX(0.5, 0).matrix()
        b = cd._bisect_compute_b(u)
        assert np.allclose(b @ b.conj().T, np.eye(2), atol=1e-8)

    def test_b_relation(self):
        # H B^dag x B x H == U
        u = qp.RX(0.5, 0).matrix()
        b = cd._bisect_compute_b(u)
        x = qp.X.compute_matrix()
        h = qp.Hadamard.compute_matrix()
        prod = h @ b.conj().T @ x @ b @ x @ h
        assert np.allclose(prod, u, atol=1e-8)

    def test_b_s_zero_branch(self):
        # s == 0 branch (real off-diagonal zero)
        u = np.diag([np.exp(0.3j), np.exp(-0.3j)]).astype(complex)
        b = cd._bisect_compute_b(u)
        assert b.shape == (2, 2)


# ---------------------------------------------------------------------------
# _build_linear_depth_ladder
# ---------------------------------------------------------------------------
class TestBuildLinearDepthLadder:
    def test_three_wires_no_ops(self):
        with qp.queuing.AnnotatedQueue() as q:
            ret = cd._build_linear_depth_ladder([0, 1, 2])
        assert ret == 2
        assert len(q.queue) == 0

    def test_four_wires(self):
        with qp.queuing.AnnotatedQueue() as q:
            ret = cd._build_linear_depth_ladder([0, 1, 2, 3])
        assert ret == 1
        assert len(q.queue) == 2

    @pytest.mark.parametrize("n", [5, 6, 7, 8])
    def test_returns_zero_for_larger(self, n):
        with qp.queuing.AnnotatedQueue() as q:
            ret = cd._build_linear_depth_ladder(list(range(n)))
        assert ret == 0
        assert len(q.queue) > 0

    def test_ops_are_toffoli_and_x(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd._build_linear_depth_ladder(list(range(6)))
        for op in q.queue:
            assert isinstance(op, (qp.Toffoli, qp.PauliX))


# ---------------------------------------------------------------------------
# _build_log_n_depth_ccx_ladder
# ---------------------------------------------------------------------------
class TestBuildLogNDepthLadder:
    @pytest.mark.parametrize(
        "n,expected",
        [
            (3, [2]),
            (4, [1]),
            (5, [0]),
            (6, [0, 5]),
            (7, [0, 4]),
            (8, [0, 3]),
            (9, [0, 2]),
            (10, [0, 1]),
        ],
    )
    def test_known_outputs(self, n, expected):
        assert cd._build_log_n_depth_ccx_ladder(list(range(n))) == expected

    def test_returns_list(self):
        assert isinstance(cd._build_log_n_depth_ccx_ladder(list(range(6))), list)


# ---------------------------------------------------------------------------
# _n_parallel_ccx_x
# ---------------------------------------------------------------------------
class TestNParallelCCXX:
    def test_basic(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd._n_parallel_ccx_x([0, 1], [2, 3], [4, 5])
        assert len(q.queue) == 4
        assert isinstance(q.queue[0], qp.PauliX)
        assert isinstance(q.queue[1], qp.Toffoli)
        assert q.queue[1].wires == Wires([0, 2, 4])

    def test_single(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd._n_parallel_ccx_x([0], [1], [2])
        assert len(q.queue) == 2


# ---------------------------------------------------------------------------
# ctrl_decomp_bisect
# ---------------------------------------------------------------------------
class TestCtrlDecompBisect:
    def test_raises_for_multiqubit_target(self):
        with pytest.raises(ValueError, match="single-qubit"):
            cd.ctrl_decomp_bisect(qp.CNOT([0, 1]), Wires([2]))

    def test_returns_list(self):
        res = cd.ctrl_decomp_bisect(qp.T(0), Wires([1, 2, 3]))
        assert isinstance(res, list)
        assert len(res) > 0

    @pytest.mark.parametrize(
        "op",
        [
            qp.T(0),
            qp.Hadamard(0),
            qp.QubitUnitary(np.array([[0, 1j], [1j, 0]]), 0),
            qp.RX(0.3, 0),
        ],
    )
    def test_correctness(self, op):
        ctrl = [1, 2, 3]
        res = cd.ctrl_decomp_bisect(op, Wires(ctrl))
        expected = _state_of_controlled(op, ctrl, 4)
        got = _state_of(res, 4)
        assert np.allclose(expected, got, atol=1e-7)

    def test_queues_when_recording(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd.ctrl_decomp_bisect(qp.T(0), Wires([1, 2, 3]))
        assert len(q.queue) > 0


# ---------------------------------------------------------------------------
# ctrl_decomp_zyz
# ---------------------------------------------------------------------------
class TestCtrlDecompZyz:
    def test_raises_for_multiqubit_target(self):
        with pytest.raises(ValueError, match="single-qubit"):
            cd.ctrl_decomp_zyz(qp.CNOT([0, 1]), Wires([2]))

    def test_single_control_correctness(self):
        op = qp.RX(0.123, wires=1)
        res = cd.ctrl_decomp_zyz(op, Wires([0]))
        expected = _state_of_controlled(op, [0], 2)
        got = _state_of(res, 2)
        assert np.allclose(expected, got, atol=1e-7)

    def test_multi_control_correctness(self):
        op = qp.RX(0.123, wires=2)
        res = cd.ctrl_decomp_zyz(op, Wires([0, 1]))
        expected = _state_of_controlled(op, [0, 1], 3)
        got = _state_of(res, 3)
        assert np.allclose(expected, got, atol=1e-7)

    def test_returns_list(self):
        res = cd.ctrl_decomp_zyz(qp.RX(0.5, 1), Wires([0]))
        assert isinstance(res, list)

    def test_queues_when_recording(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd.ctrl_decomp_zyz(qp.RX(0.5, 1), Wires([0]))
        assert len(q.queue) > 0

    def test_global_phase_handled(self):
        # A target with a non-trivial global phase should still be correct.
        op = qp.GlobalPhase(0.3, wires=1) @ qp.RX(0.2, wires=1)
        res = cd.ctrl_decomp_zyz(op, Wires([0]))
        expected = _state_of_controlled(op, [0], 2)
        got = _state_of(res, 2)
        assert np.allclose(expected, got, atol=1e-7)


# ---------------------------------------------------------------------------
# Condition functions
# ---------------------------------------------------------------------------
class TestConditions:
    def test_bisect_condition(self):
        assert cd._ctrl_decomp_bisect_condition(1, 2)
        assert not cd._ctrl_decomp_bisect_condition(1, 1)
        assert not cd._ctrl_decomp_bisect_condition(2, 2)

    def test_single_ctrl_zyz_condition(self):
        assert cd._single_ctrl_decomp_zyz_condition(1, 1)
        assert not cd._single_ctrl_decomp_zyz_condition(1, 2)
        assert not cd._single_ctrl_decomp_zyz_condition(2, 1)

    def test_multi_ctrl_zyz_condition(self):
        assert cd._multi_ctrl_decomp_zyz_condition(1, 2)
        assert not cd._multi_ctrl_decomp_zyz_condition(1, 1)

    def test_mcx_many_workers_condition(self):
        assert cd._mcx_many_workers_condition(3, 1)
        assert cd._mcx_many_workers_condition(4, 2)
        assert not cd._mcx_many_workers_condition(2, 5)
        assert not cd._mcx_many_workers_condition(4, 1)

    def test_mcx_two_workers_condition(self):
        assert cd._mcx_two_workers_condition(3, 2)
        assert cd._mcx_two_workers_condition(5, 1)
        assert not cd._mcx_two_workers_condition(6, 1)
        assert not cd._mcx_two_workers_condition(2, 2)

    def test_mcx_one_worker_condition(self):
        assert cd._mcx_one_worker_condition(3, 1)
        assert not cd._mcx_one_worker_condition(3, 2)
        assert not cd._mcx_one_worker_condition(2, 1)


# ---------------------------------------------------------------------------
# Resource functions
# ---------------------------------------------------------------------------
class TestResources:
    def test_bisect_resources_equal_split(self):
        res = cd._ctrl_decomp_bisect_resources(1, 4)
        assert res[qp.Hadamard] == 2
        assert res[cd.resource_rep(qp.QubitUnitary, num_wires=1)] == 4

    def test_bisect_resources_unequal_split(self):
        res = cd._ctrl_decomp_bisect_resources(1, 5)
        assert res[qp.Hadamard] == 2
        assert res[cd.resource_rep(qp.QubitUnitary, num_wires=1)] == 4

    def test_single_ctrl_zyz_resources(self):
        res = cd._single_ctrl_decomp_zyz_resources()
        assert res[qp.RZ] == 3
        assert res[qp.RY] == 2
        assert res[qp.CNOT] == 2

    def test_multi_ctrl_zyz_resources(self):
        res = cd._multi_ctrl_decomp_zyz_resources(3, 2, "borrowed")
        assert res[qp.CRZ] == 3
        assert res[qp.CRY] == 2

    def test_mcx_many_workers_resource_borrowed(self):
        res = cd._mcx_many_workers_resource(4, "borrowed", 2)
        assert res[qp.Toffoli] == 4 * (4 - 2)

    def test_mcx_many_workers_resource_zeroed_exact(self):
        res = cd._mcx_many_workers_resource(4, "zeroed", 2)
        assert res[qp.TemporaryAND] == 2
        assert res[cd.adjoint_resource_rep(qp.TemporaryAND)] == 2
        assert res[cd.resource_rep(qp.Toffoli)] == 1

    def test_mcx_many_workers_resource_zeroed_extra(self):
        res = cd._mcx_many_workers_resource(4, "zeroed", 3)
        assert res[qp.TemporaryAND] == 2

    def test_mcx_two_workers_resource_zeroed_small(self):
        res = cd._mcx_two_workers_resource(4, "zeroed")
        assert res[qp.Toffoli] == 2 * 4 - 3 - 2
        assert res[qp.X] == 2 * 4 - 3 - 3

    def test_mcx_two_workers_resource_zeroed_large(self):
        res = cd._mcx_two_workers_resource(6, "zeroed")
        assert res[qp.Toffoli] == 2 * 6 - 3 - 4
        assert res[qp.X] == 2 * 6 - 3 - 5

    def test_mcx_two_workers_resource_borrowed(self):
        res = cd._mcx_two_workers_resource(4, "borrowed")
        assert res[qp.Toffoli] == 4 * 4 - 8
        assert res[qp.X] == 4 * 4 - 8 - 4

    def test_mcx_one_worker_resource_zeroed(self):
        res = cd._mcx_one_worker_resource(4, "zeroed")
        assert res[qp.Toffoli] == 2 * 4 - 5
        assert res[qp.TemporaryAND] == 1
        assert res[qp.X] == 2 * 4 - 5 - 1

    def test_mcx_one_worker_resource_borrowed(self):
        res = cd._mcx_one_worker_resource(4, "borrowed")
        assert res[qp.Toffoli] == 4 * 4 - 8
        assert res[qp.X] == 4 * 4 - 8 - 4

    def test_decompose_mcx_no_worker_resource_equal(self):
        res = cd._decompose_mcx_no_worker_resource(4)
        assert res[qp.Hadamard] == 2
        assert res[cd.resource_rep(qp.QubitUnitary, num_wires=1)] == 2

    def test_decompose_mcx_no_worker_resource_unequal(self):
        res = cd._decompose_mcx_no_worker_resource(5)
        assert res[qp.Hadamard] == 2

    def test_controlled_two_qubit_unitary_resource(self):
        res = cd._controlled_two_qubit_unitary_resource(2, 2, 0, 1, "borrowed")
        assert res[qp.PauliX] == 0
        res2 = cd._controlled_two_qubit_unitary_resource(2, 2, 1, 1, "borrowed")
        assert res2[qp.PauliX] == 2


# ---------------------------------------------------------------------------
# Decomposition rules
# ---------------------------------------------------------------------------
class TestDecompositionRules:
    def test_ctrl_decomp_bisect_rule(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd.ctrl_decomp_bisect_rule(qp.RX(0.5, 0).matrix(), [0, 1, 2])
        assert len(q.queue) > 0

    def test_single_ctrl_decomp_zyz_rule(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd.single_ctrl_decomp_zyz_rule(qp.RX(0.5, 0).matrix(), [0, 1])
        assert len(q.queue) > 0

    def test_multi_control_decomp_zyz_rule(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd.multi_control_decomp_zyz_rule(
                qp.RX(0.5, 0).matrix(), [0, 1, 2], work_wires=[3], work_wire_type="borrowed"
            )
        assert len(q.queue) > 0

    def test_controlled_two_qubit_unitary_rule(self):
        u = _random_unitary(4, seed=42)
        with qp.queuing.AnnotatedQueue() as q:
            cd.controlled_two_qubit_unitary_rule(
                u,
                wires=[0, 1, 2, 3],
                control_values=[True, True],
                work_wires=[4],
                work_wire_type="borrowed",
            )
        assert len(q.queue) > 0

    def test_controlled_two_qubit_unitary_rule_zero_controls(self):
        u = _random_unitary(4, seed=42)
        with qp.queuing.AnnotatedQueue() as q:
            cd.controlled_two_qubit_unitary_rule(
                u,
                wires=[0, 1, 2, 3],
                control_values=[False, True],
                work_wires=[4],
                work_wire_type="borrowed",
            )
        # zero control values add PauliX gates
        assert any(isinstance(op, qp.PauliX) for op in q.queue)


# ---------------------------------------------------------------------------
# MCX worker decompositions
# ---------------------------------------------------------------------------
class TestMCXWorkers:
    def test_mcx_many_workers_borrowed(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd._mcx_many_workers(
                wires=list(range(5)), work_wires=list(range(5, 8)), work_wire_type="borrowed"
            )
        assert len(q.queue) > 0

    def test_mcx_many_workers_zeroed(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd._mcx_many_workers(
                wires=list(range(5)), work_wires=list(range(5, 8)), work_wire_type="zeroed"
            )
        assert len(q.queue) > 0

    def test_mcx_two_workers_zeroed(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd._mcx_two_workers(
                wires=list(range(5)), work_wires=[5, 6], work_wire_type="zeroed"
            )
        assert len(q.queue) > 0

    def test_mcx_two_workers_borrowed(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd._mcx_two_workers(
                wires=list(range(5)), work_wires=[5, 6], work_wire_type="borrowed"
            )
        assert len(q.queue) > 0

    def test_mcx_one_worker_zeroed(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd._mcx_one_worker(wires=list(range(5)), work_wires=[5], work_wire_type="zeroed")
        assert len(q.queue) > 0

    def test_mcx_one_worker_borrowed(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd._mcx_one_worker(wires=list(range(5)), work_wires=[5], work_wire_type="borrowed")
        assert len(q.queue) > 0

    def test_mcx_one_worker_skip_toggle(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd._mcx_one_worker(
                wires=list(range(5)),
                work_wires=[5],
                work_wire_type="borrowed",
                _skip_toggle_detection=True,
            )
        assert len(q.queue) > 0


# ---------------------------------------------------------------------------
# flip_zero_control wrapped decompositions - correctness
# ---------------------------------------------------------------------------
def _check_mcx_decomp(fn, n_ctrl, **kwargs):
    wires = list(range(n_ctrl + 1))
    with qp.queuing.AnnotatedQueue() as q:
        fn(
            wires=wires,
            control_wires=wires[:-1],
            control_values=[True] * n_ctrl,
            **kwargs,
        )
    dev = qp.device("default.qubit", wires=range(n_ctrl + 5))

    @qp.qnode(dev)
    def c1():
        qp.MultiControlledX(wires=wires, control_values=[True] * n_ctrl)
        return qp.state()

    @qp.qnode(dev)
    def c2():
        for op in q.queue:
            qp.apply(op)
        return qp.state()

    return np.allclose(c1(), c2(), atol=1e-7)


class TestFlipZeroControlDecomps:
    def test_no_worker(self):
        assert _check_mcx_decomp(cd.decompose_mcx_with_no_worker, 3)

    def test_one_zeroed_worker(self):
        assert _check_mcx_decomp(cd.decompose_mcx_one_zeroed_worker, 3)

    def test_one_borrowed_worker(self):
        assert _check_mcx_decomp(cd.decompose_mcx_one_borrowed_worker, 3)

    def test_two_zeroed_workers(self):
        assert _check_mcx_decomp(cd.decompose_mcx_two_zeroed_workers, 4)

    def test_two_borrowed_workers(self):
        assert _check_mcx_decomp(cd.decompose_mcx_two_borrowed_workers, 4)

    def test_many_zeroed_workers(self):
        assert _check_mcx_decomp(cd.decompose_mcx_many_zeroed_workers, 4)

    def test_many_borrowed_workers(self):
        assert _check_mcx_decomp(cd.decompose_mcx_many_borrowed_workers, 4)

    def test_explicit_one_worker(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd.decompose_mcx_one_worker_explicit(
                wires=list(range(5)),
                control_wires=[0, 1, 2, 3],
                control_values=[True] * 4,
                work_wires=[5],
                work_wire_type="zeroed",
            )
        assert len(q.queue) > 0

    def test_explicit_two_workers(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd.decompose_mcx_two_workers_explicit(
                wires=list(range(5)),
                control_wires=[0, 1, 2, 3],
                control_values=[True] * 4,
                work_wires=[5, 6],
                work_wire_type="zeroed",
            )
        assert len(q.queue) > 0

    def test_explicit_many_workers(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd.decompose_mcx_many_workers_explicit(
                wires=list(range(5)),
                control_wires=[0, 1, 2, 3],
                control_values=[True] * 4,
                work_wires=[5, 6],
                work_wire_type="zeroed",
            )
        assert len(q.queue) > 0


# ---------------------------------------------------------------------------
# _ctrl_global_phase
# ---------------------------------------------------------------------------
class TestCtrlGlobalPhase:
    def test_basic(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd._ctrl_global_phase(0.5, [0, 1])
        assert len(q.queue) == 1
        assert isinstance(q.queue[0], qp.ops.op_math.Controlled)

    def test_with_work_wires(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd._ctrl_global_phase(0.5, [0, 1], work_wires=[2], work_wire_type="zeroed")
        assert len(q.queue) == 1


# ---------------------------------------------------------------------------
# _single_control_zyz / _multi_control_zyz
# ---------------------------------------------------------------------------
class TestZyzHelpers:
    def test_single_control_zyz(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd._single_control_zyz(0.1, 0.2, 0.3, wires=[0, 1])
        assert len(q.queue) > 0

    def test_single_control_zyz_zero_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd._single_control_zyz(0.0, 0.0, 0.0, wires=[0, 1])
        # only the two CNOTs remain
        assert len(q.queue) == 2

    def test_multi_control_zyz(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd._multi_control_zyz(
                0.1, 0.2, 0.3, wires=[0, 1, 2], work_wires=[3], work_wire_type="borrowed"
            )
        assert len(q.queue) > 0

    def test_multi_control_zyz_zero_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            cd._multi_control_zyz(
                0.0, 0.0, 0.0, wires=[0, 1, 2], work_wires=[3], work_wire_type="borrowed"
            )
        assert len(q.queue) == 2
