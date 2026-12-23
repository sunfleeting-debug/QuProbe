# === Segment 0 ===
import numpy as np

import pennylane as qp

from pennylane.ops.op_math.decompositions.controlled_decompositions import (
    ctrl_decomp_bisect,
    ctrl_decomp_zyz,
    _ctrl_decomp_bisect_condition,
    _ctrl_decomp_bisect_resources,
    _single_ctrl_decomp_zyz_condition,
    _single_ctrl_decomp_zyz_resources,
    _multi_ctrl_decomp_zyz_condition,
    _multi_ctrl_decomp_zyz_resources,
    _mcx_many_workers_condition,
    _mcx_many_workers_resource,
    _mcx_two_workers_condition,
    _mcx_two_workers_resource,
    _mcx_one_worker_condition,
    _mcx_one_worker_resource,
    _decompose_mcx_no_worker_resource,
    _not_zero,
    _ctrl_decomp_bisect_general,
    _ctrl_decomp_bisect_od,
    _ctrl_decomp_bisect_md,
    _convert_to_real_diagonal,
    _param_su2,
    _bisect_compute_a,
    _bisect_compute_b,
    _single_control_zyz,
    _multi_control_zyz,
    _ctrl_global_phase,
    _build_linear_depth_ladder,
    _build_log_n_depth_ccx_ladder,
    _n_parallel_ccx_x,
)

from pennylane.wires import Wires

from pennylane import math as qmlmath

import pytest

def _random_su2(seed=42):
    """Return a random SU(2) matrix (det=1, unitary)."""
    rng = np.random.default_rng(seed)
    # Haar-random SU(2) via QR of complex Ginibre
    z = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    q, r = np.linalg.qr(z)
    d = np.diag(r) / np.abs(np.diag(r))
    u = q * d
    if np.linalg.det(u) < 0:
        u *= -1
    return u

class TestConditionFunctions:
    """Tests for the *_condition helper functions."""

    def test_ctrl_decomp_bisect_condition_true(self):
        assert _ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=2) is True

    """Tests for the *_condition helper functions."""

    def test_ctrl_decomp_bisect_condition_false_multi_target(self):
        assert _ctrl_decomp_bisect_condition(num_target_wires=2, num_control_wires=2) is False

    """Tests for the *_condition helper functions."""

    def test_ctrl_decomp_bisect_condition_false_single_control(self):
        # Condition only checks target==1 and control>1
        assert _ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=1) is False

    """Tests for the *_condition helper functions."""

    def test_single_ctrl_decomp_zyz_condition_true(self):
        assert _single_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=1) is True

    """Tests for the *_condition helper functions."""

    def test_single_ctrl_decomp_zyz_condition_false(self):
        assert _single_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=2) is False

    """Tests for the *_condition helper functions."""

    def test_multi_ctrl_decomp_zyz_condition_true(self):
        assert _multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=3) is True

    """Tests for the *_condition helper functions."""

    def test_multi_ctrl_decomp_zyz_condition_false(self):
        assert _multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=1) is False

    """Tests for the *_condition helper functions."""

    def test_mcx_many_workers_condition_true(self):
        assert _mcx_many_workers_condition(num_control_wires=5, num_work_wires=3) is True

    """Tests for the *_condition helper functions."""

    def test_mcx_many_workers_condition_false_too_few_workers(self):
        assert _mcx_many_workers_condition(num_control_wires=5, num_work_wires=2) is False

    """Tests for the *_condition helper functions."""

    def test_mcx_two_workers_condition_true(self):
        assert _mcx_two_workers_condition(num_control_wires=4, num_work_wires=2) is True

    """Tests for the *_condition helper functions."""

    def test_mcx_two_workers_condition_true_one_worker_small(self):
        # 1 work wire, < 6 controls
        assert _mcx_two_workers_condition(num_control_wires=4, num_work_wires=1) is True

    """Tests for the *_condition helper functions."""

    def test_mcx_two_workers_condition_false_one_worker_large(self):
        # 1 work wire, >= 6 controls
        assert _mcx_two_workers_condition(num_control_wires=6, num_work_wires=1) is False

    """Tests for the *_condition helper functions."""

    def test_mcx_one_worker_condition_true(self):
        assert _mcx_one_worker_condition(num_control_wires=4, num_work_wires=1) is True

    """Tests for the *_condition helper functions."""

    def test_mcx_one_worker_condition_false(self):
        assert _mcx_one_worker_condition(num_control_wires=4, num_work_wires=2) is False

class TestResourceFunctions:
    def test_ctrl_decomp_bisect_resources_even_controls(self):
        # 4 control wires -> len_k1=2, len_k2=2 (equal)
        res = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=4)
        # Should have Hadamard: 2
        had_key = [k for k in res if k is qp.Hadamard or (hasattr(k, 'op_type') and k.op_type is qp.Hadamard)]
        # Just check total counts are positive
        assert all(v > 0 for v in res.values())
        assert len(res) >= 4  # at least QubitUnitary, adjoint, controlled X, Hadamard, GlobalPhase

    def test_ctrl_decomp_bisect_resources_odd_controls(self):
        # 3 control wires -> len_k1=2, len_k2=1 (unequal)
        res = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)
        assert all(v > 0 for v in res.values())
        # Unequal case has two controlled X entries
        assert len(res) >= 5

    def test_single_ctrl_decomp_zyz_resources(self):
        res = _single_ctrl_decomp_zyz_resources()
        assert res[qp.RZ] == 3
        assert res[qp.RY] == 2
        assert res[qp.CNOT] == 2

    def test_multi_ctrl_decomp_zyz_resources(self):
        res = _multi_ctrl_decomp_zyz_resources(
            num_control_wires=3, num_work_wires=1, work_wire_type="borrowed"
        )
        assert res[qp.CRZ] == 3
        assert res[qp.CRY] == 2

    def test_mcx_many_workers_resource_borrowed(self):
        res = _mcx_many_workers_resource(
            num_control_wires=5, work_wire_type="borrowed", num_work_wires=3
        )
        # borrowed: only Toffoli
        assert res[qp.Toffoli] == 4 * 3  # 4 * (5-2) = 12

    def test_mcx_two_workers_resource_borrowed_small(self):
        res = _mcx_two_workers_resource(num_control_wires=4, work_wire_type="borrowed")
        n_ccx = 4 * 4 - 8  # 8
        assert res[qp.Toffoli] == n_ccx
        assert res[qp.X] == n_ccx - 4  # 4

    def test_mcx_one_worker_resource_zeroed(self):
        res = _mcx_one_worker_resource(num_control_wires=4, work_wire_type="zeroed")
        n_ccx = 2 * 4 - 5  # 3
        assert res[qp.TemporaryAND] == 1
        assert res[qp.X] == n_ccx - 1  # 2

    def test_mcx_one_worker_resource_borrowed(self):
        res = _mcx_one_worker_resource(num_control_wires=4, work_wire_type="borrowed")
        n_ccx = 4 * 4 - 8  # 8
        assert res[qp.Toffoli] == n_ccx
        assert res[qp.X] == n_ccx - 4  # 4

    def test_decompose_mcx_no_worker_resource_even(self):
        # 4 controls -> len_k1=2, len_k2=2 (equal)
        res = _decompose_mcx_no_worker_resource(num_control_wires=4)
        assert res[qp.Hadamard] == 2
        assert all(v > 0 for v in res.values())

    def test_decompose_mcx_no_worker_resource_odd(self):
        # 3 controls -> len_k1=2, len_k2=1 (unequal)
        res = _decompose_mcx_no_worker_resource(num_control_wires=3)
        assert res[qp.Hadamard] == 2
        assert all(v > 0 for v in res.values())

class TestNotZero:
    def test_not_zero_with_nonzero(self):
        result = _not_zero(1.5)
        assert bool(result) is True

    def test_not_zero_with_zero(self):
        result = _not_zero(0.0)
        assert bool(result) is False

    def test_not_zero_with_tiny_value(self):
        # allclose default tolerance ~1e-8
        result = _not_zero(1e-15)
        assert bool(result) is False

    def test_not_zero_with_complex(self):
        result = _not_zero(complex(0, 1e-15))
        assert bool(result) is False

class TestParamSU2:
    def test_param_su2_identity(self):
        # a=1, b=0 -> identity
        m = _param_su2(1.0, 0.0, 0.0, 0.0)
        expected = np.eye(2, dtype=complex)
        np.testing.assert_allclose(m, expected, atol=1e-12)

    def test_param_su2_unitarity(self):
        m = _param_su2(0.6, 0.8, 0.0, 0.0)
        # Check unitarity
        prod = m @ m.conj().T
        np.testing.assert_allclose(prod, np.eye(2), atol=1e-12)

    def test_param_su2_det_one(self):
        m = _param_su2(0.5, 0.5, 0.5, 0.5)
        det = np.linalg.det(m)
        np.testing.assert_allclose(det, 1.0 + 0j, atol=1e-12)

    def test_param_su2_x_gate(self):
        # X gate = [[0,1],[1,0]] but det=-1, so not SU(2).
        # _param_su2 with ar=0, ai=0, br=1, bi=0 gives [[0,-1],[1,0]]
        m = _param_su2(0.0, 0.0, 1.0, 0.0)
        expected = np.array([[0, -1], [1, 0]], dtype=complex)
        np.testing.assert_allclose(m, expected, atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(m), 1.0 + 0j, atol=1e-12)

class TestConvertToRealDiagonal:
    def test_real_diagonal(self):
        q = np.eye(2, dtype=complex)
        result = _convert_to_real_diagonal(q)
        diag = np.diag(result)
        assert np.all(np.isreal(diag))

    def test_unitarity_preserved(self):
        rng = np.random.default_rng(42)
        z = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
        q, r = np.linalg.qr(z)
        d = np.diag(r) / np.abs(np.diag(r))
        q = q * d
        result = _convert_to_real_diagonal(q)
        prod = result @ result.conj().T
        np.testing.assert_allclose(prod, np.eye(2), atol=1e-10)

class TestBisectCompute:
    def test_compute_b_unitarity(self):
        U = _random_su2(seed=3)
        d, q = np.linalg.eig(U)
        q = _convert_to_real_diagonal(q)
        b = _bisect_compute_b(q)
        prod = b @ b.conj().T
        np.testing.assert_allclose(prod, np.eye(2), atol=1e-10)

    def test_compute_b_det_one(self):
        U = _random_su2(seed=4)
        d, q = np.linalg.eig(U)
        q = _convert_to_real_diagonal(q)
        b = _bisect_compute_b(q)
        np.testing.assert_allclose(np.linalg.det(b), 1.0 + 0j, atol=1e-10)

    def test_compute_a_special_case_zr_minus_one(self):
        # When zr == -1, should return [[1,-1],[1,1]]/sqrt(2)
        q = np.array([[0, 1], [-1, 0]], dtype=complex)  # z[1,1] = 0, not -1
        # Construct q where q[1,1] = -1
        q = np.array([[1, 0], [0, -1]], dtype=complex)
        a = _bisect_compute_a(q)
        expected = np.array([[1, -1], [1, 1]], dtype=complex) * 2**-0.5
        np.testing.assert_allclose(a, expected, atol=1e-10)

class TestCtrlDecompBisect:
    def test_returns_list_of_operations(self):
        target = qp.PauliX(wires=0)
        control_wires = Wires([1, 2])
        result = ctrl_decomp_bisect(target, control_wires)
        assert isinstance(result, list)
        assert len(result) > 0
        for op in result:
            assert isinstance(op, qp.operation.Operator)

    def test_multi_qubit_target_raises(self):
        target = qp.CNOT(wires=[0, 1])
        control_wires = Wires([2])
        with pytest.raises(ValueError, match="single-qubit operation"):
            ctrl_decomp_bisect(target, control_wires)

class TestCtrlDecompZyz:
    def test_single_control_returns_ops(self):
        target = qp.RZ(0.5, wires=0)
        control_wires = Wires([1])
        result = ctrl_decomp_zyz(target, control_wires)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_multi_control_returns_ops(self):
        target = qp.RY(0.3, wires=0)
        control_wires = Wires([1, 2])
        result = ctrl_decomp_zyz(target, control_wires)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_multi_qubit_target_raises(self):
        target = qp.CNOT(wires=[0, 1])
        control_wires = Wires([2])
        with pytest.raises(ValueError, match="single-qubit operation"):
            ctrl_decomp_zyz(target, control_wires)

    def test_decomposition_correctness_single_control(self):
        """Verify controlled-RZ decomposition reproduces the correct matrix."""
        theta = 0.7
        target = qp.RZ(theta, wires=2)
        control_wires = Wires([0, 1])
        ops_list = ctrl_decomp_zyz(target, control_wires)

        n_wires = 3
        full_matrix = np.eye(8, dtype=complex)
        for op in ops_list:
            m = op.matrix(wire_order=list(range(n_wires)))
            full_matrix = m @ full_matrix

        # Build expected: controlled-RZ
        # RZ(theta) = diag(e^{-i*theta/2}, e^{i*theta/2})
        # Controlled-RZ: identity on |0*>, then diag on |11*>
        rz = qp.RZ.compute_matrix(theta)
        expected = np.eye(8, dtype=complex)
        # Block for |11> (last 2x2 block)
        expected[6:8, 6:8] = rz
        np.testing.assert_allclose(full_matrix, expected, atol=1e-10)

    def test_decomposition_correctness_multi_control(self):
        """Verify controlled-RY with 2 controls."""
        theta = 0.5
        target = qp.RY(theta, wires=2)
        control_wires = Wires([0, 1])
        ops_list = ctrl_decomp_zyz(target, control_wires)

        n_wires = 3
        full_matrix = np.eye(8, dtype=complex)
        for op in ops_list:
            m = op.matrix(wire_order=list(range(n_wires)))
            full_matrix = m @ full_matrix

        # Build expected: controlled-RY with controls on 0,1
        ry = qp.RY.compute_matrix(theta)
        expected = np.eye(8, dtype=complex)
        expected[6:8, 6:8] = ry
        np.testing.assert_allclose(full_matrix, expected, atol=1e-10)

class TestBisectDecompositions:
    def test_bisect_general_unitarity(self):
        """_ctrl_decomp_bisect_general should produce a valid unitary."""
        U = _random_su2(seed=11)
        wires = Wires([0, 1, 2])  # 2 controls + 1 target

        with qp.queuing.AnnotatedQueue() as q:
            _ctrl_decomp_bisect_general(U, wires)

        n_wires = 3
        full_matrix = np.eye(8, dtype=complex)
        for op in q.queue:
            m = op.matrix(wire_order=[0, 1, 2])
            full_matrix = m @ full_matrix

        prod = full_matrix @ full_matrix.conj().T
        np.testing.assert_allclose(prod, np.eye(8), atol=1e-10)

class TestCtrlGlobalPhase:
    def test_produces_ctrl_global_phase(self):
        phase = 0.5
        control_wires = Wires([0, 1])

        with qp.queuing.AnnotatedQueue() as q:
            _ctrl_global_phase(phase, control_wires)

        assert len(q.queue) > 0

class TestBuildLinearDepthLadder:
    def test_three_wires_returns_two(self):
        wires = Wires([0, 1, 2])
        with qp.queuing.AnnotatedQueue() as q:
            result = _build_linear_depth_ladder(wires)
        assert result == 2

    def test_four_wires_returns_one(self):
        wires = Wires([0, 1, 2, 3])
        with qp.queuing.AnnotatedQueue() as q:
            result = _build_linear_depth_ladder(wires)
        assert result == 1
        # Should have Toffoli and X gates
        assert len(q.queue) >= 2

    def test_five_wires_returns_zero(self):
        wires = Wires([0, 1, 2, 3, 4])
        with qp.queuing.AnnotatedQueue() as q:
            result = _build_linear_depth_ladder(wires)
        assert result == 0
        assert len(q.queue) > 0

class TestBuildLogNDepthCcxLadder:
    def test_four_control_wires(self):
        control_wires = Wires([0, 1, 2, 3])
        with qp.queuing.AnnotatedQueue() as q:
            result = _build_log_n_depth_ccx_ladder(control_wires)
        assert isinstance(result, list)
        assert len(result) >= 1
        # All returned indices should be valid wire indices
        for idx in result:
            assert 0 <= idx < len(control_wires)

    def test_five_control_wires(self):
        control_wires = Wires([0, 1, 2, 3, 4])
        with qp.queuing.AnnotatedQueue() as q:
            result = _build_log_n_depth_ccx_ladder(control_wires)
        assert isinstance(result, list)
        assert len(result) >= 1

    def test_six_control_wires(self):
        control_wires = Wires([0, 1, 2, 3, 4, 5])
        with qp.queuing.AnnotatedQueue() as q:
            result = _build_log_n_depth_ccx_ladder(control_wires)
        assert isinstance(result, list)
        assert len(result) >= 1

class TestNParallelCcxX:
    def test_produces_correct_gate_count(self):
        cx = Wires([0, 1])
        cy = Wires([2, 3])
        ct = Wires([4, 5])
        with qp.queuing.AnnotatedQueue() as q:
            _n_parallel_ccx_x(cx, cy, ct)
        # For 2 pairs: 2 X gates + 2 Toffoli gates = 4 ops
        assert len(q.queue) == 4

    def test_single_pair(self):
        cx = Wires([0])
        cy = Wires([1])
        ct = Wires([2])
        with qp.queuing.AnnotatedQueue() as q:
            _n_parallel_ccx_x(cx, cy, ct)
        assert len(q.queue) == 2  # 1 X + 1 Toffoli

class TestMCXDecompositionCorrectness:
    def test_mcx_one_worker_zeroed_correctness(self):
        """Verify MCX with 3 controls and 1 zeroed work wire."""
        n_wires = 5  # 3 controls + 1 work + 1 target
        control_wires = Wires([0, 1, 2])
        work_wires = Wires([3])
        target_wire = 4
        all_wires = Wires([0, 1, 2, 3, 4])

        from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_one_worker

        with qp.queuing.AnnotatedQueue() as q:
            _mcx_one_worker(
                list(all_wires),
                work_wires=list(work_wires),
                work_wire_type="zeroed",
                _skip_toggle_detection=True,
            )

        # Build the full unitary
        full_matrix = np.eye(2**n_wires, dtype=complex)
        for op in q.queue:
            m = op.matrix(wire_order=list(range(n_wires)))
            full_matrix = m @ full_matrix

        # Check unitarity
        prod = full_matrix @ full_matrix.conj().T
        np.testing.assert_allclose(prod, np.eye(2**n_wires), atol=1e-10)

        # Check that |111, w, 0> -> |111, w, 1> and |111, w, 1> -> |111, w, 0>
        # for w=0 (the work wire should be 0)
        # Index for |111, 0, 0> = 0b11100 = 28
        # Index for |111, 0, 1> = 0b11101 = 29
        idx_00 = 28
        idx_01 = 29
        # The MCX should flip the target when all controls are 1 and work=0
        # Check column 28: should have 1 at row 29
        assert abs(full_matrix[29, 28] - 1.0) < 1e-10
        assert abs(full_matrix[28, 28]) < 1e-10

    def test_mcx_no_worker_correctness(self):
        """Verify MCX with 3 controls and no work wires."""
        n_wires = 4  # 3 controls + 1 target
        control_wires = Wires([0, 1, 2])
        target_wire = 3
        all_wires = Wires([0, 1, 2, 3])

        from pennylane.ops.op_math.decompositions.controlled_decompositions import _decompose_mcx_with_no_worker

        with qp.queuing.AnnotatedQueue() as q:
            _decompose_mcx_with_no_worker(list(all_wires))

        full_matrix = np.eye(2**n_wires, dtype=complex)
        for op in q.queue:
            m = op.matrix(wire_order=list(range(n_wires)))
            full_matrix = m @ full_matrix

        # Check unitarity
        prod = full_matrix @ full_matrix.conj().T
        np.testing.assert_allclose(prod, np.eye(2**n_wires), atol=1e-10)

        # Check that |111, 0> -> |111, 1> and |111, 1> -> |111, 0>
        # Index for |1110> = 14, |1111> = 15
        assert abs(full_matrix[15, 14] - 1.0) < 1e-10
        assert abs(full_matrix[14, 14]) < 1e-10

class TestEdgeCases:
    def test_ctrl_decomp_bisect_with_hadamard(self):
        """Test decomposition with Hadamard target."""
        target = qp.Hadamard(wires=0)
        control_wires = Wires([1, 2])
        result = ctrl_decomp_bisect(target, control_wires)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_ctrl_decomp_zyz_with_identity_like(self):
        """Test with a gate close to identity."""
        target = qp.RZ(0.0, wires=0)
        control_wires = Wires([1])
        result = ctrl_decomp_zyz(target, control_wires)
        assert isinstance(result, list)

    def test_bisect_compute_b_identity(self):
        """Test _bisect_compute_b with identity-like input."""
        q = np.eye(2, dtype=complex)
        b = _bisect_compute_b(q)
        prod = b @ b.conj().T
        np.testing.assert_allclose(prod, np.eye(2), atol=1e-10)

    def test_bisect_compute_a_identity(self):
        """Test _bisect_compute_a with identity-like input."""
        q = np.eye(2, dtype=complex)
        a = _bisect_compute_a(q)
        prod = a @ a.conj().T
        np.testing.assert_allclose(prod, np.eye(2), atol=1e-10)

    def test_convert_to_real_diagonal_nontrivial(self):
        """Test with a non-diagonal unitary."""
        U = _random_su2(seed=99)
        d, q = np.linalg.eig(U)
        result = _convert_to_real_diagonal(q)
        diag = np.diag(result)
        assert np.all(np.isreal(diag))
        # Unitarity preserved
        prod = result @ result.conj().T
        np.testing.assert_allclose(prod, np.eye(2), atol=1e-10)

    def test_mcx_one_worker_borrowed_correctness(self):
        """Verify MCX with 3 controls and 1 borrowed work wire."""
        n_wires = 5  # 3 controls + 1 work + 1 target
        all_wires = Wires(list(range(5)))

        from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_one_worker

        with qp.queuing.AnnotatedQueue() as q:
            _mcx_one_worker(
                list(all_wires),
                work_wires=[3],
                work_wire_type="borrowed",
            )

        full_matrix = np.eye(2**n_wires, dtype=complex)
        for op in q.queue:
            m = op.matrix(wire_order=list(range(n_wires)))
            full_matrix = m @ full_matrix

        # Check unitarity
        prod = full_matrix @ full_matrix.conj().T
        np.testing.assert_allclose(prod, np.eye(2**n_wires), atol=1e-10)

    def test_ctrl_decomp_bisect_od_matches_controlled(self):
        """_ctrl_decomp_bisect_od should reproduce controlled-U for real-diagonal matrices."""
        # Create a real diagonal SU(2) matrix
        U = np.array([[np.cos(0.3), -np.sin(0.3)], [np.sin(0.3), np.cos(0.3)]], dtype=complex)
        # This is actually a rotation, not diagonal. Let's use a proper one.
        U = np.array([[1, 0], [0, 1]], dtype=complex)  # identity
        wires = Wires([0, 1, 2])

        with qp.queuing.AnnotatedQueue() as q:
            _ctrl_decomp_bisect_od(U, wires)

        n_wires = 3
        full_matrix = np.eye(8, dtype=complex)
        for op in q.queue:
            m = op.matrix(wire_order=[0, 1, 2])
            full_matrix = m @ full_matrix

        # For identity U, controlled-U should be identity
        np.testing.assert_allclose(full_matrix, np.eye(8), atol=1e-10)

# === Segment 1 ===
import numpy as np
import pennylane as qp
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _build_linear_depth_ladder, _build_log_n_depth_ccx_ladder, _n_parallel_ccx_x
from pennylane.wires import Wires
from pennylane import math as qmlmath
import pytest

def _random_su2_s1(seed=42):
    """Return a random SU(2) matrix (det=1, unitary)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    q, r = np.linalg.qr(z)
    d = np.diag(r) / np.abs(np.diag(r))
    u = q * d
    if np.linalg.det(u) < 0:
        u *= -1
    return u

class TestResourceFunctions_s1:

    def test_mcx_two_workers_resource_zeroed_small(self):
        res = _mcx_two_workers_resource(num_control_wires=4, work_wire_type='zeroed')
        n_ccx = 2 * 4 - 3
        assert res[qp.TemporaryAND] == 1
        assert res[qp.X] == n_ccx - 3

class TestConvertToRealDiagonal_s1:

    def test_complex_diagonal_made_real(self):
        q = np.array([[np.exp(1j * 0.5), 0], [0, np.exp(1j * 1.2)]], dtype=complex)
        result = _convert_to_real_diagonal(q)
        diag = np.diag(result)
        assert np.all(np.abs(diag.imag) < 1e-10)
        assert abs(result[0, 1]) < 1e-12
        assert abs(result[1, 0]) < 1e-12

class TestBisectCompute_s1:

    def test_compute_a_unitarity(self):
        U = _random_su2_s1(seed=1)
        d, q = np.linalg.eig(U)
        q = _convert_to_real_diagonal(q)
        a = _bisect_compute_a(q)
        prod = a @ a.conj().T
        np.testing.assert_allclose(prod, np.eye(2), atol=0.05)

    def test_compute_a_det_one(self):
        U = _random_su2_s1(seed=2)
        d, q = np.linalg.eig(U)
        q = _convert_to_real_diagonal(q)
        a = _bisect_compute_a(q)
        np.testing.assert_allclose(np.linalg.det(a), 1.0 + 0j, atol=0.05)

class TestCtrlDecompBisect_s1:

    def test_decomposition_correctness_single_control(self):
        """Verify the decomposition reproduces the controlled-PauliX matrix."""
        target = qp.PauliX(wires=2)
        control_wires = Wires([0, 1])
        ops_list = ctrl_decomp_bisect(target, control_wires)
        n_wires = 3
        full_matrix = np.eye(2 ** n_wires, dtype=complex)
        for op in ops_list:
            m = op.matrix(wire_order=list(range(n_wires)))
            full_matrix = m @ full_matrix
        expected = np.eye(8, dtype=complex)
        expected[[6, 7], :] = expected[[7, 6], :]
        phase = full_matrix[0, 0] / expected[0, 0]
        np.testing.assert_allclose(full_matrix, phase * expected, atol=1e-10)

# === Segment 2 ===
import numpy as np
import pennylane as qp
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, single_ctrl_decomp_zyz_rule, controlled_two_qubit_unitary_rule, _not_zero
from pennylane.wires import Wires
from pennylane import math as qmlmath
import pytest

def _random_su2_matrix(seed=42):
    """Return a random SU(2) matrix (det=1, unitary)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal() + 1j * rng.standard_normal()
    x = rng.standard_normal() + 1j * rng.standard_normal()
    v = np.array([x, z])
    v /= np.linalg.norm(v)
    U = np.outer(v, np.conj(v))
    U *= np.exp(1j * np.angle(np.linalg.det(U)))
    return U

def _random_unitary_2qubit(seed=42):
    """Return a random 4x4 unitary matrix."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    Q, R = np.linalg.qr(A)
    d = np.diag(R)
    Q = Q @ np.diag(d / np.abs(d))
    return Q

def test_ctrl_decomp_zyz_single_control_correctness_s2_1():
    """Test ctrl_decomp_zyz with a single control wire produces correct unitary."""
    target = qp.RX(0.5, wires=1)
    control_wires = Wires([0])
    ops_list = ctrl_decomp_zyz(target, control_wires)
    num_wires = 2
    dev = qp.device('default.qubit', wires=num_wires)

    @qp.qnode(dev)
    def decomp_circuit():
        for op in ops_list:
            qp.apply(op)
        return qp.state()
    state_decomp = decomp_circuit()

    @qp.qnode(dev)
    def direct_circuit():
        qp.ctrl(qp.RX(0.5, wires=1), control=[0])
        return qp.state()
    state_direct = direct_circuit()
    overlap = np.abs(np.vdot(state_decomp, state_direct))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_ctrl_decomp_zyz_multi_control_correctness_s2_2():
    """Test ctrl_decomp_zyz with multiple control wires produces correct unitary."""
    target = qp.RX(0.7, wires=3)
    control_wires = Wires([0, 1])
    work_wires = Wires([2])
    ops_list = ctrl_decomp_zyz(target, control_wires, work_wires=work_wires)
    num_wires = 4
    dev = qp.device('default.qubit', wires=num_wires)

    @qp.qnode(dev)
    def decomp_circuit():
        for op in ops_list:
            qp.apply(op)
        return qp.state()
    state_decomp = decomp_circuit()

    @qp.qnode(dev)
    def direct_circuit():
        qp.ctrl(qp.RX(0.7, wires=3), control=[0, 1])
        return qp.state()
    state_direct = direct_circuit()
    overlap = np.abs(np.vdot(state_decomp, state_direct))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_ctrl_decomp_zyz_raises_on_multi_qubit_target_s2_3():
    """Test that ctrl_decomp_zyz raises ValueError for multi-qubit target."""
    target = qp.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit operation'):
        ctrl_decomp_zyz(target, Wires([2]))

def test_single_ctrl_decomp_zyz_rule_with_identity_s2_4():
    """Test single_ctrl_decomp_zyz_rule with identity matrix gives controlled-identity."""
    U = np.eye(2, dtype=complex)
    wires = Wires([0, 1])
    dev = qp.device('default.qubit', wires=2)

    @qp.qnode(dev)
    def rule_circuit():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        single_ctrl_decomp_zyz_rule(U, wires)
        return qp.state()
    state_rule = rule_circuit()

    @qp.qnode(dev)
    def direct_circuit():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(qp.QubitUnitary(U, wires=1), control=[0])
        return qp.state()
    state_direct = direct_circuit()
    overlap = np.abs(np.vdot(state_rule, state_direct))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_single_ctrl_decomp_zyz_rule_with_phase_s2_5():
    """Test single_ctrl_decomp_zyz_rule with a matrix that has non-trivial global phase."""
    U = np.exp(1j * 0.3) * np.array([[0, 1], [1, 0]], dtype=complex)
    wires = Wires([0, 1])
    dev = qp.device('default.qubit', wires=2)

    @qp.qnode(dev)
    def rule_circuit():
        qp.Hadamard(wires=0)
        single_ctrl_decomp_zyz_rule(U, wires)
        return qp.state()
    state_rule = rule_circuit()

    @qp.qnode(dev)
    def direct_circuit():
        qp.Hadamard(wires=0)
        qp.ctrl(qp.QubitUnitary(U, wires=1), control=[0])
        return qp.state()
    state_direct = direct_circuit()
    overlap = np.abs(np.vdot(state_rule, state_direct))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_controlled_two_qubit_unitary_rule_all_one_controls_s2_6():
    """Test controlled_two_qubit_unitary_rule with all control values = 1 (no X gates)."""
    U = _random_unitary_2qubit(seed=99)
    wires = Wires([0, 1, 2])
    control_values = [True]
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    def rule_circuit():
        qp.Hadamard(wires=0)
        controlled_two_qubit_unitary_rule(U, wires, control_values, [], 'zeroed')
        return qp.state()
    state_rule = rule_circuit()

    @qp.qnode(dev)
    def direct_circuit():
        qp.Hadamard(wires=0)
        qp.ctrl(qp.QubitUnitary(U, wires=[1, 2]), control=[0])
        return qp.state()
    state_direct = direct_circuit()
    overlap = np.abs(np.vdot(state_rule, state_direct))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_controlled_two_qubit_unitary_rule_zero_control_s2_7():
    """Test controlled_two_qubit_unitary_rule with control value = 0 (X gates applied)."""
    U = _random_unitary_2qubit(seed=77)
    wires = Wires([0, 1, 2])
    control_values = [False]
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    def rule_circuit():
        qp.PauliX(wires=0)
        controlled_two_qubit_unitary_rule(U, wires, control_values, [], 'zeroed')
        return qp.state()
    state_rule = rule_circuit()

    @qp.qnode(dev)
    def direct_circuit():
        qp.PauliX(wires=0)
        qp.ctrl(qp.QubitUnitary(U, wires=[1, 2]), control=[0], control_values=[False])
        return qp.state()
    state_direct = direct_circuit()
    overlap = np.abs(np.vdot(state_rule, state_direct))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_controlled_two_qubit_unitary_rule_mixed_controls_s2_8():
    """Test controlled_two_qubit_unitary_rule with multiple controls, mixed values."""
    U = _random_unitary_2qubit(seed=55)
    wires = Wires([0, 1, 2, 3])
    control_values = [True, False]
    dev = qp.device('default.qubit', wires=4)

    @qp.qnode(dev)
    def rule_circuit():
        qp.PauliX(wires=1)
        controlled_two_qubit_unitary_rule(U, wires, control_values, [], 'zeroed')
        return qp.state()
    state_rule = rule_circuit()

    @qp.qnode(dev)
    def direct_circuit():
        qp.PauliX(wires=1)
        qp.ctrl(qp.QubitUnitary(U, wires=[2, 3]), control=[0, 1], control_values=[True, False])
        return qp.state()
    state_direct = direct_circuit()
    overlap = np.abs(np.vdot(state_rule, state_direct))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_controlled_two_qubit_unitary_rule_zero_control_no_activation_s2_9():
    """Test that controlled_two_qubit_unitary_rule does NOT activate when control condition not met."""
    U = _random_unitary_2qubit(seed=33)
    wires = Wires([0, 1, 2])
    control_values = [True]
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    def rule_circuit():
        controlled_two_qubit_unitary_rule(U, wires, control_values, [], 'zeroed')
        return qp.state()
    state_rule = rule_circuit()
    expected = np.zeros(8, dtype=complex)
    expected[0] = 1.0
    overlap = np.abs(np.vdot(state_rule, expected))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_ctrl_decomp_zyz_with_work_wires_zeroed_s2_10():
    """Test ctrl_decomp_zyz with work_wire_type='zeroed'."""
    target = qp.RY(1.2, wires=2)
    control_wires = Wires([0, 1])
    work_wires = Wires([3])
    ops_list = ctrl_decomp_zyz(target, control_wires, work_wires=work_wires, work_wire_type='zeroed')
    num_wires = 4
    dev = qp.device('default.qubit', wires=num_wires)

    @qp.qnode(dev)
    def decomp_circuit():
        for op in ops_list:
            qp.apply(op)
        return qp.state()
    state_decomp = decomp_circuit()

    @qp.qnode(dev)
    def direct_circuit():
        qp.ctrl(qp.RY(1.2, wires=2), control=[0, 1])
        return qp.state()
    state_direct = direct_circuit()
    overlap = np.abs(np.vdot(state_decomp, state_direct))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_single_ctrl_decomp_zyz_rule_nontrivial_phase_s2_11():
    """Test single_ctrl_decomp_zyz_rule exercises the cond branch with non-zero phase."""
    theta = 0.7
    U = np.exp(1j * theta) * np.eye(2, dtype=complex)
    wires = Wires([0, 1])
    dev = qp.device('default.qubit', wires=2)

    @qp.qnode(dev)
    def rule_circuit():
        qp.PauliX(wires=0)
        single_ctrl_decomp_zyz_rule(U, wires)
        return qp.state()
    state_rule = rule_circuit()

    @qp.qnode(dev)
    def direct_circuit():
        qp.PauliX(wires=0)
        qp.ctrl(qp.QubitUnitary(U, wires=1), control=[0])
        return qp.state()
    state_direct = direct_circuit()
    overlap = np.abs(np.vdot(state_rule, state_direct))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_controlled_two_qubit_unitary_rule_with_work_wires_s2_12():
    """Test controlled_two_qubit_unitary_rule with work wires provided."""
    U = _random_unitary_2qubit(seed=111)
    wires = Wires([0, 1, 2])
    control_values = [True]
    work_wires = Wires([3])
    dev = qp.device('default.qubit', wires=4)

    @qp.qnode(dev)
    def rule_circuit():
        qp.Hadamard(wires=0)
        controlled_two_qubit_unitary_rule(U, wires, control_values, work_wires, 'borrowed')
        return qp.state()
    state_rule = rule_circuit()

    @qp.qnode(dev)
    def direct_circuit():
        qp.Hadamard(wires=0)
        qp.ctrl(qp.QubitUnitary(U, wires=[1, 2]), control=[0], work_wires=[3], work_wire_type='borrowed')
        return qp.state()
    state_direct = direct_circuit()
    overlap = np.abs(np.vdot(state_rule, state_direct))
    assert np.isclose(overlap, 1.0, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pennylane as qp
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, multi_control_decomp_zyz_rule, _not_zero, _ctrl_global_phase
from pennylane.wires import Wires
from pennylane import math as qmlmath
import pytest

def _random_su2_s3(seed=42):
    """Return a random SU(2) matrix (det=1, unitary)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal() + 1j * rng.standard_normal()
    w = rng.standard_normal() + 1j * rng.standard_normal()
    norm = np.sqrt(np.abs(z) ** 2 + np.abs(w) ** 2)
    n, m = (z / norm, w / norm)
    U = np.array([[n, -np.conj(m)], [m, np.conj(n)]])
    U *= np.exp(-1j * np.angle(np.linalg.det(U)) / 2)
    return U

def test_ctrl_decomp_bisect_general_algorithm_s3_1():
    """Exercise the general (non-OD, non-MD) branch of ctrl_decomp_bisect using Hadamard."""
    op = qp.Hadamard(0)
    control_wires = Wires([1, 2, 3])
    ops_list = ctrl_decomp_bisect(op, control_wires)
    assert isinstance(ops_list, list)
    assert len(ops_list) > 0
    n_wires = 1 + len(control_wires)
    dev = qp.device('default.qubit', wires=n_wires)

    @qp.qnode(dev)
    def circuit_decomp():
        qp.Hadamard(wires=0)
        for o in ops_list:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circuit_ref():
        qp.Hadamard(wires=0)
        qp.ctrl(op, control_wires)
        return qp.state()
    state_decomp = circuit_decomp()
    state_ref = circuit_ref()
    overlap = np.abs(np.vdot(state_ref, state_decomp))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_ctrl_decomp_bisect_general_with_complex_state_s3_2():
    """Test general branch with a non-trivial SU(2) matrix that isn't OD or MD."""
    U = _random_su2_s3(seed=123)
    op = qp.QubitUnitary(U, wires=0)
    control_wires = Wires([1, 2])
    ops_list = ctrl_decomp_bisect(op, control_wires)
    assert isinstance(ops_list, list)
    assert len(ops_list) > 0
    n_wires = 1 + len(control_wires)
    dev = qp.device('default.qubit', wires=n_wires)

    @qp.qnode(dev)
    def circuit_decomp():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        for o in ops_list:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circuit_ref():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(op, control_wires)
        return qp.state()
    state_decomp = circuit_decomp()
    state_ref = circuit_ref()
    overlap = np.abs(np.vdot(state_ref, state_decomp))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_ctrl_decomp_zyz_single_control_with_work_wires_s3_3():
    """Exercise ctrl_decomp_zyz with explicit work_wires (lines 184, 188)."""
    U = _random_su2_s3(seed=7)
    op = qp.QubitUnitary(U, wires=0)
    control_wires = Wires([1])
    work_wires = Wires([2])
    ops_list = ctrl_decomp_zyz(op, control_wires, work_wires=work_wires)
    assert isinstance(ops_list, list)
    assert len(ops_list) > 0
    n_wires = 3
    dev = qp.device('default.qubit', wires=n_wires)

    @qp.qnode(dev)
    def circuit_decomp():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        for o in ops_list:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circuit_ref():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(op, control_wires)
        return qp.state()
    state_decomp = circuit_decomp()
    state_ref = circuit_ref()
    overlap = np.abs(np.vdot(state_ref, state_decomp))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_ctrl_decomp_zyz_multi_control_with_work_wires_s3_4():
    """Exercise ctrl_decomp_zyz with multiple control wires and work wires (lines 209-210)."""
    U = _random_su2_s3(seed=99)
    op = qp.QubitUnitary(U, wires=0)
    control_wires = Wires([1, 2, 3])
    work_wires = Wires([4, 5])
    ops_list = ctrl_decomp_zyz(op, control_wires, work_wires=work_wires)
    assert isinstance(ops_list, list)
    assert len(ops_list) > 0
    n_wires = 6
    dev = qp.device('default.qubit', wires=n_wires)

    @qp.qnode(dev)
    def circuit_decomp():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.Hadamard(wires=2)
        qp.Hadamard(wires=3)
        for o in ops_list:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circuit_ref():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.Hadamard(wires=2)
        qp.Hadamard(wires=3)
        qp.ctrl(op, control_wires)
        return qp.state()
    state_decomp = circuit_decomp()
    state_ref = circuit_ref()
    overlap = np.abs(np.vdot(state_ref, state_decomp))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_ctrl_decomp_zyz_multi_control_no_work_wires_s3_5():
    """Exercise ctrl_decomp_zyz with multiple control wires and no work wires."""
    U = _random_su2_s3(seed=55)
    op = qp.QubitUnitary(U, wires=0)
    control_wires = Wires([1, 2])
    ops_list = ctrl_decomp_zyz(op, control_wires)
    assert isinstance(ops_list, list)
    assert len(ops_list) > 0
    n_wires = 3
    dev = qp.device('default.qubit', wires=n_wires)

    @qp.qnode(dev)
    def circuit_decomp():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        for o in ops_list:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circuit_ref():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(op, control_wires)
        return qp.state()
    state_decomp = circuit_decomp()
    state_ref = circuit_ref()
    overlap = np.abs(np.vdot(state_ref, state_decomp))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_ctrl_decomp_zyz_single_control_no_work_wires_s3_6():
    """Test ctrl_decomp_zyz with single control and no work wires."""
    U = _random_su2_s3(seed=33)
    op = qp.QubitUnitary(U, wires=0)
    control_wires = Wires([1])
    ops_list = ctrl_decomp_zyz(op, control_wires)
    assert isinstance(ops_list, list)
    assert len(ops_list) > 0
    n_wires = 2
    dev = qp.device('default.qubit', wires=n_wires)

    @qp.qnode(dev)
    def circuit_decomp():
        qp.Hadamard(wires=0)
        for o in ops_list:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circuit_ref():
        qp.Hadamard(wires=0)
        qp.ctrl(op, control_wires)
        return qp.state()
    state_decomp = circuit_decomp()
    state_ref = circuit_ref()
    overlap = np.abs(np.vdot(state_ref, state_decomp))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_ctrl_decomp_zyz_with_zeroed_work_wires_s3_7():
    """Test ctrl_decomp_zyz with work_wire_type='zeroed'."""
    U = _random_su2_s3(seed=44)
    op = qp.QubitUnitary(U, wires=0)
    control_wires = Wires([1, 2])
    work_wires = Wires([3])
    ops_list = ctrl_decomp_zyz(op, control_wires, work_wires=work_wires, work_wire_type='zeroed')
    assert isinstance(ops_list, list)
    assert len(ops_list) > 0
    n_wires = 4
    dev = qp.device('default.qubit', wires=n_wires)

    @qp.qnode(dev)
    def circuit_decomp():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.Hadamard(wires=2)
        for o in ops_list:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circuit_ref():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.Hadamard(wires=2)
        qp.ctrl(op, control_wires)
        return qp.state()
    state_decomp = circuit_decomp()
    state_ref = circuit_ref()
    overlap = np.abs(np.vdot(state_ref, state_decomp))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_ctrl_decomp_bisect_with_T_gate_s3_8():
    """Test ctrl_decomp_bisect with T gate (OD algorithm path)."""
    op = qp.T(0)
    control_wires = Wires([1, 2, 3, 4, 5])
    ops_list = ctrl_decomp_bisect(op, control_wires)
    assert isinstance(ops_list, list)
    assert len(ops_list) > 0
    n_wires = 6
    dev = qp.device('default.qubit', wires=n_wires)

    @qp.qnode(dev)
    def circuit_decomp():
        qp.Hadamard(wires=0)
        for o in ops_list:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circuit_ref():
        qp.Hadamard(wires=0)
        qp.ctrl(op, control_wires)
        return qp.state()
    state_decomp = circuit_decomp()
    state_ref = circuit_ref()
    overlap = np.abs(np.vdot(state_ref, state_decomp))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_ctrl_decomp_bisect_with_MD_matrix_s3_9():
    """Test ctrl_decomp_bisect with a matrix that triggers MD algorithm."""
    U = np.array([[0, 1j], [1j, 0]], dtype=complex)
    op = qp.QubitUnitary(U, wires=0)
    control_wires = Wires([1, 2, 3, 4, 5])
    ops_list = ctrl_decomp_bisect(op, control_wires)
    assert isinstance(ops_list, list)
    assert len(ops_list) > 0
    n_wires = 6
    dev = qp.device('default.qubit', wires=n_wires)

    @qp.qnode(dev)
    def circuit_decomp():
        qp.Hadamard(wires=0)
        for o in ops_list:
            qp.apply(o)
        return qp.state()

    @qp.qnode(dev)
    def circuit_ref():
        qp.Hadamard(wires=0)
        qp.ctrl(op, control_wires)
        return qp.state()
    state_decomp = circuit_decomp()
    state_ref = circuit_ref()
    overlap = np.abs(np.vdot(state_ref, state_decomp))
    assert np.isclose(overlap, 1.0, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pennylane as qp
from pennylane import ops
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, _build_linear_depth_ladder, _build_log_n_depth_ccx_ladder

def _make_complex_unitary_2x2(seed=42):
    """[I3] Generic complex unitary with entry-wise phases (2x2)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _make_complex_unitary_4x4(seed=42):
    """[I3] Generic complex unitary with entry-wise phases (4x4)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _controlled_matrix(U, num_controls=1):
    """Build the controlled-U matrix: block-diag(I, U) with num_controls control qubits."""
    d = U.shape[0]
    dim = d * 2 ** num_controls
    C = np.eye(dim, dtype=complex)
    C[d:, d:] = U
    return C

def test_qsc_noobs_r1_ctrl_decomp_bisect_condition_s4_1():
    """Verify _ctrl_decomp_bisect_condition returns True for (1, >1) and False otherwise."""
    assert _ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=2) is True
    assert _ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=3) is True
    assert _ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=1) is False
    assert _ctrl_decomp_bisect_condition(num_target_wires=2, num_control_wires=2) is False
    assert _ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=0) is False

def test_qsc_noobs_r1_single_ctrl_decomp_zyz_condition_s4_2():
    """Verify _single_ctrl_decomp_zyz_condition returns True only for (1, 1)."""
    assert _single_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=1) is True
    assert _single_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=2) is False
    assert _single_ctrl_decomp_zyz_condition(num_target_wires=2, num_control_wires=1) is False

def test_qsc_noobs_r1_multi_ctrl_decomp_zyz_condition_s4_3():
    """Verify _multi_ctrl_decomp_zyz_condition returns True for (1, >1)."""
    assert _multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=2) is True
    assert _multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=5) is True
    assert _multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=1) is False
    assert _multi_ctrl_decomp_zyz_condition(num_target_wires=2, num_control_wires=3) is False

def test_qsc_noobs_r1_mcx_two_workers_condition_s4_4():
    """Verify _mcx_two_workers_condition logic."""
    assert _mcx_two_workers_condition(num_control_wires=4, num_work_wires=2) is True
    assert _mcx_two_workers_condition(num_control_wires=5, num_work_wires=1) is True
    assert _mcx_two_workers_condition(num_control_wires=6, num_work_wires=1) is False
    assert _mcx_two_workers_condition(num_control_wires=2, num_work_wires=2) is False
    assert _mcx_two_workers_condition(num_control_wires=4, num_work_wires=0) is False

def test_qsc_noobs_r1_mcx_one_worker_condition_s4_5():
    """Verify _mcx_one_worker_condition: num_control_wires > 2 and num_work_wires == 1."""
    assert _mcx_one_worker_condition(num_control_wires=3, num_work_wires=1) is True
    assert _mcx_one_worker_condition(num_control_wires=5, num_work_wires=1) is True
    assert _mcx_one_worker_condition(num_control_wires=3, num_work_wires=2) is False
    assert _mcx_one_worker_condition(num_control_wires=2, num_work_wires=1) is False

def test_qsc_noobs_r1_ctrl_decomp_bisect_resources_even_s4_6():
    """Verify _ctrl_decomp_bisect_resources for even split (num_control_wires=2)."""
    res = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=2)
    assert isinstance(res, dict)
    assert len(res) == 5
    total_ops = sum(res.values())
    assert total_ops > 0

def test_qsc_noobs_r1_ctrl_decomp_bisect_resources_odd_s4_7():
    """Verify _ctrl_decomp_bisect_resources for odd split (num_control_wires=3)."""
    res = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)
    assert isinstance(res, dict)
    assert len(res) == 6
    total_ops = sum(res.values())
    assert total_ops > 0

def test_qsc_noobs_r1_single_ctrl_decomp_zyz_resources_s4_8():
    """Verify _single_ctrl_decomp_zyz_resources returns expected gate counts."""
    res = _single_ctrl_decomp_zyz_resources()
    assert isinstance(res, dict)
    assert len(res) == 4
    assert res[ops.RZ] == 3
    assert res[ops.RY] == 2
    assert res[ops.CNOT] == 2

def test_qsc_noobs_r1_multi_ctrl_decomp_zyz_resources_s4_9():
    """Verify _multi_ctrl_decomp_zyz_resources returns expected gate counts."""
    res = _multi_ctrl_decomp_zyz_resources(num_control_wires=2, num_work_wires=1, work_wire_type='borrowed')
    assert isinstance(res, dict)
    assert len(res) == 4
    assert res[ops.CRZ] == 3
    assert res[ops.CRY] == 2

def test_qsc_noobs_r1_mcx_many_workers_resource_borrowed_s4_10():
    """Verify _mcx_many_workers_resource for borrowed work wires."""
    res = _mcx_many_workers_resource(num_control_wires=4, work_wire_type='borrowed', num_work_wires=2)
    assert isinstance(res, dict)
    assert len(res) == 1
    assert res[ops.Toffoli] == 4 * 2

def test_qsc_noobs_r1_mcx_one_worker_resource_zeroed_s4_11():
    """Verify _mcx_one_worker_resource for zeroed work wires."""
    res = _mcx_one_worker_resource(num_control_wires=4, work_wire_type='zeroed')
    assert isinstance(res, dict)
    assert res[ops.Toffoli] == 3
    assert res[ops.X] == 2

def test_qsc_noobs_r1_mcx_one_worker_resource_borrowed_s4_12():
    """Verify _mcx_one_worker_resource for borrowed work wires."""
    res = _mcx_one_worker_resource(num_control_wires=4, work_wire_type='borrowed')
    assert isinstance(res, dict)
    assert res[ops.Toffoli] == 8
    assert res[ops.X] == 4

def test_qsc_noobs_r1_decompose_mcx_no_worker_resource_even_s4_13():
    """Verify _decompose_mcx_no_worker_resource for even split."""
    res = _decompose_mcx_no_worker_resource(num_control_wires=2)
    assert isinstance(res, dict)
    assert len(res) == 5
    assert res[ops.Hadamard] == 2

def test_qsc_noobs_r1_decompose_mcx_no_worker_resource_odd_s4_14():
    """Verify _decompose_mcx_no_worker_resource for odd split."""
    res = _decompose_mcx_no_worker_resource(num_control_wires=3)
    assert isinstance(res, dict)
    assert len(res) == 6
    assert res[ops.Hadamard] == 2

def test_qsc_noobs_r1_not_zero_complex_s4_15():
    """Verify _not_zero works with complex inputs."""
    assert bool(_not_zero(1.0 + 0.5j)) is True
    assert bool(_not_zero(0.0 + 0j)) is False
    assert bool(_not_zero(1e-12 + 1e-12j)) is False

def test_qsc_noobs_r1_param_su2_exact_values_s4_16():
    """Verify _param_su2 produces exact expected matrix entries."""
    M = np.array(_param_su2(1.0, 0.0, 0.0, 0.0))
    np.testing.assert_allclose(M, np.eye(2, dtype=complex), rtol=1e-10, atol=1e-10)
    M2 = np.array(_param_su2(0.0, 1.0, 0.0, 0.0))
    expected = np.array([[1j, 0], [0, -1j]], dtype=complex)
    np.testing.assert_allclose(M2, expected, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_convert_to_real_diagonal_s4_17():
    """Verify _convert_to_real_diagonal makes diagonal of Q real."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    Q_mod = _convert_to_real_diagonal(U)
    Q_mod_np = np.array(Q_mod)
    diag = np.diag(Q_mod_np)
    np.testing.assert_allclose(np.imag(diag), 0.0, atol=1e-10)
    np.testing.assert_allclose(Q_mod_np @ Q_mod_np.conj().T, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_bisect_compute_a_special_case_s4_18():
    """Verify _bisect_compute_a for U with z[1,1] = -1 (special case)."""
    U = np.array([[-1 + 0j, 0], [0, -1 + 0j]])
    A = np.array(_bisect_compute_a(U))
    expected = np.array([[1 + 0j, -1 + 0j], [1 + 0j, 1 + 0j]]) * 2 ** (-0.5)
    np.testing.assert_allclose(A, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_bisect_compute_b_identity_s4_19():
    """Verify _bisect_compute_b for identity matrix."""
    U = np.eye(2, dtype=complex)
    B = np.array(_bisect_compute_b(U))
    np.testing.assert_allclose(B @ B.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_bisect_raises_on_multi_qubit_s4_20():
    """Verify ctrl_decomp_bisect raises ValueError for multi-qubit target."""
    cnot = ops.CNOT(wires=[0, 1])
    with qp.QueuingManager.stop_recording():
        try:
            ctrl_decomp_bisect(cnot, Wires([2]))
            assert False, 'Should have raised ValueError'
        except ValueError as e:
            assert 'single-qubit operation' in str(e)

def test_qsc_noobs_r1_ctrl_decomp_zyz_raises_on_multi_qubit_s4_21():
    """Verify ctrl_decomp_zyz raises ValueError for multi-qubit target."""
    cnot = ops.CNOT(wires=[0, 1])
    with qp.QueuingManager.stop_recording():
        try:
            ctrl_decomp_zyz(cnot, Wires([2]))
            assert False, 'Should have raised ValueError'
        except ValueError as e:
            assert 'single-qubit operation' in str(e)

def test_qsc_noobs_r1_ctrl_decomp_zyz_single_control_s4_22():
    """Verify ctrl_decomp_zyz with single control produces correct controlled unitary."""
    U = ops.RZ.compute_matrix(0.73) @ ops.RY.compute_matrix(0.37) @ ops.RZ.compute_matrix(0.51)
    target = ops.QubitUnitary(U, wires=[1])
    with qp.QueuingManager.stop_recording():
        queue = ctrl_decomp_zyz(target, Wires([0]))
    assert len(queue) > 0
    dev = qp.device('default.qubit')

    @qp.qnode(dev)
    def circuit():
        qp.PauliX(0)
        for op in queue:
            qp.apply(op)
        return qp.state()
    state = circuit()
    expected = np.zeros(4, dtype=complex)
    expected[2] = U[0, 0]
    expected[3] = U[1, 0]
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_zyz_multi_control_s4_23():
    """Verify ctrl_decomp_zyz with multiple controls produces correct controlled unitary."""
    U = ops.RZ.compute_matrix(0.73) @ ops.RY.compute_matrix(0.37)
    target = ops.QubitUnitary(U, wires=[2])
    with qp.QueuingManager.stop_recording():
        queue = ctrl_decomp_zyz(target, Wires([0, 1]))
    assert len(queue) > 0
    dev = qp.device('default.qubit')

    @qp.qnode(dev)
    def circuit():
        qp.PauliX(0)
        qp.PauliX(1)
        for op in queue:
            qp.apply(op)
        return qp.state()
    state = circuit()
    expected = np.zeros(8, dtype=complex)
    expected[6] = U[0, 0]
    expected[7] = U[1, 0]
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_zyz_complex_unitary_s4_24():
    """Verify ctrl_decomp_zyz with a complex non-Hermitian unitary."""
    U = _make_complex_unitary_2x2(seed=77)
    target = ops.QubitUnitary(U, wires=[1])
    with qp.QueuingManager.stop_recording():
        queue = ctrl_decomp_zyz(target, Wires([0]))
    assert len(queue) > 0
    dev = qp.device('default.qubit')

    @qp.qnode(dev)
    def circuit():
        qp.PauliX(0)
        for op in queue:
            qp.apply(op)
        return qp.state()
    state = circuit()
    expected = np.zeros(4, dtype=complex)
    expected[2] = U[0, 0]
    expected[3] = U[1, 0]
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_build_linear_depth_ladder_3_wires_s4_25():
    """Verify _build_linear_depth_ladder returns 2 for 3 wires."""
    wires = [0, 1, 2]
    with qp.QueuingManager.stop_recording():
        result = _build_linear_depth_ladder(wires)
    assert result == 2

def test_qsc_noobs_r1_build_linear_depth_ladder_4_wires_s4_26():
    """Verify _build_linear_depth_ladder returns 1 for 4 wires."""
    wires = [0, 1, 2, 3]
    with qp.QueuingManager.stop_recording():
        result = _build_linear_depth_ladder(wires)
    assert result == 1

def test_qsc_noobs_r1_build_linear_depth_ladder_5_wires_s4_27():
    """Verify _build_linear_depth_ladder returns 0 for 5 wires."""
    wires = [0, 1, 2, 3, 4]
    with qp.QueuingManager.stop_recording():
        result = _build_linear_depth_ladder(wires)
    assert result == 0

def test_qsc_noobs_r1_build_log_n_depth_ccx_ladder_3_wires_s4_28():
    """Verify _build_log_n_depth_ccx_ladder for 3 control wires."""
    control_wires = [0, 1, 2]
    with qp.QueuingManager.stop_recording():
        result = _build_log_n_depth_ccx_ladder(control_wires)
    assert isinstance(result, list)
    assert len(result) >= 1

def test_qsc_noobs_r1_build_log_n_depth_ccx_ladder_5_wires_s4_29():
    """Verify _build_log_n_depth_ccx_ladder for 5 control wires."""
    control_wires = [0, 1, 2, 3, 4]
    with qp.QueuingManager.stop_recording():
        result = _build_log_n_depth_ccx_ladder(control_wires)
    assert isinstance(result, list)
    assert len(result) >= 1

def test_qsc_noobs_r1_bisect_compute_a_zr_near_minus_one_s4_30():
    """Verify _bisect_compute_a handles U with U[1,1] close to -1."""
    U = np.array([[-1 + 0j, 0], [0, -1 + 0j]])
    A = np.array(_bisect_compute_a(U))
    expected = np.array([[1 + 0j, -1 + 0j], [1 + 0j, 1 + 0j]]) * 2 ** (-0.5)
    np.testing.assert_allclose(A, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(A @ A.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_bisect_compute_b_complex_offdiag_s4_31():
    """Verify _bisect_compute_b for U with complex off-diagonal elements."""
    theta = 0.73
    phi = 0.37
    U = np.array([[np.cos(theta / 2), -np.exp(1j * phi) * np.sin(theta / 2)], [np.exp(1j * phi) * np.sin(theta / 2), np.exp(1j * phi) * np.cos(theta / 2)]], dtype=complex)
    B = np.array(_bisect_compute_b(U))
    np.testing.assert_allclose(B @ B.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ctrl_decomp_zyz_preserves_unitarity_s4_32():
    """Verify that the ZYZ controlled decomposition preserves unitarity."""
    U = _make_complex_unitary_2x2(seed=42)
    target = ops.QubitUnitary(U, wires=[1])
    with qp.QueuingManager.stop_recording():
        queue = ctrl_decomp_zyz(target, Wires([0]))
    dev = qp.device('default.qubit')
    results = []
    for init_state in range(4):

        @qp.qnode(dev)
        def circuit(s=init_state):
            if s & 1:
                qp.PauliX(0)
            if s & 2:
                qp.PauliX(1)
            for op in queue:
                qp.apply(op)
            return qp.state()
        results.append(circuit())
    full_mat = np.column_stack(results)
    np.testing.assert_allclose(full_mat @ full_mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pennylane as qp
from pennylane import ops, queuing
from pennylane.wires import Wires
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect, ctrl_decomp_zyz, _ctrl_decomp_bisect_condition, _ctrl_decomp_bisect_resources, _single_ctrl_decomp_zyz_condition, _single_ctrl_decomp_zyz_resources, _multi_ctrl_decomp_zyz_condition, _multi_ctrl_decomp_zyz_resources, _mcx_many_workers_condition, _mcx_many_workers_resource, _mcx_two_workers_condition, _mcx_two_workers_resource, _mcx_one_worker_condition, _mcx_one_worker_resource, _decompose_mcx_no_worker_resource, _not_zero, _ctrl_decomp_bisect_general, _ctrl_decomp_bisect_od, _ctrl_decomp_bisect_md, _convert_to_real_diagonal, _param_su2, _bisect_compute_a, _bisect_compute_b, _single_control_zyz, _multi_control_zyz, _ctrl_global_phase, ctrl_decomp_bisect_rule, single_ctrl_decomp_zyz_rule, multi_control_decomp_zyz_rule
import pytest

def _make_complex_su2(seed=42):
    """Generate a random SU(2) matrix with non-trivial complex phases."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    det = np.linalg.det(U)
    U = U / det ** 0.5
    return U

def _make_real_diagonal_su2(seed=42):
    """Generate a random SU(2) matrix with real diagonal entries."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.3, 2.5)
    U = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    assert abs(np.linalg.det(U) - 1.0) < 1e-10
    return U

def test_qsc_noobs_r2_bisect_compute_a_boundary_s5_1():
    """Test _bisect_compute_a at the boundary case zr ≈ -1."""
    U = np.array([[-1 + 0j, 0], [0, -1 + 0j]], dtype=complex)
    A = _bisect_compute_a(U)
    expected = np.array([[1 + 0j, -1 + 0j], [1 + 0j, 1 + 0j]]) * 2 ** (-0.5)
    np.testing.assert_allclose(A, expected, atol=1e-10)

def test_qsc_noobs_r2_convert_to_real_diagonal_s5_2():
    """Test _convert_to_real_diagonal produces correct result."""
    U = np.array([[np.exp(1j * 0.5), 0], [0, np.exp(-1j * 0.5)]], dtype=complex)
    Q = _convert_to_real_diagonal(U)
    diag = np.diag(Q)
    np.testing.assert_allclose(np.imag(diag), np.zeros(2), atol=1e-10)
    np.testing.assert_allclose(Q @ Q.conj().T, np.eye(2), atol=1e-10)

def test_qsc_noobs_r2_not_zero_function_s5_3():
    """Test _not_zero with various inputs including edge cases."""
    assert _not_zero(1.0) == True
    assert _not_zero(0.0) == False
    assert _not_zero(1e-15) == False
    assert _not_zero(1e-05) == True
    assert _not_zero(complex(0, 1e-15)) == False
    assert _not_zero(complex(0.5, 0.3)) == True

def test_qsc_noobs_r2_ctrl_decomp_bisect_condition_values_s5_4():
    """Test _ctrl_decomp_bisect_condition with various wire counts."""
    assert _ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=2) == True
    assert _ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=3) == True
    assert _ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=1) == False
    assert _ctrl_decomp_bisect_condition(num_target_wires=2, num_control_wires=2) == False

def test_qsc_noobs_r2_ctrl_decomp_bisect_resources_even_odd_s5_5():
    """Test _ctrl_decomp_bisect_resources for both even and odd control wire counts."""
    res_even = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=2)
    assert len(res_even) == 5
    had_count = sum((v for k, v in res_even.items() if k == qp.Hadamard))
    assert had_count == 2
    res_odd = _ctrl_decomp_bisect_resources(num_target_wires=1, num_control_wires=3)
    assert len(res_odd) == 6

def test_qsc_noobs_r2_single_ctrl_decomp_zyz_resources_s5_6():
    """Test _single_ctrl_decomp_zyz_resources returns correct structure."""
    res = _single_ctrl_decomp_zyz_resources()
    assert len(res) == 4
    assert qp.RZ in res
    assert qp.RY in res
    assert qp.CNOT in res
    assert res[qp.RZ] == 3
    assert res[qp.RY] == 2
    assert res[qp.CNOT] == 2

def test_qsc_noobs_r2_multi_ctrl_decomp_zyz_resources_s5_7():
    """Test _multi_ctrl_decomp_zyz_resources returns correct structure."""
    res = _multi_ctrl_decomp_zyz_resources(num_control_wires=3, num_work_wires=2, work_wire_type='borrowed')
    assert len(res) == 4
    assert qp.CRZ in res
    assert qp.CRY in res
    assert res[qp.CRZ] == 3
    assert res[qp.CRY] == 2

def test_qsc_noobs_r2_ctrl_decomp_zyz_error_multiwire_target_s5_8():
    """Test ctrl_decomp_zyz raises ValueError for multi-wire target."""
    U2 = np.eye(4, dtype=complex)
    target = qp.QubitUnitary(U2, wires=[0, 1])
    control_wires = Wires([2])
    with pytest.raises(ValueError, match='single-qubit operation'):
        ctrl_decomp_zyz(target, control_wires)

def test_qsc_noobs_r2_ctrl_decomp_bisect_error_multiwire_target_s5_9():
    """Test ctrl_decomp_bisect raises ValueError for multi-wire target."""
    U2 = np.eye(4, dtype=complex)
    target = qp.QubitUnitary(U2, wires=[0, 1])
    control_wires = Wires([2])
    with pytest.raises(ValueError, match='single-qubit operation'):
        ctrl_decomp_bisect(target, control_wires)

def test_qsc_noobs_r2_mcx_conditions_s5_10():
    """Test MCX condition functions with boundary values."""
    assert _mcx_many_workers_condition(num_control_wires=4, num_work_wires=2) == True
    assert _mcx_many_workers_condition(num_control_wires=4, num_work_wires=1) == False
    assert _mcx_many_workers_condition(num_control_wires=3, num_work_wires=1) == True
    assert _mcx_many_workers_condition(num_control_wires=2, num_work_wires=0) == False
    assert _mcx_two_workers_condition(num_control_wires=4, num_work_wires=2) == True
    assert _mcx_two_workers_condition(num_control_wires=4, num_work_wires=1) == True
    assert _mcx_two_workers_condition(num_control_wires=6, num_work_wires=1) == False
    assert _mcx_two_workers_condition(num_control_wires=3, num_work_wires=0) == False
    assert _mcx_one_worker_condition(num_control_wires=4, num_work_wires=1) == True
    assert _mcx_one_worker_condition(num_control_wires=4, num_work_wires=2) == False
    assert _mcx_one_worker_condition(num_control_wires=2, num_work_wires=1) == False

def test_qsc_noobs_r2_mcx_resources_s5_11():
    """Test MCX resource functions return correct structures."""
    res = _mcx_many_workers_resource(num_control_wires=4, work_wire_type='borrowed', num_work_wires=2)
    assert qp.Toffoli in res
    assert res[qp.Toffoli] == 8
    res2 = _mcx_two_workers_resource(num_control_wires=4, work_wire_type='zeroed')
    assert qp.Toffoli in res2
    assert qp.X in res2
    res3 = _mcx_one_worker_resource(num_control_wires=4, work_wire_type='borrowed')
    assert qp.Toffoli in res3
    assert qp.X in res3

def test_qsc_noobs_r2_decompose_mcx_no_worker_resource_s5_12():
    """Test _decompose_mcx_no_worker_resource for even and odd control counts."""
    res_even = _decompose_mcx_no_worker_resource(num_control_wires=4)
    assert qp.Hadamard in res_even
    assert res_even[qp.Hadamard] == 2
    res_odd = _decompose_mcx_no_worker_resource(num_control_wires=3)
    assert qp.Hadamard in res_odd
    assert len(res_odd) == 6
