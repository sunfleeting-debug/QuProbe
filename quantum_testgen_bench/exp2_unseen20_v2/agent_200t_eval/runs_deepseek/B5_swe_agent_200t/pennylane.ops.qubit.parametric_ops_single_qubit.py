"""Unit tests for pennylane.ops.qubit.parametric_ops_single_qubit."""

import numpy as np
import pytest
import scipy as sp

import pennylane as qp
from pennylane import numpy as pnp
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit import parametric_ops_single_qubit as mod
from pennylane.ops.qubit.parametric_ops_single_qubit import (
    RX,
    RY,
    RZ,
    PhaseShift,
    Rot,
    U1,
    U2,
    U3,
    _can_replace,
    stack_last,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def circuit_matrix(ops, wire_order=None):
    """Return the unitary implemented by a list of operations in circuit order.

    ``ops[0]`` is applied first, so the resulting matrix is
    ``ops[-1].matrix() @ ... @ ops[0].matrix()``.
    """
    mat = np.eye(1, dtype=complex)
    for op in ops:
        om = op.matrix(wire_order=wire_order) if wire_order is not None else op.matrix()
        if om.shape == (1, 1):
            mat = om[0, 0] * mat
        else:
            if mat.shape == (1, 1):
                mat = om * mat[0, 0]
            else:
                mat = om @ mat
    return mat


def queued_matrix(fn, *args, wire_order=None, **kwargs):
    """Run ``fn`` in a recording queue and return the resulting unitary."""
    with qp.queuing.AnnotatedQueue() as q:
        fn(*args, **kwargs)
    return circuit_matrix(list(q.queue), wire_order=wire_order)


def assert_equal_up_to_global_phase(a, b, atol=1e-8):
    """Assert two unitaries agree up to a global phase."""
    a = np.asarray(a)
    b = np.asarray(b)
    idx = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    phase = a[idx] / b[idx]
    assert np.allclose(a, phase * b, atol=atol), f"{a}\n!=\n{phase * b}"


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


class TestCanReplace:
    def test_true_for_close_values(self):
        assert _can_replace(0.0, 0.0)
        assert _can_replace(1e-12, 0.0)
        assert _can_replace(np.pi, np.pi)

    def test_false_for_distant_values(self):
        assert not _can_replace(0.1, 0.0)
        assert not _can_replace(np.pi / 2, 0.0)

    def test_false_when_requires_grad(self):
        x = pnp.array(0.0, requires_grad=True)
        assert not _can_replace(x, 0.0)

    def test_true_when_no_grad(self):
        x = pnp.array(0.0, requires_grad=False)
        assert _can_replace(x, 0.0)

    def test_array_inputs(self):
        assert _can_replace(np.array([0.0, 0.0]), 0.0)
        assert not _can_replace(np.array([0.0, 0.1]), 0.0)


class TestStackLast:
    def test_stacks_along_last_axis(self):
        a = np.array([1.0, 2.0])
        b = np.array([3.0, 4.0])
        res = stack_last([a, b])
        assert res.shape == (2, 2)
        assert np.allclose(res, [[1.0, 3.0], [2.0, 4.0]])

    def test_scalar_inputs(self):
        res = stack_last([1.0, 2.0])
        assert np.allclose(res, [1.0, 2.0])


# ---------------------------------------------------------------------------
# Shared behavior for the single-parameter rotations RX, RY, RZ
# ---------------------------------------------------------------------------


ROTATION_CLASSES = [RX, RY, RZ]


class TestRotationMetadata:
    @pytest.mark.parametrize("cls", ROTATION_CLASSES)
    def test_class_attributes(self, cls):
        assert cls.num_wires == 1
        assert cls.num_params == 1
        assert cls.ndim_params == (0,)
        assert cls.grad_method == "A"
        assert cls.parameter_frequencies == [(1,)]
        assert cls.resource_keys == set()
        assert cls.has_decomposition is False

    @pytest.mark.parametrize("cls", ROTATION_CLASSES)
    def test_resource_params(self, cls):
        op = cls(0.3, wires=0)
        assert op.resource_params == {}

    @pytest.mark.parametrize("cls", ROTATION_CLASSES)
    def test_compute_decomposition_undefined(self, cls):
        with pytest.raises(DecompositionUndefinedError):
            cls.compute_decomposition(0.5, wires=0)

    @pytest.mark.parametrize("cls", ROTATION_CLASSES)
    def test_decomposition_raises(self, cls):
        op = cls(0.5, wires=0)
        with pytest.raises(DecompositionUndefinedError):
            op.decomposition()

    @pytest.mark.parametrize("cls", ROTATION_CLASSES)
    def test_wrong_number_of_wires(self, cls):
        with pytest.raises(ValueError, match="wrong number of wires"):
            cls(0.5, wires=[0, 1])

    @pytest.mark.parametrize("cls", ROTATION_CLASSES)
    def test_id_is_preserved(self, cls):
        op = cls(0.5, wires=0, id="my-id")
        assert op.id == "my-id"

    @pytest.mark.parametrize("cls", ROTATION_CLASSES)
    def test_label_is_class_name(self, cls):
        assert cls(0.5, wires=0).label() == cls.__name__


class TestRX:
    def test_basis(self):
        assert RX.basis == "X"

    def test_matrix_values(self):
        theta = 0.7
        expected = np.array(
            [
                [np.cos(theta / 2), -1j * np.sin(theta / 2)],
                [-1j * np.sin(theta / 2), np.cos(theta / 2)],
            ]
        )
        assert np.allclose(RX.compute_matrix(theta), expected)
        assert np.allclose(RX(theta, wires=0).matrix(), expected)

    def test_matrix_is_unitary(self):
        mat = RX.compute_matrix(1.234)
        assert np.allclose(mat @ mat.conj().T, np.eye(2))

    def test_matrix_dtype_is_complex(self):
        assert np.iscomplexobj(RX.compute_matrix(0.5))

    def test_matrix_special_angles(self):
        assert np.allclose(RX.compute_matrix(0.0), np.eye(2))
        assert np.allclose(RX.compute_matrix(np.pi), -1j * np.array([[0, 1], [1, 0]]))
        assert np.allclose(RX.compute_matrix(2 * np.pi), -np.eye(2))

    def test_batched_matrix(self):
        thetas = np.array([0.1, 0.2, 0.3])
        mats = RX.compute_matrix(thetas)
        assert mats.shape == (3, 2, 2)
        for i, t in enumerate(thetas):
            assert np.allclose(mats[i], RX.compute_matrix(t))

    def test_sparse_matrix(self):
        theta = 0.7
        sm = RX.compute_sparse_matrix(theta)
        assert sp.sparse.issparse(sm)
        assert np.allclose(sm.toarray(), RX.compute_matrix(theta))

    @pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
    def test_sparse_matrix_formats(self, fmt):
        sm = RX.compute_sparse_matrix(0.7, format=fmt)
        assert sm.format == fmt
        assert np.allclose(sm.toarray(), RX.compute_matrix(0.7))

    def test_generator(self):
        op = RX(0.5, wires=2)
        gen = op.generator()
        assert np.allclose(gen.matrix(wire_order=[2]), -0.5 * qp.PauliX(2).matrix())

    def test_adjoint(self):
        op = RX(0.5, wires=0)
        adj = op.adjoint()
        assert isinstance(adj, RX)
        assert np.allclose(adj.data[0], -0.5)
        assert np.allclose(adj.matrix(), op.matrix().conj().T)

    def test_pow(self):
        op = RX(0.5, wires=0)
        res = op.pow(2)
        assert len(res) == 1
        assert isinstance(res[0], RX)
        assert np.allclose(res[0].data[0], 1.0)
        assert np.allclose(res[0].matrix(), op.matrix() @ op.matrix())

    def test_pow_fractional(self):
        op = RX(0.5, wires=0)
        res = op.pow(0.5)
        assert np.allclose(res[0].data[0], 0.25)

    def test_controlled(self):
        op = RX(0.5, wires=1)
        ctrl = op._controlled([0])
        assert isinstance(ctrl, qp.CRX)
        assert ctrl.wires == qp.wires.Wires([0, 1])
        assert np.allclose(ctrl.data[0], 0.5)

    def test_simplify_identity(self):
        for angle in (0.0, 4 * np.pi, -4 * np.pi, 8 * np.pi):
            res = RX(angle, wires=0).simplify()
            assert isinstance(res, qp.Identity)
            assert res.wires == qp.wires.Wires([0])

    def test_simplify_reduces_modulo(self):
        res = RX(4 * np.pi + 0.3, wires=0).simplify()
        assert isinstance(res, RX)
        assert np.allclose(res.data[0], 0.3)

    def test_simplify_keeps_nonzero(self):
        res = RX(0.3, wires=0).simplify()
        assert isinstance(res, RX)
        assert np.allclose(res.data[0], 0.3)

    def test_simplify_does_not_replace_trainable(self):
        x = pnp.array(0.0, requires_grad=True)
        res = RX(x, wires=0).simplify()
        assert isinstance(res, RX)

    def test_single_qubit_rot_angles(self):
        op = RX(0.5, wires=0)
        angles = op.single_qubit_rot_angles()
        assert len(angles) == 3
        assert np.allclose(angles, [np.pi / 2, 0.5, -np.pi / 2])
        # RZ(-pi/2) RY(theta) RZ(pi/2) == RX(theta)
        recon = (
            qp.RZ(-np.pi / 2, wires=0).matrix()
            @ qp.RY(0.5, wires=0).matrix()
            @ qp.RZ(np.pi / 2, wires=0).matrix()
        )
        assert np.allclose(recon, op.matrix())

    def test_single_qubit_rot_angles_batched(self):
        op = RX(np.array([0.1, 0.2]), wires=0)
        angles = op.single_qubit_rot_angles()
        assert np.allclose(angles[0], [np.pi / 2, np.pi / 2])
        assert np.allclose(angles[1], [0.1, 0.2])
        assert np.allclose(angles[2], [-np.pi / 2, -np.pi / 2])


class TestRY:
    def test_basis(self):
        assert RY.basis == "Y"

    def test_matrix_values(self):
        theta = 0.7
        expected = np.array(
            [
                [np.cos(theta / 2), -np.sin(theta / 2)],
                [np.sin(theta / 2), np.cos(theta / 2)],
            ]
        )
        assert np.allclose(RY.compute_matrix(theta), expected)
        assert np.allclose(RY(theta, wires=0).matrix(), expected)

    def test_matrix_is_unitary(self):
        mat = RY.compute_matrix(1.234)
        assert np.allclose(mat @ mat.conj().T, np.eye(2))

    def test_matrix_special_angles(self):
        assert np.allclose(RY.compute_matrix(0.0), np.eye(2))
        assert np.allclose(RY.compute_matrix(np.pi), -1j * np.array([[0, -1j], [1j, 0]]))

    def test_batched_matrix(self):
        thetas = np.array([0.1, 0.2])
        mats = RY.compute_matrix(thetas)
        assert mats.shape == (2, 2, 2)
        for i, t in enumerate(thetas):
            assert np.allclose(mats[i], RY.compute_matrix(t))

    def test_sparse_matrix(self):
        theta = 0.7
        sm = RY.compute_sparse_matrix(theta)
        assert sp.sparse.issparse(sm)
        assert np.allclose(sm.toarray(), RY.compute_matrix(theta))

    def test_generator(self):
        op = RY(0.5, wires=2)
        gen = op.generator()
        assert np.allclose(gen.matrix(wire_order=[2]), -0.5 * qp.PauliY(2).matrix())

    def test_adjoint(self):
        op = RY(0.5, wires=0)
        adj = op.adjoint()
        assert isinstance(adj, RY)
        assert np.allclose(adj.data[0], -0.5)
        assert np.allclose(adj.matrix(), op.matrix().conj().T)

    def test_pow(self):
        op = RY(0.5, wires=0)
        res = op.pow(3)
        assert len(res) == 1
        assert isinstance(res[0], RY)
        assert np.allclose(res[0].data[0], 1.5)

    def test_controlled(self):
        op = RY(0.5, wires=1)
        ctrl = op._controlled([0])
        assert isinstance(ctrl, qp.CRY)
        assert ctrl.wires == qp.wires.Wires([0, 1])

    def test_simplify_identity(self):
        res = RY(4 * np.pi, wires=0).simplify()
        assert isinstance(res, qp.Identity)

    def test_simplify_reduces_modulo(self):
        res = RY(4 * np.pi + 0.3, wires=0).simplify()
        assert isinstance(res, RY)
        assert np.allclose(res.data[0], 0.3)

    def test_simplify_does_not_replace_trainable(self):
        x = pnp.array(0.0, requires_grad=True)
        assert isinstance(RY(x, wires=0).simplify(), RY)

    def test_single_qubit_rot_angles(self):
        op = RY(0.5, wires=0)
        assert np.allclose(op.single_qubit_rot_angles(), [0.0, 0.5, 0.0])


class TestRZ:
    def test_basis(self):
        assert RZ.basis == "Z"

    def test_matrix_values(self):
        theta = 0.7
        expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        assert np.allclose(RZ.compute_matrix(theta), expected)
        assert np.allclose(RZ(theta, wires=0).matrix(), expected)

    def test_matrix_is_unitary(self):
        mat = RZ.compute_matrix(1.234)
        assert np.allclose(mat @ mat.conj().T, np.eye(2))

    def test_matrix_special_angles(self):
        assert np.allclose(RZ.compute_matrix(0.0), np.eye(2))
        assert np.allclose(RZ.compute_matrix(np.pi), -1j * np.diag([1, -1]))

    def test_batched_matrix(self):
        thetas = np.array([0.1, 0.2])
        mats = RZ.compute_matrix(thetas)
        assert mats.shape == (2, 2, 2)
        for i, t in enumerate(thetas):
            assert np.allclose(mats[i], RZ.compute_matrix(t))

    def test_sparse_matrix(self):
        theta = 0.7
        sm = RZ.compute_sparse_matrix(theta)
        assert sp.sparse.issparse(sm)
        assert np.allclose(sm.toarray(), RZ.compute_matrix(theta))

    def test_eigvals_scalar(self):
        theta = 0.7
        expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        assert np.allclose(RZ.compute_eigvals(theta), expected)
        assert np.allclose(RZ.compute_eigvals(theta), np.diag(RZ.compute_matrix(theta)))

    def test_eigvals_batched(self):
        thetas = np.array([0.1, 0.2])
        ev = RZ.compute_eigvals(thetas)
        assert ev.shape == (2, 2)
        for i, t in enumerate(thetas):
            assert np.allclose(ev[i], RZ.compute_eigvals(t))

    def test_generator(self):
        op = RZ(0.5, wires=2)
        gen = op.generator()
        assert np.allclose(gen.matrix(wire_order=[2]), -0.5 * qp.PauliZ(2).matrix())

    def test_adjoint(self):
        op = RZ(0.5, wires=0)
        adj = op.adjoint()
        assert isinstance(adj, RZ)
        assert np.allclose(adj.data[0], -0.5)
        assert np.allclose(adj.matrix(), op.matrix().conj().T)

    def test_pow(self):
        op = RZ(0.5, wires=0)
        res = op.pow(2)
        assert len(res) == 1
        assert isinstance(res[0], RZ)
        assert np.allclose(res[0].data[0], 1.0)

    def test_controlled(self):
        op = RZ(0.5, wires=1)
        ctrl = op._controlled([0])
        assert isinstance(ctrl, qp.CRZ)
        assert ctrl.wires == qp.wires.Wires([0, 1])

    def test_simplify_identity(self):
        res = RZ(4 * np.pi, wires=0).simplify()
        assert isinstance(res, qp.Identity)

    def test_simplify_reduces_modulo(self):
        res = RZ(4 * np.pi + 0.3, wires=0).simplify()
        assert isinstance(res, RZ)
        assert np.allclose(res.data[0], 0.3)

    def test_simplify_does_not_replace_trainable(self):
        x = pnp.array(0.0, requires_grad=True)
        assert isinstance(RZ(x, wires=0).simplify(), RZ)

    def test_single_qubit_rot_angles(self):
        op = RZ(0.5, wires=0)
        assert np.allclose(op.single_qubit_rot_angles(), [0.5, 0.0, 0.0])


# ---------------------------------------------------------------------------
# PhaseShift
# ---------------------------------------------------------------------------


class TestPhaseShift:
    def test_metadata(self):
        assert PhaseShift.num_wires == 1
        assert PhaseShift.num_params == 1
        assert PhaseShift.ndim_params == (0,)
        assert PhaseShift.basis == "Z"
        assert PhaseShift.grad_method == "A"
        assert PhaseShift.parameter_frequencies == [(1,)]
        assert PhaseShift.resource_keys == set()
        assert PhaseShift(0.5, wires=0).resource_params == {}

    def test_matrix_values(self):
        phi = 0.7
        expected = np.diag([1.0, np.exp(1j * phi)])
        assert np.allclose(PhaseShift.compute_matrix(phi), expected)
        assert np.allclose(PhaseShift(phi, wires=0).matrix(), expected)

    def test_matrix_is_unitary(self):
        mat = PhaseShift.compute_matrix(1.234)
        assert np.allclose(mat @ mat.conj().T, np.eye(2))

    def test_matrix_special_angles(self):
        assert np.allclose(PhaseShift.compute_matrix(0.0), np.eye(2))
        assert np.allclose(PhaseShift.compute_matrix(np.pi), np.diag([1, -1]))

    def test_batched_matrix(self):
        phis = np.array([0.1, 0.2])
        mats = PhaseShift.compute_matrix(phis)
        assert mats.shape == (2, 2, 2)
        for i, p in enumerate(phis):
            assert np.allclose(mats[i], PhaseShift.compute_matrix(p))

    def test_eigvals_scalar(self):
        phi = 0.7
        expected = np.array([1.0, np.exp(1j * phi)])
        assert np.allclose(PhaseShift.compute_eigvals(phi), expected)
        assert np.allclose(PhaseShift.compute_eigvals(phi), np.diag(PhaseShift.compute_matrix(phi)))

    def test_eigvals_batched(self):
        phis = np.array([0.1, 0.2])
        ev = PhaseShift.compute_eigvals(phis)
        assert ev.shape == (2, 2)
        for i, p in enumerate(phis):
            assert np.allclose(ev[i], PhaseShift.compute_eigvals(p))

    def test_generator(self):
        op = PhaseShift(0.5, wires=2)
        gen = op.generator()
        assert isinstance(gen, qp.Projector)
        assert np.allclose(gen.matrix(), np.array([[0, 0], [0, 1]]))

    def test_label_default(self):
        assert PhaseShift(0.5, wires=0).label() == "Rϕ"

    def test_label_with_decimals(self):
        assert PhaseShift(0.5, wires=0).label(decimals=2) == "Rϕ\n(0.50)"

    def test_label_with_base_label(self):
        assert PhaseShift(0.5, wires=0).label(base_label="X") == "X"

    def test_label_with_cache(self):
        op = PhaseShift(0.5, wires=0)
        cache = {}
        assert op.label(decimals=2, cache=cache) == "Rϕ\n(0.50)"
        assert op.label(decimals=2, cache=cache) == "Rϕ\n(0.50)"

    def test_compute_decomposition(self):
        phi = 0.7
        decomp = PhaseShift.compute_decomposition(phi, wires=0)
        assert len(decomp) == 2
        assert isinstance(decomp[0], RZ)
        assert isinstance(decomp[1], qp.GlobalPhase)
        assert np.allclose(decomp[0].data[0], phi)
        assert np.allclose(decomp[1].data[0], -phi / 2)
        assert np.allclose(circuit_matrix(decomp), PhaseShift(phi, wires=0).matrix())

    def test_decomposition_method(self):
        op = PhaseShift(0.7, wires=0)
        assert op.has_decomposition
        assert np.allclose(circuit_matrix(op.decomposition()), op.matrix())

    def test_adjoint(self):
        op = PhaseShift(0.5, wires=0)
        adj = op.adjoint()
        assert isinstance(adj, PhaseShift)
        assert np.allclose(adj.data[0], -0.5)
        assert np.allclose(adj.matrix(), op.matrix().conj().T)

    def test_pow(self):
        op = PhaseShift(0.5, wires=0)
        res = op.pow(2)
        assert len(res) == 1
        assert isinstance(res[0], PhaseShift)
        assert np.allclose(res[0].data[0], 1.0)

    def test_controlled(self):
        op = PhaseShift(0.5, wires=1)
        ctrl = op._controlled([0])
        assert isinstance(ctrl, qp.ControlledPhaseShift)
        assert ctrl.wires == qp.wires.Wires([0, 1])

    def test_simplify_identity(self):
        for angle in (0.0, 2 * np.pi, -2 * np.pi, 4 * np.pi):
            res = PhaseShift(angle, wires=0).simplify()
            assert isinstance(res, qp.Identity)

    def test_simplify_reduces_modulo(self):
        res = PhaseShift(2 * np.pi + 0.3, wires=0).simplify()
        assert isinstance(res, PhaseShift)
        assert np.allclose(res.data[0], 0.3)

    def test_simplify_does_not_replace_trainable(self):
        x = pnp.array(0.0, requires_grad=True)
        assert isinstance(PhaseShift(x, wires=0).simplify(), PhaseShift)

    def test_single_qubit_rot_angles(self):
        op = PhaseShift(0.5, wires=0)
        assert np.allclose(op.single_qubit_rot_angles(), [0.5, 0.0, 0.0])

    def test_wrong_number_of_wires(self):
        with pytest.raises(ValueError, match="wrong number of wires"):
            PhaseShift(0.5, wires=[0, 1])


# ---------------------------------------------------------------------------
# Rot
# ---------------------------------------------------------------------------


class TestRot:
    def test_metadata(self):
        assert Rot.num_wires == 1
        assert Rot.num_params == 3
        assert Rot.ndim_params == (0, 0, 0)
        assert Rot.grad_method == "A"
        assert Rot.parameter_frequencies == [(1,), (1,), (1,)]
        assert Rot.resource_keys == set()
        assert Rot(0.1, 0.2, 0.3, wires=0).resource_params == {}
        assert Rot(0.1, 0.2, 0.3, wires=0).label() == "Rot"

    def test_matrix_values(self):
        phi, theta, omega = 0.1, 0.2, 0.3
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array(
            [
                [np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s],
                [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c],
            ]
        )
        assert np.allclose(Rot.compute_matrix(phi, theta, omega), expected)
        assert np.allclose(Rot(phi, theta, omega, wires=0).matrix(), expected)

    def test_matrix_is_unitary(self):
        mat = Rot.compute_matrix(0.4, 1.1, -0.7)
        assert np.allclose(mat @ mat.conj().T, np.eye(2))

    def test_matrix_matches_rz_ry_rz_product(self):
        phi, theta, omega = 0.4, 1.1, -0.7
        expected = (
            RZ.compute_matrix(omega) @ RY.compute_matrix(theta) @ RZ.compute_matrix(phi)
        )
        assert np.allclose(Rot.compute_matrix(phi, theta, omega), expected)

    def test_matrix_identity(self):
        assert np.allclose(Rot.compute_matrix(0, 0, 0), np.eye(2))

    def test_batched_matrix(self):
        p = np.array([0.1, 0.2])
        mats = Rot.compute_matrix(p, p, p)
        assert mats.shape == (2, 2, 2)
        for i in range(2):
            assert np.allclose(mats[i], Rot.compute_matrix(p[i], p[i], p[i]))

    def test_compute_decomposition(self):
        phi, theta, omega = 0.1, 0.2, 0.3
        decomp = Rot.compute_decomposition(phi, theta, omega, wires=0)
        assert len(decomp) == 3
        assert isinstance(decomp[0], RZ)
        assert isinstance(decomp[1], RY)
        assert isinstance(decomp[2], RZ)
        assert np.allclose(decomp[0].data[0], phi)
        assert np.allclose(decomp[1].data[0], theta)
        assert np.allclose(decomp[2].data[0], omega)
        assert np.allclose(
            circuit_matrix(decomp), Rot(phi, theta, omega, wires=0).matrix()
        )

    def test_decomposition_method(self):
        op = Rot(0.1, 0.2, 0.3, wires=0)
        assert op.has_decomposition
        assert np.allclose(circuit_matrix(op.decomposition()), op.matrix())

    def test_adjoint(self):
        op = Rot(0.1, 0.2, 0.3, wires=0)
        adj = op.adjoint()
        assert isinstance(adj, Rot)
        assert np.allclose(adj.data, [-0.3, -0.2, -0.1])
        assert np.allclose(adj.matrix(), op.matrix().conj().T)

    def test_controlled(self):
        op = Rot(0.1, 0.2, 0.3, wires=1)
        ctrl = op._controlled([0])
        assert isinstance(ctrl, qp.CRot)
        assert ctrl.wires == qp.wires.Wires([0, 1])

    def test_single_qubit_rot_angles(self):
        op = Rot(0.1, 0.2, 0.3, wires=0)
        assert np.allclose(op.single_qubit_rot_angles(), [0.1, 0.2, 0.3])

    def test_simplify_identity(self):
        res = Rot(0.0, 0.0, 0.0, wires=0).simplify()
        assert isinstance(res, qp.Identity)
        res = Rot(4 * np.pi, 4 * np.pi, 4 * np.pi, wires=0).simplify()
        assert isinstance(res, qp.Identity)

    def test_simplify_to_rx(self):
        res = Rot(np.pi / 2, 0.3, 7 * np.pi / 2, wires=0).simplify()
        assert isinstance(res, RX)
        assert np.allclose(res.data[0], 0.3)
        assert np.allclose(res.matrix(), Rot(np.pi / 2, 0.3, 7 * np.pi / 2, wires=0).matrix())

    def test_simplify_to_ry(self):
        res = Rot(0.0, 0.3, 0.0, wires=0).simplify()
        assert isinstance(res, RY)
        assert np.allclose(res.data[0], 0.3)

    def test_simplify_to_rz(self):
        res = Rot(0.1, 0.0, 0.2, wires=0).simplify()
        assert isinstance(res, RZ)
        assert np.allclose(res.data[0], 0.3)
        assert np.allclose(res.matrix(), Rot(0.1, 0.0, 0.2, wires=0).matrix())

    def test_simplify_to_hadamard(self):
        res = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
        assert isinstance(res, qp.Hadamard)
        assert_equal_up_to_global_phase(
            res.matrix(), Rot(np.pi, np.pi / 2, 0.0, wires=0).matrix()
        )

    def test_simplify_generic_reduces_modulo(self):
        res = Rot(4 * np.pi + 0.1, 4 * np.pi + 0.2, 4 * np.pi + 0.3, wires=0).simplify()
        assert isinstance(res, Rot)
        assert np.allclose(res.data, [0.1, 0.2, 0.3])

    def test_simplify_does_not_replace_trainable(self):
        x = pnp.array(0.0, requires_grad=True)
        res = Rot(x, x, x, wires=0).simplify()
        assert isinstance(res, Rot)

    def test_wrong_number_of_wires(self):
        with pytest.raises(ValueError, match="wrong number of wires"):
            Rot(0.1, 0.2, 0.3, wires=[0, 1])


# ---------------------------------------------------------------------------
# U1
# ---------------------------------------------------------------------------


class TestU1:
    def test_metadata(self):
        assert U1.num_wires == 1
        assert U1.num_params == 1
        assert U1.ndim_params == (0,)
        assert U1.grad_method == "A"
        assert U1.parameter_frequencies == [(1,)]
        assert U1.resource_keys == set()
        assert U1(0.5, wires=0).resource_params == {}
        assert U1(0.5, wires=0).label() == "U1"

    def test_matrix_values(self):
        phi = 0.7
        expected = np.diag([1.0, np.exp(1j * phi)])
        assert np.allclose(U1.compute_matrix(phi), expected)
        assert np.allclose(U1(phi, wires=0).matrix(), expected)

    def test_matrix_equals_phaseshift(self):
        for phi in (0.0, 0.3, np.pi, -1.2):
            assert np.allclose(U1.compute_matrix(phi), PhaseShift.compute_matrix(phi))

    def test_matrix_is_unitary(self):
        mat = U1.compute_matrix(1.234)
        assert np.allclose(mat @ mat.conj().T, np.eye(2))

    def test_batched_matrix(self):
        phis = np.array([0.1, 0.2])
        mats = U1.compute_matrix(phis)
        assert mats.shape == (2, 2, 2)
        for i, p in enumerate(phis):
            assert np.allclose(mats[i], U1.compute_matrix(p))

    def test_generator(self):
        op = U1(0.5, wires=2)
        gen = op.generator()
        assert isinstance(gen, qp.Projector)
        assert np.allclose(gen.matrix(), np.array([[0, 0], [0, 1]]))

    def test_compute_decomposition(self):
        phi = 0.7
        decomp = U1.compute_decomposition(phi, wires=0)
        assert len(decomp) == 1
        assert isinstance(decomp[0], PhaseShift)
        assert np.allclose(decomp[0].data[0], phi)
        assert np.allclose(circuit_matrix(decomp), U1(phi, wires=0).matrix())

    def test_decomposition_method(self):
        op = U1(0.7, wires=0)
        assert op.has_decomposition
        assert np.allclose(circuit_matrix(op.decomposition()), op.matrix())

    def test_adjoint(self):
        op = U1(0.5, wires=0)
        adj = op.adjoint()
        assert isinstance(adj, U1)
        assert np.allclose(adj.data[0], -0.5)
        assert np.allclose(adj.matrix(), op.matrix().conj().T)

    def test_pow(self):
        op = U1(0.5, wires=0)
        res = op.pow(2)
        assert len(res) == 1
        assert isinstance(res[0], U1)
        assert np.allclose(res[0].data[0], 1.0)

    def test_simplify_identity(self):
        for angle in (0.0, 2 * np.pi, -2 * np.pi):
            res = U1(angle, wires=0).simplify()
            assert isinstance(res, qp.Identity)

    def test_simplify_reduces_modulo(self):
        res = U1(2 * np.pi + 0.3, wires=0).simplify()
        assert isinstance(res, U1)
        assert np.allclose(res.data[0], 0.3)

    def test_simplify_does_not_replace_trainable(self):
        x = pnp.array(0.0, requires_grad=True)
        assert isinstance(U1(x, wires=0).simplify(), U1)

    def test_wrong_number_of_wires(self):
        with pytest.raises(ValueError, match="wrong number of wires"):
            U1(0.5, wires=[0, 1])


# ---------------------------------------------------------------------------
# U2
# ---------------------------------------------------------------------------


class TestU2:
    def test_metadata(self):
        assert U2.num_wires == 1
        assert U2.num_params == 2
        assert U2.ndim_params == (0, 0)
        assert U2.grad_method == "A"
        assert U2.parameter_frequencies == [(1,), (1,)]
        assert U2.resource_keys == set()
        assert U2(0.1, 0.2, wires=0).resource_params == {}
        assert U2(0.1, 0.2, wires=0).label() == "U2"

    def test_matrix_values(self):
        phi, delta = 0.1, 0.2
        expected = np.array(
            [
                [1.0, -np.exp(1j * delta)],
                [np.exp(1j * phi), np.exp(1j * (phi + delta))],
            ]
        ) / np.sqrt(2)
        assert np.allclose(U2.compute_matrix(phi, delta), expected)
        assert np.allclose(U2(phi, delta, wires=0).matrix(), expected)

    def test_matrix_is_unitary(self):
        mat = U2.compute_matrix(0.4, 1.1)
        assert np.allclose(mat @ mat.conj().T, np.eye(2))

    def test_matrix_zero_angles(self):
        expected = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)
        assert np.allclose(U2.compute_matrix(0.0, 0.0), expected)

    def test_batched_matrix(self):
        p = np.array([0.1, 0.2])
        mats = U2.compute_matrix(p, p)
        assert mats.shape == (2, 2, 2)
        for i in range(2):
            assert np.allclose(mats[i], U2.compute_matrix(p[i], p[i]))

    def test_compute_decomposition(self):
        phi, delta = 0.7, 0.3
        decomp = U2.compute_decomposition(phi, delta, wires=0)
        assert len(decomp) == 3
        assert isinstance(decomp[0], Rot)
        assert isinstance(decomp[1], PhaseShift)
        assert isinstance(decomp[2], PhaseShift)
        assert np.allclose(decomp[0].data, [delta, np.pi / 2, -delta])
        assert np.allclose(decomp[1].data[0], delta)
        assert np.allclose(decomp[2].data[0], phi)
        assert np.allclose(circuit_matrix(decomp), U2(phi, delta, wires=0).matrix())

    def test_decomposition_method(self):
        op = U2(0.7, 0.3, wires=0)
        assert op.has_decomposition
        assert np.allclose(circuit_matrix(op.decomposition()), op.matrix())

    def test_adjoint(self):
        phi, delta = 0.4, 1.1
        op = U2(phi, delta, wires=0)
        adj = op.adjoint()
        assert isinstance(adj, U2)
        assert np.allclose(adj.data[0], (np.pi - delta) % (2 * np.pi))
        assert np.allclose(adj.data[1], (np.pi - phi) % (2 * np.pi))
        assert np.allclose(adj.matrix(), op.matrix().conj().T)

    def test_simplify_to_ry(self):
        res = U2(0.0, 0.0, wires=0).simplify()
        assert isinstance(res, RY)
        assert np.allclose(res.data[0], np.pi / 2)
        assert np.allclose(res.matrix(), U2(0.0, 0.0, wires=0).matrix())

    def test_simplify_to_rx_branch_one(self):
        res = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
        assert isinstance(res, RX)
        assert np.allclose(res.data[0], np.pi / 2)
        assert np.allclose(res.matrix(), U2(3 * np.pi / 2, np.pi / 2, wires=0).matrix())

    def test_simplify_to_rx_branch_two(self):
        res = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
        assert isinstance(res, RX)
        assert np.allclose(res.data[0], 3 * np.pi / 2)
        assert_equal_up_to_global_phase(
            res.matrix(), U2(np.pi / 2, 3 * np.pi / 2, wires=0).matrix()
        )

    def test_simplify_generic_reduces_modulo(self):
        res = U2(2 * np.pi + 0.1, 2 * np.pi + 0.2, wires=0).simplify()
        assert isinstance(res, U2)
        assert np.allclose(res.data, [0.1, 0.2])

    def test_simplify_does_not_replace_trainable(self):
        x = pnp.array(0.0, requires_grad=True)
        assert isinstance(U2(x, x, wires=0).simplify(), U2)

    def test_wrong_number_of_wires(self):
        with pytest.raises(ValueError, match="wrong number of wires"):
            U2(0.1, 0.2, wires=[0, 1])


# ---------------------------------------------------------------------------
# U3
# ---------------------------------------------------------------------------


class TestU3:
    def test_metadata(self):
        assert U3.num_wires == 1
        assert U3.num_params == 3
        assert U3.ndim_params == (0, 0, 0)
        assert U3.grad_method == "A"
        assert U3.parameter_frequencies == [(1,), (1,), (1,)]
        assert U3.resource_keys == set()
        assert U3(0.1, 0.2, 0.3, wires=0).resource_params == {}
        assert U3(0.1, 0.2, 0.3, wires=0).label() == "U3"

    def test_matrix_values(self):
        theta, phi, delta = 0.1, 0.2, 0.3
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array(
            [
                [c, -s * np.exp(1j * delta)],
                [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))],
            ]
        )
        assert np.allclose(U3.compute_matrix(theta, phi, delta), expected)
        assert np.allclose(U3(theta, phi, delta, wires=0).matrix(), expected)

    def test_matrix_is_unitary(self):
        mat = U3.compute_matrix(0.4, 1.1, -0.7)
        assert np.allclose(mat @ mat.conj().T, np.eye(2))

    def test_matrix_zero_angles(self):
        assert np.allclose(U3.compute_matrix(0.0, 0.0, 0.0), np.eye(2))

    def test_batched_matrix(self):
        p = np.array([0.1, 0.2])
        mats = U3.compute_matrix(p, p, p)
        assert mats.shape == (2, 2, 2)
        for i in range(2):
            assert np.allclose(mats[i], U3.compute_matrix(p[i], p[i], p[i]))

    def test_compute_decomposition(self):
        theta, phi, delta = 0.5, 0.7, 0.3
        decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
        assert len(decomp) == 3
        assert isinstance(decomp[0], Rot)
        assert isinstance(decomp[1], PhaseShift)
        assert isinstance(decomp[2], PhaseShift)
        assert np.allclose(decomp[0].data, [delta, theta, -delta])
        assert np.allclose(decomp[1].data[0], delta)
        assert np.allclose(decomp[2].data[0], phi)
        assert np.allclose(
            circuit_matrix(decomp), U3(theta, phi, delta, wires=0).matrix()
        )

    def test_decomposition_method(self):
        op = U3(0.5, 0.7, 0.3, wires=0)
        assert op.has_decomposition
        assert np.allclose(circuit_matrix(op.decomposition()), op.matrix())

    def test_adjoint(self):
        theta, phi, delta = 0.4, 1.1, 0.7
        op = U3(theta, phi, delta, wires=0)
        adj = op.adjoint()
        assert isinstance(adj, U3)
        assert np.allclose(adj.data[0], theta)
        assert np.allclose(adj.data[1], (np.pi - delta) % (2 * np.pi))
        assert np.allclose(adj.data[2], (np.pi - phi) % (2 * np.pi))
        assert np.allclose(adj.matrix(), op.matrix().conj().T)

    def test_simplify_identity(self):
        res = U3(0.0, 0.0, 0.0, wires=0).simplify()
        assert isinstance(res, qp.Identity)

    def test_simplify_to_phaseshift(self):
        res = U3(0.0, 0.3, 0.0, wires=0).simplify()
        assert isinstance(res, PhaseShift)
        assert np.allclose(res.data[0], 0.3)
        assert np.allclose(res.matrix(), U3(0.0, 0.3, 0.0, wires=0).matrix())

    def test_simplify_to_rx(self):
        res = U3(0.5, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
        assert isinstance(res, RX)
        assert np.allclose(res.data[0], 0.5)
        assert np.allclose(
            res.matrix(), U3(0.5, 3 * np.pi / 2, np.pi / 2, wires=0).matrix()
        )

    def test_simplify_to_ry(self):
        res = U3(0.5, 0.0, 0.0, wires=0).simplify()
        assert isinstance(res, RY)
        assert np.allclose(res.data[0], 0.5)
        assert np.allclose(res.matrix(), U3(0.5, 0.0, 0.0, wires=0).matrix())

    def test_simplify_generic_reduces_modulo(self):
        res = U3(4 * np.pi + 0.1, 2 * np.pi + 0.2, 2 * np.pi + 0.3, wires=0).simplify()
        assert isinstance(res, U3)
        assert np.allclose(res.data, [0.1, 0.2, 0.3])

    def test_simplify_does_not_replace_trainable(self):
        x = pnp.array(0.0, requires_grad=True)
        assert isinstance(U3(x, x, x, wires=0).simplify(), U3)

    def test_wrong_number_of_wires(self):
        with pytest.raises(ValueError, match="wrong number of wires"):
            U3(0.1, 0.2, 0.3, wires=[0, 1])


# ---------------------------------------------------------------------------
# Decomposition helper functions and resource functions
# ---------------------------------------------------------------------------


class TestResourceFunctions:
    def test_rx_resources(self):
        assert mod._rx_to_rot_resources() == {Rot: 1}
        assert mod._rx_to_rz_ry_resources() == {RZ: 2, RY: 1}
        assert mod._rx_to_ppr_resources() == {qp.decomposition.resource_rep(qp.PauliRot, pauli_word="X"): 1}
        assert len(mod._rx_to_ry_cliff_resources()) == 1
        assert len(mod._rx_to_rz_cliff_resources()) == 1

    def test_ry_resources(self):
        assert mod._ry_to_rot_resources() == {Rot: 1}
        assert mod._ry_to_rz_rx_resources() == {RZ: 2, RX: 1}
        assert mod._ry_to_ppr_resources() == {qp.decomposition.resource_rep(qp.PauliRot, pauli_word="Y"): 1}
        assert len(mod._ry_to_rx_cliff_resources()) == 1
        assert len(mod._ry_to_rz_cliff_resources()) == 1

    def test_rz_resources(self):
        assert mod._rz_to_ps_resources() == {PhaseShift: 1, qp.GlobalPhase: 1}
        assert mod._rz_to_rot_resources() == {Rot: 1}
        assert mod._rz_to_ry_rx_resources() == {RY: 2, RX: 1}
        assert mod._rz_to_ppr_resources() == {qp.decomposition.resource_rep(qp.PauliRot, pauli_word="Z"): 1}
        assert len(mod._rz_to_rx_cliff_resources()) == 1
        assert len(mod._rz_to_ry_cliff_resources()) == 1

    def test_other_resources(self):
        assert mod._phaseshift_to_rz_gp_resources() == {RZ: 1, qp.GlobalPhase: 1}
        assert mod._rot_to_rz_ry_rz_resources() == {RZ: 2, RY: 1}
        assert mod._u1_phaseshift_resources() == {PhaseShift: 1}
        assert mod._u2_phaseshift_rot_resources() == {PhaseShift: 2, Rot: 1}
        assert mod._u3_phaseshift_rot_resources() == {PhaseShift: 2, Rot: 1}

    def test_cphase_to_ppr_resource(self):
        res = mod._cphase_to_ppr_resource(num_control_wires=1)
        assert res == {
            qp.decomposition.resource_rep(qp.PauliRot, pauli_word="Z"): 2,
            qp.decomposition.resource_rep(qp.PauliRot, pauli_word="ZZ"): 1,
            qp.decomposition.resource_rep(qp.GlobalPhase): 1,
        }
        res3 = mod._cphase_to_ppr_resource(num_control_wires=3)
        assert res3[qp.decomposition.resource_rep(qp.PauliRot, pauli_word="Z")] == 4
        assert res3[qp.decomposition.resource_rep(qp.PauliRot, pauli_word="ZZ")] == 6
        assert res3[qp.decomposition.resource_rep(qp.PauliRot, pauli_word="ZZZ")] == 4
        assert res3[qp.decomposition.resource_rep(qp.PauliRot, pauli_word="ZZZZ")] == 1
        assert res3[qp.decomposition.resource_rep(qp.GlobalPhase)] == 1

    @pytest.mark.parametrize(
        "fn,cls",
        [
            (mod._controlled_rx_resource, qp.CRX),
            (mod._controlled_ry_resource, qp.CRY),
            (mod._controlled_rz_resource, qp.CRZ),
            (mod._controlled_rot_resource, qp.CRot),
        ],
    )
    def test_single_control_resources(self, fn, cls):
        res = fn(num_control_wires=1, num_work_wires=0, work_wire_type="borrowed")
        assert res == {cls: 1}

    def test_multi_control_rx_resources(self):
        res = mod._controlled_rx_resource(
            num_control_wires=2, num_work_wires=0, work_wire_type="borrowed"
        )
        assert res[qp.Hadamard] == 2
        assert res[RZ] == 2
        mcx_keys = [k for k in res if getattr(k, "op_type", None) is qp.MultiControlledX]
        assert len(mcx_keys) == 1
        assert res[mcx_keys[0]] == 2

    def test_multi_control_ry_resources(self):
        res = mod._controlled_ry_resource(
            num_control_wires=3, num_work_wires=0, work_wire_type="borrowed"
        )
        assert res[RY] == 2
        mcx_keys = [k for k in res if getattr(k, "op_type", None) is qp.MultiControlledX]
        assert res[mcx_keys[0]] == 2

    def test_multi_control_rz_resources(self):
        res = mod._controlled_rz_resource(
            num_control_wires=2, num_work_wires=0, work_wire_type="borrowed"
        )
        assert res[RZ] == 2
        mcx_keys = [k for k in res if getattr(k, "op_type", None) is qp.MultiControlledX]
        assert res[mcx_keys[0]] == 2

    def test_multi_control_rot_resources(self):
        res = mod._controlled_rot_resource(
            num_control_wires=2, num_work_wires=0, work_wire_type="borrowed"
        )
        assert res[RZ] == 3
        assert res[RY] == 2
        mcx_keys = [k for k in res if getattr(k, "op_type", None) is qp.MultiControlledX]
        assert res[mcx_keys[0]] == 2


class TestDecompositionImplementations:
    @pytest.mark.parametrize(
        "fn,cls,args",
        [
            (mod._rx_to_rot, RX, (0.7,)),
            (mod._rx_to_rz_ry, RX, (0.7,)),
            (mod._ry_to_rot, RY, (0.7,)),
            (mod._ry_to_rz_rx, RY, (0.7,)),
            (mod._rz_to_ps, RZ, (0.7,)),
            (mod._rz_to_rot, RZ, (0.7,)),
            (mod._rz_to_ry_rx, RZ, (0.7,)),
        ],
    )
    def test_rotation_decompositions_match_matrix(self, fn, cls, args):
        mat = queued_matrix(fn, *args, wires=0)
        assert np.allclose(mat, cls(*args, wires=0).matrix())

    @pytest.mark.parametrize(
        "fn,cls",
        [
            (mod._rx_to_ry_cliff, RX),
            (mod._rx_to_rz_cliff, RX),
            (mod._ry_to_rx_cliff, RY),
            (mod._ry_to_rz_cliff, RY),
            (mod._rz_to_rx_cliff, RZ),
            (mod._rz_to_ry_cliff, RZ),
        ],
    )
    def test_clifford_decompositions_match_matrix(self, fn, cls):
        with qp.queuing.AnnotatedQueue() as q:
            fn(0.7, wires=0)
        assert len(q.queue) == 1
        op = q.queue[0]
        assert isinstance(op, qp.ops.op_math.ChangeOpBasis)
        decomp = op.decomposition()
        assert np.allclose(circuit_matrix(decomp), cls(0.7, wires=0).matrix())

    @pytest.mark.parametrize(
        "fn,letter,cls",
        [
            (mod._rx_to_ppr, "X", RX),
            (mod._ry_to_ppr, "Y", RY),
            (mod._rz_to_ppr, "Z", RZ),
        ],
    )
    def test_ppr_decompositions(self, fn, letter, cls):
        with qp.queuing.AnnotatedQueue() as q:
            fn(0.7, wires=0)
        assert len(q.queue) == 1
        op = q.queue[0]
        assert isinstance(op, qp.PauliRot)
        assert op.hyperparameters["pauli_word"] == letter
        assert np.allclose(op.matrix(), cls(0.7, wires=0).matrix())

    def test_phaseshift_to_rz_gp(self):
        mat = queued_matrix(mod._phaseshift_to_rz_gp, 0.7, wires=0)
        assert np.allclose(mat, PhaseShift(0.7, wires=0).matrix())

    def test_u1_phaseshift(self):
        mat = queued_matrix(mod._u1_phaseshift, 0.7, wires=0)
        assert np.allclose(mat, U1(0.7, wires=0).matrix())

    def test_rot_to_rz_ry_rz(self):
        mat = queued_matrix(mod._rot_to_rz_ry_rz, 0.1, 0.2, 0.3, wires=0)
        assert np.allclose(mat, Rot(0.1, 0.2, 0.3, wires=0).matrix())

    def test_u2_phaseshift_rot(self):
        mat = queued_matrix(mod._u2_phaseshift_rot, 0.7, 0.3, wires=0)
        assert np.allclose(mat, U2(0.7, 0.3, wires=0).matrix())

    def test_u3_phaseshift_rot(self):
        mat = queued_matrix(mod._u3_phaseshift_rot, 0.5, 0.7, 0.3, wires=0)
        assert np.allclose(mat, U3(0.5, 0.7, 0.3, wires=0).matrix())

    def test_adjoint_rot(self):
        op = Rot(0.1, 0.2, 0.3, wires=0)
        mat = queued_matrix(mod._adjoint_rot, 0.1, 0.2, 0.3, wires=0)
        assert np.allclose(mat, op.matrix().conj().T)

    def test_adjoint_u2(self):
        op = U2(0.7, 0.3, wires=0)
        mat = queued_matrix(mod._adjoint_u2, 0.7, 0.3, wires=0)
        assert np.allclose(mat, op.matrix().conj().T)

    def test_adjoint_u3(self):
        op = U3(0.5, 0.7, 0.3, wires=0)
        mat = queued_matrix(mod._adjoint_u3, 0.5, 0.7, 0.3, wires=0)
        assert np.allclose(mat, op.matrix().conj().T)


class TestControlledDecompositions:
    @pytest.mark.parametrize(
        "fn,cls,args",
        [
            (mod._controlled_rx_decomp, qp.CRX, (0.7,)),
            (mod._controlled_ry_decomp, qp.CRY, (0.7,)),
            (mod._controlled_rz_decomp, qp.CRZ, (0.7,)),
            (mod._controlled_rot_decomp, qp.CRot, (0.1, 0.2, 0.3)),
        ],
    )
    def test_single_control_wire(self, fn, cls, args):
        with qp.queuing.AnnotatedQueue() as q:
            fn(
                *args,
                wires=[0, 1],
                control_wires=[0],
                work_wires=None,
                work_wire_type="borrowed",
            )
        assert len(q.queue) == 1
        assert isinstance(q.queue[0], cls)

    @pytest.mark.parametrize(
        "fn,target,args",
        [
            (mod._controlled_rx_decomp, RX, (0.7,)),
            (mod._controlled_ry_decomp, RY, (0.7,)),
            (mod._controlled_rz_decomp, RZ, (0.7,)),
            (mod._controlled_rot_decomp, Rot, (0.1, 0.2, 0.3)),
        ],
    )
    def test_multi_control_wires_unitary(self, fn, target, args):
        with qp.queuing.AnnotatedQueue() as q:
            fn(
                *args,
                wires=[0, 1, 2],
                control_wires=[0, 1],
                work_wires=None,
                work_wire_type="borrowed",
            )
        ops = list(q.queue)
        mat = circuit_matrix(ops, wire_order=[0, 1, 2])
        expected = np.eye(8, dtype=complex)
        expected[6:, 6:] = target(*args, wires=2).matrix()
        assert np.allclose(mat, expected)

    def test_cphase_to_ppr_single_control(self):
        theta = 0.7
        with qp.queuing.AnnotatedQueue() as q:
            mod._cphase_to_ppr(theta, wires=[0, 1])
        mat = circuit_matrix(list(q.queue), wire_order=[0, 1])
        expected = qp.ctrl(PhaseShift(theta, wires=1), control=[0]).matrix(
            wire_order=[0, 1]
        )
        assert np.allclose(mat, expected)

    def test_cphase_to_ppr_two_controls(self):
        theta = 0.7
        with qp.queuing.AnnotatedQueue() as q:
            mod._cphase_to_ppr(theta, wires=[0, 1, 2])
        mat = circuit_matrix(list(q.queue), wire_order=[0, 1, 2])
        expected = qp.ctrl(PhaseShift(theta, wires=2), control=[0, 1]).matrix(
            wire_order=[0, 1, 2]
        )
        assert np.allclose(mat, expected)


class TestRegisteredDecompositions:
    @pytest.mark.parametrize(
        "cls,names",
        [
            (RX, ["_rx_to_rot", "_rx_to_rz_ry", "_rx_to_ppr", "_rx_to_ry_cliff", "_rx_to_rz_cliff"]),
            (RY, ["_ry_to_rot", "_ry_to_rz_rx", "_ry_to_ppr", "_ry_to_rx_cliff", "_ry_to_rz_cliff"]),
            (
                RZ,
                [
                    "_rz_to_ps",
                    "_rz_to_rot",
                    "_rz_to_ry_rx",
                    "_rz_to_ppr",
                    "_rz_to_rx_cliff",
                    "_rz_to_ry_cliff",
                ],
            ),
            (PhaseShift, ["_phaseshift_to_rz_gp"]),
            (Rot, ["_rot_to_rz_ry_rz"]),
            (U1, ["_u1_phaseshift"]),
            (U2, ["_u2_phaseshift_rot"]),
            (U3, ["_u3_phaseshift_rot"]),
        ],
    )
    def test_decomposition_rules_registered(self, cls, names):
        registered = [rule.name for rule in qp.list_decomps(cls)]
        assert registered == names

    @pytest.mark.parametrize(
        "key,expected",
        [
            ("Adjoint(RX)", "qjit_compatible_adjoint_rotation"),
            ("Pow(RX)", "qjit_compatible_pow_rotation"),
            ("Adjoint(RY)", "qjit_compatible_adjoint_rotation"),
            ("Pow(RY)", "qjit_compatible_pow_rotation"),
            ("Adjoint(RZ)", "qjit_compatible_adjoint_rotation"),
            ("Pow(RZ)", "qjit_compatible_pow_rotation"),
            ("Adjoint(PhaseShift)", "qjit_compatible_adjoint_rotation"),
            ("Pow(PhaseShift)", "qjit_compatible_pow_rotation"),
            ("Adjoint(U1)", "qjit_compatible_adjoint_rotation"),
            ("Pow(U1)", "qjit_compatible_pow_rotation"),
            ("Adjoint(Rot)", "_adjoint_rot"),
            ("Adjoint(U2)", "_adjoint_u2"),
            ("Adjoint(U3)", "_adjoint_u3"),
        ],
    )
    def test_adjoint_pow_rules(self, key, expected):
        rules = [rule.name for rule in qp.list_decomps(key)]
        assert rules == [expected]

    def test_adjoint_rot_rule_application(self):
        op = qp.adjoint(Rot(0.1, 0.2, 0.3, wires=0))
        decomp = op.decomposition()
        assert len(decomp) == 1
        assert isinstance(decomp[0], Rot)
        assert np.allclose(decomp[0].matrix(), op.matrix())

    def test_adjoint_u2_rule_application(self):
        op = qp.adjoint(U2(0.4, 1.1, wires=0))
        decomp = op.decomposition()
        assert len(decomp) == 1
        assert isinstance(decomp[0], U2)
        assert np.allclose(decomp[0].matrix(), op.matrix())

    def test_adjoint_u3_rule_application(self):
        op = qp.adjoint(U3(0.4, 1.1, 0.7, wires=0))
        decomp = op.decomposition()
        assert len(decomp) == 1
        assert isinstance(decomp[0], U3)
        assert np.allclose(decomp[0].matrix(), op.matrix())

    def test_controlled_rx_rule_zero_control_value(self):
        op = qp.ctrl(RX(0.5, wires=1), control=[0], control_values=[0])
        decomp = op.decomposition()
        # flip_zero_control wraps the decomposition with X gates
        assert isinstance(decomp[0], qp.PauliX)
        assert isinstance(decomp[-1], qp.PauliX)
        mat = circuit_matrix(decomp, wire_order=[0, 1])
        assert np.allclose(mat, op.matrix(wire_order=[0, 1]))

    def test_controlled_rot_rule_zero_control_value(self):
        op = qp.ctrl(Rot(0.1, 0.2, 0.3, wires=1), control=[0], control_values=[0])
        decomp = op.decomposition()
        assert isinstance(decomp[0], qp.PauliX)
        assert isinstance(decomp[-1], qp.PauliX)
        mat = circuit_matrix(decomp, wire_order=[0, 1])
        assert np.allclose(mat, op.matrix(wire_order=[0, 1]))


# ---------------------------------------------------------------------------
# Decomposition graph selection
# ---------------------------------------------------------------------------


class TestDecompositionGraphSelection:
    @pytest.mark.parametrize(
        "cls,args,gate_set,expected_rule",
        [
            (RX, (0.5,), {Rot}, "_rx_to_rot"),
            (RX, (0.5,), {RZ, RY}, "_rx_to_rz_ry"),
            (RX, (0.5,), {qp.PauliRot}, "_rx_to_ppr"),
            (RY, (0.5,), {Rot}, "_ry_to_rot"),
            (RY, (0.5,), {RZ, RX}, "_ry_to_rz_rx"),
            (RY, (0.5,), {qp.PauliRot}, "_ry_to_ppr"),
            (RZ, (0.5,), {PhaseShift, qp.GlobalPhase}, "_rz_to_ps"),
            (RZ, (0.5,), {Rot}, "_rz_to_rot"),
            (RZ, (0.5,), {RY, RX}, "_rz_to_ry_rx"),
            (RZ, (0.5,), {qp.PauliRot}, "_rz_to_ppr"),
        ],
    )
    def test_graph_picks_expected_rule(self, cls, args, gate_set, expected_rule):
        from pennylane.decomposition import DecompositionGraph

        op = cls(*args, wires=0)
        graph = DecompositionGraph([op], gate_set=gate_set)
        solution = graph.solve()
        rule = solution.decomposition(op)
        assert rule.name == expected_rule

    def test_has_decomp_graph(self):
        from pennylane.decomposition import has_decomp

        for cls in (RX, RY, RZ, PhaseShift, Rot, U1, U2, U3):
            assert has_decomp(cls)

    def test_rx_rule_resources_are_exact(self):
        for name in ("_rx_to_rot", "_rx_to_rz_ry", "_rx_to_ppr", "_rx_to_ry_cliff", "_rx_to_rz_cliff"):
            rule = getattr(mod, name)
            assert rule.exact_resources is True

    def test_ry_rule_resources_are_exact(self):
        for name in ("_ry_to_rot", "_ry_to_rz_rx", "_ry_to_ppr", "_ry_to_rx_cliff", "_ry_to_rz_cliff"):
            rule = getattr(mod, name)
            assert rule.exact_resources is True

    def test_rz_rule_resources_are_exact(self):
        for name in (
            "_rz_to_ps",
            "_rz_to_rot",
            "_rz_to_ry_rx",
            "_rz_to_ppr",
            "_rz_to_rx_cliff",
            "_rz_to_ry_cliff",
        ):
            rule = getattr(mod, name)
            assert rule.exact_resources is True

    @staticmethod
    def _op_type_counts(resources):
        """Map CompressedResourceOp keys in ``gate_counts`` back to operator types."""
        return {k.op_type: v for k, v in resources.gate_counts.items()}

    def test_rx_to_rz_ry_resource_counts(self):
        res = mod._rx_to_rz_ry.compute_resources()
        assert res.num_gates == 3
        assert self._op_type_counts(res) == {RZ: 2, RY: 1}

    def test_rz_to_ps_resource_counts(self):
        res = mod._rz_to_ps.compute_resources()
        assert res.num_gates == 2
        assert self._op_type_counts(res) == {PhaseShift: 1, qp.GlobalPhase: 1}

    def test_u2_resource_counts(self):
        res = mod._u2_phaseshift_rot.compute_resources()
        assert res.num_gates == 3
        assert self._op_type_counts(res) == {PhaseShift: 2, Rot: 1}

    def test_u3_resource_counts(self):
        res = mod._u3_phaseshift_rot.compute_resources()
        assert res.num_gates == 3
        assert self._op_type_counts(res) == {PhaseShift: 2, Rot: 1}

    def test_adjoint_rules_resource_counts(self):
        assert self._op_type_counts(mod._adjoint_rot.compute_resources()) == {Rot: 1}
        assert self._op_type_counts(mod._adjoint_u2.compute_resources()) == {U2: 1}
        assert self._op_type_counts(mod._adjoint_u3.compute_resources()) == {U3: 1}

    def test_controlled_rule_resource_counts_single_control(self):
        for fn, cls in [
            (mod._controlled_rx_resource, qp.CRX),
            (mod._controlled_ry_resource, qp.CRY),
            (mod._controlled_rz_resource, qp.CRZ),
            (mod._controlled_rot_resource, qp.CRot),
        ]:
            res = fn(num_control_wires=1, num_work_wires=0, work_wire_type="borrowed")
            assert res == {cls: 1}

    def test_cphase_resource_counts(self):
        res = mod._cphase_to_ppr.compute_resources(num_control_wires=1)
        assert res.num_gates == 4
        assert res.gate_counts[qp.decomposition.resource_rep(qp.PauliRot, pauli_word="Z")] == 2
        assert res.gate_counts[qp.decomposition.resource_rep(qp.PauliRot, pauli_word="ZZ")] == 1
        assert res.gate_counts[qp.decomposition.resource_rep(qp.GlobalPhase)] == 1


# ---------------------------------------------------------------------------
# Differentiability / gradient behavior
# ---------------------------------------------------------------------------


class TestGradients:
    @pytest.mark.parametrize(
        "gate,args,expected",
        [
            (RX, (0.3,), -np.sin(0.3)),
            (RY, (0.3,), -np.sin(0.3)),
            (RZ, (0.3,), 0.0),
            (PhaseShift, (0.3,), 0.0),
            (U1, (0.3,), 0.0),
        ],
    )
    def test_single_parameter_gradient(self, gate, args, expected):
        dev = qp.device("default.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(x):
            gate(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        x = pnp.array(args[0], requires_grad=True)
        grad = qp.jacobian(circuit)(x)
        assert np.allclose(grad, expected, atol=1e-7)

    def test_rot_gradient(self):
        dev = qp.device("default.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(phi, theta, omega):
            Rot(phi, theta, omega, wires=0)
            return qp.expval(qp.PauliZ(0))

        phi = pnp.array(0.3, requires_grad=True)
        theta = pnp.array(0.4, requires_grad=True)
        omega = pnp.array(0.5, requires_grad=True)
        grads = qp.jacobian(circuit)(phi, theta, omega)
        assert np.allclose(grads[0], 0.0, atol=1e-7)
        assert np.allclose(grads[1], -np.sin(0.4), atol=1e-7)
        assert np.allclose(grads[2], 0.0, atol=1e-7)

    def test_u3_gradient(self):
        dev = qp.device("default.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(theta, phi, delta):
            U3(theta, phi, delta, wires=0)
            return qp.expval(qp.PauliZ(0))

        theta = pnp.array(0.3, requires_grad=True)
        phi = pnp.array(0.4, requires_grad=True)
        delta = pnp.array(0.5, requires_grad=True)
        grads = qp.jacobian(circuit)(theta, phi, delta)
        assert np.allclose(grads[0], -np.sin(0.3), atol=1e-7)
        assert np.allclose(grads[1], 0.0, atol=1e-7)
        assert np.allclose(grads[2], 0.0, atol=1e-7)


# ---------------------------------------------------------------------------
# Batched operations and mixed interfaces
# ---------------------------------------------------------------------------


class TestBatchedAndMixed:
    @pytest.mark.parametrize("cls", [RX, RY, RZ, PhaseShift, U1])
    def test_batched_operation_matrix(self, cls):
        angles = np.array([0.1, 0.2, 0.3])
        op = cls(angles, wires=0)
        mat = op.matrix()
        assert mat.shape == (3, 2, 2)
        for i, a in enumerate(angles):
            assert np.allclose(mat[i], cls(a, wires=0).matrix())

    @pytest.mark.parametrize("cls", [RX, RY, RZ, PhaseShift, U1])
    def test_batched_simplify_identity(self, cls):
        res = cls(np.zeros(3), wires=0).simplify()
        assert isinstance(res, qp.Identity)

    @pytest.mark.parametrize("cls", [RX, RY, RZ, PhaseShift, U1])
    def test_batched_simplify_preserves_values(self, cls):
        angles = np.array([0.1, 0.2])
        res = cls(angles, wires=0).simplify()
        assert isinstance(res, cls)
        assert np.allclose(res.data[0], angles)

    def test_rot_batched_matrix(self):
        angles = np.array([0.1, 0.2])
        op = Rot(angles, angles, angles, wires=0)
        mat = op.matrix()
        assert mat.shape == (2, 2, 2)
        for i, a in enumerate(angles):
            assert np.allclose(mat[i], Rot(a, a, a, wires=0).matrix())

    def test_u2_batched_matrix(self):
        angles = np.array([0.1, 0.2])
        op = U2(angles, angles, wires=0)
        mat = op.matrix()
        assert mat.shape == (2, 2, 2)
        for i, a in enumerate(angles):
            assert np.allclose(mat[i], U2(a, a, wires=0).matrix())

    def test_u3_batched_matrix(self):
        angles = np.array([0.1, 0.2])
        op = U3(angles, angles, angles, wires=0)
        mat = op.matrix()
        assert mat.shape == (2, 2, 2)
        for i, a in enumerate(angles):
            assert np.allclose(mat[i], U3(a, a, a, wires=0).matrix())

    def test_mixed_interface_matrix(self):
        x = pnp.array(0.3, requires_grad=True)
        mat = Rot.compute_matrix(x, 0.2, 0.3)
        assert np.iscomplexobj(mat)
        assert np.allclose(mat, Rot.compute_matrix(0.3, 0.2, 0.3))

    def test_mixed_interface_u2(self):
        x = pnp.array(0.3, requires_grad=True)
        mat = U2.compute_matrix(x, 0.2)
        assert np.allclose(mat, U2.compute_matrix(0.3, 0.2))

    def test_mixed_interface_u3(self):
        x = pnp.array(0.3, requires_grad=True)
        mat = U3.compute_matrix(x, 0.2, 0.3)
        assert np.allclose(mat, U3.compute_matrix(0.3, 0.2, 0.3))


# ---------------------------------------------------------------------------
# Additional edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    @pytest.mark.parametrize("cls", [RX, RY, RZ])
    def test_negative_angle_simplify_preserves_unitary(self, cls):
        op = cls(-0.3, wires=0)
        res = op.simplify()
        assert isinstance(res, cls)
        assert_equal_up_to_global_phase(res.matrix(), op.matrix())

    @pytest.mark.parametrize("cls", [PhaseShift, U1])
    def test_negative_angle_simplify_preserves_unitary(self, cls):
        op = cls(-0.3, wires=0)
        res = op.simplify()
        assert isinstance(res, cls)
        assert np.allclose(res.matrix(), op.matrix())

    def test_rot_negative_angle_simplify_preserves_unitary(self):
        op = Rot(-0.3, -0.2, -0.1, wires=0)
        res = op.simplify()
        assert isinstance(res, Rot)
        assert_equal_up_to_global_phase(res.matrix(), op.matrix())

    def test_u2_negative_angle_simplify_preserves_unitary(self):
        op = U2(-0.3, -0.2, wires=0)
        res = op.simplify()
        assert isinstance(res, U2)
        assert_equal_up_to_global_phase(res.matrix(), op.matrix())

    def test_u3_negative_angle_simplify_preserves_unitary(self):
        op = U3(-0.3, -0.2, -0.1, wires=0)
        res = op.simplify()
        assert isinstance(res, U3)
        assert_equal_up_to_global_phase(res.matrix(), op.matrix())

    def test_rx_eigvals(self):
        op = RX(0.5, wires=0)
        ev = op.eigvals()
        assert np.allclose(np.sort_complex(ev), np.sort_complex(np.linalg.eigvals(op.matrix())))

    def test_ry_eigvals(self):
        op = RY(0.5, wires=0)
        ev = op.eigvals()
        assert np.allclose(np.sort_complex(ev), np.sort_complex(np.linalg.eigvals(op.matrix())))

    def test_rz_eigvals_match_matrix_diagonal(self):
        op = RZ(0.5, wires=0)
        assert np.allclose(op.eigvals(), np.diag(op.matrix()))

    def test_phaseshift_eigvals_match_matrix_diagonal(self):
        op = PhaseShift(0.5, wires=0)
        assert np.allclose(op.eigvals(), np.diag(op.matrix()))

    def test_u1_eigvals_match_matrix_diagonal(self):
        op = U1(0.5, wires=0)
        assert np.allclose(op.eigvals(), np.diag(op.matrix()))

    def test_rot_eigvals_match_matrix(self):
        op = Rot(0.1, 0.2, 0.3, wires=0)
        ev = op.eigvals()
        assert np.allclose(np.sort_complex(ev), np.sort_complex(np.linalg.eigvals(op.matrix())))

    def test_u2_eigvals_match_matrix(self):
        op = U2(0.1, 0.2, wires=0)
        ev = op.eigvals()
        assert np.allclose(np.sort_complex(ev), np.sort_complex(np.linalg.eigvals(op.matrix())))

    def test_u3_eigvals_match_matrix(self):
        op = U3(0.1, 0.2, 0.3, wires=0)
        ev = op.eigvals()
        assert np.allclose(np.sort_complex(ev), np.sort_complex(np.linalg.eigvals(op.matrix())))

    def test_adjoint_of_adjoint_is_identity_product(self):
        for op in [
            RX(0.5, wires=0),
            RY(0.5, wires=0),
            RZ(0.5, wires=0),
            PhaseShift(0.5, wires=0),
            Rot(0.1, 0.2, 0.3, wires=0),
            U1(0.5, wires=0),
            U2(0.1, 0.2, wires=0),
            U3(0.1, 0.2, 0.3, wires=0),
        ]:
            prod = op.matrix() @ op.adjoint().matrix()
            assert np.allclose(prod, np.eye(2), atol=1e-8)

    def test_pow_matches_repeated_matrix(self):
        for op, z in [
            (RX(0.5, wires=0), 2),
            (RY(0.5, wires=0), 2),
            (RZ(0.5, wires=0), 2),
            (PhaseShift(0.5, wires=0), 2),
            (U1(0.5, wires=0), 2),
            (Rot(0.1, 0.2, 0.3, wires=0), 2),
            (U2(0.1, 0.2, wires=0), 2),
            (U3(0.1, 0.2, 0.3, wires=0), 2),
        ]:
            powered = op.pow(z)
            mat = np.eye(2, dtype=complex)
            for _ in range(z):
                mat = op.matrix() @ mat
            prod = np.eye(2, dtype=complex)
            for p in powered:
                prod = p.matrix() @ prod
            assert np.allclose(prod, mat, atol=1e-8)

    def test_single_qubit_rot_angles_reconstruct_rotations(self):
        for op in [RX(0.5, wires=0), RY(0.5, wires=0), RZ(0.5, wires=0)]:
            phi, theta, omega = op.single_qubit_rot_angles()
            recon = (
                RZ(omega, wires=0).matrix()
                @ RY(theta, wires=0).matrix()
                @ RZ(phi, wires=0).matrix()
            )
            assert_equal_up_to_global_phase(recon, op.matrix())

    def test_phaseshift_single_qubit_rot_angles_reconstruct(self):
        op = PhaseShift(0.5, wires=0)
        phi, theta, omega = op.single_qubit_rot_angles()
        recon = (
            RZ(omega, wires=0).matrix()
            @ RY(theta, wires=0).matrix()
            @ RZ(phi, wires=0).matrix()
        )
        assert_equal_up_to_global_phase(recon, op.matrix())

    def test_rot_simplify_rz_sum_modulo(self):
        res = Rot(2 * np.pi + 0.1, 0.0, 2 * np.pi + 0.2, wires=0).simplify()
        assert isinstance(res, RZ)
        assert np.allclose(res.data[0], 0.3)

    def test_u3_simplify_identity_modulo(self):
        res = U3(4 * np.pi, 2 * np.pi, 2 * np.pi, wires=0).simplify()
        assert isinstance(res, qp.Identity)

    def test_u2_simplify_identity_modulo(self):
        res = U2(2 * np.pi, 2 * np.pi, wires=0).simplify()
        assert isinstance(res, RY)
        assert np.allclose(res.data[0], np.pi / 2)

    def test_rot_simplify_rx_modulo(self):
        res = Rot(np.pi / 2 + 4 * np.pi, 0.3, 7 * np.pi / 2, wires=0).simplify()
        assert isinstance(res, RX)
        assert np.allclose(res.data[0], 0.3)

    def test_rz_to_ps_global_phase_value(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._rz_to_ps(0.8, wires=0)
        ops = list(q.queue)
        assert isinstance(ops[0], PhaseShift)
        assert isinstance(ops[1], qp.GlobalPhase)
        assert np.allclose(ops[0].data[0], 0.8)
        assert np.allclose(ops[1].data[0], 0.4)

    def test_phaseshift_to_rz_gp_global_phase_value(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._phaseshift_to_rz_gp(0.8, wires=0)
        ops = list(q.queue)
        assert isinstance(ops[0], RZ)
        assert isinstance(ops[1], qp.GlobalPhase)
        assert np.allclose(ops[0].data[0], 0.8)
        assert np.allclose(ops[1].data[0], -0.4)

    def test_rx_to_rot_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._rx_to_rot(0.8, wires=0)
        ops = list(q.queue)
        assert len(ops) == 1
        assert isinstance(ops[0], Rot)
        assert np.allclose(ops[0].data, [np.pi / 2, 0.8, 3.5 * np.pi])

    def test_ry_to_rot_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._ry_to_rot(0.8, wires=0)
        ops = list(q.queue)
        assert len(ops) == 1
        assert isinstance(ops[0], Rot)
        assert np.allclose(ops[0].data, [0.0, 0.8, 0.0])

    def test_rz_to_rot_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._rz_to_rot(0.8, wires=0)
        ops = list(q.queue)
        assert len(ops) == 1
        assert isinstance(ops[0], Rot)
        assert np.allclose(ops[0].data, [0.0, 0.0, 0.8])

    def test_rx_to_rz_ry_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._rx_to_rz_ry(0.8, wires=0)
        ops = list(q.queue)
        assert len(ops) == 3
        assert isinstance(ops[0], RZ)
        assert isinstance(ops[1], RY)
        assert isinstance(ops[2], RZ)
        assert np.allclose(ops[0].data[0], np.pi / 2)
        assert np.allclose(ops[1].data[0], 0.8)
        assert np.allclose(ops[2].data[0], -np.pi / 2)

    def test_ry_to_rz_rx_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._ry_to_rz_rx(0.8, wires=0)
        ops = list(q.queue)
        assert len(ops) == 3
        assert isinstance(ops[0], RZ)
        assert isinstance(ops[1], RX)
        assert isinstance(ops[2], RZ)
        assert np.allclose(ops[0].data[0], -np.pi / 2)
        assert np.allclose(ops[1].data[0], 0.8)
        assert np.allclose(ops[2].data[0], np.pi / 2)

    def test_rz_to_ry_rx_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._rz_to_ry_rx(0.8, wires=0)
        ops = list(q.queue)
        assert len(ops) == 3
        assert isinstance(ops[0], RY)
        assert isinstance(ops[1], RX)
        assert isinstance(ops[2], RY)
        assert np.allclose(ops[0].data[0], np.pi / 2)
        assert np.allclose(ops[1].data[0], 0.8)
        assert np.allclose(ops[2].data[0], -np.pi / 2)

    def test_rot_to_rz_ry_rz_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._rot_to_rz_ry_rz(0.1, 0.2, 0.3, wires=0)
        ops = list(q.queue)
        assert len(ops) == 3
        assert isinstance(ops[0], RZ)
        assert isinstance(ops[1], RY)
        assert isinstance(ops[2], RZ)
        assert np.allclose(ops[0].data[0], 0.1)
        assert np.allclose(ops[1].data[0], 0.2)
        assert np.allclose(ops[2].data[0], 0.3)

    def test_u2_phaseshift_rot_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._u2_phaseshift_rot(0.7, 0.3, wires=0)
        ops = list(q.queue)
        assert len(ops) == 3
        assert isinstance(ops[0], Rot)
        assert isinstance(ops[1], PhaseShift)
        assert isinstance(ops[2], PhaseShift)
        assert np.allclose(ops[0].data, [0.3, np.pi / 2, -0.3])
        assert np.allclose(ops[1].data[0], 0.3)
        assert np.allclose(ops[2].data[0], 0.7)

    def test_u3_phaseshift_rot_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._u3_phaseshift_rot(0.5, 0.7, 0.3, wires=0)
        ops = list(q.queue)
        assert len(ops) == 3
        assert isinstance(ops[0], Rot)
        assert isinstance(ops[1], PhaseShift)
        assert isinstance(ops[2], PhaseShift)
        assert np.allclose(ops[0].data, [0.3, 0.5, -0.3])
        assert np.allclose(ops[1].data[0], 0.3)
        assert np.allclose(ops[2].data[0], 0.7)

    def test_adjoint_rot_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._adjoint_rot(0.1, 0.2, 0.3, wires=0)
        ops = list(q.queue)
        assert len(ops) == 1
        assert isinstance(ops[0], Rot)
        assert np.allclose(ops[0].data, [-0.3, -0.2, -0.1])

    def test_adjoint_u2_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._adjoint_u2(0.1, 0.2, wires=0)
        ops = list(q.queue)
        assert len(ops) == 1
        assert isinstance(ops[0], U2)
        assert np.allclose(ops[0].data[0], (np.pi - 0.2) % (2 * np.pi))
        assert np.allclose(ops[0].data[1], (np.pi - 0.1) % (2 * np.pi))

    def test_adjoint_u3_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._adjoint_u3(0.1, 0.2, 0.3, wires=0)
        ops = list(q.queue)
        assert len(ops) == 1
        assert isinstance(ops[0], U3)
        assert np.allclose(ops[0].data[0], 0.1)
        assert np.allclose(ops[0].data[1], (np.pi - 0.3) % (2 * np.pi))
        assert np.allclose(ops[0].data[2], (np.pi - 0.2) % (2 * np.pi))

    def test_controlled_rx_decomp_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._controlled_rx_decomp(
                0.8,
                wires=[0, 1, 2],
                control_wires=[0, 1],
                work_wires=None,
                work_wire_type="borrowed",
            )
        ops = list(q.queue)
        assert isinstance(ops[0], qp.Hadamard)
        assert isinstance(ops[1], RZ)
        assert np.allclose(ops[1].data[0], 0.4)
        assert isinstance(ops[2], qp.MultiControlledX)
        assert isinstance(ops[3], RZ)
        assert np.allclose(ops[3].data[0], -0.4)
        assert isinstance(ops[4], qp.MultiControlledX)
        assert isinstance(ops[5], qp.Hadamard)

    def test_controlled_ry_decomp_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._controlled_ry_decomp(
                0.8,
                wires=[0, 1, 2],
                control_wires=[0, 1],
                work_wires=None,
                work_wire_type="borrowed",
            )
        ops = list(q.queue)
        assert isinstance(ops[0], RY)
        assert np.allclose(ops[0].data[0], 0.4)
        assert isinstance(ops[1], qp.MultiControlledX)
        assert isinstance(ops[2], RY)
        assert np.allclose(ops[2].data[0], -0.4)
        assert isinstance(ops[3], qp.MultiControlledX)

    def test_controlled_rz_decomp_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._controlled_rz_decomp(
                0.8,
                wires=[0, 1, 2],
                control_wires=[0, 1],
                work_wires=None,
                work_wire_type="borrowed",
            )
        ops = list(q.queue)
        assert isinstance(ops[0], RZ)
        assert np.allclose(ops[0].data[0], 0.4)
        assert isinstance(ops[1], qp.MultiControlledX)
        assert isinstance(ops[2], RZ)
        assert np.allclose(ops[2].data[0], -0.4)
        assert isinstance(ops[3], qp.MultiControlledX)

    def test_controlled_rot_decomp_angles(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._controlled_rot_decomp(
                0.7,
                0.3,
                0.5,
                wires=[0, 1, 2],
                control_wires=[0, 1],
                work_wires=None,
                work_wire_type="borrowed",
            )
        ops = list(q.queue)
        assert isinstance(ops[0], RZ)
        assert np.allclose(ops[0].data[0], 0.1)
        assert isinstance(ops[1], qp.MultiControlledX)
        assert isinstance(ops[2], RZ)
        assert np.allclose(ops[2].data[0], -0.6)
        assert isinstance(ops[3], RY)
        assert np.allclose(ops[3].data[0], -0.15)
        assert isinstance(ops[4], qp.MultiControlledX)
        assert isinstance(ops[5], RY)
        assert np.allclose(ops[5].data[0], 0.15)
        assert isinstance(ops[6], RZ)
        assert np.allclose(ops[6].data[0], 0.5)

    def test_cphase_to_ppr_angles_single_control(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._cphase_to_ppr(0.5, wires=[0, 1])
        ops = list(q.queue)
        assert len(ops) == 4
        assert all(isinstance(op, qp.PauliRot) for op in ops[:3])
        assert isinstance(ops[3], qp.GlobalPhase)
        assert np.allclose(ops[0].data[0], 0.25)
        assert np.allclose(ops[1].data[0], 0.25)
        assert np.allclose(ops[2].data[0], -0.25)
        assert np.allclose(ops[3].data[0], -0.125)

    def test_cphase_to_ppr_angles_two_controls(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._cphase_to_ppr(0.5, wires=[0, 1, 2])
        ops = list(q.queue)
        assert len(ops) == 8
        assert all(isinstance(op, qp.PauliRot) for op in ops[:7])
        assert isinstance(ops[7], qp.GlobalPhase)
        assert np.allclose(ops[0].data[0], 0.125)
        assert np.allclose(ops[3].data[0], -0.125)
        assert np.allclose(ops[6].data[0], 0.125)
        assert np.allclose(ops[7].data[0], -0.0625)

    def test_phase_shift_equals_rz_up_to_global_phase(self):
        for phi in (0.2, 1.1, -0.7, np.pi):
            assert_equal_up_to_global_phase(
                PhaseShift.compute_matrix(phi), RZ.compute_matrix(phi)
            )

    def test_u1_equals_phaseshift_up_to_global_phase(self):
        for phi in (0.2, 1.1, -0.7):
            assert_equal_up_to_global_phase(U1.compute_matrix(phi), PhaseShift.compute_matrix(phi))

    def test_rx_equals_rot_up_to_global_phase(self):
        theta = 0.7
        assert_equal_up_to_global_phase(
            RX.compute_matrix(theta), Rot.compute_matrix(np.pi / 2, theta, 3.5 * np.pi)
        )

    def test_ry_equals_rot_up_to_global_phase(self):
        theta = 0.7
        assert_equal_up_to_global_phase(
            RY.compute_matrix(theta), Rot.compute_matrix(0.0, theta, 0.0)
        )

    def test_rz_equals_rot_up_to_global_phase(self):
        theta = 0.7
        assert_equal_up_to_global_phase(
            RZ.compute_matrix(theta), Rot.compute_matrix(0.0, 0.0, theta)
        )

    def test_u2_equals_rot_and_phaseshift_product(self):
        phi, delta = 0.7, 0.3
        mat = (
            PhaseShift.compute_matrix(phi + delta)
            @ Rot.compute_matrix(delta, np.pi / 2, -delta)
        )
        assert_equal_up_to_global_phase(mat, U2.compute_matrix(phi, delta))

    def test_u3_equals_rot_and_phaseshift_product(self):
        theta, phi, delta = 0.5, 0.7, 0.3
        mat = (
            PhaseShift.compute_matrix(phi + delta)
            @ Rot.compute_matrix(delta, theta, -delta)
        )
        assert_equal_up_to_global_phase(mat, U3.compute_matrix(theta, phi, delta))

    def test_rot_equals_rz_ry_rz_product(self):
        phi, theta, omega = 0.4, 1.1, -0.7
        mat = RZ.compute_matrix(omega) @ RY.compute_matrix(theta) @ RZ.compute_matrix(phi)
        assert np.allclose(mat, Rot.compute_matrix(phi, theta, omega))

    def test_rx_equals_rz_ry_rz_product(self):
        theta = 0.7
        mat = RZ.compute_matrix(-np.pi / 2) @ RY.compute_matrix(theta) @ RZ.compute_matrix(np.pi / 2)
        assert np.allclose(mat, RX.compute_matrix(theta))

    def test_ry_equals_rz_rx_rz_product(self):
        theta = 0.7
        mat = RZ.compute_matrix(np.pi / 2) @ RX.compute_matrix(theta) @ RZ.compute_matrix(-np.pi / 2)
        assert np.allclose(mat, RY.compute_matrix(theta))

    def test_rz_equals_ry_rx_ry_product(self):
        theta = 0.7
        mat = RY.compute_matrix(-np.pi / 2) @ RX.compute_matrix(theta) @ RY.compute_matrix(np.pi / 2)
        assert np.allclose(mat, RZ.compute_matrix(theta))


# ---------------------------------------------------------------------------
# Final refinement: batched decompositions, wire labels, resource propagation
# ---------------------------------------------------------------------------


class TestBatchedDecompositions:
    def test_phaseshift_compute_decomposition_batched(self):
        phis = np.array([0.1, 0.2])
        decomp = PhaseShift.compute_decomposition(phis, wires=0)
        assert len(decomp) == 2
        assert np.allclose(decomp[0].data[0], phis)
        assert np.allclose(decomp[1].data[0], -phis / 2)

    def test_rot_compute_decomposition_batched(self):
        p = np.array([0.1, 0.2])
        decomp = Rot.compute_decomposition(p, p, p, wires=0)
        assert len(decomp) == 3
        for op in decomp:
            assert np.allclose(op.data[0], p)

    def test_u1_compute_decomposition_batched(self):
        phis = np.array([0.1, 0.2])
        decomp = U1.compute_decomposition(phis, wires=0)
        assert len(decomp) == 1
        assert np.allclose(decomp[0].data[0], phis)

    def test_u2_compute_decomposition_batched(self):
        p = np.array([0.1, 0.2])
        decomp = U2.compute_decomposition(p, p, wires=0)
        assert len(decomp) == 3
        assert np.allclose(decomp[0].data[1], np.pi / 2)
        assert np.allclose(decomp[1].data[0], p)
        assert np.allclose(decomp[2].data[0], p)

    def test_u3_compute_decomposition_batched(self):
        p = np.array([0.1, 0.2])
        decomp = U3.compute_decomposition(p, p, p, wires=0)
        assert len(decomp) == 3
        assert np.allclose(decomp[0].data[1], p)
        assert np.allclose(decomp[1].data[0], p)
        assert np.allclose(decomp[2].data[0], p)

    def test_batched_adjoint(self):
        p = np.array([0.1, 0.2])
        for cls in (RX, RY, RZ, PhaseShift, U1):
            op = cls(p, wires=0)
            adj = op.adjoint()
            assert np.allclose(adj.data[0], -p)

    def test_batched_pow(self):
        p = np.array([0.1, 0.2])
        for cls in (RX, RY, RZ, PhaseShift, U1):
            op = cls(p, wires=0)
            res = op.pow(2)
            assert len(res) == 1
            assert np.allclose(res[0].data[0], 2 * p)

    def test_batched_u2_adjoint(self):
        p = np.array([0.1, 0.2])
        op = U2(p, p, wires=0)
        adj = op.adjoint()
        assert np.allclose(adj.data[0], (np.pi - p) % (2 * np.pi))
        assert np.allclose(adj.data[1], (np.pi - p) % (2 * np.pi))

    def test_batched_u3_adjoint(self):
        p = np.array([0.1, 0.2])
        op = U3(p, p, p, wires=0)
        adj = op.adjoint()
        assert np.allclose(adj.data[0], p)
        assert np.allclose(adj.data[1], (np.pi - p) % (2 * np.pi))
        assert np.allclose(adj.data[2], (np.pi - p) % (2 * np.pi))


class TestWireLabels:
    @pytest.mark.parametrize("cls", [RX, RY, RZ, PhaseShift, U1])
    def test_string_wire(self, cls):
        op = cls(0.5, wires="a")
        assert op.wires == qp.wires.Wires(["a"])
        assert np.allclose(op.matrix(), cls(0.5, wires=0).matrix())

    def test_rot_string_wire(self):
        op = Rot(0.1, 0.2, 0.3, wires="a")
        assert op.wires == qp.wires.Wires(["a"])
        assert np.allclose(op.matrix(), Rot(0.1, 0.2, 0.3, wires=0).matrix())

    def test_u2_string_wire(self):
        op = U2(0.1, 0.2, wires="a")
        assert op.wires == qp.wires.Wires(["a"])

    def test_u3_string_wire(self):
        op = U3(0.1, 0.2, 0.3, wires="a")
        assert op.wires == qp.wires.Wires(["a"])

    def test_simplify_preserves_wires(self):
        for op in [
            RX(0.0, wires="a"),
            RY(0.0, wires="a"),
            RZ(0.0, wires="a"),
            PhaseShift(0.0, wires="a"),
            U1(0.0, wires="a"),
            Rot(0.0, 0.0, 0.0, wires="a"),
            U3(0.0, 0.0, 0.0, wires="a"),
        ]:
            res = op.simplify()
            assert isinstance(res, qp.Identity)
            assert res.wires == qp.wires.Wires(["a"])

    def test_adjoint_preserves_wires(self):
        for op in [
            RX(0.5, wires="a"),
            RY(0.5, wires="a"),
            RZ(0.5, wires="a"),
            PhaseShift(0.5, wires="a"),
            U1(0.5, wires="a"),
            Rot(0.1, 0.2, 0.3, wires="a"),
            U2(0.1, 0.2, wires="a"),
            U3(0.1, 0.2, 0.3, wires="a"),
        ]:
            assert op.adjoint().wires == qp.wires.Wires(["a"])

    def test_controlled_preserves_target_wires(self):
        op = RX(0.5, wires="a")
        ctrl = op._controlled(["c"])
        assert ctrl.wires == qp.wires.Wires(["c", "a"])


class TestResourcePropagation:
    def test_cphase_to_ppr_resource_zero_controls(self):
        res = mod._cphase_to_ppr_resource(num_control_wires=0)
        assert res == {
            qp.decomposition.resource_rep(qp.PauliRot, pauli_word="Z"): 1,
            qp.decomposition.resource_rep(qp.GlobalPhase): 1,
        }

    def test_controlled_rx_resource_propagates_work_wire_params(self):
        res = mod._controlled_rx_resource(
            num_control_wires=2, num_work_wires=1, work_wire_type="zeroed"
        )
        mcx = [k for k in res if getattr(k, "op_type", None) is qp.MultiControlledX][0]
        assert mcx.params["num_control_wires"] == 2
        assert mcx.params["num_work_wires"] == 1
        assert mcx.params["work_wire_type"] == "zeroed"
        assert mcx.params["num_zero_control_values"] == 0

    @pytest.mark.parametrize(
        "fn",
        [
            mod._controlled_ry_resource,
            mod._controlled_rz_resource,
            mod._controlled_rot_resource,
        ],
    )
    def test_other_controlled_resources_propagate_work_wire_params(self, fn):
        res = fn(num_control_wires=3, num_work_wires=2, work_wire_type="burnable")
        mcx = [k for k in res if getattr(k, "op_type", None) is qp.MultiControlledX][0]
        assert mcx.params["num_control_wires"] == 3
        assert mcx.params["num_work_wires"] == 2
        assert mcx.params["work_wire_type"] == "burnable"

    def test_controlled_rx_decomp_propagates_work_wires(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._controlled_rx_decomp(
                0.5,
                wires=[0, 1, 2, 4],
                control_wires=[0, 1],
                work_wires=[3],
                work_wire_type="zeroed",
            )
        mcx_ops = [op for op in q.queue if isinstance(op, qp.MultiControlledX)]
        assert len(mcx_ops) == 2
        for op in mcx_ops:
            assert op.hyperparameters["work_wires"] == qp.wires.Wires([3])
            assert op.hyperparameters["work_wire_type"] == "zeroed"

    def test_controlled_rot_decomp_propagates_work_wires(self):
        with qp.queuing.AnnotatedQueue() as q:
            mod._controlled_rot_decomp(
                0.1,
                0.2,
                0.3,
                wires=[0, 1, 2, 4],
                control_wires=[0, 1],
                work_wires=[3],
                work_wire_type="zeroed",
            )
        mcx_ops = [op for op in q.queue if isinstance(op, qp.MultiControlledX)]
        assert len(mcx_ops) == 2
        for op in mcx_ops:
            assert op.hyperparameters["work_wires"] == qp.wires.Wires([3])
            assert op.hyperparameters["work_wire_type"] == "zeroed"


class TestLabelAndMisc:
    def test_rot_label_with_decimals(self):
        label = Rot(0.1, 0.2, 0.3, wires=0).label(decimals=2)
        assert label.startswith("Rot")
        assert "0.10" in label and "0.20" in label and "0.30" in label

    def test_rx_label_with_decimals(self):
        label = RX(0.5, wires=0).label(decimals=2)
        assert label == "RX\n(0.50)"

    def test_phaseshift_label_uses_custom_base(self):
        assert PhaseShift(0.5, wires=0).label(base_label="PS") == "PS"

    def test_phaseshift_label_ignores_empty_base(self):
        assert PhaseShift(0.5, wires=0).label(base_label="") == "Rϕ"

    def test_has_decomposition_class_attributes(self):
        assert RX.has_decomposition is False
        assert RY.has_decomposition is False
        assert RZ.has_decomposition is False
        assert PhaseShift.has_decomposition is True
        assert Rot.has_decomposition is True
        assert U1.has_decomposition is True
        assert U2.has_decomposition is True
        assert U3.has_decomposition is True

    def test_u3_simplify_falls_through_when_p0_zero_p1_zero_p2_nonzero(self):
        res = U3(0.0, 0.0, 0.5, wires=0).simplify()
        assert isinstance(res, U3)
        assert np.allclose(res.data, [0.0, 0.0, 0.5])

    def test_u3_simplify_falls_through_when_p0_zero_p1_nonzero_p2_nonzero(self):
        res = U3(0.0, 0.3, 0.5, wires=0).simplify()
        assert isinstance(res, U3)
        assert np.allclose(res.data, [0.0, 0.3, 0.5])

    def test_rot_simplify_falls_through_when_p0_nonzero_p1_nonzero(self):
        res = Rot(0.1, 0.2, 0.3, wires=0).simplify()
        assert isinstance(res, Rot)
        assert np.allclose(res.data, [0.1, 0.2, 0.3])

    def test_rot_simplify_rz_branch_when_p0_zero(self):
        res = Rot(0.0, 0.0, 0.3, wires=0).simplify()
        assert isinstance(res, RZ)
        assert np.allclose(res.data[0], 0.3)

    def test_u2_simplify_falls_through_when_only_one_condition_met(self):
        res = U2(0.0, np.pi / 2, wires=0).simplify()
        assert isinstance(res, U2)
        assert np.allclose(res.data, [0.0, np.pi / 2])

    def test_identity_ops_from_simplify_have_no_params(self):
        for op in [RX(0.0, wires=0), PhaseShift(0.0, wires=0), Rot(0.0, 0.0, 0.0, wires=0)]:
            res = op.simplify()
            assert isinstance(res, qp.Identity)
            assert len(res.data) == 0

    def test_operation_names(self):
        assert RX(0.5, wires=0).name == "RX"
        assert RY(0.5, wires=0).name == "RY"
        assert RZ(0.5, wires=0).name == "RZ"
        assert PhaseShift(0.5, wires=0).name == "PhaseShift"
        assert Rot(0.1, 0.2, 0.3, wires=0).name == "Rot"
        assert U1(0.5, wires=0).name == "U1"
        assert U2(0.1, 0.2, wires=0).name == "U2"
        assert U3(0.1, 0.2, 0.3, wires=0).name == "U3"

    def test_parameters_are_stored_in_order(self):
        assert RX(0.5, wires=0).parameters == [0.5]
        assert Rot(0.1, 0.2, 0.3, wires=0).parameters == [0.1, 0.2, 0.3]
        assert U2(0.1, 0.2, wires=0).parameters == [0.1, 0.2]
        assert U3(0.1, 0.2, 0.3, wires=0).parameters == [0.1, 0.2, 0.3]

    def test_rot_simplify_returns_new_operation(self):
        op = Rot(0.1, 0.2, 0.3, wires=0)
        res = op.simplify()
        assert res is not op
        assert isinstance(res, Rot)

    def test_simplify_returns_new_operation(self):
        for op in [RX(0.5, wires=0), RY(0.5, wires=0), RZ(0.5, wires=0)]:
            assert op.simplify() is not op

    def test_adjoint_returns_new_operation(self):
        for op in [RX(0.5, wires=0), RY(0.5, wires=0), RZ(0.5, wires=0)]:
            adj = op.adjoint()
            assert adj is not op

    def test_pow_zero_gives_identity_like_rotation(self):
        for cls in (RX, RY, RZ, PhaseShift, U1):
            op = cls(0.5, wires=0)
            res = op.pow(0)
            assert len(res) == 1
            assert np.allclose(res[0].matrix(), np.eye(2))

    def test_rx_matrix_imaginary_part_structure(self):
        mat = RX.compute_matrix(0.7)
        # diagonal is real, off-diagonal is purely imaginary and symmetric
        assert np.allclose(np.diag(mat).imag, 0.0)
        assert np.allclose(mat[0, 1].real, 0.0)
        assert np.allclose(mat[0, 1], mat[1, 0])

    def test_ry_matrix_real_structure(self):
        mat = RY.compute_matrix(0.7)
        assert np.allclose(mat.imag, 0.0)
        assert np.allclose(mat[0, 1], -mat[1, 0])

    def test_rz_matrix_diagonal(self):
        mat = RZ.compute_matrix(0.7)
        assert np.allclose(mat[0, 1], 0.0)
        assert np.allclose(mat[1, 0], 0.0)
        assert np.allclose(mat[1, 1], np.conj(mat[0, 0]))

    def test_phaseshift_matrix_first_entry_is_one(self):
        mat = PhaseShift.compute_matrix(0.7)
        assert np.allclose(mat[0, 0], 1.0)
        assert np.allclose(mat[0, 1], 0.0)
        assert np.allclose(mat[1, 0], 0.0)
        assert np.allclose(mat[1, 1], np.exp(1j * 0.7))

    def test_u2_matrix_first_entry_is_inv_sqrt2(self):
        mat = U2.compute_matrix(0.1, 0.2)
        assert np.allclose(mat[0, 0], 1 / np.sqrt(2))

    def test_u3_matrix_top_left_is_cos(self):
        theta = 0.7
        mat = U3.compute_matrix(theta, 0.2, 0.3)
        assert np.allclose(mat[0, 0], np.cos(theta / 2))
        assert np.allclose(mat[1, 0], np.sin(theta / 2) * np.exp(0.2j))
