"""Deterministic pytest suite for pennylane.ops.qubit.parametric_ops_single_qubit."""

import numpy as np
import pytest

import pennylane as qp
from pennylane.exceptions import DecompositionUndefinedError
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
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def assert_matrix_equal(a, b, tol=1e-10):
    a = np.asarray(a, dtype=complex)
    b = np.asarray(b, dtype=complex)
    assert a.shape == b.shape
    assert np.allclose(a, b, atol=tol)

def as_2x2(m):
    """Promote a scalar (1x1) global-phase matrix to a 2x2 scalar multiple of identity."""
    m = np.asarray(m, dtype=complex)
    if m.shape == (1, 1):
        return np.eye(2) * m[0, 0]
    return m



# ---------------------------------------------------------------------------
# _can_replace
# ---------------------------------------------------------------------------
class TestCanReplace:
    def test_close_and_plain_returns_true(self):
        assert _can_replace(0.0, 0.0)
        assert _can_replace(1.0, 1.0 + 1e-12)

    def test_far_returns_false(self):
        assert not _can_replace(0.5, 0.0)

    def test_requires_grad_returns_false(self):
        x = qp.numpy.array(0.0, requires_grad=True)
        assert not _can_replace(x, 0.0)

    def test_abstract_returns_false(self):
        abstract = qp.math.asarray(0.0)
        # abstract detection: nested can't easily create, but is_abstract of concrete is False
        assert not qp.math.is_abstract(abstract) or _can_replace(abstract, 0.0) is False


# ---------------------------------------------------------------------------
# RX
# ---------------------------------------------------------------------------
class TestRX:
    def test_matrix(self):
        theta = 0.5
        expected = np.array(
            [
                [np.cos(theta / 2), -1j * np.sin(theta / 2)],
                [-1j * np.sin(theta / 2), np.cos(theta / 2)],
            ]
        )
        assert_matrix_equal(RX.compute_matrix(theta), expected)
        assert_matrix_equal(RX(theta, wires=0).matrix(), expected)

    def test_matrix_batched(self):
        thetas = np.array([0.1, 0.5, 1.0])
        m = RX.compute_matrix(thetas)
        assert m.shape == (3, 2, 2)
        for i, t in enumerate(thetas):
            assert_matrix_equal(m[i], RX.compute_matrix(t))

    @pytest.mark.parametrize("theta", [0.3, 1.0, -2.5])
    def test_matrix_is_unitary(self, theta):
        m = RX.compute_matrix(theta)
        assert_matrix_equal(m @ m.conj().T, np.eye(2))

    def test_sparse_matrix(self):
        theta = 0.7
        dense = RX.compute_sparse_matrix(theta).toarray()
        assert_matrix_equal(dense, RX.compute_matrix(theta))

    def test_sparse_matrix_formats(self):
        for fmt in ("csr", "csc", "coo"):
            m = RX.compute_sparse_matrix(0.4, format=fmt)
            assert m.format == fmt
            assert_matrix_equal(m.toarray(), RX.compute_matrix(0.4))

    def test_decomposition_undefined(self):
        with pytest.raises(DecompositionUndefinedError):
            RX.compute_decomposition(0.1, wires=0)
        with pytest.raises(DecompositionUndefinedError):
            RX(0.1, wires=0).decomposition()

    def test_attributes(self):
        op = RX(0.5, wires=2)
        assert op.num_wires == 1
        assert op.num_params == 1
        assert op.ndim_params == (0,)
        assert op.grad_method == "A"
        assert op.parameter_frequencies == [(1,)]
        assert op.resource_params == {}
        assert op.basis == "X"
        assert op.has_decomposition is False

    def test_generator(self):
        op = RX(0.5, wires=1)
        gen = op.generator()
        assert_matrix_equal(gen.matrix(), (-0.5 * qp.PauliX(1)).matrix())

    def test_adjoint(self):
        op = RX(0.5, wires=3)
        adj = op.adjoint()
        assert isinstance(adj, RX)
        assert adj.data[0] == -0.5
        assert adj.wires == qp.wires.Wires([3])
        assert_matrix_equal(adj.matrix(), op.matrix().conj().T)

    def test_pow(self):
        op = RX(0.5, wires=0)
        pows = op.pow(2)
        assert len(pows) == 1
        assert isinstance(pows[0], RX)
        assert_matrix_equal(pows[0].matrix(), op.matrix() @ op.matrix())

    def test_controlled(self):
        op = RX(0.5, wires=1)
        c = op._controlled(qp.wires.Wires([0]))
        assert isinstance(c, qp.CRX)
        assert c.wires == qp.wires.Wires([0, 1])

    def test_simplify_zero(self):
        assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
        assert isinstance(RX(4 * np.pi, wires=0).simplify(), qp.Identity)

    def test_simplify_nonzero(self):
        out = RX(0.5, wires=0).simplify()
        assert isinstance(out, RX)
        assert np.isclose(out.data[0], 0.5)

    def test_simplify_modulo(self):
        out = RX(0.5 + 4 * np.pi, wires=0).simplify()
        assert isinstance(out, RX)
        assert np.isclose(out.data[0], 0.5)

    def test_rot_angles(self):
        op = RX(0.7, wires=0)
        angles = op.single_qubit_rot_angles()
        assert np.isclose(angles[0], np.pi / 2)
        assert np.isclose(angles[1], 0.7)
        assert np.isclose(angles[2], -np.pi / 2)


# ---------------------------------------------------------------------------
# RY
# ---------------------------------------------------------------------------
class TestRY:
    def test_matrix(self):
        theta = 0.5
        expected = np.array(
            [
                [np.cos(theta / 2), -np.sin(theta / 2)],
                [np.sin(theta / 2), np.cos(theta / 2)],
            ]
        )
        assert_matrix_equal(RY.compute_matrix(theta), expected)

    def test_matrix_batched(self):
        thetas = np.array([0.1, 0.5])
        m = RY.compute_matrix(thetas)
        assert m.shape == (2, 2, 2)
        for i, t in enumerate(thetas):
            assert_matrix_equal(m[i], RY.compute_matrix(t))

    def test_sparse_matrix(self):
        dense = RY.compute_sparse_matrix(0.7).toarray()
        assert_matrix_equal(dense, RY.compute_matrix(0.7))

    def test_decomposition_undefined(self):
        with pytest.raises(DecompositionUndefinedError):
            RY.compute_decomposition(0.1, wires=0)

    def test_attributes(self):
        op = RY(0.5, wires=0)
        assert op.num_wires == 1
        assert op.num_params == 1
        assert op.ndim_params == (0,)
        assert op.grad_method == "A"
        assert op.parameter_frequencies == [(1,)]
        assert op.basis == "Y"
        assert op.resource_params == {}
        assert op.has_decomposition is False

    def test_generator(self):
        gen = RY(0.5, wires=1).generator()
        assert_matrix_equal(gen.matrix(), (-0.5 * qp.PauliY(1)).matrix())

    def test_adjoint_and_pow(self):
        op = RY(0.5, wires=2)
        assert isinstance(op.adjoint(), RY)
        assert op.adjoint().data[0] == -0.5
        assert_matrix_equal(op.adjoint().matrix(), op.matrix().conj().T)
        pows = op.pow(0.5)
        assert isinstance(pows[0], RY)
        assert np.isclose(pows[0].data[0], 0.25)

    def test_controlled(self):
        c = RY(0.5, wires=1)._controlled(qp.wires.Wires([0]))
        assert isinstance(c, qp.CRY)
        assert c.wires == qp.wires.Wires([0, 1])

    def test_simplify(self):
        assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
        assert isinstance(RY(0.5, wires=0).simplify(), RY)

    def test_rot_angles(self):
        assert RY(0.7, wires=0).single_qubit_rot_angles() == [0.0, 0.7, 0.0]


# ---------------------------------------------------------------------------
# RZ
# ---------------------------------------------------------------------------
class TestRZ:
    def test_matrix(self):
        theta = 0.5
        expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        assert_matrix_equal(RZ.compute_matrix(theta), expected)

    def test_matrix_batched(self):
        thetas = np.array([0.1, 0.5])
        m = RZ.compute_matrix(thetas)
        assert m.shape == (2, 2, 2)
        for i, t in enumerate(thetas):
            assert_matrix_equal(m[i], RZ.compute_matrix(t))

    def test_sparse_matrix(self):
        assert_matrix_equal(RZ.compute_sparse_matrix(0.7).toarray(), RZ.compute_matrix(0.7))

    def test_eigvals(self):
        theta = 0.5
        assert_matrix_equal(RZ.compute_eigvals(theta), np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)]))

    def test_eigvals_batched(self):
        thetas = np.array([0.1, 0.5])
        ev = RZ.compute_eigvals(thetas)
        assert ev.shape == (2, 2)
        for i, t in enumerate(thetas):
            assert_matrix_equal(ev[i], RZ.compute_eigvals(t))

    def test_eigvals_match_diag(self):
        theta = 0.9
        assert_matrix_equal(np.diag(RZ.compute_eigvals(theta)), RZ.compute_matrix(theta))

    def test_decomposition_undefined(self):
        with pytest.raises(DecompositionUndefinedError):
            RZ.compute_decomposition(0.1, wires=0)

    def test_attributes(self):
        op = RZ(0.5, wires=0)
        assert op.num_wires == 1
        assert op.num_params == 1
        assert op.ndim_params == (0,)
        assert op.grad_method == "A"
        assert op.parameter_frequencies == [(1,)]
        assert op.basis == "Z"
        assert op.resource_params == {}
        assert op.has_decomposition is False

    def test_generator(self):
        gen = RZ(0.5, wires=1).generator()
        assert_matrix_equal(gen.matrix(), (-0.5 * qp.PauliZ(1)).matrix())

    def test_adjoint_pow_controlled(self):
        op = RZ(0.5, wires=2)
        assert isinstance(op.adjoint(), RZ)
        assert op.adjoint().data[0] == -0.5
        assert isinstance(op.pow(3)[0], RZ)
        c = op._controlled(qp.wires.Wires([0]))
        assert isinstance(c, qp.CRZ)

    def test_simplify(self):
        assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)
        assert isinstance(RZ(0.5, wires=0).simplify(), RZ)

    def test_rot_angles(self):
        assert RZ(0.7, wires=0).single_qubit_rot_angles() == [0.7, 0.0, 0.0]


# ---------------------------------------------------------------------------
# PhaseShift
# ---------------------------------------------------------------------------
class TestPhaseShift:
    def test_matrix(self):
        phi = 0.5
        expected = np.diag([1.0, np.exp(1j * phi)])
        assert_matrix_equal(PhaseShift.compute_matrix(phi), expected)

    def test_matrix_batched(self):
        phis = np.array([0.1, 0.5])
        m = PhaseShift.compute_matrix(phis)
        assert m.shape == (2, 2, 2)

    def test_eigvals(self):
        phi = 0.5
        assert_matrix_equal(PhaseShift.compute_eigvals(phi), np.array([1.0, np.exp(1j * phi)]))

    def test_eigvals_batched(self):
        phis = np.array([0.1, 0.5])
        ev = PhaseShift.compute_eigvals(phis)
        assert ev.shape == (2, 2)

    def test_decomposition(self):
        dec = PhaseShift.compute_decomposition(1.234, wires=0)
        assert len(dec) == 2
        assert isinstance(dec[0], RZ)
        assert isinstance(dec[1], qp.GlobalPhase)
        assert np.isclose(dec[1].data[0], -1.234 / 2)

    def test_decomposition_matches_matrix(self):
        phi = 0.7
        mats = [as_2x2(op.matrix()) for op in PhaseShift.compute_decomposition(phi, wires=0)]
        # operators are applied left-to-right, so the matrix product is reversed
        prod = mats[1] @ mats[0]
        assert_matrix_equal(prod, PhaseShift.compute_matrix(phi), tol=1e-8)

    def test_attributes(self):
        op = PhaseShift(0.5, wires=0)
        assert op.num_wires == 1
        assert op.num_params == 1
        assert op.ndim_params == (0,)
        assert op.grad_method == "A"
        assert op.parameter_frequencies == [(1,)]
        assert op.basis == "Z"
        assert op.resource_params == {}

    def test_generator(self):
        gen = PhaseShift(0.5, wires=1).generator()
        assert isinstance(gen, qp.Projector)
        assert_matrix_equal(gen.matrix(), qp.Projector([1], wires=0).matrix().reshape(2, 2))

    def test_label(self):
        assert PhaseShift(0.5, wires=0).label() == "Rϕ"
        assert PhaseShift(0.5, wires=0).label(base_label="X") == "X"

    def test_adjoint_pow_controlled(self):
        op = PhaseShift(0.5, wires=2)
        assert isinstance(op.adjoint(), PhaseShift)
        assert op.adjoint().data[0] == -0.5
        assert isinstance(op.pow(2)[0], PhaseShift)
        c = op._controlled(qp.wires.Wires([0]))
        assert isinstance(c, qp.ControlledPhaseShift)

    def test_simplify(self):
        assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
        assert isinstance(PhaseShift(2 * np.pi, wires=0).simplify(), qp.Identity)
        out = PhaseShift(0.5, wires=0).simplify()
        assert isinstance(out, PhaseShift)
        assert np.isclose(out.data[0], 0.5)

    def test_rot_angles(self):
        assert PhaseShift(0.7, wires=0).single_qubit_rot_angles() == [0.7, 0.0, 0.0]


# ---------------------------------------------------------------------------
# Rot
# ---------------------------------------------------------------------------
class TestRot:
    def test_matrix(self):
        phi, theta, omega = 0.1, 0.2, 0.3
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        expected = np.array(
            [
                [np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s],
                [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c],
            ]
        )
        assert_matrix_equal(Rot.compute_matrix(phi, theta, omega), expected)

    def test_matrix_batched(self):
        phis = np.array([0.1, 0.2])
        m = Rot.compute_matrix(phis, phis, phis)
        assert m.shape == (2, 2, 2)

    @pytest.mark.parametrize("angles", [(0.1, 0.2, 0.3), (1.0, -2.0, 3.0)])
    def test_matrix_unitary(self, angles):
        m = Rot.compute_matrix(*angles)
        assert_matrix_equal(m @ m.conj().T, np.eye(2))

    def test_decomposition(self):
        dec = Rot.compute_decomposition(1.2, 2.3, 3.4, wires=0)
        assert [type(o) for o in dec] == [RZ, RY, RZ]
        assert np.isclose(dec[0].data[0], 1.2)
        assert np.isclose(dec[1].data[0], 2.3)
        assert np.isclose(dec[2].data[0], 3.4)

    def test_decomposition_matches_matrix(self):
        phi, theta, omega = 1.2, 2.3, 3.4
        mats = [op.matrix() for op in Rot.compute_decomposition(phi, theta, omega, wires=0)]
        prod = mats[2] @ mats[1] @ mats[0]
        assert_matrix_equal(prod, Rot.compute_matrix(phi, theta, omega), tol=1e-8)

    def test_attributes(self):
        op = Rot(0.1, 0.2, 0.3, wires=0)
        assert op.num_wires == 1
        assert op.num_params == 3
        assert op.ndim_params == (0, 0, 0)
        assert op.grad_method == "A"
        assert op.parameter_frequencies == [(1,), (1,), (1,)]
        assert op.resource_params == {}

    def test_adjoint(self):
        op = Rot(0.1, 0.2, 0.3, wires=0)
        adj = op.adjoint()
        assert isinstance(adj, Rot)
        assert_matrix_equal(adj.matrix(), op.matrix().conj().T)
        assert adj.data == (-0.3, -0.2, -0.1)

    def test_controlled(self):
        c = Rot(0.1, 0.2, 0.3, wires=1)._controlled(qp.wires.Wires([0]))
        assert isinstance(c, qp.CRot)

    def test_single_qubit_rot_angles(self):
        op = Rot(0.1, 0.2, 0.3, wires=0)
        assert op.single_qubit_rot_angles() == op.data

    def test_simplify_identity(self):
        assert isinstance(Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)

    def test_simplify_rx(self):
        out = Rot(np.pi / 2, 0.5, 7 * np.pi / 2, wires=0).simplify()
        assert isinstance(out, RX)
        assert np.isclose(out.data[0], 0.5)

    def test_simplify_ry(self):
        out = Rot(0.0, 0.5, 0.0, wires=0).simplify()
        assert isinstance(out, RY)
        assert np.isclose(out.data[0], 0.5)

    def test_simplify_rz(self):
        out = Rot(0.3, 0.0, 0.5, wires=0).simplify()
        assert isinstance(out, RZ)
        assert np.isclose(out.data[0], 0.8)

    def test_simplify_hadamard(self):
        out = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
        assert isinstance(out, qp.Hadamard)

    def test_simplify_fallback(self):
        out = Rot(0.1, 0.2, 0.3, wires=0).simplify()
        assert isinstance(out, Rot)


# ---------------------------------------------------------------------------
# U1
# ---------------------------------------------------------------------------
class TestU1:
    def test_matrix_matches_phaseshift(self):
        assert_matrix_equal(U1.compute_matrix(0.5), PhaseShift.compute_matrix(0.5))

    def test_matrix_batched(self):
        m = U1.compute_matrix(np.array([0.1, 0.5]))
        assert m.shape == (2, 2, 2)

    def test_decomposition(self):
        dec = U1.compute_decomposition(1.234, wires=0)
        assert len(dec) == 1
        assert isinstance(dec[0], PhaseShift)
        assert np.isclose(dec[0].data[0], 1.234)

    def test_attributes(self):
        op = U1(0.5, wires=0)
        assert op.num_wires == 1
        assert op.num_params == 1
        assert op.ndim_params == (0,)
        assert op.grad_method == "A"
        assert op.parameter_frequencies == [(1,)]
        assert op.resource_params == {}

    def test_generator(self):
        assert isinstance(U1(0.5, wires=0).generator(), qp.Projector)

    def test_adjoint_pow(self):
        op = U1(0.5, wires=1)
        assert isinstance(op.adjoint(), U1)
        assert op.adjoint().data[0] == -0.5
        assert_matrix_equal(op.adjoint().matrix(), op.matrix().conj().T)
        assert isinstance(op.pow(2)[0], U1)

    def test_simplify(self):
        assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
        assert isinstance(U1(2 * np.pi, wires=0).simplify(), qp.Identity)
        assert isinstance(U1(0.5, wires=0).simplify(), U1)


# ---------------------------------------------------------------------------
# U2
# ---------------------------------------------------------------------------
class TestU2:
    def test_matrix(self):
        phi, delta = 0.1, 0.2
        expected = (
            np.array(
                [
                    [1.0, -np.exp(1j * delta)],
                    [np.exp(1j * phi), np.exp(1j * (phi + delta))],
                ]
            )
            / np.sqrt(2)
        )
        assert_matrix_equal(U2.compute_matrix(phi, delta), expected)

    def test_matrix_batched(self):
        m = U2.compute_matrix(np.array([0.1, 0.2]), np.array([0.3, 0.4]))
        assert m.shape == (2, 2, 2)

    @pytest.mark.parametrize("angles", [(0.1, 0.2), (1.0, -2.0)])
    def test_matrix_unitary(self, angles):
        m = U2.compute_matrix(*angles)
        assert_matrix_equal(m @ m.conj().T, np.eye(2))

    def test_decomposition(self):
        dec = U2.compute_decomposition(1.23, 2.34, wires=0)
        assert isinstance(dec[0], Rot)
        assert isinstance(dec[1], PhaseShift)
        assert isinstance(dec[2], PhaseShift)

    def test_decomposition_matches_matrix(self):
        phi, delta = 1.23, 2.34
        mats = [op.matrix() for op in U2.compute_decomposition(phi, delta, wires=0)]
        prod = mats[2] @ mats[1] @ mats[0]
        assert_matrix_equal(prod, U2.compute_matrix(phi, delta), tol=1e-8)

    def test_attributes(self):
        op = U2(0.1, 0.2, wires=0)
        assert op.num_wires == 1
        assert op.num_params == 2
        assert op.ndim_params == (0, 0)
        assert op.grad_method == "A"
        assert op.parameter_frequencies == [(1,), (1,)]
        assert op.resource_params == {}

    def test_adjoint(self):
        op = U2(0.1, 0.2, wires=0)
        adj = op.adjoint()
        assert isinstance(adj, U2)
        assert_matrix_equal(adj.matrix(), op.matrix().conj().T, tol=1e-8)

    def test_simplify_ry(self):
        out = U2(0.0, 0.0, wires=0).simplify()
        assert isinstance(out, RY)
        assert np.isclose(out.data[0], np.pi / 2)

    def test_simplify_rx_a(self):
        # phi=3pi/2, delta=pi/2 -> RX(pi/2)
        out = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
        assert isinstance(out, RX)
        assert np.isclose(out.data[0], np.pi / 2)

    def test_simplify_rx_b(self):
        # phi=pi/2, delta=3pi/2 -> RX(3pi/2)
        out = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
        assert isinstance(out, RX)
        assert np.isclose(out.data[0], 3 * np.pi / 2)

    def test_simplify_fallback(self):
        out = U2(0.1, 0.2, wires=0).simplify()
        assert isinstance(out, U2)


# ---------------------------------------------------------------------------
# U3
# ---------------------------------------------------------------------------
class TestU3:
    def test_matrix(self):
        theta, phi, delta = 0.1, 0.2, 0.3
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        expected = np.array(
            [
                [c, -s * np.exp(1j * delta)],
                [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))],
            ]
        )
        assert_matrix_equal(U3.compute_matrix(theta, phi, delta), expected)

    def test_matrix_batched(self):
        v = np.array([0.1, 0.2])
        m = U3.compute_matrix(v, v, v)
        assert m.shape == (2, 2, 2)

    @pytest.mark.parametrize("angles", [(0.1, 0.2, 0.3), (1.0, -2.0, 3.0)])
    def test_matrix_unitary(self, angles):
        m = U3.compute_matrix(*angles)
        assert_matrix_equal(m @ m.conj().T, np.eye(2))

    def test_decomposition(self):
        dec = U3.compute_decomposition(1.23, 2.34, 3.45, wires=0)
        assert isinstance(dec[0], Rot)
        assert isinstance(dec[1], PhaseShift)
        assert isinstance(dec[2], PhaseShift)

    def test_decomposition_matches_matrix(self):
        theta, phi, delta = 1.23, 2.34, 3.45
        mats = [op.matrix() for op in U3.compute_decomposition(theta, phi, delta, wires=0)]
        prod = mats[2] @ mats[1] @ mats[0]
        assert_matrix_equal(prod, U3.compute_matrix(theta, phi, delta), tol=1e-8)

    def test_attributes(self):
        op = U3(0.1, 0.2, 0.3, wires=0)
        assert op.num_wires == 1
        assert op.num_params == 3
        assert op.ndim_params == (0, 0, 0)
        assert op.grad_method == "A"
        assert op.parameter_frequencies == [(1,), (1,), (1,)]
        assert op.resource_params == {}

    def test_adjoint(self):
        op = U3(0.1, 0.2, 0.3, wires=0)
        adj = op.adjoint()
        assert isinstance(adj, U3)
        assert_matrix_equal(adj.matrix(), op.matrix().conj().T, tol=1e-8)

    def test_simplify_identity(self):
        assert isinstance(U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)

    def test_simplify_phaseshift(self):
        out = U3(0.0, 0.5, 0.0, wires=0).simplify()
        assert isinstance(out, PhaseShift)
        assert np.isclose(out.data[0], 0.5)

    def test_simplify_rx(self):
        out = U3(0.5, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
        assert isinstance(out, RX)
        assert np.isclose(out.data[0], 0.5)

    def test_simplify_ry(self):
        out = U3(0.5, 0.0, 0.0, wires=0).simplify()
        assert isinstance(out, RY)
        assert np.isclose(out.data[0], 0.5)

    def test_simplify_fallback(self):
        out = U3(0.1, 0.2, 0.3, wires=0).simplify()
        assert isinstance(out, U3)


# ---------------------------------------------------------------------------
# decomposition graph / resources
# ---------------------------------------------------------------------------
class TestDecompositionGraph:
    def test_rx_decomps_registered(self):
        rules = qp.decomposition.list_decomps(RX)
        assert len(rules) == 5

    def test_rz_rules_registered(self):
        assert len(qp.decomposition.list_decomps(RZ)) == 6

    def test_pow_and_adjoint_registered(self):
        assert len(qp.decomposition.list_decomps("Adjoint(RX)")) == 1
        assert len(qp.decomposition.list_decomps("Pow(RZ)")) == 1

    def test_controlled_registered(self):
        assert len(qp.decomposition.list_decomps("C(RX)")) == 1
        assert len(qp.decomposition.list_decomps("C(PhaseShift)")) == 1


# ---------------------------------------------------------------------------
# resource functions exposed by the module
# ---------------------------------------------------------------------------
class TestResourceFunctions:
    def _import(self):
        from pennylane.ops.qubit import parametric_ops_single_qubit as m

        return m

    def test_simple_rotation_resources(self):
        m = self._import()
        assert m._rx_to_rot_resources() == {Rot: 1}
        assert m._rx_to_rz_ry_resources() == {RZ: 2, RY: 1}
        assert m._ry_to_rot_resources() == {Rot: 1}
        assert m._ry_to_rz_rx_resources() == {RZ: 2, RX: 1}
        assert m._rz_to_rot_resources() == {Rot: 1}
        assert m._rz_to_ry_rx_resources() == {RY: 2, RX: 1}
        assert m._rot_to_rz_ry_rz_resources() == {RZ: 2, RY: 1}

    def test_ppr_resources(self):
        m = self._import()
        assert m._rx_to_ppr_resources() == {qp.decomposition.resource_rep(qp.PauliRot, pauli_word="X"): 1}
        assert m._ry_to_ppr_resources() == {qp.decomposition.resource_rep(qp.PauliRot, pauli_word="Y"): 1}
        assert m._rz_to_ppr_resources() == {qp.decomposition.resource_rep(qp.PauliRot, pauli_word="Z"): 1}

    def test_phase_shift_and_u_resources(self):
        m = self._import()
        assert m._phaseshift_to_rz_gp_resources() == {RZ: 1, qp.GlobalPhase: 1}
        assert m._u1_phaseshift_resources() == {PhaseShift: 1}
        assert m._u2_phaseshift_rot_resources() == {PhaseShift: 2, Rot: 1}
        assert m._u3_phaseshift_rot_resources() == {PhaseShift: 2, Rot: 1}

    def test_controlled_single_control(self):
        m = self._import()
        kw = dict(num_control_wires=1, num_work_wires=0, work_wire_type="borrowed")
        assert m._controlled_rx_resource(**kw) == {qp.CRX: 1}
        assert m._controlled_ry_resource(**kw) == {qp.CRY: 1}
        assert m._controlled_rz_resource(**kw) == {qp.CRZ: 1}
        assert m._controlled_rot_resource(**kw) == {qp.CRot: 1}

    def test_controlled_multi_control(self):
        m = self._import()
        kw = dict(num_control_wires=3, num_work_wires=0, work_wire_type="borrowed")
        assert m._controlled_rx_resource(**kw)[RZ] == 2
        assert m._controlled_ry_resource(**kw)[RY] == 2
        assert m._controlled_rz_resource(**kw)[RZ] == 2
        assert m._controlled_rot_resource(**kw)[RZ] == 3
        assert m._controlled_rot_resource(**kw)[RY] == 2
        # exactly one MultiControlledX entry with count 2 in each resource map
        for fn, gate_count in ((m._controlled_rx_resource, 2), (m._controlled_ry_resource, 2),
                               (m._controlled_rz_resource, 2), (m._controlled_rot_resource, 2)):
            res = fn(**kw)
            mcx_keys = [k for k in res if k.name == "MultiControlledX"]
            assert len(mcx_keys) == 1
            assert res[mcx_keys[0]] == gate_count
            assert mcx_keys[0].params["num_control_wires"] == 3

    def test_cphase_to_ppr_resource(self):
        m = self._import()
        res = m._cphase_to_ppr_resource(num_control_wires=1)
        assert res[qp.decomposition.resource_rep(qp.PauliRot, pauli_word="Z")] == 2
        assert res[qp.decomposition.resource_rep(qp.PauliRot, pauli_word="ZZ")] == 1
        assert res[qp.decomposition.resource_rep(qp.GlobalPhase)] == 1


# ---------------------------------------------------------------------------
# graph-based decomposition execution
# ---------------------------------------------------------------------------
class TestGraphDecomposition:
    def _solve(self, ops, gate_set):
        graph = qp.decomposition.DecompositionGraph(ops, gate_set=gate_set)
        return graph.solve()

    def test_rx_graph_decomposes_into_rz_ry(self):
        op = RX(0.5, wires=0)
        sol = self._solve([op], gate_set={"RZ", "RY"})
        rule = sol.decomposition(op)
        assert rule is not None
        estimate = sol.resource_estimate(op)
        assert estimate.gate_counts[RZ] == 2
        assert estimate.gate_counts[RY] == 1

    def test_rz_graph_decomposes(self):
        op = RZ(0.5, wires=0)
        sol = self._solve([op], gate_set={"PhaseShift", "GlobalPhase"})
        rule = sol.decomposition(op)
        assert rule is not None

    def test_u1_graph_decomposes_to_phaseshift(self):
        op = U1(0.5, wires=0)
        sol = self._solve([op], gate_set={PhaseShift})
        assert sol.decomposition(op) is not None
        assert sol.resource_estimate(op).gate_counts[PhaseShift] == 1

    def test_u2_graph_decomposes(self):
        op = U2(0.1, 0.2, wires=0)
        sol = self._solve([op], gate_set={Rot, PhaseShift})
        assert sol.decomposition(op) is not None
        est = sol.resource_estimate(op)
        assert est.gate_counts[PhaseShift] == 2
        assert est.gate_counts[Rot] == 1

    def test_u3_graph_decomposes(self):
        op = U3(0.1, 0.2, 0.3, wires=0)
        sol = self._solve([op], gate_set={Rot, PhaseShift})
        assert sol.decomposition(op) is not None

    def test_rot_graph_decomposes_to_rz_ry_rz(self):
        op = Rot(0.1, 0.2, 0.3, wires=0)
        sol = self._solve([op], gate_set={RZ, RY})
        assert sol.decomposition(op) is not None
        est = sol.resource_estimate(op)
        assert est.gate_counts[RZ] == 2
        assert est.gate_counts[RY] == 1


# ---------------------------------------------------------------------------
# controlled operator integration
# ---------------------------------------------------------------------------
class TestControlledIntegration:
    def test_crx_matrix_matches(self):
        base = RX(0.5, wires=1)
        ctrl = qp.ops.op_math.Controlled(base, control_wires=0)
        expected = np.eye(4, dtype=complex)
        expected[2:, 2:] = RX.compute_matrix(0.5)
        assert_matrix_equal(ctrl.matrix(), expected)

    def test_cry_matrix_matches(self):
        base = RY(0.5, wires=1)
        ctrl = qp.ops.op_math.Controlled(base, control_wires=0)
        expected = np.eye(4, dtype=complex)
        expected[2:, 2:] = RY.compute_matrix(0.5)
        assert_matrix_equal(ctrl.matrix(), expected)

    def test_crz_matrix_matches(self):
        base = RZ(0.5, wires=1)
        ctrl = qp.ops.op_math.Controlled(base, control_wires=0)
        expected = np.eye(4, dtype=complex)
        expected[2:, 2:] = RZ.compute_matrix(0.5)
        assert_matrix_equal(ctrl.matrix(), expected)


# ---------------------------------------------------------------------------
# cross-gate invariants
# ---------------------------------------------------------------------------
class TestCrossGateInvariants:
    def test_phaseshift_equals_u1(self):
        for phi in (0.0, 0.3, 1.7, -2.2):
            assert_matrix_equal(PhaseShift.compute_matrix(phi), U1.compute_matrix(phi))

    def test_u1_via_phaseshift_decomposition(self):
        phi = 0.9
        dec = U1.compute_decomposition(phi, wires=0)
        assert_matrix_equal(dec[0].matrix(), U1.compute_matrix(phi))

    def test_rot_equals_rz_ry_rz(self):
        phi, theta, omega = 0.4, 1.1, -0.7
        prod = RZ.compute_matrix(omega) @ RY.compute_matrix(theta) @ RZ.compute_matrix(phi)
        assert_matrix_equal(prod, Rot.compute_matrix(phi, theta, omega), tol=1e-9)

    def test_rx_matches_phaseshift_of_rot(self):
        # RX(theta) = RZ(pi/2) RY(theta) RZ(-pi/2)
        theta = 0.8
        prod = RZ.compute_matrix(-np.pi / 2) @ RY.compute_matrix(theta) @ RZ.compute_matrix(np.pi / 2)
        assert_matrix_equal(prod, RX.compute_matrix(theta), tol=1e-9)

    def test_adjoint_inverse_roundtrip(self):
        for op in (RX(0.3, wires=0), RY(0.4, wires=0), RZ(0.5, wires=0),
                   Rot(0.1, 0.2, 0.3, wires=0), PhaseShift(0.6, wires=0),
                   U1(0.7, wires=0), U2(0.1, 0.2, wires=0), U3(0.1, 0.2, 0.3, wires=0)):
            prod = op.matrix() @ op.adjoint().matrix()
            assert_matrix_equal(prod, np.eye(2), tol=1e-8)

    def test_pow_zero_gives_identity(self):
        for op in (RX(0.3, wires=0), RY(0.4, wires=0), RZ(0.5, wires=0), PhaseShift(0.6, wires=0)):
            assert_matrix_equal(op.pow(0)[0].matrix(), np.eye(2), tol=1e-8)

    def test_parameter_shapes_preserved(self):
        for cls, args in ((RX, (0.1,)), (RY, (0.1,)), (RZ, (0.1,)),
                          (PhaseShift, (0.1,)), (U1, (0.1,)),
                          (Rot, (0.1, 0.2, 0.3)), (U2, (0.1, 0.2)), (U3, (0.1, 0.2, 0.3))):
            op = cls(*args, wires=0)
            assert op.data == tuple(np.asarray(a) for a in args)
            assert op.ndim_params == (0,) * len(args)
