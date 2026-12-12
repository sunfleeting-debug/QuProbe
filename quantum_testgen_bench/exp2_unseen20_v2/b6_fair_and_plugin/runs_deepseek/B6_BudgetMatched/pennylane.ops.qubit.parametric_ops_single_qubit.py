"""Deterministic unit tests for
``pennylane.ops.qubit.parametric_ops_single_qubit``.

Everything is imported from the real installed package (never from
``target_source_readonly``).  Tests are fast, deterministic and self-contained.
"""

import math

import numpy as np
import pytest
import scipy.sparse as sparse

import pennylane as qp
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit import parametric_ops_single_qubit as mod
from pennylane.ops.qubit.parametric_ops_single_qubit import (
    PhaseShift,
    Rot,
    RX,
    RY,
    RZ,
    U1,
    U2,
    U3,
    _can_replace,
)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

I2 = np.eye(2, dtype=complex)


def prod_matrix(ops):
    """Return the matrix product of a sequence of operators (left to right)."""
    mat = I2
    for op in ops:
        mat = mat @ qp.matrix(op)
    return mat


def assert_unitary(mat, atol=1e-10):
    mat = np.asarray(mat)
    assert np.allclose(mat @ mat.conj().T, np.eye(mat.shape[-1]), atol=atol)


SINGLE_PARAM_GATES = [RX, RY, RZ, PhaseShift, U1]


# ---------------------------------------------------------------------------
# module level helper
# ---------------------------------------------------------------------------


class TestCanReplace:
    def test_true_when_close_and_not_trainable(self):
        assert _can_replace(0.0, 0)
        assert _can_replace(np.pi / 2, np.pi / 2)

    def test_false_when_not_close(self):
        assert not _can_replace(0.1, 0)
        assert not _can_replace(np.pi / 2, 0)

    def test_false_for_trainable_autograd_tensor(self):
        pnp = pytest.importorskip("pennylane.numpy")
        x = pnp.array(0.0, requires_grad=True)
        assert not _can_replace(x, 0)

    def test_false_for_trainable_torch_tensor(self):
        torch = pytest.importorskip("torch")
        x = torch.tensor(0.0, requires_grad=True)
        assert not _can_replace(x, 0)

    def test_plain_tensor_close_is_true(self):
        torch = pytest.importorskip("torch")
        assert _can_replace(torch.tensor(0.0), 0)


# ---------------------------------------------------------------------------
# class level metadata
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("op", SINGLE_PARAM_GATES)
def test_single_param_gate_metadata(op):
    assert op.num_wires == 1
    assert op.num_params == 1
    assert op.ndim_params == (0,)
    assert op.grad_method == "A"
    assert op.parameter_frequencies == [(1,)]
    assert op.resource_params.fget is not None  # property exists
    assert op(0.3, wires=0).resource_params == {}
    assert len(op(0.3, wires=0).data) == 1


def test_rot_metadata():
    assert Rot.num_wires == 1
    assert Rot.num_params == 3
    assert Rot.ndim_params == (0, 0, 0)
    assert Rot.parameter_frequencies == [(1,), (1,), (1,)]
    assert Rot(0.1, 0.2, 0.3, wires=0).resource_params == {}


def test_u2_metadata():
    assert U2.num_wires == 1
    assert U2.num_params == 2
    assert U2.ndim_params == (0, 0)
    assert U2.parameter_frequencies == [(1,), (1,)]
    assert U2(0.1, 0.2, wires=0).resource_params == {}


def test_u3_metadata():
    assert U3.num_wires == 1
    assert U3.num_params == 3
    assert U3.ndim_params == (0, 0, 0)
    assert U3.parameter_frequencies == [(1,), (1,), (1,)]
    assert U3(0.1, 0.2, 0.3, wires=0).resource_params == {}


def test_repr_and_id():
    op = RX(0.5, wires=1, id="my_id")
    assert op.id == "my_id"
    assert op.wires == qp.wires.Wires([1])
    assert "0.5" in repr(op)


# ---------------------------------------------------------------------------
# matrix representations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("theta", [0.0, 0.1, -1.3, np.pi, 2 * np.pi, 5.7])
def test_rx_matrix(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]])
    got = RX.compute_matrix(theta)
    assert np.allclose(got, expected)
    assert np.allclose(RX(theta, wires=0).matrix(), expected)
    assert_unitary(got)


@pytest.mark.parametrize("theta", [0.0, 0.1, -1.3, np.pi, 2 * np.pi, 5.7])
def test_ry_matrix(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]])
    got = RY.compute_matrix(theta)
    assert np.allclose(got, expected)
    assert np.allclose(RY(theta, wires=0).matrix(), expected)
    assert_unitary(got)


@pytest.mark.parametrize("theta", [0.0, 0.1, -1.3, np.pi, 2 * np.pi, 5.7])
def test_rz_matrix(theta):
    expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
    got = RZ.compute_matrix(theta)
    assert np.allclose(got, expected)
    assert np.allclose(RZ(theta, wires=0).matrix(), expected)
    assert_unitary(got)


@pytest.mark.parametrize("phi", [0.0, 0.1, -1.3, np.pi, 2 * np.pi, 5.7])
def test_phaseshift_matrix(phi):
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    got = PhaseShift.compute_matrix(phi)
    assert np.allclose(got, expected)
    assert np.allclose(PhaseShift(phi, wires=0).matrix(), expected)
    assert_unitary(got)


@pytest.mark.parametrize("phi", [0.0, 0.1, 2.2, -3.0])
def test_u1_matrix_matches_phaseshift(phi):
    assert np.allclose(U1.compute_matrix(phi), PhaseShift.compute_matrix(phi))
    assert np.allclose(U1(phi, wires=0).matrix(), np.array([[1, 0], [0, np.exp(1j * phi)]]))


@pytest.mark.parametrize("angles", [(0.0, 0.0, 0.0), (0.1, 0.2, 0.3), (1.2, -0.7, 2.5)])
def test_rot_matrix(angles):
    phi, theta, omega = angles
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    expected = np.array(
        [
            [np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s],
            [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c],
        ]
    )
    got = Rot.compute_matrix(phi, theta, omega)
    assert np.allclose(got, expected)
    assert np.allclose(Rot(phi, theta, omega, wires=0).matrix(), expected)
    assert_unitary(got)


@pytest.mark.parametrize("angles", [(0.0, 0.0, 0.0), (0.1, 0.2, 0.3), (1.2, -0.7, 2.5)])
def test_rot_matrix_is_rz_ry_rz(angles):
    phi, theta, omega = angles
    composed = prod_matrix([RZ(phi, wires=0), RY(theta, wires=0), RZ(omega, wires=0)])
    assert np.allclose(composed, Rot.compute_matrix(phi, theta, omega))


@pytest.mark.parametrize("angles", [(0.0, 0.0), (0.1, 0.2), (1.2, -0.7)])
def test_u2_matrix(angles):
    phi, delta = angles
    expected = (
        np.array(
            [
                [1, -np.exp(1j * delta)],
                [np.exp(1j * phi), np.exp(1j * (phi + delta))],
            ]
        )
        / np.sqrt(2)
    )
    got = U2.compute_matrix(phi, delta)
    assert np.allclose(got, expected)
    assert np.allclose(U2(phi, delta, wires=0).matrix(), expected)
    assert_unitary(got)


@pytest.mark.parametrize("angles", [(0.0, 0.0, 0.0), (0.1, 0.2, 0.3), (1.2, -0.7, 2.5)])
def test_u3_matrix(angles):
    theta, phi, delta = angles
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    expected = np.array(
        [
            [c, -np.exp(1j * delta) * s],
            [np.exp(1j * phi) * s, np.exp(1j * (phi + delta)) * c],
        ]
    )
    got = U3.compute_matrix(theta, phi, delta)
    assert np.allclose(got, expected)
    assert np.allclose(U3(theta, phi, delta, wires=0).matrix(), expected)
    assert_unitary(got)


def test_identity_special_cases():
    assert np.allclose(RX.compute_matrix(0.0), I2)
    assert np.allclose(RY.compute_matrix(0.0), I2)
    assert np.allclose(RZ.compute_matrix(0.0), I2)
    assert np.allclose(PhaseShift.compute_matrix(0.0), I2)
    # RX(2 pi) = -i X * ... = -I
    assert np.allclose(RX.compute_matrix(2 * np.pi), -I2)
    assert np.allclose(RZ.compute_matrix(2 * np.pi), -I2)
    # RZ(pi) = -i Z
    assert np.allclose(RZ.compute_matrix(np.pi), np.diag([-1j, 1j]))


# ---------------------------------------------------------------------------
# batched / vectorized matrix inputs
# ---------------------------------------------------------------------------


def test_batched_rx_matrix():
    thetas = np.array([0.1, 0.2, 0.3])
    got = RX.compute_matrix(thetas)
    assert got.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        assert np.allclose(got[i], RX.compute_matrix(t))


def test_batched_ry_matrix():
    thetas = np.array([0.1, 0.2, 0.3])
    got = RY.compute_matrix(thetas)
    assert got.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        assert np.allclose(got[i], RY.compute_matrix(t))


def test_batched_rz_matrix():
    thetas = np.array([0.1, 0.2, 0.3])
    got = RZ.compute_matrix(thetas)
    assert got.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        assert np.allclose(got[i], RZ.compute_matrix(t))


def test_batched_phaseshift_matrix():
    phis = np.array([0.1, 0.2, 0.3])
    got = PhaseShift.compute_matrix(phis)
    assert got.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        assert np.allclose(got[i], PhaseShift.compute_matrix(p))


def test_batched_u2_and_u3_matrices():
    p = np.array([0.1, 0.2])
    d = np.array([0.3, 0.4])
    t = np.array([0.5, 0.6])
    assert U2.compute_matrix(p, d).shape == (2, 2, 2)
    assert U3.compute_matrix(t, p, d).shape == (2, 2, 2)
    assert np.allclose(U2.compute_matrix(p, d)[0], U2.compute_matrix(0.1, 0.3))
    assert np.allclose(U3.compute_matrix(t, p, d)[1], U3.compute_matrix(0.6, 0.2, 0.4))


def test_batched_rot_matrix():
    p = np.array([0.1, 0.2])
    t = np.array([0.3, 0.4])
    w = np.array([0.5, 0.6])
    got = Rot.compute_matrix(p, t, w)
    assert got.shape == (2, 2, 2)
    assert np.allclose(got[0], Rot.compute_matrix(0.1, 0.3, 0.5))


# ---------------------------------------------------------------------------
# sparse matrices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gate", [RX, RY, RZ])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_sparse_matrices(gate, fmt):
    theta = 0.7
    smat = gate.compute_sparse_matrix(theta, format=fmt)
    assert sparse.issparse(smat)
    assert smat.format == fmt
    assert np.allclose(smat.toarray(), gate.compute_matrix(theta))


# ---------------------------------------------------------------------------
# eigvals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("theta", [0.0, 0.5, np.pi, 3.3])
def test_rz_eigvals(theta):
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    assert np.allclose(RZ.compute_eigvals(theta), expected)
    assert np.allclose(RZ(theta, wires=0).eigvals(), expected)


def test_rz_eigvals_batched():
    thetas = np.array([0.1, 0.2])
    got = RZ.compute_eigvals(thetas)
    assert got.shape == (2, 2)
    assert np.allclose(got[0], RZ.compute_eigvals(0.1))


@pytest.mark.parametrize("phi", [0.0, 0.5, np.pi, 3.3])
def test_phaseshift_eigvals(phi):
    expected = np.array([1.0, np.exp(1j * phi)])
    assert np.allclose(PhaseShift.compute_eigvals(phi), expected)
    assert np.allclose(PhaseShift(phi, wires=0).eigvals(), expected)


def test_phaseshift_eigvals_batched():
    phis = np.array([0.1, 0.2])
    got = PhaseShift.compute_eigvals(phis)
    assert got.shape == (2, 2)
    assert np.allclose(got[1], PhaseShift.compute_eigvals(0.2))


# ---------------------------------------------------------------------------
# generators
# ---------------------------------------------------------------------------


def test_generators():
    for gate, pauli in [(RX, qp.PauliX), (RY, qp.PauliY), (RZ, qp.PauliZ)]:
        gen = gate(0.5, wires=0).generator()
        expected = qp.Hamiltonian([-0.5], [pauli(wires=0)])
        assert qp.equal(gen, expected)
        assert np.allclose(qp.matrix(gen), qp.matrix(expected))


def test_phaseshift_generator_is_projector():
    gen = PhaseShift(0.5, wires=0).generator()
    assert isinstance(gen, qp.Projector)
    assert np.allclose(gen.matrix(), qp.Projector(np.array([1]), wires=0).matrix())
    assert np.allclose(U1(0.5, wires=0).generator().matrix(), gen.matrix())


# ---------------------------------------------------------------------------
# adjoint
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gate", SINGLE_PARAM_GATES)
def test_adjoint_single_param(gate):
    op = gate(0.7, wires=2)
    adj = op.adjoint()
    assert type(adj) is gate
    assert np.allclose(adj.data[0], -0.7)
    assert adj.wires == op.wires


@pytest.mark.parametrize("gate", [RX, RY, RZ, PhaseShift, U1])
def test_adjoint_matrix_is_dagger(gate):
    op = gate(0.7, wires=0)
    assert np.allclose(qp.matrix(op.adjoint()), qp.matrix(op).conj().T)


def test_rot_adjoint():
    op = Rot(0.1, 0.2, 0.3, wires=1)
    adj = op.adjoint()
    assert type(adj) is Rot
    assert np.allclose(adj.data, [-0.3, -0.2, -0.1])
    assert np.allclose(qp.matrix(adj), qp.matrix(op).conj().T)


def test_u2_adjoint():
    op = U2(0.1, 0.2, wires=0)
    adj = op.adjoint()
    assert type(adj) is U2
    new_delta = (np.pi - 0.1) % (2 * np.pi)
    new_phi = (np.pi - 0.2) % (2 * np.pi)
    assert np.allclose(adj.data, [new_phi, new_delta])
    assert np.allclose(qp.matrix(adj), qp.matrix(op).conj().T)


def test_u3_adjoint():
    op = U3(0.1, 0.2, 0.3, wires=0)
    adj = op.adjoint()
    assert type(adj) is U3
    assert np.allclose(adj.data[0], 0.1)
    assert np.allclose(qp.matrix(adj), qp.matrix(op).conj().T)


def test_adjoint_twice_is_original_matrix():
    for op in [RX(0.4, 0), RY(0.4, 0), RZ(0.4, 0), PhaseShift(0.4, 0), Rot(0.1, 0.2, 0.3, 0)]:
        assert np.allclose(qp.matrix(op.adjoint().adjoint()), qp.matrix(op))


# ---------------------------------------------------------------------------
# pow
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gate", SINGLE_PARAM_GATES)
@pytest.mark.parametrize("z", [0, 1, 2, -1, 0.5])
def test_pow_single_param(gate, z):
    op = gate(0.7, wires=0)
    (powed,) = op.pow(z)
    assert type(powed) is gate
    assert np.allclose(powed.data[0], 0.7 * z)


@pytest.mark.parametrize("z", [1, 2, 3])
def test_pow_matrix_matches_matrix_power(z):
    for op in [RX(0.7, 0), RY(0.7, 0), RZ(0.7, 0), PhaseShift(0.7, 0)]:
        (powed,) = op.pow(z)
        expected = np.linalg.matrix_power(qp.matrix(op), z)
        assert np.allclose(qp.matrix(powed), expected)


def test_rot_and_u2_u3_pow():
    (r,) = Rot(0.1, 0.2, 0.3, wires=0).pow(2)
    assert type(r) is Rot and np.allclose(r.data, [0.2, 0.4, 0.6])
    (u2,) = U2(0.1, 0.2, wires=0).pow(3)
    assert type(u2) is U2 and np.allclose(u2.data, [0.3, 0.6])
    (u3,) = U3(0.1, 0.2, 0.3, wires=0).pow(2)
    assert type(u3) is U3 and np.allclose(u3.data, [0.2, 0.4, 0.6])


# ---------------------------------------------------------------------------
# decomposition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gate", [RX, RY, RZ])
def test_rotation_decomposition_undefined(gate):
    assert gate.has_decomposition is False
    with pytest.raises(DecompositionUndefinedError):
        gate.compute_decomposition(0.5, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        gate(0.5, wires=0).decomposition()


@pytest.mark.parametrize("phi", [0.0, 0.5, -1.2, 3.0])
def test_phaseshift_decomposition(phi):
    ops = PhaseShift.compute_decomposition(phi, wires=0)
    assert [type(o).__name__ for o in ops] == ["RZ", "GlobalPhase"]
    assert np.allclose(prod_matrix(ops), PhaseShift.compute_matrix(phi))
    assert np.allclose(prod_matrix(PhaseShift(phi, wires=0).decomposition()), qp.matrix(PhaseShift(phi, wires=0)))


def test_u1_decomposition():
    ops = U1.compute_decomposition(0.7, wires=0)
    assert len(ops) == 1 and type(ops[0]) is PhaseShift
    assert np.allclose(prod_matrix(ops), U1.compute_matrix(0.7))


@pytest.mark.parametrize("angles", [(0.0, 0.0, 0.0), (0.1, 0.2, 0.3), (1.2, -0.7, 2.5)])
def test_rot_decomposition(angles):
    phi, theta, omega = angles
    ops = Rot.compute_decomposition(phi, theta, omega, wires=0)
    assert [type(o).__name__ for o in ops] == ["RZ", "RY", "RZ"]
    assert np.allclose(prod_matrix(ops), Rot.compute_matrix(phi, theta, omega))


@pytest.mark.parametrize("angles", [(0.0, 0.0), (0.1, 0.2), (1.2, -0.7)])
def test_u2_decomposition(angles):
    phi, delta = angles
    ops = U2.compute_decomposition(phi, delta, wires=0)
    assert [type(o).__name__ for o in ops] == ["Rot", "PhaseShift", "PhaseShift"]
    assert np.allclose(prod_matrix(ops), U2.compute_matrix(phi, delta), atol=1e-10)


@pytest.mark.parametrize("angles", [(0.0, 0.0, 0.0), (0.1, 0.2, 0.3), (1.2, -0.7, 2.5)])
def test_u3_decomposition(angles):
    theta, phi, delta = angles
    ops = U3.compute_decomposition(theta, phi, delta, wires=0)
    assert [type(o).__name__ for o in ops] == ["Rot", "PhaseShift", "PhaseShift"]
    assert np.allclose(prod_matrix(ops), U3.compute_matrix(theta, phi, delta), atol=1e-10)


def test_rot_matches_u3_when_angles_align():
    # U3(theta, phi, delta) == Rot(phi, theta, -phi?) -- use documented relation via decomposition
    theta, phi, delta = 0.4, 0.9, -1.1
    assert np.allclose(
        qp.matrix(U3(theta, phi, delta, wires=0)),
        prod_matrix(U3.compute_decomposition(theta, phi, delta, wires=0)),
    )


# ---------------------------------------------------------------------------
# simplify
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gate", SINGLE_PARAM_GATES)
def test_simplify_zero_becomes_identity(gate):
    result = gate(0.0, wires=1).simplify()
    assert type(result) is qp.Identity
    assert result.wires == qp.wires.Wires([1])


@pytest.mark.parametrize("gate", [RX, RY, RZ])
def test_simplify_periodic_zero_becomes_identity(gate):
    assert type(gate(4 * np.pi, wires=0).simplify()) is qp.Identity


@pytest.mark.parametrize("gate", [PhaseShift, U1])
def test_simplify_phaseshift_period(gate):
    assert type(gate(2 * np.pi, wires=0).simplify()) is qp.Identity
    reduced = gate(0.5 + 2 * np.pi, wires=0).simplify()
    assert type(reduced) is gate
    assert np.allclose(reduced.data[0], 0.5)


@pytest.mark.parametrize("gate", [RX, RY, RZ])
def test_simplify_mod_reduces_angle(gate):
    result = gate(0.5 + 4 * np.pi, wires=0).simplify()
    assert type(result) is gate
    assert np.allclose(result.data[0], 0.5)


def test_rot_simplify_identity():
    result = Rot(0.0, 0.0, 0.0, wires=0).simplify()
    assert type(result) is qp.Identity


def test_rot_simplify_rx():
    result = Rot(np.pi / 2, 0.3, 7 * np.pi / 2, wires=0).simplify()
    assert type(result) is RX
    assert np.allclose(result.data[0], 0.3)


def test_rot_simplify_ry():
    result = Rot(0.0, 0.3, 0.0, wires=0).simplify()
    assert type(result) is RY
    assert np.allclose(result.data[0], 0.3)


def test_rot_simplify_rz():
    result = Rot(1.0, 0.0, 1.0, wires=0).simplify()
    assert type(result) is RZ
    assert np.allclose(result.data[0], 2.0)


def test_rot_simplify_hadamard():
    result = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
    assert type(result) is qp.Hadamard


def test_rot_simplify_generic_mod():
    result = Rot(0.1 + 4 * np.pi, 0.2, 0.3, wires=0).simplify()
    assert type(result) is Rot
    assert np.allclose(result.data, [0.1, 0.2, 0.3])


def test_u2_simplify_branches():
    assert type(U2(0.0, 0.0, wires=0).simplify()) is RY
    r1 = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert type(r1) is RX and np.allclose(r1.data[0], np.pi / 2)
    r2 = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert type(r2) is RX and np.allclose(r2.data[0], 3 * np.pi / 2)
    generic = U2(0.4, 0.6, wires=0).simplify()
    assert type(generic) is U2


def test_u3_simplify_branches():
    assert type(U3(0.0, 0.0, 0.0, wires=0).simplify()) is qp.Identity
    ps = U3(0.0, 0.5, 0.0, wires=0).simplify()
    assert type(ps) is PhaseShift and np.allclose(ps.data[0], 0.5)
    rx = U3(0.3, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert type(rx) is RX and np.allclose(rx.data[0], 0.3)
    ry = U3(0.3, 0.0, 0.0, wires=0).simplify()
    assert type(ry) is RY and np.allclose(ry.data[0], 0.3)
    generic = U3(0.3, 0.4, 0.5, wires=0).simplify()
    assert type(generic) is U3


def test_simplified_matrix_matches_original_matrix():
    cases = [
        RX(0.5, 0),
        RY(1.5, 0),
        RZ(2.5, 0),
        PhaseShift(0.5, 0),
        U1(0.5, 0),
        Rot(0.4, 0.5, 0.6, 0),
        U2(0.4, 0.6, 0),
        U3(0.3, 0.4, 0.5, 0),
    ]
    for op in cases:
        simplified = op.simplify()
        assert np.allclose(qp.matrix(simplified), qp.matrix(op), atol=1e-10)


# ---------------------------------------------------------------------------
# single_qubit_rot_angles
# ---------------------------------------------------------------------------


def test_rx_rot_angles():
    angles = RX(0.7, wires=0).single_qubit_rot_angles()
    assert np.allclose(angles, [np.pi / 2, 0.7, -np.pi / 2])
    assert np.allclose(prod_matrix(Rot(*angles, wires=0)), qp.matrix(RX(0.7, wires=0)))


def test_ry_rot_angles():
    angles = RY(0.7, wires=0).single_qubit_rot_angles()
    assert np.allclose(angles, [0.0, 0.7, 0.0])
    assert np.allclose(prod_matrix(Rot(*angles, wires=0)), qp.matrix(RY(0.7, wires=0)))


def test_rz_and_phaseshift_rot_angles():
    for gate in (RZ, PhaseShift):
        angles = gate(0.7, wires=0).single_qubit_rot_angles()
        assert np.allclose(angles, [0.7, 0.0, 0.0])
        assert np.allclose(prod_matrix(Rot(*angles, wires=0)), qp.matrix(gate(0.7, wires=0)))


def test_rot_rot_angles_is_data():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    assert np.allclose(op.single_qubit_rot_angles(), op.data)


# ---------------------------------------------------------------------------
# label
# ---------------------------------------------------------------------------


def test_phaseshift_label():
    op = PhaseShift(0.1234, wires=0)
    assert op.label() == "Rϕ"
    assert op.label(decimals=2) == "Rϕ(0.12)"
    assert op.label(base_label="custom") == "custom(0.1234)"


# ---------------------------------------------------------------------------
# controlled operations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gate, controlled_type",
    [
        (RX, qp.CRX),
        (RY, qp.CRY),
        (RZ, qp.CRZ),
        (PhaseShift, qp.ControlledPhaseShift),
    ],
)
def test_controlled_single_param(gate, controlled_type):
    op = gate(0.5, wires=1)
    ctrl = op._controlled(0)
    assert type(ctrl) is controlled_type
    assert ctrl.wires == qp.wires.Wires([0, 1])
    assert np.allclose(ctrl.data[0], 0.5)
    assert np.allclose(qp.matrix(ctrl), qp.matrix(controlled_type(0.5, wires=[0, 1])))


def test_controlled_rot():
    op = Rot(0.1, 0.2, 0.3, wires=1)
    ctrl = op._controlled(0)
    assert type(ctrl) is qp.CRot
    assert ctrl.wires == qp.wires.Wires([0, 1])
    assert np.allclose(ctrl.data, [0.1, 0.2, 0.3])


def test_qp_ctrl_matches_manual_controlled():
    op = RX(0.5, wires=1)
    via_qp = qp.ctrl(op, 0)
    assert np.allclose(qp.matrix(via_qp), qp.matrix(op._controlled(0)))


# ---------------------------------------------------------------------------
# resource / decomposition helper functions
# ---------------------------------------------------------------------------


def test_resource_helper_dicts():
    assert mod._rx_to_rot_resources() == {qp.Rot: 1}
    assert mod._rx_to_rz_ry_resources() == {qp.RZ: 2, qp.RY: 1}
    assert mod._ry_to_rot_resources() == {qp.Rot: 1}
    assert mod._ry_to_rz_rx_resources() == {qp.RZ: 2, qp.RX: 1}
    assert mod._rz_to_ps_resources() == {qp.PhaseShift: 1, qp.GlobalPhase: 1}
    assert mod._rz_to_rot_resources() == {qp.Rot: 1}
    assert mod._rz_to_ry_rx_resources() == {qp.RY: 2, qp.RX: 1}
    assert mod._rot_to_rz_ry_rz_resources() == {qp.RZ: 2, qp.RY: 1}
    assert mod._u1_phaseshift_resources() == {PhaseShift: 1}
    assert mod._u2_phaseshift_rot_resources() == {PhaseShift: 2, Rot: 1}
    assert mod._u3_phaseshift_rot_resources() == {PhaseShift: 2, Rot: 1}


def test_ppr_resource_helpers():
    assert mod._rx_to_ppr_resources() == {
        qp.decomposition.resource_rep(qp.PauliRot, pauli_word="X"): 1
    }
    assert mod._ry_to_ppr_resources() == {
        qp.decomposition.resource_rep(qp.PauliRot, pauli_word="Y"): 1
    }
    assert mod._rz_to_ppr_resources() == {
        qp.decomposition.resource_rep(qp.PauliRot, pauli_word="Z"): 1
    }


def test_cphase_to_ppr_resource_counts():
    res = mod._cphase_to_ppr_resource(2)
    rep = qp.decomposition.resource_rep
    assert res[rep(qp.PauliRot, pauli_word="Z")] == 3
    assert res[rep(qp.PauliRot, pauli_word="ZZ")] == 3
    assert res[rep(qp.PauliRot, pauli_word="ZZZ")] == 1
    assert res[rep(qp.GlobalPhase)] == 1


def test_controlled_resource_helpers():
    single = mod._controlled_rx_resource(
        num_control_wires=1, num_work_wires=0, work_wire_type="borrowed"
    )
    assert single == {qp.CRX: 1}
    multi = mod._controlled_rx_resource(
        num_control_wires=2, num_work_wires=0, work_wire_type="borrowed"
    )
    assert multi[qp.H] == 2 and multi[qp.RZ] == 2
    assert sum(v for k, v in multi.items() if isinstance(k, qp.decomposition.ResourceRep)) == 2

    assert mod._controlled_ry_resource(
        num_control_wires=1, num_work_wires=0, work_wire_type="borrowed"
    ) == {qp.CRY: 1}
    assert mod._controlled_rz_resource(
        num_control_wires=1, num_work_wires=0, work_wire_type="borrowed"
    ) == {qp.CRZ: 1}
    assert mod._controlled_rot_resource(
        num_control_wires=1, num_work_wires=0, work_wire_type="borrowed"
    ) == {qp.CRot: 1}


# ---------------------------------------------------------------------------
# interface preservation
# ---------------------------------------------------------------------------


def test_torch_matrix_matches_numpy():
    torch = pytest.importorskip("torch")
    for th in [0.1, 1.3, -2.0]:
        t = torch.tensor(th, dtype=torch.float64)
        assert np.allclose(RX.compute_matrix(t).numpy(), RX.compute_matrix(th))
        assert np.allclose(RY.compute_matrix(t).numpy(), RY.compute_matrix(th))
        assert np.allclose(RZ.compute_matrix(t).numpy(), RZ.compute_matrix(th))
        assert np.allclose(PhaseShift.compute_matrix(t).numpy(), PhaseShift.compute_matrix(th))
        assert np.allclose(
            U3.compute_matrix(t, t, t).numpy(), U3.compute_matrix(th, th, th)
        )


def test_autograd_matrix_differentiable():
    pnp = pytest.importorskip("pennylane.numpy")
    x = pnp.array(0.7, requires_grad=True)

    def f(val):
        return pnp.real(RX.compute_matrix(val)[0, 0])

    grad = qp.grad(f)(x)
    expected = -0.5 * np.sin(0.7 / 2)
    assert np.allclose(grad, expected)


def test_matrix_dtype_is_complex():
    for mat in [
        RX.compute_matrix(0.5),
        RY.compute_matrix(0.5),
        RZ.compute_matrix(0.5),
        PhaseShift.compute_matrix(0.5),
        Rot.compute_matrix(0.1, 0.2, 0.3),
        U2.compute_matrix(0.1, 0.2),
        U3.compute_matrix(0.1, 0.2, 0.3),
    ]:
        assert np.iscomplexobj(np.asarray(mat))


# ---------------------------------------------------------------------------
# quantum-circuit level behavioural sanity checks
# ---------------------------------------------------------------------------


def test_rx_rz_ry_relations_in_circuit():
    dev = qp.device("default.qubit", wires=1)

    @qp.qnode(dev)
    def circuit_rx(x):
        RX(x, wires=0)
        return qp.expval(qp.PauliZ(0))

    @qp.qnode(dev)
    def circuit_ry(x):
        RY(x, wires=0)
        return qp.expval(qp.PauliZ(0))

    @qp.qnode(dev)
    def circuit_rz(x):
        RZ(x, wires=0)
        return qp.expval(qp.PauliZ(0))

    for x in [0.0, 0.5, 2.0]:
        assert np.allclose(circuit_rx(x), circuit_ry(x))
        assert np.allclose(circuit_rz(x), 1.0)


def test_phaseshift_only_affects_phase():
    dev = qp.device("default.qubit", wires=1)

    @qp.qnode(dev)
    def circuit(phi):
        qp.Hadamard(0)
        PhaseShift(phi, wires=0)
        return qp.expval(qp.PauliX(0)), qp.expval(qp.PauliY(0))

    for phi in [0.0, 0.7, 2.0]:
        ex, ey = circuit(phi)
        assert np.allclose(ex, np.cos(phi))
        assert np.allclose(ey, np.sin(phi))
