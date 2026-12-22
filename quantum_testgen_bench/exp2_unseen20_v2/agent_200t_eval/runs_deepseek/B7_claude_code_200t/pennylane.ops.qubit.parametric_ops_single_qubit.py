"""Deterministic unit tests for pennylane.ops.qubit.parametric_ops_single_qubit."""

import math

import numpy as np
import pytest

import pennylane as qp
from pennylane import numpy as pnp
from pennylane.decomposition import (
    adjoint_resource_rep,
    change_op_basis_resource_rep,
    list_decomps,
    resource_rep,
)
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit import parametric_ops_single_qubit as mod
from pennylane.ops.qubit.parametric_ops_single_qubit import (
    PhaseShift,
    RX,
    RY,
    RZ,
    Rot,
    U1,
    U2,
    U3,
)

# A handful of deterministic, generic angles used throughout the suite.
ANGLES = [0.0, 0.3, -0.7, np.pi / 3, np.pi, 2 * np.pi + 0.25]


def _matrix_of_ops(ops, wire_order):
    return np.asarray(qp.matrix(ops, wire_order=wire_order))


def _assert_equal_up_to_phase(a, b, atol=1e-8):
    """Assert two unitary matrices are equal up to a global phase."""
    a = np.asarray(a)
    b = np.asarray(b)
    idx = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    phase = a[idx] / b[idx]
    assert abs(abs(phase) - 1) < atol
    assert np.allclose(a, phase * b, atol=atol)


def _tape_operations(fn, *args, wires=0, **kwargs):
    with qp.tape.QuantumTape() as tape:
        fn(*args, wires=wires, **kwargs)
    return tape.operations


class TestCanReplace:
    def test_true_for_close_plain_values(self):
        assert mod._can_replace(0.0, 0.0)
        assert mod._can_replace(1e-12, 0.0)
        assert mod._can_replace(np.array(2.0 * np.pi), 2.0 * np.pi)

    def test_false_when_not_close(self):
        assert not mod._can_replace(0.5, 0.0)
        assert not mod._can_replace(np.pi, 0.0)

    def test_false_when_requires_grad(self):
        x = pnp.array(0.0, requires_grad=True)
        assert not mod._can_replace(x, 0.0)

    def test_true_when_requires_grad_false(self):
        x = pnp.array(0.0, requires_grad=False)
        assert mod._can_replace(x, 0.0)


# ---------------------------------------------------------------------------
# Class-level metadata
# ---------------------------------------------------------------------------
class TestMetadata:
    @pytest.mark.parametrize("cls", [RX, RY, RZ, PhaseShift, U1])
    def test_single_parameter_metadata(self, cls):
        assert cls.num_wires == 1
        assert cls.num_params == 1
        assert cls.ndim_params == (0,)
        assert cls.grad_method == "A"
        assert cls.parameter_frequencies == [(1,)]

    def test_rot_metadata(self):
        assert Rot.num_wires == 1
        assert Rot.num_params == 3
        assert Rot.ndim_params == (0, 0, 0)
        assert Rot.grad_method == "A"
        assert Rot.parameter_frequencies == [(1,), (1,), (1,)]

    def test_u2_metadata(self):
        assert U2.num_wires == 1
        assert U2.num_params == 2
        assert U2.ndim_params == (0, 0)
        assert U2.grad_method == "A"
        assert U2.parameter_frequencies == [(1,), (1,)]

    def test_u3_metadata(self):
        assert U3.num_wires == 1
        assert U3.num_params == 3
        assert U3.ndim_params == (0, 0, 0)
        assert U3.grad_method == "A"
        assert U3.parameter_frequencies == [(1,), (1,), (1,)]

    def test_bases(self):
        assert RX.basis == "X"
        assert RY.basis == "Y"
        assert RZ.basis == "Z"
        assert PhaseShift.basis == "Z"

    def test_rx_ry_rz_has_decomposition_false(self):
        assert RX.has_decomposition is False
        assert RY.has_decomposition is False
        assert RZ.has_decomposition is False

    def test_resource_params_empty(self):
        assert RX(0.5, 0).resource_params == {}
        assert RY(0.5, 0).resource_params == {}
        assert RZ(0.5, 0).resource_params == {}
        assert PhaseShift(0.5, 0).resource_params == {}
        assert Rot(0.1, 0.2, 0.3, 0).resource_params == {}
        assert U1(0.5, 0).resource_params == {}
        assert U2(0.1, 0.2, 0).resource_params == {}
        assert U3(0.1, 0.2, 0.3, 0).resource_params == {}

    @pytest.mark.parametrize("cls", [RX, RY, RZ, PhaseShift, U1, U2, U3])
    def test_wrong_number_of_wires_raises(self, cls):
        n_params = cls.num_params
        args = [0.1] * n_params
        with pytest.raises(ValueError, match="wrong number of wires"):
            cls(*args, wires=[0, 1])

    def test_name_and_wires(self):
        assert RX(0.5, "a").wires == qp.wires.Wires(["a"])
        assert PhaseShift(0.5, 3).name == "PhaseShift"
        assert U1(0.5, 3).name == "U1"


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------
class TestGenerators:
    def test_rx_generator(self):
        g = RX(0.5, wires=2).generator()
        assert qp.equal(g, qp.Hamiltonian([-0.5], [qp.PauliX(wires=2)]))

    def test_ry_generator(self):
        g = RY(0.5, wires=2).generator()
        assert qp.equal(g, qp.Hamiltonian([-0.5], [qp.PauliY(wires=2)]))

    def test_rz_generator(self):
        g = RZ(0.5, wires=2).generator()
        assert qp.equal(g, qp.Hamiltonian([-0.5], [qp.PauliZ(wires=2)]))

    def test_phaseshift_generator(self):
        g = PhaseShift(0.5, wires=1).generator()
        assert isinstance(g, qp.Projector)
        assert np.allclose(np.asarray(g.data[0]), np.array([1]))
        assert g.wires == qp.wires.Wires([1])

    def test_u1_generator(self):
        g = U1(0.5, wires=1).generator()
        assert isinstance(g, qp.Projector)
        assert np.allclose(np.asarray(g.data[0]), np.array([1]))


# ---------------------------------------------------------------------------
# Matrix, eigvals, sparse matrices
# ---------------------------------------------------------------------------
class TestMatrices:
    @pytest.mark.parametrize("theta", ANGLES)
    def test_rx_matrix(self, theta):
        c, s = math.cos(theta / 2), math.sin(theta / 2)
        expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
        assert np.allclose(RX.compute_matrix(theta), expected)
        assert np.allclose(RX(theta, 0).matrix(), expected)

    @pytest.mark.parametrize("theta", ANGLES)
    def test_ry_matrix(self, theta):
        c, s = math.cos(theta / 2), math.sin(theta / 2)
        expected = np.array([[c, -s], [s, c]], dtype=complex)
        assert np.allclose(RY.compute_matrix(theta), expected)
        assert np.allclose(RY(theta, 0).matrix(), expected)

    @pytest.mark.parametrize("theta", ANGLES)
    def test_rz_matrix(self, theta):
        expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        assert np.allclose(RZ.compute_matrix(theta), expected)
        assert np.allclose(RZ(theta, 0).matrix(), expected)

    @pytest.mark.parametrize("theta", ANGLES)
    def test_phaseshift_matrix(self, theta):
        expected = np.diag([1.0, np.exp(1j * theta)])
        assert np.allclose(PhaseShift.compute_matrix(theta), expected)
        assert np.allclose(PhaseShift(theta, 0).matrix(), expected)

    @pytest.mark.parametrize("theta", ANGLES)
    def test_u1_matrix_matches_phaseshift(self, theta):
        assert np.allclose(U1.compute_matrix(theta), PhaseShift.compute_matrix(theta))
        assert np.allclose(U1(theta, 0).matrix(), PhaseShift(theta, 0).matrix())

    @pytest.mark.parametrize("phi,delta", [(0.1, 0.2), (np.pi, np.pi / 2), (-1.3, 2.1)])
    def test_u2_matrix(self, phi, delta):
        expected = (1 / np.sqrt(2)) * np.array(
            [
                [1, -np.exp(1j * delta)],
                [np.exp(1j * phi), np.exp(1j * (phi + delta))],
            ]
        )
        assert np.allclose(U2.compute_matrix(phi, delta), expected, atol=1e-10)
        assert np.allclose(U2(phi, delta, 0).matrix(), expected, atol=1e-10)

    @pytest.mark.parametrize("theta,phi,delta", [(0.1, 0.2, 0.3), (np.pi / 2, -0.4, 1.7)])
    def test_u3_matrix(self, theta, phi, delta):
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        expected = np.array(
            [
                [c, -s * np.exp(1j * delta)],
                [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))],
            ]
        )
        assert np.allclose(U3.compute_matrix(theta, phi, delta), expected, atol=1e-10)
        assert np.allclose(U3(theta, phi, delta, 0).matrix(), expected, atol=1e-10)

    @pytest.mark.parametrize("phi,theta,omega", [(0.1, 0.2, 0.3), (-0.5, 1.2, 2.0)])
    def test_rot_matrix(self, phi, theta, omega):
        expected = qp.matrix(
            [RZ(phi, 0), RY(theta, 0), RZ(omega, 0)], wire_order=[0]
        )
        assert np.allclose(Rot.compute_matrix(phi, theta, omega), expected, atol=1e-10)
        assert np.allclose(Rot(phi, theta, omega, 0).matrix(), expected, atol=1e-10)

    @pytest.mark.parametrize("theta", ANGLES)
    def test_rz_eigvals(self, theta):
        expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        assert np.allclose(RZ.compute_eigvals(theta), expected)
        assert np.allclose(RZ(theta, 0).eigvals(), expected)

    @pytest.mark.parametrize("phi", ANGLES)
    def test_phaseshift_eigvals(self, phi):
        expected = np.array([1.0, np.exp(1j * phi)])
        assert np.allclose(PhaseShift.compute_eigvals(phi), expected)
        assert np.allclose(PhaseShift(phi, 0).eigvals(), expected)

    def test_batched_matrices(self):
        vals = np.array([0.1, 0.2, 0.3, 0.4])
        for cls in [RX, RY, RZ, PhaseShift, U1]:
            mat = cls.compute_matrix(vals)
            assert mat.shape == (4, 2, 2)
            assert np.allclose(mat[0], cls.compute_matrix(vals[0]))
            assert np.allclose(mat[3], cls.compute_matrix(vals[3]))
        assert Rot.compute_matrix(vals, vals, vals).shape == (4, 2, 2)
        assert U2.compute_matrix(vals, vals).shape == (4, 2, 2)
        assert U3.compute_matrix(vals, vals, vals).shape == (4, 2, 2)

    def test_batched_eigvals(self):
        vals = np.array([0.1, 0.4, 0.9])
        assert RZ.compute_eigvals(vals).shape == (3, 2)
        assert PhaseShift.compute_eigvals(vals).shape == (3, 2)
        assert np.allclose(RZ.compute_eigvals(vals)[1], RZ.compute_eigvals(vals[1]))
        assert np.allclose(PhaseShift.compute_eigvals(vals)[2], PhaseShift.compute_eigvals(vals[2]))

    def test_sparse_matrices(self):
        theta = 0.73
        assert np.allclose(RX.compute_sparse_matrix(theta).toarray(), RX.compute_matrix(theta))
        assert np.allclose(RY.compute_sparse_matrix(theta).toarray(), RY.compute_matrix(theta))
        assert np.allclose(RZ.compute_sparse_matrix(theta).toarray(), RZ.compute_matrix(theta))

    def test_sparse_matrix_format(self):
        for cls in [RX, RY, RZ]:
            assert cls.compute_sparse_matrix(0.4, format="coo").format == "coo"
            assert cls.compute_sparse_matrix(0.4, format="csc").format == "csc"

    @pytest.mark.parametrize("op", [RX(0.4, 0), RY(0.4, 0), RZ(0.4, 0), PhaseShift(0.4, 0), U1(0.4, 0)])
    def test_single_qubit_gates_unitary(self, op):
        mat = np.asarray(op.matrix())
        assert np.allclose(mat.conj().T @ mat, np.eye(2), atol=1e-10)

    @pytest.mark.parametrize(
        "op",
        [Rot(0.1, 0.2, 0.3, 0), U2(0.1, 0.2, 0), U3(0.1, 0.2, 0.3, 0)],
    )
    def test_multi_param_gates_unitary(self, op):
        mat = np.asarray(op.matrix())
        assert np.allclose(mat.conj().T @ mat, np.eye(2), atol=1e-10)

    def test_phaseshift_equals_rz_up_to_global_phase(self):
        theta = 0.7
        _assert_equal_up_to_phase(PhaseShift(theta, 0).matrix(), RZ(theta, 0).matrix())

    def test_rot_equals_rz_ry_rz(self):
        phi, theta, omega = 0.2, 0.9, -0.4
        # Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi)
        expected = RZ(omega, 0).matrix() @ RY(theta, 0).matrix() @ RZ(phi, 0).matrix()
        assert np.allclose(Rot(phi, theta, omega, 0).matrix(), expected, atol=1e-10)

    def test_u2_equals_phaseshift_rot(self):
        phi, delta = 0.3, 0.7
        expected = (
            PhaseShift(phi + delta, 0).matrix()
            @ Rot(delta, np.pi / 2, -delta, 0).matrix()
        )
        assert np.allclose(U2(phi, delta, 0).matrix(), expected, atol=1e-10)

    def test_u3_equals_phaseshift_rot(self):
        theta, phi, delta = 0.3, 0.7, 1.1
        expected = (
            PhaseShift(phi + delta, 0).matrix()
            @ Rot(delta, theta, -delta, 0).matrix()
        )
        assert np.allclose(U3(theta, phi, delta, 0).matrix(), expected, atol=1e-10)


# ---------------------------------------------------------------------------
# Adjoint, pow, controlled, simplify, rot angles, labels
# ---------------------------------------------------------------------------
class TestMethods:
    @pytest.mark.parametrize("cls,param", [(RX, 0.4), (RY, 0.4), (RZ, 0.4), (PhaseShift, 0.4), (U1, 0.4)])
    def test_adjoint_single_param(self, cls, param):
        op = cls(param, wires=1)
        adj = op.adjoint()
        assert isinstance(adj, cls)
        assert adj.data[0] == -param
        assert adj.wires == op.wires
        _assert_equal_up_to_phase(op.matrix(), adj.matrix().conj().T)

    def test_rot_adjoint(self):
        op = Rot(0.1, 0.2, 0.3, wires=0)
        adj = op.adjoint()
        assert isinstance(adj, Rot)
        assert np.allclose(adj.parameters[:3], [-0.3, -0.2, -0.1])
        assert np.allclose(adj.matrix(), op.matrix().conj().T)

    def test_u2_adjoint_is_inverse(self):
        op = U2(0.1, 0.2, wires=0)
        adj = op.adjoint()
        assert isinstance(adj, U2)
        assert np.allclose(adj.matrix(), op.matrix().conj().T)

    def test_u3_adjoint_is_inverse(self):
        op = U3(0.1, 0.2, 0.3, wires=0)
        adj = op.adjoint()
        assert isinstance(adj, U3)
        assert np.allclose(adj.matrix(), op.matrix().conj().T)

    @pytest.mark.parametrize("cls", [RX, RY, RZ, PhaseShift, U1])
    @pytest.mark.parametrize("z", [2, 0.5, -1])
    def test_pow_single_param(self, cls, z):
        op = cls(0.4, wires=2)
        new_ops = op.pow(z)
        assert len(new_ops) == 1
        assert isinstance(new_ops[0], cls)
        assert np.isclose(new_ops[0].data[0], 0.4 * z)
        assert new_ops[0].wires == op.wires

    def test_pow_rx_matrix_is_power(self):
        op = RX(0.4, 0)
        powered = op.pow(2)[0]
        assert np.allclose(powered.matrix(), op.matrix() @ op.matrix())

    def test_controlled_single_param(self):
        wire = qp.wires.Wires([1])
        assert isinstance(RX(0.4, 0)._controlled(wire), qp.CRX)
        assert isinstance(RY(0.4, 0)._controlled(wire), qp.CRY)
        assert isinstance(RZ(0.4, 0)._controlled(wire), qp.CRZ)
        assert isinstance(PhaseShift(0.4, 0)._controlled(wire), qp.ControlledPhaseShift)
        assert isinstance(Rot(0.1, 0.2, 0.3, 0)._controlled(wire), qp.CRot)

    def test_controlled_wire_order(self):
        ctrl = RX(0.4, 2)._controlled(qp.wires.Wires([0]))
        assert ctrl.wires == qp.wires.Wires([0, 2])

    @pytest.mark.parametrize("cls", [RX, RY, RZ])
    def test_simplify_zero_to_identity(self, cls):
        simplified = cls(4 * np.pi, wires=1).simplify()
        assert isinstance(simplified, qp.Identity)

    @pytest.mark.parametrize("cls", [RX, RY, RZ])
    def test_simplify_mod_and_returns_new_gate(self, cls):
        theta = 0.5 + 4 * np.pi
        op = cls(theta, wires=1)
        simplified = op.simplify()
        assert isinstance(simplified, cls)
        assert np.isclose(simplified.data[0], 0.5)
        _assert_equal_up_to_phase(op.matrix(), simplified.matrix())

    def test_simplify_phaseshift(self):
        assert isinstance(PhaseShift(2 * np.pi, 1).simplify(), qp.Identity)
        op = PhaseShift(0.5 + 2 * np.pi, wires=1)
        simplified = op.simplify()
        assert isinstance(simplified, PhaseShift)
        assert np.isclose(simplified.data[0], 0.5)

    def test_simplify_u1(self):
        assert isinstance(U1(2 * np.pi, 1).simplify(), qp.Identity)
        simplified = U1(0.5 + 2 * np.pi, wires=1).simplify()
        assert isinstance(simplified, U1)
        assert np.isclose(simplified.data[0], 0.5)

    def test_simplify_requires_grad_not_replaced(self):
        x = pnp.array(0.0, requires_grad=True)
        assert isinstance(RX(x, 0).simplify(), RX)
        assert isinstance(PhaseShift(x, 0).simplify(), PhaseShift)
        assert isinstance(U1(x, 0).simplify(), U1)

    def test_rot_simplify_identity(self):
        assert isinstance(Rot(0, 0, 0, wires=0).simplify(), qp.Identity)
        assert isinstance(Rot(4 * np.pi, 4 * np.pi, 4 * np.pi, wires=0).simplify(), qp.Identity)

    def test_rot_simplify_rx(self):
        simplified = Rot(np.pi / 2, 0.3, 7 * np.pi / 2, wires=0).simplify()
        assert isinstance(simplified, RX)
        assert np.isclose(simplified.data[0], 0.3)

    def test_rot_simplify_ry(self):
        simplified = Rot(0, 0.3, 0, wires=0).simplify()
        assert isinstance(simplified, RY)
        assert np.isclose(simplified.data[0], 0.3)

    def test_rot_simplify_rz(self):
        simplified = Rot(0.2, 0, 0.3, wires=0).simplify()
        assert isinstance(simplified, RZ)
        assert np.isclose(simplified.data[0], 0.5)

    def test_rot_simplify_hadamard(self):
        simplified = Rot(np.pi, np.pi / 2, 0, wires=0).simplify()
        assert isinstance(simplified, qp.Hadamard)

    def test_rot_simplify_returns_rot_with_mod_params(self):
        op = Rot(0.2, 0.3, 0.4, wires=0)
        simplified = op.simplify()
        assert isinstance(simplified, Rot)
        assert np.allclose(simplified.data, [0.2, 0.3, 0.4])
        op_wrapped = Rot(0.2 + 4 * np.pi, 0.3, 0.4, wires=0)
        simplified_wrapped = op_wrapped.simplify()
        assert isinstance(simplified_wrapped, Rot)
        assert np.allclose(simplified_wrapped.data, [0.2, 0.3, 0.4])

    def test_u2_simplify_ry(self):
        simplified = U2(0, 0, wires=0).simplify()
        assert isinstance(simplified, RY)
        assert np.isclose(simplified.data[0], np.pi / 2)

    def test_u2_simplify_rx_1(self):
        simplified = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
        assert isinstance(simplified, RX)
        assert np.isclose(simplified.data[0], np.pi / 2)

    def test_u2_simplify_rx_2(self):
        simplified = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
        assert isinstance(simplified, RX)
        assert np.isclose(simplified.data[0], 3 * np.pi / 2)

    def test_u2_simplify_returns_u2(self):
        op = U2(0.1, 0.2, wires=0)
        simplified = op.simplify()
        assert isinstance(simplified, U2)
        assert np.allclose(simplified.data, [0.1, 0.2])

    def test_u3_simplify_identity(self):
        assert isinstance(U3(0, 0, 0, wires=0).simplify(), qp.Identity)

    def test_u3_simplify_phaseshift(self):
        simplified = U3(0, 0.4, 0, wires=0).simplify()
        assert isinstance(simplified, PhaseShift)
        assert np.isclose(simplified.data[0], 0.4)

    def test_u3_simplify_rx(self):
        simplified = U3(0.3, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
        assert isinstance(simplified, RX)
        assert np.isclose(simplified.data[0], 0.3)

    def test_u3_simplify_ry(self):
        simplified = U3(0.3, 0, 0, wires=0).simplify()
        assert isinstance(simplified, RY)
        assert np.isclose(simplified.data[0], 0.3)

    def test_u3_simplify_returns_u3(self):
        op = U3(0.1, 0.2, 0.3, wires=0)
        simplified = op.simplify()
        assert isinstance(simplified, U3)
        assert np.allclose(simplified.data, [0.1, 0.2, 0.3])

    def test_rot_angles(self):
        assert np.allclose(RX(0.5, 0).single_qubit_rot_angles(), [np.pi / 2, 0.5, -np.pi / 2])
        assert np.allclose(RY(0.5, 0).single_qubit_rot_angles(), [0.0, 0.5, 0.0])
        assert np.allclose(RZ(0.5, 0).single_qubit_rot_angles(), [0.5, 0.0, 0.0])
        assert np.allclose(PhaseShift(0.5, 0).single_qubit_rot_angles(), [0.5, 0.0, 0.0])
        assert tuple(Rot(0.1, 0.2, 0.3, 0).single_qubit_rot_angles()) == (0.1, 0.2, 0.3)

    def test_rot_angles_reconstruct_rot(self):
        op = Rot(0.4, 0.7, -0.2, wires=0)
        phi, theta, omega = op.single_qubit_rot_angles()
        assert np.allclose(Rot(phi, theta, omega, 0).matrix(), op.matrix())

    def test_phaseshift_label(self):
        op = PhaseShift(0.5, wires=0)
        assert op.label() == "Rϕ"
        assert op.label(decimals=2) == "Rϕ\n(0.50)"
        assert op.label(base_label="custom") == "custom"
        assert op.label(base_label="custom", decimals=1) == "custom\n(0.5)"

    def test_other_labels_default(self):
        assert RX(0.5, 0).label() == "RX"
        assert U2(0.1, 0.2, 0).label() == "U2"


# ---------------------------------------------------------------------------
# compute_decomposition static methods
# ---------------------------------------------------------------------------
class TestComputeDecomposition:
    @pytest.mark.parametrize("cls", [RX, RY, RZ])
    def test_rx_ry_rz_decomposition_raises(self, cls):
        with pytest.raises(DecompositionUndefinedError):
            cls.compute_decomposition(0.5, wires=0)

    def test_phaseshift_compute_decomposition(self):
        ops = PhaseShift.compute_decomposition(0.5, wires=2)
        assert len(ops) == 2
        assert isinstance(ops[0], RZ)
        assert ops[0].wires == qp.wires.Wires([2])
        assert isinstance(ops[1], qp.GlobalPhase)
        assert np.isclose(ops[1].data[0], -0.25)

    def test_phaseshift_decomposition_matrix(self):
        op = PhaseShift(0.5, wires=0)
        assert np.allclose(_matrix_of_ops(op.decomposition(), [0]), op.matrix())

    def test_u1_compute_decomposition(self):
        ops = U1.compute_decomposition(0.5, wires=2)
        assert len(ops) == 1
        assert isinstance(ops[0], PhaseShift)
        assert np.isclose(ops[0].data[0], 0.5)

    def test_u1_decomposition_matrix(self):
        op = U1(0.5, wires=0)
        assert np.allclose(_matrix_of_ops(op.decomposition(), [0]), op.matrix())

    def test_u2_compute_decomposition(self):
        ops = U2.compute_decomposition(0.1, 0.2, wires=1)
        assert len(ops) == 3
        assert isinstance(ops[0], Rot)
        assert np.allclose(ops[0].parameters, [0.2, np.pi / 2, -0.2])
        assert isinstance(ops[1], PhaseShift)
        assert isinstance(ops[2], PhaseShift)
        assert np.isclose(ops[1].data[0], 0.2)
        assert np.isclose(ops[2].data[0], 0.1)
        assert all(op.wires == qp.wires.Wires([1]) for op in ops)

    def test_u2_decomposition_matrix(self):
        op = U2(0.1, 0.2, wires=0)
        assert np.allclose(_matrix_of_ops(op.decomposition(), [0]), op.matrix())

    def test_u3_compute_decomposition(self):
        ops = U3.compute_decomposition(0.1, 0.2, 0.3, wires=1)
        assert len(ops) == 3
        assert isinstance(ops[0], Rot)
        assert np.allclose(ops[0].parameters, [0.3, 0.1, -0.3])
        assert isinstance(ops[1], PhaseShift)
        assert isinstance(ops[2], PhaseShift)
        assert np.isclose(ops[1].data[0], 0.3)
        assert np.isclose(ops[2].data[0], 0.2)

    def test_u3_decomposition_matrix(self):
        op = U3(0.1, 0.2, 0.3, wires=0)
        assert np.allclose(_matrix_of_ops(op.decomposition(), [0]), op.matrix())

    def test_rot_compute_decomposition(self):
        ops = Rot.compute_decomposition(0.1, 0.2, 0.3, wires=1)
        assert [type(op) for op in ops] == [RZ, RY, RZ]
        assert [op.data[0] for op in ops] == [0.1, 0.2, 0.3]

    def test_rot_decomposition_matrix(self):
        op = Rot(0.1, 0.2, 0.3, wires=0)
        assert np.allclose(_matrix_of_ops(op.decomposition(), [0]), op.matrix())


# ---------------------------------------------------------------------------
# Decomposition rules and resource functions
# ---------------------------------------------------------------------------
class TestDecompositionRules:
    @pytest.mark.parametrize(
        "op_cls,expected_rule_names",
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
    def test_registered_rule_names(self, op_cls, expected_rule_names):
        names = [rule.name for rule in list_decomps(op_cls)]
        assert names == expected_rule_names

    def test_rx_rule_matrices(self):
        op = RX(0.7, wires=0)
        for rule in list_decomps(RX):
            ops = _tape_operations(rule, 0.7, wires=[0])
            _assert_equal_up_to_phase(_matrix_of_ops(ops, [0]), op.matrix())

    def test_ry_rule_matrices(self):
        op = RY(0.7, wires=0)
        for rule in list_decomps(RY):
            ops = _tape_operations(rule, 0.7, wires=[0])
            _assert_equal_up_to_phase(_matrix_of_ops(ops, [0]), op.matrix())

    def test_rz_rule_matrices(self):
        op = RZ(0.7, wires=0)
        for rule in list_decomps(RZ):
            ops = _tape_operations(rule, 0.7, wires=[0])
            _assert_equal_up_to_phase(_matrix_of_ops(ops, [0]), op.matrix())

    def test_phaseshift_rule_matrix(self):
        op = PhaseShift(0.7, wires=0)
        ops = _tape_operations(mod._phaseshift_to_rz_gp, 0.7, wires=[0])
        assert np.allclose(_matrix_of_ops(ops, [0]), op.matrix())

    def test_rot_rule_matrix(self):
        op = Rot(0.1, 0.2, 0.3, wires=0)
        ops = _tape_operations(mod._rot_to_rz_ry_rz, 0.1, 0.2, 0.3, wires=[0])
        assert np.allclose(_matrix_of_ops(ops, [0]), op.matrix())

    def test_adjoint_rot_rule_matrix(self):
        op = Rot(0.1, 0.2, 0.3, wires=0)
        ops = _tape_operations(mod._adjoint_rot, 0.1, 0.2, 0.3, wires=[0])
        assert np.allclose(_matrix_of_ops(ops, [0]), op.adjoint().matrix())

    def test_u1_rule_matrix(self):
        op = U1(0.7, wires=0)
        ops = _tape_operations(mod._u1_phaseshift, 0.7, wires=[0])
        assert len(ops) == 1 and isinstance(ops[0], PhaseShift)
        assert np.allclose(_matrix_of_ops(ops, [0]), op.matrix())

    def test_u2_rule_matrix(self):
        op = U2(0.1, 0.2, wires=0)
        ops = _tape_operations(mod._u2_phaseshift_rot, 0.1, 0.2, wires=[0])
        assert np.allclose(_matrix_of_ops(ops, [0]), op.matrix())

    def test_adjoint_u2_rule_matrix(self):
        op = U2(0.1, 0.2, wires=0)
        ops = _tape_operations(mod._adjoint_u2, 0.1, 0.2, wires=[0])
        assert np.allclose(_matrix_of_ops(ops, [0]), op.adjoint().matrix())

    def test_u3_rule_matrix(self):
        op = U3(0.1, 0.2, 0.3, wires=0)
        ops = _tape_operations(mod._u3_phaseshift_rot, 0.1, 0.2, 0.3, wires=[0])
        assert np.allclose(_matrix_of_ops(ops, [0]), op.matrix())

    def test_adjoint_u3_rule_matrix(self):
        op = U3(0.1, 0.2, 0.3, wires=0)
        ops = _tape_operations(mod._adjoint_u3, 0.1, 0.2, 0.3, wires=[0])
        assert np.allclose(_matrix_of_ops(ops, [0]), op.adjoint().matrix())

    def test_rule_resource_dicts(self):
        assert mod._rx_to_rot_resources() == {Rot: 1}
        assert mod._rx_to_rz_ry_resources() == {RZ: 2, RY: 1}
        assert mod._rx_to_ry_cliff_resources() == {change_op_basis_resource_rep(qp.S, RY): 1}
        assert mod._rx_to_rz_cliff_resources() == {
            change_op_basis_resource_rep(qp.Hadamard, RZ, qp.Hadamard): 1
        }
        assert mod._rx_to_ppr_resources() == {resource_rep(qp.PauliRot, pauli_word="X"): 1}

        assert mod._ry_to_rot_resources() == {Rot: 1}
        assert mod._ry_to_rz_rx_resources() == {RZ: 2, RX: 1}
        assert mod._ry_to_rx_cliff_resources() == {
            change_op_basis_resource_rep(adjoint_resource_rep(qp.S), RX, qp.S): 1
        }
        assert mod._ry_to_ppr_resources() == {resource_rep(qp.PauliRot, pauli_word="Y"): 1}

        assert mod._rz_to_ps_resources() == {PhaseShift: 1, qp.GlobalPhase: 1}
        assert mod._rz_to_rot_resources() == {Rot: 1}
        assert mod._rz_to_ry_rx_resources() == {RY: 2, RX: 1}
        assert mod._rz_to_rx_cliff_resources() == {
            change_op_basis_resource_rep(qp.Hadamard, RX, qp.Hadamard): 1
        }
        assert mod._rz_to_ppr_resources() == {resource_rep(qp.PauliRot, pauli_word="Z"): 1}

        assert mod._phaseshift_to_rz_gp_resources() == {RZ: 1, qp.GlobalPhase: 1}
        assert mod._rot_to_rz_ry_rz_resources() == {RZ: 2, RY: 1}
        assert mod._u1_phaseshift_resources() == {PhaseShift: 1}
        assert mod._u2_phaseshift_rot_resources() == {PhaseShift: 2, Rot: 1}
        assert mod._u3_phaseshift_rot_resources() == {PhaseShift: 2, Rot: 1}

    def test_ry_rz_cliff_resource_dicts(self):
        ry_expected = {
            change_op_basis_resource_rep(
                resource_rep(
                    qp.ops.op_math.Prod,
                    resources={adjoint_resource_rep(qp.S): 1, resource_rep(qp.Hadamard): 1},
                ),
                RZ,
                resource_rep(
                    qp.ops.op_math.Prod,
                    resources={resource_rep(qp.S): 1, resource_rep(qp.Hadamard): 1},
                ),
            ): 1
        }
        assert mod._ry_to_rz_cliff_resources() == ry_expected

        rz_expected = {
            change_op_basis_resource_rep(
                resource_rep(
                    qp.ops.op_math.Prod,
                    resources={resource_rep(qp.S): 1, resource_rep(qp.Hadamard): 1},
                ),
                RY,
                resource_rep(
                    qp.ops.op_math.Prod,
                    resources={adjoint_resource_rep(qp.S): 1, resource_rep(qp.Hadamard): 1},
                ),
            ): 1
        }
        assert mod._rz_to_ry_cliff_resources() == rz_expected

    def test_cphase_to_ppr_resource(self):
        assert mod._cphase_to_ppr_resource(num_control_wires=1) == {
            resource_rep(qp.PauliRot, pauli_word="Z"): 2,
            resource_rep(qp.PauliRot, pauli_word="ZZ"): 1,
            resource_rep(qp.GlobalPhase): 1,
        }
        assert mod._cphase_to_ppr_resource(num_control_wires=2) == {
            resource_rep(qp.PauliRot, pauli_word="Z"): 3,
            resource_rep(qp.PauliRot, pauli_word="ZZ"): 3,
            resource_rep(qp.PauliRot, pauli_word="ZZZ"): 1,
            resource_rep(qp.GlobalPhase): 1,
        }

    def test_cphase_to_ppr_2_wires(self):
        theta = 0.5
        ops = _tape_operations(mod._cphase_to_ppr, theta, wires=[0, 1])
        assert [op.name for op in ops] == ["PauliRot", "PauliRot", "PauliRot", "GlobalPhase"]
        expected = qp.matrix(
            qp.ops.op_math.ctrl(PhaseShift(theta, 1), control=[0]), wire_order=[0, 1]
        )
        assert np.allclose(_matrix_of_ops(ops, [0, 1]), expected)

    def test_cphase_to_ppr_3_wires(self):
        theta = 0.5
        ops = _tape_operations(mod._cphase_to_ppr, theta, wires=[0, 1, 2])
        assert len(ops) == 8
        assert isinstance(ops[-1], qp.GlobalPhase)
        expected = qp.matrix(
            qp.ops.op_math.ctrl(PhaseShift(theta, 2), control=[0, 1]), wire_order=[0, 1, 2]
        )
        assert np.allclose(_matrix_of_ops(ops, [0, 1, 2]), expected)

    # ---- controlled resource functions --------------------------------
    def test_controlled_rx_resource(self):
        one = mod._controlled_rx_resource(
            num_control_wires=1, num_work_wires=0, work_wire_type="borrowed"
        )
        assert one == {qp.CRX: 1}
        many = mod._controlled_rx_resource(
            num_control_wires=2, num_work_wires=0, work_wire_type="borrowed"
        )
        assert many[qp.H] == 2
        assert many[RZ] == 2
        mcx_key = next(
            k for k in many if "MultiControlledX" in str(k) or "ControlledX" in str(k)
        )
        assert many[mcx_key] == 2

    def test_controlled_ry_resource(self):
        one = mod._controlled_ry_resource(
            num_control_wires=1, num_work_wires=0, work_wire_type="borrowed"
        )
        assert one == {qp.CRY: 1}
        many = mod._controlled_ry_resource(
            num_control_wires=2, num_work_wires=0, work_wire_type="borrowed"
        )
        assert many[RY] == 2

    def test_controlled_rz_resource(self):
        one = mod._controlled_rz_resource(
            num_control_wires=1, num_work_wires=0, work_wire_type="borrowed"
        )
        assert one == {qp.CRZ: 1}
        many = mod._controlled_rz_resource(
            num_control_wires=2, num_work_wires=0, work_wire_type="borrowed"
        )
        assert many[RZ] == 2

    def test_controlled_rot_resource(self):
        one = mod._controlled_rot_resource(
            num_control_wires=1, num_work_wires=0, work_wire_type="borrowed"
        )
        assert one == {qp.CRot: 1}
        many = mod._controlled_rot_resource(
            num_control_wires=2, num_work_wires=0, work_wire_type="borrowed"
        )
        assert many[RZ] == 3
        assert many[RY] == 2

    # ---- controlled decomposition functions ---------------------------
    def test_controlled_rx_decomp_one_control(self):
        ops = _tape_operations(
            mod._controlled_rx_decomp,
            0.5,
            wires=[0, 1],
            control_wires=[0],
            work_wires=None,
            work_wire_type="borrowed",
        )
        assert len(ops) == 1 and isinstance(ops[0], qp.CRX)

    def test_controlled_rx_decomp_multi_control(self):
        ops = _tape_operations(
            mod._controlled_rx_decomp,
            0.5,
            wires=[0, 1, 2],
            control_wires=[0, 1],
            work_wires=None,
            work_wire_type="borrowed",
        )
        names = [op.name for op in ops]
        assert names == [
            "Hadamard",
            "RZ",
            "MultiControlledX",
            "RZ",
            "MultiControlledX",
            "Hadamard",
        ]
        expected = qp.matrix(
            qp.ops.op_math.ctrl(RX(0.5, 2), control=[0, 1]), wire_order=[0, 1, 2]
        )
        assert np.allclose(_matrix_of_ops(ops, [0, 1, 2]), expected)

    def test_controlled_ry_decomp_one_control(self):
        ops = _tape_operations(
            mod._controlled_ry_decomp,
            0.5,
            wires=[0, 1],
            control_wires=[0],
            work_wires=None,
            work_wire_type="borrowed",
        )
        assert len(ops) == 1 and isinstance(ops[0], qp.CRY)

    def test_controlled_ry_decomp_multi_control(self):
        ops = _tape_operations(
            mod._controlled_ry_decomp,
            0.5,
            wires=[0, 1, 2],
            control_wires=[0, 1],
            work_wires=None,
            work_wire_type="borrowed",
        )
        assert [op.name for op in ops] == ["RY", "MultiControlledX", "RY", "MultiControlledX"]
        expected = qp.matrix(
            qp.ops.op_math.ctrl(RY(0.5, 2), control=[0, 1]), wire_order=[0, 1, 2]
        )
        assert np.allclose(_matrix_of_ops(ops, [0, 1, 2]), expected)

    def test_controlled_rz_decomp_one_control(self):
        ops = _tape_operations(
            mod._controlled_rz_decomp,
            0.5,
            wires=[0, 1],
            control_wires=[0],
            work_wires=None,
            work_wire_type="borrowed",
        )
        assert len(ops) == 1 and isinstance(ops[0], qp.CRZ)

    def test_controlled_rz_decomp_multi_control(self):
        ops = _tape_operations(
            mod._controlled_rz_decomp,
            0.5,
            wires=[0, 1, 2],
            control_wires=[0, 1],
            work_wires=None,
            work_wire_type="borrowed",
        )
        assert [op.name for op in ops] == ["RZ", "MultiControlledX", "RZ", "MultiControlledX"]
        expected = qp.matrix(
            qp.ops.op_math.ctrl(RZ(0.5, 2), control=[0, 1]), wire_order=[0, 1, 2]
        )
        assert np.allclose(_matrix_of_ops(ops, [0, 1, 2]), expected)

    def test_controlled_rot_decomp_one_control(self):
        ops = _tape_operations(
            mod._controlled_rot_decomp,
            0.1,
            0.2,
            0.3,
            wires=[0, 1],
            control_wires=[0],
            work_wires=None,
            work_wire_type="borrowed",
        )
        assert len(ops) == 1 and isinstance(ops[0], qp.CRot)

    def test_controlled_rot_decomp_multi_control(self):
        ops = _tape_operations(
            mod._controlled_rot_decomp,
            0.1,
            0.2,
            0.3,
            wires=[0, 1, 2],
            control_wires=[0, 1],
            work_wires=None,
            work_wire_type="borrowed",
        )
        assert [op.name for op in ops] == [
            "RZ",
            "MultiControlledX",
            "RZ",
            "RY",
            "MultiControlledX",
            "RY",
            "RZ",
        ]
        expected = qp.matrix(
            qp.ops.op_math.ctrl(Rot(0.1, 0.2, 0.3, 2), control=[0, 1]), wire_order=[0, 1, 2]
        )
        assert np.allclose(_matrix_of_ops(ops, [0, 1, 2]), expected)

    def test_controlled_symbolic_rule_names(self):
        assert [r.name for r in list_decomps("C(RX)")][0].startswith("flip_zero_ctrl_values")
        assert [r.name for r in list_decomps("C(RY)")][0].startswith("flip_zero_ctrl_values")
        assert [r.name for r in list_decomps("C(RZ)")][0].startswith("flip_zero_ctrl_values")
        assert [r.name for r in list_decomps("C(Rot)")][0].startswith("flip_zero_ctrl_values")
        assert [r.name for r in list_decomps("C(PhaseShift)")][0].startswith("flip_zero_ctrl_values")

    def test_adjoint_and_pow_symbolic_rules_registered(self):
        for label in ["Adjoint(RX)", "Adjoint(RY)", "Adjoint(RZ)", "Adjoint(PhaseShift)", "Adjoint(U1)"]:
            names = [r.name for r in list_decomps(label)]
            assert names == ["qjit_compatible_adjoint_rotation"]
        for label in ["Pow(RX)", "Pow(RY)", "Pow(RZ)", "Pow(PhaseShift)", "Pow(U1)"]:
            names = [r.name for r in list_decomps(label)]
            assert names == ["qjit_compatible_pow_rotation"]
        assert [r.name for r in list_decomps("Adjoint(Rot)")] == ["_adjoint_rot"]
        assert [r.name for r in list_decomps("Adjoint(U2)")] == ["_adjoint_u2"]
        assert [r.name for r in list_decomps("Adjoint(U3)")] == ["_adjoint_u3"]


# ---------------------------------------------------------------------------
# Additional edge cases and refinement checks
# ---------------------------------------------------------------------------
class TestEdgeCases:
    @pytest.mark.parametrize("cls", [RX, RY, RZ])
    def test_simplify_negative_full_period(self, cls):
        alt = cls(-4 * np.pi, wires=3).simplify()
        assert isinstance(alt, qp.Identity)
        assert alt.wires == qp.wires.Wires([3])

    def test_simplify_preserves_wires(self):
        assert RX(0.5, wires="q0").simplify().wires == qp.wires.Wires(["q0"])
        assert PhaseShift(2 * np.pi, wires=2).simplify().wires == qp.wires.Wires([2])

    def test_simplify_trainable_param_prevents_all_replacements(self):
        x = pnp.array(np.pi / 2, requires_grad=True)
        y = pnp.array(7 * np.pi / 2, requires_grad=True)
        res = Rot(x, 0.3, y, wires=0).simplify()
        assert isinstance(res, Rot)

    def test_u2_simplify_trainable_does_not_collapse(self):
        x = pnp.array(0.0, requires_grad=True)
        assert isinstance(U2(x, x, wires=0).simplify(), U2)

    def test_u3_simplify_trainable_does_not_collapse(self):
        x = pnp.array(0.0, requires_grad=True)
        assert isinstance(U3(x, x, x, wires=0).simplify(), U3)

    def test_rot_simplify_hadamard_decomposition_phase(self):
        op = Rot(np.pi, np.pi / 2, 0, wires=0)
        simplified = op.simplify()
        assert isinstance(simplified, qp.Hadamard)
        _assert_equal_up_to_phase(op.matrix(), simplified.matrix())

    def test_u2_simplify_matrices_up_to_phase(self):
        for phi, delta in [
            (0, 0),
            (3 * np.pi / 2, np.pi / 2),
            (np.pi / 2, 3 * np.pi / 2),
        ]:
            op = U2(phi, delta, wires=0)
            _assert_equal_up_to_phase(op.matrix(), op.simplify().matrix())

    def test_u3_simplify_matrices_up_to_phase(self):
        for theta, phi, delta in [
            (0.3, 3 * np.pi / 2, np.pi / 2),
            (0.3, 0, 0),
            (0, 0.4, 0),
            (0, 0, 0),
        ]:
            op = U3(theta, phi, delta, wires=0)
            simplified = op.simplify()
            if isinstance(simplified, qp.Identity):
                assert np.allclose(op.matrix(), np.eye(2))
            else:
                _assert_equal_up_to_phase(op.matrix(), simplified.matrix())

    def test_simplify_zero_modulo_for_u1_and_phaseshift(self):
        for cls in [U1, PhaseShift]:
            op = cls(6 * np.pi, wires=0)
            assert isinstance(op.simplify(), qp.Identity)

    def test_adjoint_returns_new_object(self):
        op = RX(0.4, wires=1)
        adj = op.adjoint()
        assert adj is not op
        assert adj.wires == op.wires

    def test_pow_reduces_to_identity_matrix(self):
        op = RZ(0.4, wires=0)
        powered = op.pow(0)[0]
        assert np.allclose(powered.matrix(), np.eye(2))

    def test_controlled_zero_control_values(self):
        ctrl = qp.ops.op_math.ctrl(RX(0.4, 1), control=0, control_values=[0])
        assert len(ctrl.control_values) == 1
        assert not bool(ctrl.control_values[0])

    def test_rx_decomposition_rule_gate_counts(self):
        expected = {
            "_rx_to_rot": {"Rot": 1},
            "_rx_to_rz_ry": {"RZ": 2, "RY": 1},
            "_rx_to_ppr": {"PauliRot": 1},
        }
        for rule in list_decomps(RX):
            if rule.name in expected:
                ops = _tape_operations(rule, 0.5, wires=[0])
                counts = {}
                for op in ops:
                    key = "PauliRot" if op.name == "PauliRot" else op.name
                    counts[key] = counts.get(key, 0) + 1
                assert counts == expected[rule.name]

    def test_phaseshift_decomposition_global_phase_sign(self):
        ops = PhaseShift.compute_decomposition(1.2, wires=0)
        assert np.isclose(ops[1].data[0], -0.6)

    def test_u1_matches_phaseshift_object_behavior(self):
        u1 = U1(0.37, wires=2)
        ps = PhaseShift(0.37, wires=2)
        assert u1.wires == ps.wires
        assert np.allclose(u1.matrix(), ps.matrix())
        assert np.allclose(u1.eigvals(), ps.eigvals())

    def test_parameters_and_data_types(self):
        op = RX(0.25, wires=0)
        assert len(op.parameters) == 1
        assert op.data[0] == 0.25
        op3 = U3(0.1, 0.2, 0.3, wires=0)
        assert len(op3.parameters) == 3
        assert np.allclose(op3.parameters, [0.1, 0.2, 0.3])

    def test_u2_u3_u1_decompositions_via_decomposition_matching(self):
        for op in [
            U1(0.2, wires=0),
            U2(0.1, 0.2, wires=0),
            U3(0.1, 0.2, 0.3, wires=0),
            PhaseShift(0.2, wires=0),
            Rot(0.1, 0.2, 0.3, wires=0),
        ]:
            decomp = op.decomposition()
            assert np.allclose(_matrix_of_ops(decomp, [0]), op.matrix())
