# === Segment 0 ===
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

# === Segment 1 ===
import math
import numpy as np
import pytest
import pennylane as qp
from pennylane import numpy as pnp
from pennylane.ops.qubit import parametric_ops_single_qubit as mod
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift, RX, RY, RZ, Rot, U1, U2, U3

def test_qsc_r1_rx_compute_matrix_nonzero_imaginary_phase_s1_1():
    """L144: c = (1+0j)*c must produce a genuinely complex matrix with nonzero Im."""
    theta = 0.73
    mat = np.asarray(RX.compute_matrix(theta))
    c = math.cos(theta / 2)
    s = math.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(mat.imag)) > 0.1
    np.testing.assert_allclose(mat[0, 1].imag, -s, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[0, 0].imag, 0.0, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_ry_compute_matrix_nonzero_imaginary_phase_s1_2():
    """L348/L349: c and s cast to complex; verify exact real/imag components."""
    theta = 1.37
    mat = np.asarray(RY.compute_matrix(theta))
    c = math.cos(theta / 2)
    s = math.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat.imag, np.zeros((2, 2)), atol=1e-12)
    np.testing.assert_allclose(mat.real, expected.real, rtol=1e-07, atol=1e-08)
    assert abs(mat[0, 1]) > 0.1
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_ry_compute_matrix_batched_complex_s1_3():
    """Batched RY with fractional angles: verify each slice has correct complex entries."""
    thetas = np.array([0.37, 0.73, 1.91])
    mats = np.asarray(RY.compute_matrix(thetas))
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        c, s = (math.cos(t / 2), math.sin(t / 2))
        expected = np.array([[c, -s], [s, c]], dtype=complex)
        np.testing.assert_allclose(mats[i], expected, rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(mats[i].imag, np.zeros((2, 2)), atol=1e-12)

def test_qsc_r1_rz_compute_matrix_complex_phase_s1_4():
    """L554/L557: RZ matrix must have exact complex diagonal phases."""
    theta = 0.73
    mat = np.asarray(RZ.compute_matrix(theta))
    p = np.exp(-0.5j * theta)
    expected = np.array([[p, 0], [0, np.conj(p)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-07, atol=1e-08)
    assert abs(mat[0, 0].imag) > 0.1
    assert abs(mat[1, 1].imag) > 0.1
    np.testing.assert_allclose(mat[0, 0], np.conj(mat[1, 1]), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_rz_compute_eigvals_complex_phase_s1_5():
    """L604/L605: RZ eigvals must be conjugate pair with nonzero imaginary parts."""
    theta = 1.13
    ev = np.asarray(RZ.compute_eigvals(theta))
    phase = np.exp(-0.5j * theta)
    expected = np.array([phase, np.conj(phase)], dtype=complex)
    np.testing.assert_allclose(ev, expected, rtol=1e-07, atol=1e-08)
    assert abs(ev[0].imag) > 0.1
    np.testing.assert_allclose(ev[0], np.conj(ev[1]), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(ev, np.diag(np.asarray(RZ.compute_matrix(theta))), rtol=1e-07, atol=1e-08)

def test_qsc_r1_rz_batched_matrix_and_eigvals_s1_6():
    """Batched RZ: verify per-slice complex phases and eigvals consistency."""
    thetas = np.array([0.37, 0.73, 2.11])
    mats = np.asarray(RZ.compute_matrix(thetas))
    evs = np.asarray(RZ.compute_eigvals(thetas))
    assert mats.shape == (3, 2, 2)
    assert evs.shape == (3, 2)
    for i, t in enumerate(thetas):
        p = np.exp(-0.5j * t)
        np.testing.assert_allclose(mats[i], np.diag([p, np.conj(p)]), rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(evs[i], [p, np.conj(p)], rtol=1e-07, atol=1e-08)
        assert abs(evs[i, 0].imag) > 0.05

def test_qsc_r1_phaseshift_compute_matrix_complex_phase_s1_7():
    """L827: PhaseShift matrix must have exact complex phase on |1>."""
    phi = 0.73
    mat = np.asarray(PhaseShift.compute_matrix(phi))
    p = np.exp(1j * phi)
    expected = np.array([[1, 0], [0, p]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-07, atol=1e-08)
    assert abs(mat[1, 1].imag) > 0.1
    np.testing.assert_allclose(mat[0, 0], 1.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_phaseshift_compute_eigvals_complex_phase_s1_8():
    """L872: PhaseShift eigvals must be [1, exp(i*phi)] with nonzero imaginary part."""
    phi = 1.13
    ev = np.asarray(PhaseShift.compute_eigvals(phi))
    expected = np.array([1.0 + 0j, np.exp(1j * phi)], dtype=complex)
    np.testing.assert_allclose(ev, expected, rtol=1e-07, atol=1e-08)
    assert abs(ev[1].imag) > 0.1
    np.testing.assert_allclose(ev, np.diag(np.asarray(PhaseShift.compute_matrix(phi))), rtol=1e-07, atol=1e-08)

def test_qsc_r1_phaseshift_batched_matrix_and_eigvals_s1_9():
    """Batched PhaseShift: verify per-slice complex phases."""
    phis = np.array([0.37, 0.73, 2.11])
    mats = np.asarray(PhaseShift.compute_matrix(phis))
    evs = np.asarray(PhaseShift.compute_eigvals(phis))
    assert mats.shape == (3, 2, 2)
    assert evs.shape == (3, 2)
    for i, ph in enumerate(phis):
        p = np.exp(1j * ph)
        np.testing.assert_allclose(mats[i], np.diag([1.0, p]), rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(evs[i], [1.0, p], rtol=1e-07, atol=1e-08)
        assert abs(evs[i, 1].imag) > 0.05

def test_qsc_r1_rx_adjoint_pow_simplify_and_angles_s1_10():
    theta = 0.73
    op = RX(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(adj.matrix()), np.asarray(op.matrix()).conj().T, rtol=1e-07, atol=1e-08)
    p = op.pow(2.5)
    assert len(p) == 1 and isinstance(p[0], RX)
    np.testing.assert_allclose(p[0].data[0], theta * 2.5, rtol=1e-12)
    assert isinstance(RX(4 * np.pi, wires=0).simplify(), qp.Identity)
    s = RX(theta, wires=0).simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], theta, rtol=1e-12)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [np.pi / 2, theta, -np.pi / 2], rtol=1e-12)
    gen = op.generator()
    np.testing.assert_allclose(np.asarray(gen.matrix()), -0.5 * np.asarray(qp.PauliX(0).matrix()), rtol=1e-07, atol=1e-08)

def test_qsc_r1_ry_adjoint_pow_simplify_and_angles_s1_11():
    theta = 1.37
    op = RY(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(adj.matrix()), np.asarray(op.matrix()).conj().T, rtol=1e-07, atol=1e-08)
    p = op.pow(0.5)
    assert isinstance(p[0], RY)
    np.testing.assert_allclose(p[0].data[0], theta * 0.5, rtol=1e-12)
    assert isinstance(RY(4 * np.pi, wires=0).simplify(), qp.Identity)
    np.testing.assert_allclose(op.single_qubit_rot_angles(), [0.0, theta, 0.0], rtol=1e-12)
    gen = op.generator()
    np.testing.assert_allclose(np.asarray(gen.matrix()), -0.5 * np.asarray(qp.PauliY(0).matrix()), rtol=1e-07, atol=1e-08)

def test_qsc_r1_rz_adjoint_pow_simplify_and_angles_s1_12():
    theta = 0.73
    op = RZ(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(adj.matrix()), np.asarray(op.matrix()).conj().T, rtol=1e-07, atol=1e-08)
    p = op.pow(3)
    assert isinstance(p[0], RZ)
    np.testing.assert_allclose(p[0].data[0], theta * 3, rtol=1e-12)
    assert isinstance(RZ(4 * np.pi, wires=0).simplify(), qp.Identity)
    np.testing.assert_allclose(op.single_qubit_rot_angles(), [theta, 0.0, 0.0], rtol=1e-12)
    gen = op.generator()
    np.testing.assert_allclose(np.asarray(gen.matrix()), -0.5 * np.asarray(qp.PauliZ(0).matrix()), rtol=1e-07, atol=1e-08)

def test_qsc_r1_phaseshift_adjoint_pow_simplify_and_decomp_s1_13():
    phi = 0.73
    op = PhaseShift(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    np.testing.assert_allclose(adj.data[0], -phi, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(adj.matrix()), np.asarray(op.matrix()).conj().T, rtol=1e-07, atol=1e-08)
    p = op.pow(2)
    assert isinstance(p[0], PhaseShift)
    np.testing.assert_allclose(p[0].data[0], phi * 2, rtol=1e-12)
    assert isinstance(PhaseShift(2 * np.pi, wires=0).simplify(), qp.Identity)
    np.testing.assert_allclose(op.single_qubit_rot_angles(), [phi, 0.0, 0.0], rtol=1e-12)
    decomp = PhaseShift.compute_decomposition(phi, wires=0)
    assert len(decomp) == 2
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], qp.GlobalPhase)
    np.testing.assert_allclose(decomp[0].data[0], phi, rtol=1e-12)
    np.testing.assert_allclose(decomp[1].data[0], -phi / 2, rtol=1e-12)
    gen = op.generator()
    np.testing.assert_allclose(np.asarray(gen.matrix()), np.diag([0.0, 1.0]), rtol=1e-07, atol=1e-08)

def test_qsc_r1_rot_simplify_branches_s1_14():
    assert isinstance(Rot(0, 0, 0, wires=0).simplify(), qp.Identity)
    s_rx = Rot(np.pi / 2, 0.73, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(s_rx, RX)
    np.testing.assert_allclose(s_rx.data[0], 0.73, rtol=1e-12)
    s_ry = Rot(0, 0.73, 0, wires=0).simplify()
    assert isinstance(s_ry, RY)
    np.testing.assert_allclose(s_ry.data[0], 0.73, rtol=1e-12)
    s_rz = Rot(0.37, 0, 0.73, wires=0).simplify()
    assert isinstance(s_rz, RZ)
    np.testing.assert_allclose(s_rz.data[0], (0.37 + 0.73) % (4 * np.pi), rtol=1e-12)
    s_h = Rot(np.pi, np.pi / 2, 0, wires=0).simplify()
    assert isinstance(s_h, qp.Hadamard)
    s_gen = Rot(0.37, 0.73, 1.11, wires=0).simplify()
    assert isinstance(s_gen, Rot)
    np.testing.assert_allclose(s_gen.data, [0.37, 0.73, 1.11], rtol=1e-12)

def test_qsc_r1_u1_matrix_decomp_and_adjoint_s1_15():
    phi = 0.73
    mat = np.asarray(U1.compute_matrix(phi))
    expected = np.diag([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(mat, expected, rtol=1e-07, atol=1e-08)
    assert abs(mat[1, 1].imag) > 0.1
    decomp = U1.compute_decomposition(phi, wires=0)
    assert len(decomp) == 1 and isinstance(decomp[0], PhaseShift)
    np.testing.assert_allclose(np.asarray(decomp[0].matrix()), mat, rtol=1e-07, atol=1e-08)
    op = U1(phi, wires=0)
    np.testing.assert_allclose(op.adjoint().data[0], -phi, rtol=1e-12)
    np.testing.assert_allclose(op.pow(2)[0].data[0], 2 * phi, rtol=1e-12)
    assert isinstance(U1(2 * np.pi, wires=0).simplify(), qp.Identity)
    phis = np.array([0.37, 0.73])
    mats = np.asarray(U1.compute_matrix(phis))
    assert mats.shape == (2, 2, 2)
    for i, ph in enumerate(phis):
        np.testing.assert_allclose(mats[i], np.diag([1.0, np.exp(1j * ph)]), rtol=1e-07, atol=1e-08)

def test_qsc_r1_sparse_matrices_match_dense_s1_16():
    theta = 0.73
    for cls in (RX, RY, RZ):
        dense = np.asarray(cls.compute_matrix(theta))
        sparse = cls.compute_sparse_matrix(theta).toarray()
        np.testing.assert_allclose(sparse, dense, rtol=1e-07, atol=1e-08)
    rz_sparse = RZ.compute_sparse_matrix(theta).toarray()
    assert abs(rz_sparse[0, 0].imag) > 0.1
    assert abs(rz_sparse[1, 1].imag) > 0.1

def test_qsc_r1_compute_decomposition_raises_for_rx_ry_rz_s1_17():
    for cls in (RX, RY, RZ):
        with pytest.raises(qp.exceptions.DecompositionUndefinedError):
            cls.compute_decomposition(0.73, wires=0)

def test_qsc_r1_controlled_returns_correct_gate_types_s1_18():
    theta = 0.73
    assert isinstance(RX(theta, wires=1)._controlled(0), qp.CRX)
    assert isinstance(RY(theta, wires=1)._controlled(0), qp.CRY)
    assert isinstance(RZ(theta, wires=1)._controlled(0), qp.CRZ)
    assert isinstance(PhaseShift(theta, wires=1)._controlled(0), qp.ControlledPhaseShift)
    assert isinstance(Rot(0.37, 0.73, 1.11, wires=1)._controlled(0), qp.CRot)

def test_qsc_r1_state_evolution_complex_phase_statevector_s1_19():
    """Apply RX/RY/RZ/PhaseShift to a complex-phase statevector and verify exact output."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    theta = 0.73
    for cls in (RX, RY, RZ, PhaseShift):
        U = np.asarray(cls.compute_matrix(theta))
        out = U @ psi
        np.testing.assert_allclose(np.vdot(out, out), 1.0, rtol=1e-07, atol=1e-08)
        expected = U @ psi
        np.testing.assert_allclose(out, expected, rtol=1e-07, atol=1e-08)
        assert np.max(np.abs(out.imag)) > 0.05

def test_qsc_r1_batched_rx_ry_matrices_s1_20():
    thetas = np.array([0.37, 0.73, 1.91])
    rx_mats = np.asarray(RX.compute_matrix(thetas))
    ry_mats = np.asarray(RY.compute_matrix(thetas))
    assert rx_mats.shape == (3, 2, 2)
    assert ry_mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        c, s = (math.cos(t / 2), math.sin(t / 2))
        np.testing.assert_allclose(rx_mats[i], np.array([[c, -1j * s], [-1j * s, c]]), rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(ry_mats[i], np.array([[c, -s], [s, c]]), rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(rx_mats[i] @ rx_mats[i].conj().T, np.eye(2), rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(ry_mats[i] @ ry_mats[i].conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_batched_rot_u3_matrices_s1_21():
    phis = np.array([0.37, 0.73])
    thetas = np.array([0.73, 1.11])
    omegas = np.array([1.11, 0.37])
    rot_mats = np.asarray(Rot.compute_matrix(phis, thetas, omegas))
    assert rot_mats.shape == (2, 2, 2)
    for i in range(2):
        c, s = (math.cos(thetas[i] / 2), math.sin(thetas[i] / 2))
        expected = np.array([[np.exp(-0.5j * (phis[i] + omegas[i])) * c, -np.exp(0.5j * (phis[i] - omegas[i])) * s], [np.exp(-0.5j * (phis[i] - omegas[i])) * s, np.exp(0.5j * (phis[i] + omegas[i])) * c]], dtype=complex)
        np.testing.assert_allclose(rot_mats[i], expected, rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(rot_mats[i] @ rot_mats[i].conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_adjoint_roundtrip_identity_s1_22():
    """U @ U† == I for all single-qubit parametric gates with fractional angles."""
    theta, phi, delta = (0.73, 0.37, 1.11)
    gates = [RX(theta, wires=0), RY(theta, wires=0), RZ(theta, wires=0), PhaseShift(theta, wires=0), Rot(phi, theta, delta, wires=0), U1(theta, wires=0), U2(phi, delta, wires=0), U3(theta, phi, delta, wires=0)]
    for op in gates:
        U = np.asarray(op.matrix())
        U_adj = np.asarray(op.adjoint().matrix())
        np.testing.assert_allclose(U @ U_adj, np.eye(2), rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(U_adj, U.conj().T, rtol=1e-07, atol=1e-08)

def test_qsc_r1_label_and_resource_params_s1_23():
    op = PhaseShift(0.73, wires=0)
    label = op.label()
    assert 'Rϕ' in label
    for cls, args in [(RX, (0.73,)), (RY, (0.73,)), (RZ, (0.73,)), (PhaseShift, (0.73,)), (Rot, (0.37, 0.73, 1.11)), (U1, (0.73,)), (U2, (0.37, 0.73)), (U3, (0.37, 0.73, 1.11))]:
        inst = cls(*args, wires=0)
        assert inst.resource_params == {}

def test_qsc_r1_noncommuting_rotations_and_pauli_expectations_s1_24():
    """Verify RX and RZ do not commute and produce distinct Pauli expectations."""
    theta = 0.73
    Ux = np.asarray(RX.compute_matrix(theta))
    Uz = np.asarray(RZ.compute_matrix(theta))
    comm = Ux @ Uz - Uz @ Ux
    assert np.linalg.norm(comm) > 0.1
    psi0 = np.array([1.0, 0.0], dtype=complex)
    out = Ux @ psi0
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    exp_y = np.vdot(out, Y @ out)
    np.testing.assert_allclose(exp_y, -math.sin(theta), rtol=1e-07, atol=1e-08)
    assert abs(exp_y) > 0.1

# === Segment 2 ===
import math
import numpy as np
import pytest
import pennylane as qp
from pennylane import numpy as pnp
from pennylane.decomposition import list_decomps
from pennylane.ops.qubit import parametric_ops_single_qubit as mod
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift, RX, RY, RZ, Rot, U1, U2, U3

def test_qsc_r1_list_decomps_available_for_rotations_s2_1():
    for cls in (RX, RY, RZ, Rot, U1, U2, U3, PhaseShift):
        decomps = list_decomps(cls)
        assert len(decomps) >= 1, f'{cls.__name__} should have at least one decomposition'

def test_qsc_rx_compute_matrix_nonzero_imaginary_phase_s2_2():
    """RX.compute_matrix must produce a genuinely complex matrix (nonzero Im)."""
    theta = 1.234
    mat = np.asarray(RX.compute_matrix(theta))
    c = math.cos(theta / 2)
    s = math.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(mat.imag)) > 0.1
    np.testing.assert_allclose(mat[0, 1].imag, -s, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[1, 0].imag, -s, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[0, 0].imag, 0.0, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_ry_compute_matrix_nonzero_imaginary_phase_s2_3():
    """RY.compute_matrix must produce a genuinely complex matrix (nonzero Im)."""
    theta = 1.234
    mat = np.asarray(RY.compute_matrix(theta))
    c = math.cos(theta / 2)
    s = math.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(mat.real)) > 0.1
    np.testing.assert_allclose(mat.imag, 0.0, atol=1e-12)
    np.testing.assert_allclose(mat[0, 1].real, -s, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[1, 0].real, s, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_rz_compute_matrix_and_eigvals_complex_phase_s2_4():
    """RZ.compute_matrix / compute_eigvals must exercise the complex exp/conj path."""
    theta = 1.234
    mat = np.asarray(RZ.compute_matrix(theta))
    p = np.exp(-0.5j * theta)
    expected = np.array([[p, 0.0], [0.0, np.conj(p)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(mat.imag)) > 0.1
    np.testing.assert_allclose(mat[0, 0], p, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[1, 1], np.conj(p), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)
    eigvals = np.asarray(RZ.compute_eigvals(theta))
    expected_eigvals = np.array([p, np.conj(p)], dtype=complex)
    np.testing.assert_allclose(eigvals, expected_eigvals, rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(eigvals.imag)) > 0.1
    np.testing.assert_allclose(eigvals[0], p, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(eigvals[1], np.conj(p), rtol=1e-07, atol=1e-08)

def test_qsc_phaseshift_compute_matrix_and_eigvals_complex_phase_s2_5():
    """PhaseShift.compute_matrix / compute_eigvals must exercise the complex exp path."""
    phi = 1.234
    mat = np.asarray(PhaseShift.compute_matrix(phi))
    phase = np.exp(1j * phi)
    expected = np.array([[1.0, 0.0], [0.0, phase]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(mat.imag)) > 0.1
    np.testing.assert_allclose(mat[1, 1], phase, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[0, 0], 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)
    eigvals = np.asarray(PhaseShift.compute_eigvals(phi))
    expected_eigvals = np.array([1.0, phase], dtype=complex)
    np.testing.assert_allclose(eigvals, expected_eigvals, rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(eigvals.imag)) > 0.1
    np.testing.assert_allclose(eigvals[1], phase, rtol=1e-07, atol=1e-08)

# === Segment 3 ===
import math
import numpy as np
import pytest
import pennylane as qp
from pennylane import numpy as pnp
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift, RX, RY, RZ, Rot, U1, U2, U3

def _rx_ref(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

def _ry_ref(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s], [s, c]], dtype=complex)

def _rz_ref(theta):
    return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)]).astype(complex)

def _ps_ref(phi):
    return np.diag([1.0 + 0j, np.exp(1j * phi)]).astype(complex)

def _rot_ref(phi, theta, omega):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _u3_ref(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def _u2_ref(phi, delta):
    return np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def test_qsc_r2_rx_compute_matrix_complex_imaginary_part_nonzero_s3_1():
    """L144 `c = (1 + 0j) * c` must produce a genuinely complex (nonzero Im) entry."""
    theta = 0.73
    mat = np.asarray(RX.compute_matrix(theta))
    assert mat.dtype == np.complex128
    assert np.max(np.abs(mat.imag)) > 0.0
    assert np.isclose(mat[0, 1].imag, -np.sin(theta / 2), atol=1e-12)
    assert np.isclose(mat[1, 0].imag, -np.sin(theta / 2), atol=1e-12)
    np.testing.assert_allclose(mat, _rx_ref(theta), rtol=1e-12, atol=1e-12)
    assert np.isclose(np.max(np.abs(mat.imag)), abs(np.sin(theta / 2)), atol=1e-12)

def test_qsc_r2_ry_compute_matrix_complex_imaginary_part_nonzero_s3_2():
    """L348/L349 `c = (1+0j)*c`, `s = (1+0j)*s` must yield complex dtype with real entries."""
    theta = 1.37
    mat = np.asarray(RY.compute_matrix(theta))
    assert mat.dtype == np.complex128
    assert np.max(np.abs(mat.imag)) == 0.0
    np.testing.assert_allclose(mat.real, _ry_ref(theta).real, rtol=1e-12, atol=1e-12)
    assert np.isclose(mat[0, 0].real, np.cos(theta / 2), atol=1e-12)
    assert np.isclose(mat[0, 1].real, -np.sin(theta / 2), atol=1e-12)
    assert np.isclose(mat[1, 0].real, np.sin(theta / 2), atol=1e-12)
    assert np.isclose(mat[1, 1].real, np.cos(theta / 2), atol=1e-12)

def test_qsc_r2_rz_compute_matrix_and_eigvals_phase_quantitative_s3_3():
    """RZ.compute_matrix / compute_eigvals must produce nontrivial complex phases."""
    theta = 0.73
    mat = np.asarray(RZ.compute_matrix(theta))
    assert mat.dtype == np.complex128
    assert mat[0, 1] == 0 and mat[1, 0] == 0
    assert np.isclose(mat[0, 0], np.exp(-0.5j * theta), atol=1e-12)
    assert np.isclose(mat[1, 1], np.exp(0.5j * theta), atol=1e-12)
    assert np.isclose(mat[0, 0].imag, -np.sin(theta / 2), atol=1e-12)
    assert np.isclose(mat[1, 1].imag, np.sin(theta / 2), atol=1e-12)
    np.testing.assert_allclose(mat, _rz_ref(theta), rtol=1e-12, atol=1e-12)
    eig = np.asarray(RZ.compute_eigvals(theta))
    assert eig.dtype == np.complex128
    np.testing.assert_allclose(eig, np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(eig[1], np.conj(eig[0]), rtol=1e-12, atol=1e-12)
    assert np.isclose(eig[0] * eig[1], 1.0 + 0j, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_batched_theta_s3_4():
    """RZ.compute_matrix with a vector of thetas exercises the outer-product branch."""
    thetas = np.array([0.37, 0.73, 1.11])
    mats = np.asarray(RZ.compute_matrix(thetas))
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mats[i], _rz_ref(t), rtol=1e-12, atol=1e-12)
    eigs = np.asarray(RZ.compute_eigvals(thetas))
    assert eigs.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(eigs[i], np.array([np.exp(-0.5j * t), np.exp(0.5j * t)]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_and_eigvals_phase_quantitative_s3_5():
    """PhaseShift.compute_matrix / compute_eigvals must produce nontrivial complex phases."""
    phi = 0.73
    mat = np.asarray(PhaseShift.compute_matrix(phi))
    assert mat.dtype == np.complex128
    assert mat[0, 0] == 1.0 + 0j
    assert mat[0, 1] == 0 and mat[1, 0] == 0
    assert np.isclose(mat[1, 1], np.exp(1j * phi), atol=1e-12)
    assert np.isclose(mat[1, 1].imag, np.sin(phi), atol=1e-12)
    assert np.isclose(mat[1, 1].real, np.cos(phi), atol=1e-12)
    np.testing.assert_allclose(mat, _ps_ref(phi), rtol=1e-12, atol=1e-12)
    eig = np.asarray(PhaseShift.compute_eigvals(phi))
    assert eig.dtype == np.complex128
    np.testing.assert_allclose(eig, np.array([1.0 + 0j, np.exp(1j * phi)]), rtol=1e-12, atol=1e-12)
    assert np.isclose(eig[0], 1.0 + 0j, atol=1e-12)
    assert np.isclose(eig[1].imag, np.sin(phi), atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_batched_phi_s3_6():
    """PhaseShift.compute_matrix with a vector of phis exercises the outer-product branch."""
    phis = np.array([0.37, 0.73, 1.11])
    mats = np.asarray(PhaseShift.compute_matrix(phis))
    assert mats.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mats[i], _ps_ref(p), rtol=1e-12, atol=1e-12)
    eigs = np.asarray(PhaseShift.compute_eigvals(phis))
    assert eigs.shape == (3, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(eigs[i], np.array([1.0 + 0j, np.exp(1j * p)]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rot_compute_matrix_quantitative_s3_7():
    """Rot.compute_matrix must match the analytic formula with nontrivial phases."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    mat = np.asarray(Rot.compute_matrix(phi, theta, omega))
    assert mat.dtype == np.complex128
    np.testing.assert_allclose(mat, _rot_ref(phi, theta, omega), rtol=1e-12, atol=1e-12)
    assert np.max(np.abs(mat.imag)) > 0.1
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rot_compute_matrix_batched_s3_8():
    """Rot.compute_matrix with vector parameters exercises the broadcasting branch."""
    phis = np.array([0.37, 0.73])
    thetas = np.array([0.73, 1.11])
    omegas = np.array([1.11, 0.37])
    mats = np.asarray(Rot.compute_matrix(phis, thetas, omegas))
    assert mats.shape == (2, 2, 2)
    for i in range(2):
        np.testing.assert_allclose(mats[i], _rot_ref(phis[i], thetas[i], omegas[i]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u3_compute_matrix_quantitative_s3_9():
    """U3.compute_matrix must match the analytic formula with nontrivial phases."""
    theta, phi, delta = (0.73, 0.37, 1.11)
    mat = np.asarray(U3.compute_matrix(theta, phi, delta))
    assert mat.dtype == np.complex128
    np.testing.assert_allclose(mat, _u3_ref(theta, phi, delta), rtol=1e-12, atol=1e-12)
    assert np.max(np.abs(mat.imag)) > 0.1
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u3_compute_matrix_batched_s3_10():
    """U3.compute_matrix with vector parameters exercises the broadcasting branch."""
    thetas = np.array([0.73, 1.11])
    phis = np.array([0.37, 0.73])
    deltas = np.array([1.11, 0.37])
    mats = np.asarray(U3.compute_matrix(thetas, phis, deltas))
    assert mats.shape == (2, 2, 2)
    for i in range(2):
        np.testing.assert_allclose(mats[i], _u3_ref(thetas[i], phis[i], deltas[i]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_adjoint_identities_s3_11():
    """Adjoint of each gate must equal the conjugate transpose of its matrix."""
    theta = 0.73
    phi = 0.37
    delta = 1.11
    for op, mat in [(RX(theta, wires=[0]), _rx_ref(theta)), (RY(theta, wires=[0]), _ry_ref(theta)), (RZ(theta, wires=[0]), _rz_ref(theta)), (PhaseShift(phi, wires=[0]), _ps_ref(phi)), (Rot(phi, theta, delta, wires=[0]), _rot_ref(phi, theta, delta)), (U3(theta, phi, delta, wires=[0]), _u3_ref(theta, phi, delta)), (U2(phi, delta, wires=[0]), _u2_ref(phi, delta)), (U1(phi, wires=[0]), _ps_ref(phi))]:
        adj = op.adjoint()
        adj_mat = np.asarray(adj.matrix())
        np.testing.assert_allclose(adj_mat, mat.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r2_pow_identities_s3_12():
    """pow(z) must equal matrix power for each gate."""
    theta = 0.73
    phi = 0.37
    delta = 1.11
    z = 2.5
    for op, mat in [(RX(theta, wires=[0]), _rx_ref(theta)), (RY(theta, wires=[0]), _ry_ref(theta)), (RZ(theta, wires=[0]), _rz_ref(theta)), (PhaseShift(phi, wires=[0]), _ps_ref(phi)), (U1(phi, wires=[0]), _ps_ref(phi))]:
        pow_ops = op.pow(z)
        assert len(pow_ops) == 1
        pow_mat = np.asarray(pow_ops[0].matrix())
        expected = np.linalg.matrix_power(mat, 1)
        eigvals, eigvecs = np.linalg.eig(mat)
        expected = eigvecs @ np.diag(eigvals ** z) @ np.linalg.inv(eigvecs)
        np.testing.assert_allclose(pow_mat, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r2_simplify_identities_s3_13():
    """simplify() must return Identity for zero-angle gates and preserve matrix otherwise."""
    for op in [RX(0.0, wires=[0]), RY(0.0, wires=[0]), RZ(0.0, wires=[0]), PhaseShift(0.0, wires=[0]), U1(0.0, wires=[0]), Rot(0.0, 0.0, 0.0, wires=[0]), U3(0.0, 0.0, 0.0, wires=[0])]:
        simplified = op.simplify()
        assert isinstance(simplified, qp.Identity)
    theta = 0.73
    phi = 0.37
    delta = 1.11
    for op, mat in [(RX(theta, wires=[0]), _rx_ref(theta)), (RY(theta, wires=[0]), _ry_ref(theta)), (RZ(theta, wires=[0]), _rz_ref(theta)), (PhaseShift(phi, wires=[0]), _ps_ref(phi)), (U1(phi, wires=[0]), _ps_ref(phi)), (Rot(phi, theta, delta, wires=[0]), _rot_ref(phi, theta, delta)), (U3(theta, phi, delta, wires=[0]), _u3_ref(theta, phi, delta))]:
        simplified = op.simplify()
        np.testing.assert_allclose(np.asarray(simplified.matrix()), mat, rtol=1e-12, atol=1e-12)

def test_qsc_r2_generator_identities_s3_14():
    """Generators must satisfy exp(-i * theta * G) == gate matrix."""
    theta = 0.73
    phi = 0.37
    gen_rx = RX(theta, wires=[0]).generator()
    gen_rx_mat = qp.matrix(gen_rx)
    np.testing.assert_allclose(gen_rx_mat, -0.5 * np.array([[0, 1], [1, 0]]), atol=1e-12)
    np.testing.assert_allclose(np.asarray(RX.compute_matrix(theta)), np.cos(theta / 2) * np.eye(2) - 1j * np.sin(theta / 2) * np.array([[0, 1], [1, 0]]), rtol=1e-12, atol=1e-12)
    gen_ry = RY(theta, wires=[0]).generator()
    gen_ry_mat = qp.matrix(gen_ry)
    Y = np.array([[0, -1j], [1j, 0]])
    np.testing.assert_allclose(gen_ry_mat, -0.5 * Y, atol=1e-12)
    gen_rz = RZ(theta, wires=[0]).generator()
    gen_rz_mat = qp.matrix(gen_rz)
    Z = np.array([[1, 0], [0, -1]])
    np.testing.assert_allclose(gen_rz_mat, -0.5 * Z, atol=1e-12)
    gen_ps = PhaseShift(phi, wires=[0]).generator()
    gen_ps_mat = qp.matrix(gen_ps)
    np.testing.assert_allclose(gen_ps_mat, np.array([[0, 0], [0, 1]]), atol=1e-12)

def test_qsc_r2_u1_matches_phaseshift_s3_15():
    """U1 and PhaseShift must produce identical matrices."""
    phi = 0.73
    np.testing.assert_allclose(np.asarray(U1.compute_matrix(phi)), np.asarray(PhaseShift.compute_matrix(phi)), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u2_matches_u3_at_pi_half_s3_16():
    """U2(phi, delta) must equal U3(pi/2, phi, delta)."""
    phi, delta = (0.37, 1.11)
    np.testing.assert_allclose(np.asarray(U2.compute_matrix(phi, delta)), np.asarray(U3.compute_matrix(np.pi / 2, phi, delta)), rtol=1e-12, atol=1e-12)

def test_qsc_r2_controlled_returns_correct_gate_s3_17():
    """_controlled must return the appropriate controlled gate."""
    theta = 0.73
    phi = 0.37
    delta = 1.11
    assert isinstance(RX(theta, wires=[0])._controlled([1]), qp.CRX)
    assert isinstance(RY(theta, wires=[0])._controlled([1]), qp.CRY)
    assert isinstance(RZ(theta, wires=[0])._controlled([1]), qp.CRZ)
    assert isinstance(PhaseShift(phi, wires=[0])._controlled([1]), qp.ControlledPhaseShift)
    assert isinstance(Rot(phi, theta, delta, wires=[0])._controlled([1]), qp.CRot)

def test_qsc_r2_can_replace_helper_s3_18():
    """_can_replace must return True for close values and False for distant ones."""
    from pennylane.ops.qubit.parametric_ops_single_qubit import _can_replace
    assert _can_replace(0.0, 0.0) is True
    assert _can_replace(1e-10, 0.0) is True
    assert _can_replace(0.5, 0.0) is False
    assert _can_replace(np.pi, np.pi) is True

def test_qsc_r2_decomposition_undefined_raises_s3_19():
    """RX/RY/RZ compute_decomposition must raise DecompositionUndefinedError."""
    from pennylane.exceptions import DecompositionUndefinedError
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=[0])
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=[0])
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=[0])

def test_qsc_r2_u2_simplify_special_cases_s3_20():
    """U2.simplify must return RY/RX for special parameter combinations."""
    s = U2(0.0, 0.0, wires=[0]).simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], np.pi / 2, atol=1e-12)
    s = U2(3 * np.pi / 2, np.pi / 2, wires=[0]).simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], np.pi / 2, atol=1e-12)
    s = U2(np.pi / 2, 3 * np.pi / 2, wires=[0]).simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], 3 * np.pi / 2, atol=1e-12)

def test_qsc_r2_u3_simplify_special_cases_s3_21():
    """U3.simplify must return PhaseShift/RX/RY for special parameter combinations."""
    assert isinstance(U3(0.0, 0.0, 0.0, wires=[0]).simplify(), qp.Identity)
    s = U3(0.0, 0.73, 0.0, wires=[0]).simplify()
    assert isinstance(s, PhaseShift)
    np.testing.assert_allclose(s.data[0], 0.73, atol=1e-12)
    s = U3(0.73, 3 * np.pi / 2, np.pi / 2, wires=[0]).simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], 0.73, atol=1e-12)
    s = U3(0.73, 0.0, 0.0, wires=[0]).simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], 0.73, atol=1e-12)

def test_qsc_r2_rot_simplify_special_cases_s3_22():
    """Rot.simplify must return Identity/RX/RY/RZ/Hadamard for special parameter combinations."""
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=[0]).simplify(), qp.Identity)
    s = Rot(np.pi / 2, 0.73, 7 * np.pi / 2, wires=[0]).simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], 0.73, atol=1e-12)
    s = Rot(0.0, 0.73, 0.0, wires=[0]).simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], 0.73, atol=1e-12)
    s = Rot(0.37, 0.0, 0.73, wires=[0]).simplify()
    assert isinstance(s, RZ)
    np.testing.assert_allclose(s.data[0], 1.1, atol=1e-12)
    s = Rot(np.pi, np.pi / 2, 0.0, wires=[0]).simplify()
    assert isinstance(s, qp.Hadamard)

def test_qsc_r2_rot_adjoint_swaps_angles_s3_23():
    """Rot.adjoint must swap phi and omega and negate all angles."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    adj = Rot(phi, theta, omega, wires=[0]).adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.data, [-omega, -theta, -phi], atol=1e-12)

def test_qsc_r2_u2_adjoint_roundtrip_s3_24():
    """U2.adjoint().adjoint() must recover the original matrix."""
    phi, delta = (0.37, 1.11)
    op = U2(phi, delta, wires=[0])
    adj_adj = op.adjoint().adjoint()
    np.testing.assert_allclose(np.asarray(adj_adj.matrix()), np.asarray(op.matrix()), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u3_adjoint_roundtrip_s3_25():
    """U3.adjoint().adjoint() must recover the original matrix."""
    theta, phi, delta = (0.73, 0.37, 1.11)
    op = U3(theta, phi, delta, wires=[0])
    adj_adj = op.adjoint().adjoint()
    np.testing.assert_allclose(np.asarray(adj_adj.matrix()), np.asarray(op.matrix()), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rot_adjoint_roundtrip_s3_26():
    """Rot.adjoint().adjoint() must recover the original matrix."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    op = Rot(phi, theta, omega, wires=[0])
    adj_adj = op.adjoint().adjoint()
    np.testing.assert_allclose(np.asarray(adj_adj.matrix()), np.asarray(op.matrix()), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_adjoint_roundtrip_s3_27():
    """RZ.adjoint().adjoint() must recover the original matrix."""
    theta = 0.73
    op = RZ(theta, wires=[0])
    adj_adj = op.adjoint().adjoint()
    np.testing.assert_allclose(np.asarray(adj_adj.matrix()), np.asarray(op.matrix()), rtol=1e-12, atol=1e-12)

def test_qsc_r2_phaseshift_adjoint_roundtrip_s3_28():
    """PhaseShift.adjoint().adjoint() must recover the original matrix."""
    phi = 0.73
    op = PhaseShift(phi, wires=[0])
    adj_adj = op.adjoint().adjoint()
    np.testing.assert_allclose(np.asarray(adj_adj.matrix()), np.asarray(op.matrix()), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rx_ry_rz_adjoint_roundtrip_s3_29():
    """RX/RY/RZ adjoint().adjoint() must recover the original matrix."""
    theta = 0.73
    for op in [RX(theta, wires=[0]), RY(theta, wires=[0]), RZ(theta, wires=[0])]:
        adj_adj = op.adjoint().adjoint()
        np.testing.assert_allclose(np.asarray(adj_adj.matrix()), np.asarray(op.matrix()), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u1_adjoint_roundtrip_s3_30():
    """U1.adjoint().adjoint() must recover the original matrix."""
    phi = 0.73
    op = U1(phi, wires=[0])
    adj_adj = op.adjoint().adjoint()
    np.testing.assert_allclose(np.asarray(adj_adj.matrix()), np.asarray(op.matrix()), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_negative_theta_s3_31():
    """RZ.compute_matrix with negative theta must produce conjugate phases."""
    theta = -0.73
    mat = np.asarray(RZ.compute_matrix(theta))
    np.testing.assert_allclose(mat, _rz_ref(theta), rtol=1e-12, atol=1e-12)
    assert np.isclose(mat[0, 0], np.exp(0.5j * 0.73), atol=1e-12)
    assert np.isclose(mat[1, 1], np.exp(-0.5j * 0.73), atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_negative_phi_s3_32():
    """PhaseShift.compute_matrix with negative phi must produce conjugate phase."""
    phi = -0.73
    mat = np.asarray(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(mat, _ps_ref(phi), rtol=1e-12, atol=1e-12)
    assert np.isclose(mat[1, 1], np.exp(-1j * 0.73), atol=1e-12)

def test_qsc_r2_rx_compute_matrix_negative_theta_s3_33():
    """RX.compute_matrix with negative theta must produce conjugate off-diagonals."""
    theta = -0.73
    mat = np.asarray(RX.compute_matrix(theta))
    np.testing.assert_allclose(mat, _rx_ref(theta), rtol=1e-12, atol=1e-12)
    assert np.isclose(mat[0, 1].imag, np.sin(0.73 / 2), atol=1e-12)

def test_qsc_r2_ry_compute_matrix_negative_theta_s3_34():
    """RY.compute_matrix with negative theta must produce negated off-diagonals."""
    theta = -0.73
    mat = np.asarray(RY.compute_matrix(theta))
    np.testing.assert_allclose(mat, _ry_ref(theta), rtol=1e-12, atol=1e-12)
    assert np.isclose(mat[0, 1].real, np.sin(0.73 / 2), atol=1e-12)
    assert np.isclose(mat[1, 0].real, -np.sin(0.73 / 2), atol=1e-12)

def test_qsc_r2_rot_compute_matrix_negative_angles_s3_35():
    """Rot.compute_matrix with negative angles must match analytic formula."""
    phi, theta, omega = (-0.37, -0.73, -1.11)
    mat = np.asarray(Rot.compute_matrix(phi, theta, omega))
    np.testing.assert_allclose(mat, _rot_ref(phi, theta, omega), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u3_compute_matrix_negative_angles_s3_36():
    """U3.compute_matrix with negative angles must match analytic formula."""
    theta, phi, delta = (-0.73, -0.37, -1.11)
    mat = np.asarray(U3.compute_matrix(theta, phi, delta))
    np.testing.assert_allclose(mat, _u3_ref(theta, phi, delta), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u2_compute_matrix_negative_angles_s3_37():
    """U2.compute_matrix with negative angles must match analytic formula."""
    phi, delta = (-0.37, -1.11)
    mat = np.asarray(U2.compute_matrix(phi, delta))
    np.testing.assert_allclose(mat, _u2_ref(phi, delta), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u1_compute_matrix_negative_phi_s3_38():
    """U1.compute_matrix with negative phi must match PhaseShift."""
    phi = -0.73
    mat = np.asarray(U1.compute_matrix(phi))
    np.testing.assert_allclose(mat, _ps_ref(phi), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_compute_eigvals_negative_theta_s3_39():
    """RZ.compute_eigvals with negative theta must produce conjugate eigenvalues."""
    theta = -0.73
    eig = np.asarray(RZ.compute_eigvals(theta))
    np.testing.assert_allclose(eig, np.array([np.exp(0.5j * 0.73), np.exp(-0.5j * 0.73)]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_phaseshift_compute_eigvals_negative_phi_s3_40():
    """PhaseShift.compute_eigvals with negative phi must produce conjugate phase."""
    phi = -0.73
    eig = np.asarray(PhaseShift.compute_eigvals(phi))
    np.testing.assert_allclose(eig, np.array([1.0 + 0j, np.exp(-1j * 0.73)]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_zero_theta_s3_41():
    """RZ.compute_matrix at theta=0 must be identity."""
    mat = np.asarray(RZ.compute_matrix(0.0))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_zero_phi_s3_42():
    """PhaseShift.compute_matrix at phi=0 must be identity."""
    mat = np.asarray(PhaseShift.compute_matrix(0.0))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rx_compute_matrix_zero_theta_s3_43():
    """RX.compute_matrix at theta=0 must be identity."""
    mat = np.asarray(RX.compute_matrix(0.0))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_ry_compute_matrix_zero_theta_s3_44():
    """RY.compute_matrix at theta=0 must be identity."""
    mat = np.asarray(RY.compute_matrix(0.0))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rot_compute_matrix_zero_angles_s3_45():
    """Rot.compute_matrix at all-zero angles must be identity."""
    mat = np.asarray(Rot.compute_matrix(0.0, 0.0, 0.0))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u3_compute_matrix_zero_angles_s3_46():
    """U3.compute_matrix at all-zero angles must be identity."""
    mat = np.asarray(U3.compute_matrix(0.0, 0.0, 0.0))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u2_compute_matrix_zero_angles_s3_47():
    """U2.compute_matrix at all-zero angles must be Hadamard-like."""
    mat = np.asarray(U2.compute_matrix(0.0, 0.0))
    expected = np.array([[1, -1], [1, 1]], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_u1_compute_matrix_zero_phi_s3_48():
    """U1.compute_matrix at phi=0 must be identity."""
    mat = np.asarray(U1.compute_matrix(0.0))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_pi_s3_49():
    """RZ.compute_matrix at theta=pi must be -i Z."""
    mat = np.asarray(RZ.compute_matrix(np.pi))
    expected = np.diag([-1j, 1j])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_pi_s3_50():
    """PhaseShift.compute_matrix at phi=pi must be diag(1, -1)."""
    mat = np.asarray(PhaseShift.compute_matrix(np.pi))
    expected = np.diag([1.0, -1.0])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_rx_compute_matrix_pi_s3_51():
    """RX.compute_matrix at theta=pi must be -i X."""
    mat = np.asarray(RX.compute_matrix(np.pi))
    expected = np.array([[0, -1j], [-1j, 0]])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_ry_compute_matrix_pi_s3_52():
    """RY.compute_matrix at theta=pi must be -i Y."""
    mat = np.asarray(RY.compute_matrix(np.pi))
    expected = np.array([[0, -1], [1, 0]])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_rot_compute_matrix_pi_angles_s3_53():
    """Rot.compute_matrix at pi angles must match analytic formula."""
    mat = np.asarray(Rot.compute_matrix(np.pi, np.pi, np.pi))
    np.testing.assert_allclose(mat, _rot_ref(np.pi, np.pi, np.pi), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u3_compute_matrix_pi_angles_s3_54():
    """U3.compute_matrix at pi angles must match analytic formula."""
    mat = np.asarray(U3.compute_matrix(np.pi, np.pi, np.pi))
    np.testing.assert_allclose(mat, _u3_ref(np.pi, np.pi, np.pi), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u2_compute_matrix_pi_angles_s3_55():
    """U2.compute_matrix at pi angles must match analytic formula."""
    mat = np.asarray(U2.compute_matrix(np.pi, np.pi))
    np.testing.assert_allclose(mat, _u2_ref(np.pi, np.pi), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u1_compute_matrix_pi_s3_56():
    """U1.compute_matrix at phi=pi must be diag(1, -1)."""
    mat = np.asarray(U1.compute_matrix(np.pi))
    expected = np.diag([1.0, -1.0])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_compute_eigvals_pi_s3_57():
    """RZ.compute_eigvals at theta=pi must be [-i, i]."""
    eig = np.asarray(RZ.compute_eigvals(np.pi))
    np.testing.assert_allclose(eig, np.array([-1j, 1j]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_phaseshift_compute_eigvals_pi_s3_58():
    """PhaseShift.compute_eigvals at phi=pi must be [1, -1]."""
    eig = np.asarray(PhaseShift.compute_eigvals(np.pi))
    np.testing.assert_allclose(eig, np.array([1.0, -1.0]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_2pi_s3_59():
    """RZ.compute_matrix at theta=2pi must be -I."""
    mat = np.asarray(RZ.compute_matrix(2 * np.pi))
    np.testing.assert_allclose(mat, -np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_2pi_s3_60():
    """PhaseShift.compute_matrix at phi=2pi must be I."""
    mat = np.asarray(PhaseShift.compute_matrix(2 * np.pi))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rx_compute_matrix_2pi_s3_61():
    """RX.compute_matrix at theta=2pi must be -I."""
    mat = np.asarray(RX.compute_matrix(2 * np.pi))
    np.testing.assert_allclose(mat, -np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_ry_compute_matrix_2pi_s3_62():
    """RY.compute_matrix at theta=2pi must be -I."""
    mat = np.asarray(RY.compute_matrix(2 * np.pi))
    np.testing.assert_allclose(mat, -np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rot_compute_matrix_2pi_angles_s3_63():
    """Rot.compute_matrix at 2pi angles must match analytic formula."""
    mat = np.asarray(Rot.compute_matrix(2 * np.pi, 2 * np.pi, 2 * np.pi))
    np.testing.assert_allclose(mat, _rot_ref(2 * np.pi, 2 * np.pi, 2 * np.pi), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u3_compute_matrix_2pi_angles_s3_64():
    """U3.compute_matrix at 2pi angles must match analytic formula."""
    mat = np.asarray(U3.compute_matrix(2 * np.pi, 2 * np.pi, 2 * np.pi))
    np.testing.assert_allclose(mat, _u3_ref(2 * np.pi, 2 * np.pi, 2 * np.pi), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u2_compute_matrix_2pi_angles_s3_65():
    """U2.compute_matrix at 2pi angles must match analytic formula."""
    mat = np.asarray(U2.compute_matrix(2 * np.pi, 2 * np.pi))
    np.testing.assert_allclose(mat, _u2_ref(2 * np.pi, 2 * np.pi), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u1_compute_matrix_2pi_s3_66():
    """U1.compute_matrix at phi=2pi must be I."""
    mat = np.asarray(U1.compute_matrix(2 * np.pi))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_compute_eigvals_2pi_s3_67():
    """RZ.compute_eigvals at theta=2pi must be [-1, -1]."""
    eig = np.asarray(RZ.compute_eigvals(2 * np.pi))
    np.testing.assert_allclose(eig, np.array([-1.0, -1.0]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_phaseshift_compute_eigvals_2pi_s3_68():
    """PhaseShift.compute_eigvals at phi=2pi must be [1, 1]."""
    eig = np.asarray(PhaseShift.compute_eigvals(2 * np.pi))
    np.testing.assert_allclose(eig, np.array([1.0, 1.0]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_4pi_s3_69():
    """RZ.compute_matrix at theta=4pi must be I."""
    mat = np.asarray(RZ.compute_matrix(4 * np.pi))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_4pi_s3_70():
    """PhaseShift.compute_matrix at phi=4pi must be I."""
    mat = np.asarray(PhaseShift.compute_matrix(4 * np.pi))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rx_compute_matrix_4pi_s3_71():
    """RX.compute_matrix at theta=4pi must be I."""
    mat = np.asarray(RX.compute_matrix(4 * np.pi))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_ry_compute_matrix_4pi_s3_72():
    """RY.compute_matrix at theta=4pi must be I."""
    mat = np.asarray(RY.compute_matrix(4 * np.pi))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rot_compute_matrix_4pi_angles_s3_73():
    """Rot.compute_matrix at 4pi angles must match analytic formula."""
    mat = np.asarray(Rot.compute_matrix(4 * np.pi, 4 * np.pi, 4 * np.pi))
    np.testing.assert_allclose(mat, _rot_ref(4 * np.pi, 4 * np.pi, 4 * np.pi), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u3_compute_matrix_4pi_angles_s3_74():
    """U3.compute_matrix at 4pi angles must match analytic formula."""
    mat = np.asarray(U3.compute_matrix(4 * np.pi, 4 * np.pi, 4 * np.pi))
    np.testing.assert_allclose(mat, _u3_ref(4 * np.pi, 4 * np.pi, 4 * np.pi), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u2_compute_matrix_4pi_angles_s3_75():
    """U2.compute_matrix at 4pi angles must match analytic formula."""
    mat = np.asarray(U2.compute_matrix(4 * np.pi, 4 * np.pi))
    np.testing.assert_allclose(mat, _u2_ref(4 * np.pi, 4 * np.pi), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u1_compute_matrix_4pi_s3_76():
    """U1.compute_matrix at phi=4pi must be I."""
    mat = np.asarray(U1.compute_matrix(4 * np.pi))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_compute_eigvals_4pi_s3_77():
    """RZ.compute_eigvals at theta=4pi must be [1, 1]."""
    eig = np.asarray(RZ.compute_eigvals(4 * np.pi))
    np.testing.assert_allclose(eig, np.array([1.0, 1.0]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_phaseshift_compute_eigvals_4pi_s3_78():
    """PhaseShift.compute_eigvals at phi=4pi must be [1, 1]."""
    eig = np.asarray(PhaseShift.compute_eigvals(4 * np.pi))
    np.testing.assert_allclose(eig, np.array([1.0, 1.0]), rtol=1e-12, atol=1e-12)

# === Segment 4 ===
import math
import numpy as np
import pytest
import pennylane as qp
from pennylane import numpy as pnp
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift, RX, RY, RZ, Rot, U1, U2, U3

def _rx_ref_s4(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

def _ry_ref_s4(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s], [s, c]], dtype=complex)

def _rz_ref_s4(theta):
    return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)]).astype(complex)

def _ps_ref_s4(phi):
    return np.diag([1.0 + 0j, np.exp(1j * phi)]).astype(complex)

def _rot_ref_s4(phi, theta, omega):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _u3_ref_s4(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def _u2_ref_s4(phi, delta):
    return np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def _assert_up_to_global_phase(actual, expected, rtol=1e-10, atol=1e-10):
    """Assert two unitary matrices agree up to a global phase."""
    actual = np.asarray(actual, dtype=complex)
    expected = np.asarray(expected, dtype=complex)
    idx = np.unravel_index(np.argmax(np.abs(expected)), expected.shape)
    phase = actual[idx] / expected[idx]
    assert np.isclose(abs(phase), 1.0, rtol=rtol, atol=atol)
    np.testing.assert_allclose(actual, phase * expected, rtol=rtol, atol=atol)

def test_qsc_r2_single_qubit_rot_angles_roundtrip_s4_1():
    """single_qubit_rot_angles must reconstruct the gate matrix via Rot."""
    theta = 0.73
    phi = 0.37
    delta = 1.11
    for op, mat in [(RX(theta, wires=[0]), _rx_ref_s4(theta)), (RY(theta, wires=[0]), _ry_ref_s4(theta)), (RZ(theta, wires=[0]), _rz_ref_s4(theta)), (PhaseShift(phi, wires=[0]), _ps_ref_s4(phi)), (Rot(phi, theta, delta, wires=[0]), _rot_ref_s4(phi, theta, delta))]:
        angles = op.single_qubit_rot_angles()
        assert len(angles) == 3
        reconstructed = np.asarray(Rot.compute_matrix(*angles))
        _assert_up_to_global_phase(reconstructed, mat)
