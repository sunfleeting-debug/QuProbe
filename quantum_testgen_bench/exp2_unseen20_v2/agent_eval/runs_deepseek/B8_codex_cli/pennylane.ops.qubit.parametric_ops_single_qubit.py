"""Comprehensive deterministic pytest suite for
``pennylane.ops.qubit.parametric_ops_single_qubit``.

All symbols are imported from the installed PennyLane package (never from the
read-only source snapshot).  Tests are self-contained, fast and seed-free.
"""

import math

import numpy as np
import pytest
import scipy.sparse as sps

import pennylane as qp

# --- symbols under test -----------------------------------------------------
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
import pennylane.ops.qubit.parametric_ops_single_qubit as mod

from pennylane.exceptions import DecompositionUndefinedError


# --- reference matrices -----------------------------------------------------
PAULI = {
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def _expm_gen(pauli, theta):
    """exp(-i theta/2 P) via a closed form."""
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    p = PAULI[pauli]
    return c * np.eye(2, dtype=complex) - 1j * s * p


def _expm(gen, theta):
    """Matrix exponential exp(-i theta gen / 2) via scipy (gen is hermitian)."""
    from scipy.linalg import expm

    return expm(-0.5j * theta * gen)


def _assert_unitary(mat, atol=1e-10):
    mat = np.asarray(mat)
    assert mat.shape[-2:] == (2, 2)
    prod = mat @ mat.conj().swapaxes(-1, -2)
    assert np.allclose(prod, np.eye(2), atol=atol)


ALL_GATES = [RX, RY, RZ, PhaseShift, Rot, U1, U2, U3]


# ---------------------------------------------------------------------------
# module plumbing
# ---------------------------------------------------------------------------
class TestModulePlumbing:
    def test_public_aliases_identical(self):
        assert qp.RX is RX
        assert qp.RY is RY
        assert qp.RZ is RZ
        assert qp.PhaseShift is PhaseShift
        assert qp.Rot is Rot
        assert qp.U1 is U1
        assert qp.U2 is U2
        assert qp.U3 is U3

    @pytest.mark.parametrize("cls", ALL_GATES)
    def test_num_wires_is_one(self, cls):
        assert cls.num_wires == 1

    def test_num_params(self):
        for cls in (RX, RY, RZ, PhaseShift, U1):
            assert cls.num_params == 1
        for cls in (U2,):
            assert cls.num_params == 2
        for cls in (Rot, U3):
            assert cls.num_params == 3

    def test_ndim_params(self):
        assert RX.ndim_params == (0,)
        assert RY.ndim_params == (0,)
        assert RZ.ndim_params == (0,)
        assert PhaseShift.ndim_params == (0,)
        assert U1.ndim_params == (0,)
        assert U2.ndim_params == (0, 0)
        assert Rot.ndim_params == (0, 0, 0)
        assert U3.ndim_params == (0, 0, 0)

    def test_grad_method_and_frequencies(self):
        for cls in ALL_GATES:
            assert cls.grad_method == "A"
        assert RX.parameter_frequencies == [(1,)]
        assert U2.parameter_frequencies == [(1,), (1,)]
        assert U3.parameter_frequencies == [(1,), (1,), (1,)]
        assert Rot.parameter_frequencies == [(1,), (1,), (1,)]

    def test_basis_attributes(self):
        assert RX.basis == "X"
        assert RY.basis == "Y"
        assert RZ.basis == "Z"
        assert PhaseShift.basis == "Z"
        # U1/U2/U3/Rot do not expose a computational-basis label.
        assert U1(0.3, wires=0).basis is None
        assert U2(0.1, 0.2, wires=0).basis is None
        assert U3(0.1, 0.2, 0.3, wires=0).basis is None
        assert Rot(0.1, 0.2, 0.3, wires=0).basis is None

    def test_resource_keys_and_params_empty(self):
        for cls in ALL_GATES:
            assert cls.resource_keys == set()
            op = cls(*([0.1] * cls.num_params), wires=0)
            assert op.resource_params == {}

    def test_has_decomposition_flags(self):
        # Rot-like gates have a decomposition; raw rotations do not.
        assert RX.has_decomposition is False
        assert RY.has_decomposition is False
        assert RZ.has_decomposition is False
        assert PhaseShift.has_decomposition is True
        assert Rot.has_decomposition is True
        assert U1.has_decomposition is True
        assert U2.has_decomposition is True
        assert U3.has_decomposition is True

    @pytest.mark.parametrize("cls", ALL_GATES)
    def test_two_wires_rejected(self, cls):
        # These are strictly single-wire operations.
        with pytest.raises(ValueError):
            cls(*([0.1] * cls.num_params), wires=[0, 1])

    @pytest.mark.parametrize(
        "cls,args", [(U1, (0.3,)), (U2, (0.1, 0.2)), (U3, (0.1, 0.2, 0.3))]
    )
    def test_legacy_gates_lack_rot_angles(self, cls, args):
        # U1/U2/U3 inherit the base stub, which raises rather than returning
        # Z-Y-Z Euler angles (only RX/RY/RZ/PhaseShift/Rot implement them).
        with pytest.raises(NotImplementedError):
            cls(*args, wires=0).single_qubit_rot_angles()


# ---------------------------------------------------------------------------
# _can_replace helper
# ---------------------------------------------------------------------------
class TestCanReplace:
    def test_equal_scalars(self):
        assert _can_replace(0.0, 0.0) is True
        assert _can_replace(np.pi, np.pi) is True

    def test_unequal_scalars(self):
        assert _can_replace(0.1, 0.0) is False

    def test_array_equal_scalar(self):
        assert _can_replace(np.array([0.0]), 0.0) is True
        assert _can_replace(np.zeros(3), 0.0) is True

    def test_array_not_close(self):
        assert _can_replace(np.array([0.5]), 0.0) is False

    def test_tolerance_boundary(self):
        # np.allclose-style tolerance: tiny differences replace, larger do not.
        assert _can_replace(0.0, 1e-9) is True
        assert _can_replace(np.pi, np.pi + 1e-12) is True
        assert _can_replace(0.0, 1e-6) is False
        # 2*pi is not close to 0 (periodicity is handled by the callers).
        assert _can_replace(2 * np.pi, 0.0) is False

    def test_requires_grad_is_not_replaceable(self):
        import pennylane.numpy as pnp

        x = pnp.array(0.0, requires_grad=True)
        # requires_grad → cannot be replaced even though numerically zero
        assert _can_replace(x, 0.0) is False


def test_stack_last_stacks_along_last_axis():
    a = np.array([1, 2])
    b = np.array([3, 4])
    out = stack_last([a, b])
    assert out.shape == (2, 2)
    assert np.array_equal(out, np.array([[1, 3], [2, 4]]))


# ---------------------------------------------------------------------------
# per-gate behaviour
# ---------------------------------------------------------------------------
class _GateCase:
    """Mixin collecting the common analytic/value invariants for a Pauli rotation."""

    cls = None
    pauli = None

    def op(self, theta=0.37, wire=0):
        return self.cls(theta, wires=wire)

    def test_operation_creation(self):
        op = self.op(0.5, wire=2)
        assert op.wires == qp.wires.Wires([2])
        assert qp.math.allclose(op.data[0], 0.5)

    def test_matrix_matches_analytic(self):
        theta = 0.83
        expected = _expm_gen(self.pauli, theta)
        assert np.allclose(self.cls.compute_matrix(theta), expected)

    def test_matrix_matches_scipy_expm(self):
        theta = -1.21
        expected = _expm(PAULI[self.pauli], theta)
        assert np.allclose(self.cls.compute_matrix(theta), expected)

    def test_matrix_unitary(self):
        _assert_unitary(self.cls.compute_matrix(0.61))

    def test_matrix_determinant_is_one(self):
        assert np.isclose(np.linalg.det(self.cls.compute_matrix(0.4)), 1.0 + 0j, atol=1e-10)

    def test_matrix_batched_shape(self):
        theta = np.array([0.1, 0.2, 0.3])
        mat = self.cls.compute_matrix(theta)
        assert mat.shape == (3, 2, 2)
        for i, t in enumerate(theta):
            assert np.allclose(mat[i], self.cls.compute_matrix(t))

    def test_matrix_identity_at_zero(self):
        assert np.allclose(self.cls.compute_matrix(0.0), np.eye(2))

    def test_sparse_matrix_matches_dense(self):
        theta = 0.9
        dense = self.cls.compute_matrix(theta)
        sparse = self.cls.compute_sparse_matrix(theta)
        assert sps.issparse(sparse)
        assert np.allclose(sparse.toarray(), dense)

    def test_sparse_matrix_format(self):
        assert self.cls.compute_sparse_matrix(0.3, format="csc").format == "csc"
        assert self.cls.compute_sparse_matrix(0.3, format="coo").format == "coo"

    def test_generator_is_hamiltonian(self):
        op = self.op(0.3)
        gen = op.generator()
        assert isinstance(gen, qp.Hamiltonian)
        # RX/RY/RZ generator = -0.5 * Pauli
        assert np.allclose(gen.matrix(), -0.5 * PAULI[self.pauli])

    def test_adjoint_negates_parameter(self):
        op = self.op(0.42)
        adj = op.adjoint()
        assert isinstance(adj, self.cls)
        assert qp.math.allclose(adj.data[0], -0.42)
        assert adj.wires == op.wires

    def test_adjoint_matrix_is_inverse(self):
        op = self.op(0.42)
        assert np.allclose(op.adjoint().matrix(), op.matrix().conj().T)

    def test_pow_scales_parameter(self):
        op = self.op(0.5)
        res = op.pow(3)
        assert len(res) == 1
        assert isinstance(res[0], self.cls)
        assert qp.math.allclose(res[0].data[0], 1.5)

    def test_controlled_returns_controlled_class(self):
        op = self.op(0.5, wire=1)
        ctrled = op._controlled([0])
        assert ctrled.wires == qp.wires.Wires([0, 1])
        assert qp.math.allclose(ctrled.data[0], 0.5)
        # controlled matrix equals block diag(I, op)
        expected = np.block(
            [[np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), op.matrix()]]
        )
        assert np.allclose(ctrled.matrix(), expected)

    def test_simplify_zero_gives_identity(self):
        assert isinstance(self.op(0.0).simplify(), qp.Identity)

    def test_simplify_keeps_nonzero(self):
        out = self.op(0.5).simplify()
        assert isinstance(out, self.cls)
        assert qp.math.allclose(out.data[0], 0.5)

    def test_simplify_periodicity(self):
        # 4*pi period for the rotations
        assert isinstance(self.op(4 * np.pi).simplify(), qp.Identity)

    def test_single_qubit_rot_angles_roundtrip(self):
        op = self.op(0.5)
        angles = op.single_qubit_rot_angles()
        assert len(angles) == 3
        # Reconstruct the matrix from the returned Z-Y-Z angles.
        p, t, o = angles
        recon = (
            RZ.compute_matrix(o) @ RY.compute_matrix(t) @ RZ.compute_matrix(p)
        )
        # rotations have a global phase of exp(+/- i theta/2); compare up to phase
        ratio = recon @ op.matrix().conj().T
        assert np.allclose(ratio, np.exp(1j * np.angle(ratio[0, 0])) * np.eye(2))


class TestRX(_GateCase):
    cls = RX
    pauli = "X"

    def test_matrix_entries(self):
        theta = 0.77
        mat = RX.compute_matrix(theta)
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        assert np.allclose(mat, [[c, -1j * s], [-1j * s, c]])

    def test_compute_decomposition_undefined(self):
        with pytest.raises(DecompositionUndefinedError):
            RX.compute_decomposition(0.5, wires=0)

    def test_decomposition_method_raises(self):
        with pytest.raises(DecompositionUndefinedError):
            RX(0.5, wires=0).decomposition()

    def test_single_qubit_rot_angles_values(self):
        angles = RX(0.4, wires=0).single_qubit_rot_angles()
        assert np.isclose(angles[0], np.pi / 2)
        assert np.isclose(angles[1], 0.4)
        assert np.isclose(angles[2], -np.pi / 2)

    def test_simplify_wraps_modulo(self):
        out = RX(0.5 + 4 * np.pi, wires=0).simplify()
        assert isinstance(out, RX)
        assert qp.math.allclose(out.data[0], 0.5)


class TestRY(_GateCase):
    cls = RY
    pauli = "Y"

    def test_matrix_entries(self):
        theta = 0.77
        mat = RY.compute_matrix(theta)
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        assert np.allclose(mat, [[c, -s], [s, c]])

    def test_compute_decomposition_undefined(self):
        with pytest.raises(DecompositionUndefinedError):
            RY.compute_decomposition(0.5, wires=0)

    def test_single_qubit_rot_angles_values(self):
        assert RY(0.4, wires=0).single_qubit_rot_angles() == [0.0, 0.4, 0.0]


class TestRZ(_GateCase):
    cls = RZ
    pauli = "Z"

    def test_matrix_is_diagonal_phase(self):
        theta = 0.77
        mat = RZ.compute_matrix(theta)
        assert np.allclose(mat, np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)]))

    def test_compute_decomposition_undefined(self):
        with pytest.raises(DecompositionUndefinedError):
            RZ.compute_decomposition(0.5, wires=0)

    def test_compute_eigvals_scalar(self):
        theta = 0.5
        assert np.allclose(
            RZ.compute_eigvals(theta),
            [np.exp(-0.5j * theta), np.exp(0.5j * theta)],
        )

    def test_compute_eigvals_match_matrix_diagonal(self):
        for theta in (0.0, 0.3, -1.7, np.pi, 2 * np.pi):
            ev = RZ.compute_eigvals(theta)
            diag = np.diag(RZ.compute_matrix(theta))
            # eigenvalues may differ by ordering; compare as a set
            assert np.allclose(np.sort(ev), np.sort(diag))

    def test_compute_eigvals_batched(self):
        theta = np.array([0.1, 0.2, 0.3])
        ev = RZ.compute_eigvals(theta)
        assert ev.shape == (3, 2)
        for i, t in enumerate(theta):
            assert np.allclose(ev[i], RZ.compute_eigvals(t))

    def test_op_eigvals_uses_compute_eigvals(self):
        assert np.allclose(RZ(0.5, wires=0).eigvals(), RZ.compute_eigvals(0.5))

    def test_single_qubit_rot_angles_values(self):
        angles = RZ(0.4, wires=0).single_qubit_rot_angles()
        assert angles[0] == 0.4
        assert angles[1] == 0.0
        assert angles[2] == 0.0

    def test_simplify_does_not_collapse_2pi(self):
        # RZ has a 4*pi period; 2*pi is a non-trivial phase
        out = RZ(2 * np.pi, wires=0).simplify()
        assert isinstance(out, RZ)


# ---------------------------------------------------------------------------
# PhaseShift
# ---------------------------------------------------------------------------
class TestPhaseShift:
    def test_label_default(self):
        assert PhaseShift(0.5, wires=0).label() == "Rϕ"

    def test_label_explicit(self):
        assert PhaseShift(0.5, wires=0).label(base_label="X") == "X"

    def test_matrix_is_diagonal(self):
        phi = 0.83
        assert np.allclose(
            PhaseShift.compute_matrix(phi), np.diag([1.0, np.exp(1j * phi)])
        )

    def test_matrix_unitary_and_determinant(self):
        phi = 0.37
        mat = PhaseShift.compute_matrix(phi)
        _assert_unitary(mat)
        assert np.isclose(np.linalg.det(mat), np.exp(1j * phi))

    def test_matrix_equals_global_phase_times_rz(self):
        phi = 0.37
        assert np.allclose(
            PhaseShift.compute_matrix(phi),
            np.exp(1j * phi / 2) * RZ.compute_matrix(phi),
        )

    def test_matrix_batched(self):
        phi = np.array([0.1, 0.2, 0.3])
        mat = PhaseShift.compute_matrix(phi)
        assert mat.shape == (3, 2, 2)

    def test_compute_eigvals(self):
        phi = 0.37
        assert np.allclose(
            PhaseShift.compute_eigvals(phi), [1.0, np.exp(1j * phi)]
        )

    def test_compute_eigvals_batched(self):
        phi = np.array([0.1, 0.2])
        ev = PhaseShift.compute_eigvals(phi)
        assert ev.shape == (2, 2)

    def test_generator_is_projector(self):
        gen = PhaseShift(0.3, wires=0).generator()
        assert isinstance(gen, qp.Projector)
        assert np.allclose(gen.matrix(), np.diag([0.0, 1.0]))

    def test_compute_decomposition(self):
        decomp = PhaseShift.compute_decomposition(0.5, wires=0)
        assert isinstance(decomp[0], RZ)
        assert isinstance(decomp[1], qp.GlobalPhase)
        assert qp.math.allclose(decomp[1].data[0], -0.25)

    def test_decomposition_method(self):
        names = [op.name for op in PhaseShift(0.5, wires=0).decomposition()]
        assert names == ["RZ", "GlobalPhase"]

    def test_adjoint(self):
        assert qp.math.allclose(PhaseShift(0.5, wires=0).adjoint().data[0], -0.5)

    def test_pow(self):
        assert qp.math.allclose(PhaseShift(0.5, wires=0).pow(2)[0].data[0], 1.0)

    def test_controlled(self):
        ctrled = PhaseShift(0.5, wires=1)._controlled([0])
        assert ctrled.wires == qp.wires.Wires([0, 1])

    def test_simplify(self):
        assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
        assert isinstance(PhaseShift(2 * np.pi, wires=0).simplify(), qp.Identity)
        out = PhaseShift(0.5, wires=0).simplify()
        assert isinstance(out, PhaseShift)
        assert qp.math.allclose(out.data[0], 0.5)

    def test_single_qubit_rot_angles(self):
        angles = PhaseShift(0.4, wires=0).single_qubit_rot_angles()
        assert angles[0] == 0.4
        assert angles[1] == 0.0
        assert angles[2] == 0.0


# ---------------------------------------------------------------------------
# Rot
# ---------------------------------------------------------------------------
class TestRot:
    def test_matrix_matches_zxz(self):
        phi, theta, omega = 0.1, 0.2, 0.3
        expected = RZ.compute_matrix(omega) @ RY.compute_matrix(theta) @ RZ.compute_matrix(phi)
        assert np.allclose(Rot.compute_matrix(phi, theta, omega), expected)

    def test_matrix_matches_scipy_expm(self):
        phi, theta, omega = 0.1, 0.2, 0.3
        expected = (
            _expm(PAULI["Z"], omega)
            @ _expm(PAULI["Y"], theta)
            @ _expm(PAULI["Z"], phi)
        )
        assert np.allclose(Rot.compute_matrix(phi, theta, omega), expected)

    def test_matrix_unitary_and_determinant(self):
        mat = Rot.compute_matrix(0.1, 0.2, 0.3)
        _assert_unitary(mat)
        assert np.isclose(np.linalg.det(mat), 1.0 + 0j, atol=1e-10)

    def test_matrix_batched(self):
        phi = np.array([0.1, 0.2])
        theta = np.array([0.3, 0.4])
        omega = np.array([0.5, 0.6])
        mat = Rot.compute_matrix(phi, theta, omega)
        assert mat.shape == (2, 2, 2)
        for i in range(2):
            assert np.allclose(mat[i], Rot.compute_matrix(phi[i], theta[i], omega[i]))

    def test_compute_decomposition(self):
        decomp = Rot.compute_decomposition(0.1, 0.2, 0.3, wires=0)
        assert [type(op) for op in decomp] == [RZ, RY, RZ]
        assert [op.name for op in Rot(0.1, 0.2, 0.3, wires=0).decomposition()] == [
            "RZ",
            "RY",
            "RZ",
        ]

    def test_adjoint_reverses_and_negates(self):
        adj = Rot(0.1, 0.2, 0.3, wires=0).adjoint()
        assert isinstance(adj, Rot)
        assert np.allclose([d for d in adj.data], [-0.3, -0.2, -0.1])

    def test_pow_not_overridden_uses_default(self):
        # Rot keeps the inherited pow behaviour: an integer power expands to that
        # many repeated Rot factors rather than a single angle-scaled rotation.
        op = Rot(0.1, 0.2, 0.3, wires=0)
        powered = op.pow(2)
        assert isinstance(powered, list)
        assert len(powered) == 2
        assert all(isinstance(p, Rot) for p in powered)
        total = np.eye(2, dtype=complex)
        for p in reversed(powered):
            total = qp.matrix(p) @ total
        assert np.allclose(total, op.matrix() @ op.matrix(), atol=1e-10)
        assert len(op.pow(3)) == 3

    def test_controlled(self):
        ctrled = Rot(0.1, 0.2, 0.3, wires=1)._controlled([0])
        assert ctrled.wires == qp.wires.Wires([0, 1])

    def test_single_qubit_rot_angles_identity(self):
        op = Rot(0.1, 0.2, 0.3, wires=0)
        assert np.allclose(op.single_qubit_rot_angles(), [0.1, 0.2, 0.3])

    @pytest.mark.parametrize(
        "args, expected",
        [
            ((0.0, 0.0, 0.0), qp.Identity),
            ((np.pi / 2, 0.3, 7 * np.pi / 2), RX),
            ((0.0, 0.3, 0.0), RY),
            ((0.3, 0.0, 0.4), RZ),
            ((np.pi, np.pi / 2, 0.0), qp.Hadamard),
        ],
    )
    def test_simplify_branches(self, args, expected):
        out = Rot(*args, wires=0).simplify()
        assert isinstance(out, expected)

    def test_simplify_rz_combines_phases(self):
        out = Rot(0.3, 0.0, 0.4, wires=0).simplify()
        assert isinstance(out, RZ)
        assert qp.math.allclose(out.data[0], (0.3 + 0.4) % (4 * np.pi))

    def test_simplify_else_returns_rot(self):
        out = Rot(0.1, 0.2, 0.3, wires=0).simplify()
        assert isinstance(out, Rot)


# ---------------------------------------------------------------------------
# U1 / U2 / U3
# ---------------------------------------------------------------------------
class TestU1:
    def test_matrix_matches_phaseshift(self):
        phi = 0.37
        assert np.allclose(U1.compute_matrix(phi), PhaseShift.compute_matrix(phi))
        assert np.allclose(
            U1.compute_matrix(phi), np.diag([1.0, np.exp(1j * phi)])
        )

    def test_matrix_unitary(self):
        _assert_unitary(U1.compute_matrix(0.37))

    def test_matrix_batched(self):
        assert U1.compute_matrix(np.array([0.1, 0.2])).shape == (2, 2, 2)

    def test_generator_is_projector(self):
        assert isinstance(U1(0.3, wires=0).generator(), qp.Projector)

    def test_compute_decomposition(self):
        decomp = U1.compute_decomposition(0.5, wires=0)
        assert len(decomp) == 1
        assert isinstance(decomp[0], PhaseShift)
        assert [op.name for op in U1(0.5, wires=0).decomposition()] == ["PhaseShift"]

    def test_adjoint_and_pow(self):
        assert qp.math.allclose(U1(0.5, wires=0).adjoint().data[0], -0.5)
        assert qp.math.allclose(U1(0.5, wires=0).pow(3)[0].data[0], 1.5)

    def test_simplify(self):
        assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
        assert isinstance(U1(2 * np.pi, wires=0).simplify(), qp.Identity)
        assert isinstance(U1(0.5, wires=0).simplify(), U1)


class TestU2:
    def test_matrix_formula(self):
        phi, delta = 0.1, 0.2
        mat = U2.compute_matrix(phi, delta)
        expected = np.array(
            [
                [1.0, -np.exp(1j * delta)],
                [np.exp(1j * phi), np.exp(1j * (phi + delta))],
            ]
        ) / np.sqrt(2)
        assert np.allclose(mat, expected)

    def test_matrix_unitary(self):
        _assert_unitary(U2.compute_matrix(0.1, 0.2))

    def test_matrix_determinant(self):
        phi, delta = 0.1, 0.2
        assert np.isclose(np.linalg.det(U2.compute_matrix(phi, delta)), np.exp(1j * (phi + delta)))

    def test_relation_to_rot_phaseshift(self):
        phi, delta = 0.1, 0.2
        expected = PhaseShift.compute_matrix(phi + delta) @ Rot.compute_matrix(
            delta, np.pi / 2, -delta
        )
        assert np.allclose(U2.compute_matrix(phi, delta), expected)

    def test_equivalent_to_u3_at_half_pi(self):
        assert np.allclose(
            U2.compute_matrix(0.1, 0.2), U3.compute_matrix(np.pi / 2, 0.1, 0.2)
        )

    def test_matrix_batched(self):
        assert U2.compute_matrix(np.array([0.1, 0.2]), np.array([0.3, 0.4])).shape == (2, 2, 2)

    def test_compute_decomposition(self):
        decomp = U2.compute_decomposition(0.1, 0.2, wires=0)
        assert isinstance(decomp[0], Rot)
        assert isinstance(decomp[1], PhaseShift)
        assert isinstance(decomp[2], PhaseShift)
        assert [op.name for op in U2(0.1, 0.2, wires=0).decomposition()] == [
            "Rot",
            "PhaseShift",
            "PhaseShift",
        ]

    def test_decomposition_reproduces_matrix(self):
        phi, delta = 0.1, 0.2
        decomp = U2.compute_decomposition(phi, delta, wires=0)
        # circuit order: first op applied first -> matrix product reversed
        mat = decomp[2].matrix() @ decomp[1].matrix() @ decomp[0].matrix()
        assert np.allclose(mat, U2.compute_matrix(phi, delta))

    def test_adjoint(self):
        adj = U2(0.1, 0.2, wires=0).adjoint()
        assert isinstance(adj, U2)
        # adjoint is unitary inverse
        assert np.allclose(adj.matrix(), U2.compute_matrix(0.1, 0.2).conj().T)

    @pytest.mark.parametrize(
        "phi, delta, expected",
        [
            (0.0, 0.0, RY),
            (3 * np.pi / 2, np.pi / 2, RX),
            (np.pi / 2, 3 * np.pi / 2, RX),
        ],
    )
    def test_simplify_branches(self, phi, delta, expected):
        assert isinstance(U2(phi, delta, wires=0).simplify(), expected)

    def test_simplify_else(self):
        assert isinstance(U2(0.3, 0.4, wires=0).simplify(), U2)

    def test_no_single_qubit_rot_angles_impl(self):
        # U2 inherits the base stub, which raises rather than returning angles.
        with pytest.raises(NotImplementedError):
            U2(0.1, 0.2, wires=0).single_qubit_rot_angles()


class TestU3:
    def test_matrix_formula(self):
        theta, phi, delta = 0.1, 0.2, 0.3
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array(
            [
                [c, -np.exp(1j * delta) * s],
                [np.exp(1j * phi) * s, np.exp(1j * (phi + delta)) * c],
            ]
        )
        assert np.allclose(U3.compute_matrix(theta, phi, delta), expected)

    def test_matrix_unitary(self):
        _assert_unitary(U3.compute_matrix(0.1, 0.2, 0.3))

    def test_matrix_determinant(self):
        theta, phi, delta = 0.1, 0.2, 0.3
        assert np.isclose(
            np.linalg.det(U3.compute_matrix(theta, phi, delta)), np.exp(1j * (phi + delta))
        )

    def test_relation_to_rot_phaseshift(self):
        theta, phi, delta = 0.1, 0.2, 0.3
        expected = PhaseShift.compute_matrix(phi + delta) @ Rot.compute_matrix(
            delta, theta, -delta
        )
        assert np.allclose(U3.compute_matrix(theta, phi, delta), expected)

    def test_matches_rot_plus_phaseshift_decomposition(self):
        theta, phi, delta = 0.1, 0.2, 0.3
        decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
        mat = decomp[2].matrix() @ decomp[1].matrix() @ decomp[0].matrix()
        assert np.allclose(mat, U3.compute_matrix(theta, phi, delta))

    def test_matrix_batched(self):
        mat = U3.compute_matrix(
            np.array([0.1, 0.2]), np.array([0.3, 0.4]), np.array([0.5, 0.6])
        )
        assert mat.shape == (2, 2, 2)

    def test_compute_decomposition(self):
        decomp = U3.compute_decomposition(0.1, 0.2, 0.3, wires=0)
        assert isinstance(decomp[0], Rot)
        assert isinstance(decomp[1], PhaseShift)
        assert isinstance(decomp[2], PhaseShift)
        assert [op.name for op in U3(0.1, 0.2, 0.3, wires=0).decomposition()] == [
            "Rot",
            "PhaseShift",
            "PhaseShift",
        ]

    def test_adjoint(self):
        adj = U3(0.1, 0.2, 0.3, wires=0).adjoint()
        assert isinstance(adj, U3)
        assert np.allclose(adj.matrix(), U3.compute_matrix(0.1, 0.2, 0.3).conj().T)

    @pytest.mark.parametrize(
        "theta, phi, delta, expected",
        [
            (0.0, 0.0, 0.0, qp.Identity),
            (0.1, 0.0, 0.0, RY),
            (0.0, 0.5, 0.0, PhaseShift),
            (0.3, 3 * np.pi / 2, np.pi / 2, RX),
        ],
    )
    def test_simplify_branches(self, theta, phi, delta, expected):
        assert isinstance(U3(theta, phi, delta, wires=0).simplify(), expected)

    def test_simplify_else(self):
        assert isinstance(U3(0.1, 0.2, 0.3, wires=0).simplify(), U3)


# ---------------------------------------------------------------------------
# decomposition helper resource functions
# ---------------------------------------------------------------------------
class TestResourceFunctions:
    def test_rot_resources(self):
        assert mod._rx_to_rot_resources() == {qp.Rot: 1}
        assert mod._ry_to_rot_resources() == {qp.Rot: 1}
        assert mod._rz_to_rot_resources() == {qp.Rot: 1}

    def test_two_op_rotation_resources(self):
        assert mod._rx_to_rz_ry_resources() == {qp.RZ: 2, qp.RY: 1}
        assert mod._ry_to_rz_rx_resources() == {qp.RZ: 2, qp.RX: 1}
        assert mod._rz_to_ry_rx_resources() == {qp.RY: 2, qp.RX: 1}

    def test_zasource_resources(self):
        assert mod._rz_to_ps_resources() == {qp.PhaseShift: 1, qp.GlobalPhase: 1}
        assert mod._phaseshift_to_rz_gp_resources() == {qp.RZ: 1, qp.GlobalPhase: 1}

    def test_u_resources(self):
        assert mod._u1_phaseshift_resources() == {PhaseShift: 1}
        assert mod._u2_phaseshift_rot_resources() == {PhaseShift: 2, Rot: 1}
        assert mod._u3_phaseshift_rot_resources() == {PhaseShift: 2, Rot: 1}

    def test_ppr_resources(self):
        assert sum(mod._rx_to_ppr_resources().values()) == 1
        assert sum(mod._ry_to_ppr_resources().values()) == 1
        assert sum(mod._rz_to_ppr_resources().values()) == 1

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_cphase_to_ppr_counts(self, n):
        res = mod._cphase_to_ppr_resource(n)
        # GlobalPhase once
        assert res[qp.decomposition.resource_rep(qp.GlobalPhase)] == 1
        total_ppr = sum(
            v
            for k, v in res.items()
            if getattr(k, "op", None) is qp.PauliRot or "PauliRot" in repr(k)
        )
        expected = sum(math.comb(n + 1, i) for i in range(1, n + 2))
        assert total_ppr == expected

    def test_controlled_rotation_resource_single_control(self):
        res = mod._controlled_rx_resource(
            None, num_control_wires=1, num_work_wires=0, work_wire_type="borrowed"
        )
        assert res == {qp.CRX: 1}
        res = mod._controlled_ry_resource(
            None, num_control_wires=1, num_work_wires=0, work_wire_type="borrowed"
        )
        assert res == {qp.CRY: 1}
        res = mod._controlled_rz_resource(
            None, num_control_wires=1, num_work_wires=0, work_wire_type="borrowed"
        )
        assert res == {qp.CRZ: 1}
        res = mod._controlled_rot_resource(
            None, num_control_wires=1, num_work_wires=0, work_wire_type="borrowed"
        )
        assert res == {qp.CRot: 1}

    def test_controlled_rotation_resource_multi_control(self):
        res = mod._controlled_rx_resource(
            None, num_control_wires=2, num_work_wires=1, work_wire_type="borrowed"
        )
        assert res[qp.Hadamard] == 2
        assert res[qp.RZ] == 2
        assert sum(v for k, v in res.items() if k not in (qp.Hadamard, qp.RZ)) == 2

        res = mod._controlled_ry_resource(
            None, num_control_wires=2, num_work_wires=1, work_wire_type="borrowed"
        )
        assert res[qp.RY] == 2

        res = mod._controlled_rz_resource(
            None, num_control_wires=2, num_work_wires=1, work_wire_type="borrowed"
        )
        assert res[qp.RZ] == 2

    def test_controlled_rot_resource_multi_control(self):
        res = mod._controlled_rot_resource(
            None, num_control_wires=2, num_work_wires=1, work_wire_type="borrowed"
        )
        assert res[qp.RZ] == 3
        assert res[qp.RY] == 2


# ---------------------------------------------------------------------------
# end-to-end composition / execution consistency
# ---------------------------------------------------------------------------
class TestEndToEnd:
    @pytest.mark.parametrize("cls", [RX, RY, RZ, PhaseShift, U1])
    def test_single_param_gate_state(self, cls):
        theta = 0.63
        dev = qp.device("default.qubit", wires=1)

        @qp.qnode(dev)
        def circ():
            cls(theta, wires=0)
            return qp.state()

        expected = cls.compute_matrix(theta) @ np.array([1.0, 0.0])
        assert np.allclose(circ(), expected, atol=1e-8)

    def test_u2_state(self):
        phi, delta = 0.1, 0.2
        dev = qp.device("default.qubit", wires=1)

        @qp.qnode(dev)
        def circ():
            U2(phi, delta, wires=0)
            return qp.state()

        expected = U2.compute_matrix(phi, delta) @ np.array([1.0, 0.0])
        assert np.allclose(circ(), expected, atol=1e-8)

    def test_u3_state(self):
        theta, phi, delta = 0.1, 0.2, 0.3
        dev = qp.device("default.qubit", wires=1)

        @qp.qnode(dev)
        def circ():
            U3(theta, phi, delta, wires=0)
            return qp.state()

        expected = U3.compute_matrix(theta, phi, delta) @ np.array([1.0, 0.0])
        assert np.allclose(circ(), expected, atol=1e-8)

    def test_rot_state(self):
        phi, theta, omega = 0.1, 0.2, 0.3
        dev = qp.device("default.qubit", wires=1)

        @qp.qnode(dev)
        def circ():
            Rot(phi, theta, omega, wires=0)
            return qp.state()

        expected = Rot.compute_matrix(phi, theta, omega) @ np.array([1.0, 0.0])
        assert np.allclose(circ(), expected, atol=1e-8)

    @pytest.mark.parametrize("cls", [RX, RY, RZ])
    def test_controlled_decomposition_matches_controlled_matrix(self, cls):
        op = cls(0.53, wires=1)
        ctrled = qp.ctrl(op, control=0)
        decomp = ctrled.decomposition()
        assert decomp, "controlled rotation should expose a decomposition"
        # Apply the decomposition in wire order [control=0, target=1] and compare
        # against the operator's own matrix in that same ordering.
        mat = np.eye(4, dtype=complex)
        for sub in decomp:
            mat = qp.matrix(sub, wire_order=[0, 1]) @ mat
        expected = np.eye(4, dtype=complex)
        expected[2:, 2:] = op.matrix()
        assert np.allclose(mat, expected, atol=1e-10)
        assert np.allclose(mat, qp.matrix(ctrled, wire_order=[0, 1]), atol=1e-10)

    def test_rot_identity_matches_matrix_for_random_params(self):
        # deterministic sweep of parameters
        for phi in (0.0, 0.3, 1.1):
            for theta in (0.0, 0.7):
                for omega in (0.0, 0.4):
                    m = Rot.compute_matrix(phi, theta, omega)
                    r = (
                        _expm(PAULI["Z"], omega)
                        @ _expm(PAULI["Y"], theta)
                        @ _expm(PAULI["Z"], phi)
                    )
                    assert np.allclose(m, r)

    def test_u2_simplify_matrix_equivalence(self):
        # simplify branch (0,0)->RY(pi/2) must match the original up to global phase
        original = U2(0.0, 0.0, wires=0).matrix()
        simplified = U2(0.0, 0.0, wires=0).simplify().matrix()
        ratio = original @ simplified.conj().T
        assert np.allclose(
            ratio, np.exp(1j * np.angle(ratio[0, 0])) * np.eye(2), atol=1e-8
        )
