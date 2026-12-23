# === Segment 0 ===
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
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace, stack_last
import pennylane.ops.qubit.parametric_ops_single_qubit as mod
from pennylane.exceptions import DecompositionUndefinedError
PAULI = {'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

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

    @pytest.mark.parametrize('cls', ALL_GATES)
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
            assert cls.grad_method == 'A'
        assert RX.parameter_frequencies == [(1,)]
        assert U2.parameter_frequencies == [(1,), (1,)]
        assert U3.parameter_frequencies == [(1,), (1,), (1,)]
        assert Rot.parameter_frequencies == [(1,), (1,), (1,)]

    def test_basis_attributes(self):
        assert RX.basis == 'X'
        assert RY.basis == 'Y'
        assert RZ.basis == 'Z'
        assert PhaseShift.basis == 'Z'
        assert U1(0.3, wires=0).basis is None
        assert U2(0.1, 0.2, wires=0).basis is None
        assert U3(0.1, 0.2, 0.3, wires=0).basis is None
        assert Rot(0.1, 0.2, 0.3, wires=0).basis is None

    def test_resource_keys_and_params_empty(self):
        for cls in ALL_GATES:
            assert cls.resource_keys == set()
            op = cls(*[0.1] * cls.num_params, wires=0)
            assert op.resource_params == {}

    def test_has_decomposition_flags(self):
        assert RX.has_decomposition is False
        assert RY.has_decomposition is False
        assert RZ.has_decomposition is False
        assert PhaseShift.has_decomposition is True
        assert Rot.has_decomposition is True
        assert U1.has_decomposition is True
        assert U2.has_decomposition is True
        assert U3.has_decomposition is True

    @pytest.mark.parametrize('cls', ALL_GATES)
    def test_two_wires_rejected(self, cls):
        with pytest.raises(ValueError):
            cls(*[0.1] * cls.num_params, wires=[0, 1])

    @pytest.mark.parametrize('cls,args', [(U1, (0.3,)), (U2, (0.1, 0.2)), (U3, (0.1, 0.2, 0.3))])
    def test_legacy_gates_lack_rot_angles(self, cls, args):
        with pytest.raises(NotImplementedError):
            cls(*args, wires=0).single_qubit_rot_angles()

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
        assert _can_replace(0.0, 1e-09) is True
        assert _can_replace(np.pi, np.pi + 1e-12) is True
        assert _can_replace(0.0, 1e-06) is False
        assert _can_replace(2 * np.pi, 0.0) is False

    def test_requires_grad_is_not_replaceable(self):
        import pennylane.numpy as pnp
        x = pnp.array(0.0, requires_grad=True)
        assert _can_replace(x, 0.0) is False

def test_stack_last_stacks_along_last_axis_s0_1():
    a = np.array([1, 2])
    b = np.array([3, 4])
    out = stack_last([a, b])
    assert out.shape == (2, 2)
    assert np.array_equal(out, np.array([[1, 3], [2, 4]]))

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
        assert self.cls.compute_sparse_matrix(0.3, format='csc').format == 'csc'
        assert self.cls.compute_sparse_matrix(0.3, format='coo').format == 'coo'

    def test_generator_is_hamiltonian(self):
        op = self.op(0.3)
        gen = op.generator()
        assert isinstance(gen, qp.Hamiltonian)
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
        expected = np.block([[np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), op.matrix()]])
        assert np.allclose(ctrled.matrix(), expected)

    def test_simplify_zero_gives_identity(self):
        assert isinstance(self.op(0.0).simplify(), qp.Identity)

    def test_simplify_keeps_nonzero(self):
        out = self.op(0.5).simplify()
        assert isinstance(out, self.cls)
        assert qp.math.allclose(out.data[0], 0.5)

    def test_simplify_periodicity(self):
        assert isinstance(self.op(4 * np.pi).simplify(), qp.Identity)

    def test_single_qubit_rot_angles_roundtrip(self):
        op = self.op(0.5)
        angles = op.single_qubit_rot_angles()
        assert len(angles) == 3
        p, t, o = angles
        recon = RZ.compute_matrix(o) @ RY.compute_matrix(t) @ RZ.compute_matrix(p)
        ratio = recon @ op.matrix().conj().T
        assert np.allclose(ratio, np.exp(1j * np.angle(ratio[0, 0])) * np.eye(2))

class TestRX(_GateCase):
    cls = RX
    pauli = 'X'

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
    pauli = 'Y'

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
    pauli = 'Z'

    def test_matrix_is_diagonal_phase(self):
        theta = 0.77
        mat = RZ.compute_matrix(theta)
        assert np.allclose(mat, np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)]))

    def test_compute_decomposition_undefined(self):
        with pytest.raises(DecompositionUndefinedError):
            RZ.compute_decomposition(0.5, wires=0)

    def test_compute_eigvals_scalar(self):
        theta = 0.5
        assert np.allclose(RZ.compute_eigvals(theta), [np.exp(-0.5j * theta), np.exp(0.5j * theta)])

    def test_compute_eigvals_match_matrix_diagonal(self):
        for theta in (0.0, 0.3, -1.7, np.pi, 2 * np.pi):
            ev = RZ.compute_eigvals(theta)
            diag = np.diag(RZ.compute_matrix(theta))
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
        out = RZ(2 * np.pi, wires=0).simplify()
        assert isinstance(out, RZ)

class TestPhaseShift:

    def test_label_default(self):
        assert PhaseShift(0.5, wires=0).label() == 'Rϕ'

    def test_label_explicit(self):
        assert PhaseShift(0.5, wires=0).label(base_label='X') == 'X'

    def test_matrix_is_diagonal(self):
        phi = 0.83
        assert np.allclose(PhaseShift.compute_matrix(phi), np.diag([1.0, np.exp(1j * phi)]))

    def test_matrix_unitary_and_determinant(self):
        phi = 0.37
        mat = PhaseShift.compute_matrix(phi)
        _assert_unitary(mat)
        assert np.isclose(np.linalg.det(mat), np.exp(1j * phi))

    def test_matrix_equals_global_phase_times_rz(self):
        phi = 0.37
        assert np.allclose(PhaseShift.compute_matrix(phi), np.exp(1j * phi / 2) * RZ.compute_matrix(phi))

    def test_matrix_batched(self):
        phi = np.array([0.1, 0.2, 0.3])
        mat = PhaseShift.compute_matrix(phi)
        assert mat.shape == (3, 2, 2)

    def test_compute_eigvals(self):
        phi = 0.37
        assert np.allclose(PhaseShift.compute_eigvals(phi), [1.0, np.exp(1j * phi)])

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
        assert names == ['RZ', 'GlobalPhase']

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

class TestRot:

    def test_matrix_matches_zxz(self):
        phi, theta, omega = (0.1, 0.2, 0.3)
        expected = RZ.compute_matrix(omega) @ RY.compute_matrix(theta) @ RZ.compute_matrix(phi)
        assert np.allclose(Rot.compute_matrix(phi, theta, omega), expected)

    def test_matrix_matches_scipy_expm(self):
        phi, theta, omega = (0.1, 0.2, 0.3)
        expected = _expm(PAULI['Z'], omega) @ _expm(PAULI['Y'], theta) @ _expm(PAULI['Z'], phi)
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
        assert [op.name for op in Rot(0.1, 0.2, 0.3, wires=0).decomposition()] == ['RZ', 'RY', 'RZ']

    def test_adjoint_reverses_and_negates(self):
        adj = Rot(0.1, 0.2, 0.3, wires=0).adjoint()
        assert isinstance(adj, Rot)
        assert np.allclose([d for d in adj.data], [-0.3, -0.2, -0.1])

    def test_pow_not_overridden_uses_default(self):
        op = Rot(0.1, 0.2, 0.3, wires=0)
        powered = op.pow(2)
        assert isinstance(powered, list)
        assert len(powered) == 2
        assert all((isinstance(p, Rot) for p in powered))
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

    @pytest.mark.parametrize('args, expected', [((0.0, 0.0, 0.0), qp.Identity), ((np.pi / 2, 0.3, 7 * np.pi / 2), RX), ((0.0, 0.3, 0.0), RY), ((0.3, 0.0, 0.4), RZ), ((np.pi, np.pi / 2, 0.0), qp.Hadamard)])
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

class TestU1:

    def test_matrix_matches_phaseshift(self):
        phi = 0.37
        assert np.allclose(U1.compute_matrix(phi), PhaseShift.compute_matrix(phi))
        assert np.allclose(U1.compute_matrix(phi), np.diag([1.0, np.exp(1j * phi)]))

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
        assert [op.name for op in U1(0.5, wires=0).decomposition()] == ['PhaseShift']

    def test_adjoint_and_pow(self):
        assert qp.math.allclose(U1(0.5, wires=0).adjoint().data[0], -0.5)
        assert qp.math.allclose(U1(0.5, wires=0).pow(3)[0].data[0], 1.5)

    def test_simplify(self):
        assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
        assert isinstance(U1(2 * np.pi, wires=0).simplify(), qp.Identity)
        assert isinstance(U1(0.5, wires=0).simplify(), U1)

class TestU2:

    def test_matrix_formula(self):
        phi, delta = (0.1, 0.2)
        mat = U2.compute_matrix(phi, delta)
        expected = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
        assert np.allclose(mat, expected)

    def test_matrix_unitary(self):
        _assert_unitary(U2.compute_matrix(0.1, 0.2))

    def test_matrix_determinant(self):
        phi, delta = (0.1, 0.2)
        assert np.isclose(np.linalg.det(U2.compute_matrix(phi, delta)), np.exp(1j * (phi + delta)))

    def test_relation_to_rot_phaseshift(self):
        phi, delta = (0.1, 0.2)
        expected = PhaseShift.compute_matrix(phi + delta) @ Rot.compute_matrix(delta, np.pi / 2, -delta)
        assert np.allclose(U2.compute_matrix(phi, delta), expected)

    def test_equivalent_to_u3_at_half_pi(self):
        assert np.allclose(U2.compute_matrix(0.1, 0.2), U3.compute_matrix(np.pi / 2, 0.1, 0.2))

    def test_matrix_batched(self):
        assert U2.compute_matrix(np.array([0.1, 0.2]), np.array([0.3, 0.4])).shape == (2, 2, 2)

    def test_compute_decomposition(self):
        decomp = U2.compute_decomposition(0.1, 0.2, wires=0)
        assert isinstance(decomp[0], Rot)
        assert isinstance(decomp[1], PhaseShift)
        assert isinstance(decomp[2], PhaseShift)
        assert [op.name for op in U2(0.1, 0.2, wires=0).decomposition()] == ['Rot', 'PhaseShift', 'PhaseShift']

    def test_decomposition_reproduces_matrix(self):
        phi, delta = (0.1, 0.2)
        decomp = U2.compute_decomposition(phi, delta, wires=0)
        mat = decomp[2].matrix() @ decomp[1].matrix() @ decomp[0].matrix()
        assert np.allclose(mat, U2.compute_matrix(phi, delta))

    def test_adjoint(self):
        adj = U2(0.1, 0.2, wires=0).adjoint()
        assert isinstance(adj, U2)
        assert np.allclose(adj.matrix(), U2.compute_matrix(0.1, 0.2).conj().T)

    @pytest.mark.parametrize('phi, delta, expected', [(0.0, 0.0, RY), (3 * np.pi / 2, np.pi / 2, RX), (np.pi / 2, 3 * np.pi / 2, RX)])
    def test_simplify_branches(self, phi, delta, expected):
        assert isinstance(U2(phi, delta, wires=0).simplify(), expected)

    def test_simplify_else(self):
        assert isinstance(U2(0.3, 0.4, wires=0).simplify(), U2)

    def test_no_single_qubit_rot_angles_impl(self):
        with pytest.raises(NotImplementedError):
            U2(0.1, 0.2, wires=0).single_qubit_rot_angles()

class TestU3:

    def test_matrix_formula(self):
        theta, phi, delta = (0.1, 0.2, 0.3)
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array([[c, -np.exp(1j * delta) * s], [np.exp(1j * phi) * s, np.exp(1j * (phi + delta)) * c]])
        assert np.allclose(U3.compute_matrix(theta, phi, delta), expected)

    def test_matrix_unitary(self):
        _assert_unitary(U3.compute_matrix(0.1, 0.2, 0.3))

    def test_matrix_determinant(self):
        theta, phi, delta = (0.1, 0.2, 0.3)
        assert np.isclose(np.linalg.det(U3.compute_matrix(theta, phi, delta)), np.exp(1j * (phi + delta)))

    def test_relation_to_rot_phaseshift(self):
        theta, phi, delta = (0.1, 0.2, 0.3)
        expected = PhaseShift.compute_matrix(phi + delta) @ Rot.compute_matrix(delta, theta, -delta)
        assert np.allclose(U3.compute_matrix(theta, phi, delta), expected)

    def test_matches_rot_plus_phaseshift_decomposition(self):
        theta, phi, delta = (0.1, 0.2, 0.3)
        decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
        mat = decomp[2].matrix() @ decomp[1].matrix() @ decomp[0].matrix()
        assert np.allclose(mat, U3.compute_matrix(theta, phi, delta))

    def test_matrix_batched(self):
        mat = U3.compute_matrix(np.array([0.1, 0.2]), np.array([0.3, 0.4]), np.array([0.5, 0.6]))
        assert mat.shape == (2, 2, 2)

    def test_compute_decomposition(self):
        decomp = U3.compute_decomposition(0.1, 0.2, 0.3, wires=0)
        assert isinstance(decomp[0], Rot)
        assert isinstance(decomp[1], PhaseShift)
        assert isinstance(decomp[2], PhaseShift)
        assert [op.name for op in U3(0.1, 0.2, 0.3, wires=0).decomposition()] == ['Rot', 'PhaseShift', 'PhaseShift']

    def test_adjoint(self):
        adj = U3(0.1, 0.2, 0.3, wires=0).adjoint()
        assert isinstance(adj, U3)
        assert np.allclose(adj.matrix(), U3.compute_matrix(0.1, 0.2, 0.3).conj().T)

    @pytest.mark.parametrize('theta, phi, delta, expected', [(0.0, 0.0, 0.0, qp.Identity), (0.1, 0.0, 0.0, RY), (0.0, 0.5, 0.0, PhaseShift), (0.3, 3 * np.pi / 2, np.pi / 2, RX)])
    def test_simplify_branches(self, theta, phi, delta, expected):
        assert isinstance(U3(theta, phi, delta, wires=0).simplify(), expected)

    def test_simplify_else(self):
        assert isinstance(U3(0.1, 0.2, 0.3, wires=0).simplify(), U3)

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

    @pytest.mark.parametrize('n', [1, 2, 3])
    def test_cphase_to_ppr_counts(self, n):
        res = mod._cphase_to_ppr_resource(n)
        assert res[qp.decomposition.resource_rep(qp.GlobalPhase)] == 1
        total_ppr = sum((v for k, v in res.items() if getattr(k, 'op', None) is qp.PauliRot or 'PauliRot' in repr(k)))
        expected = sum((math.comb(n + 1, i) for i in range(1, n + 2)))
        assert total_ppr == expected

    def test_controlled_rotation_resource_single_control(self):
        res = mod._controlled_rx_resource(None, num_control_wires=1, num_work_wires=0, work_wire_type='borrowed')
        assert res == {qp.CRX: 1}
        res = mod._controlled_ry_resource(None, num_control_wires=1, num_work_wires=0, work_wire_type='borrowed')
        assert res == {qp.CRY: 1}
        res = mod._controlled_rz_resource(None, num_control_wires=1, num_work_wires=0, work_wire_type='borrowed')
        assert res == {qp.CRZ: 1}
        res = mod._controlled_rot_resource(None, num_control_wires=1, num_work_wires=0, work_wire_type='borrowed')
        assert res == {qp.CRot: 1}

    def test_controlled_rotation_resource_multi_control(self):
        res = mod._controlled_rx_resource(None, num_control_wires=2, num_work_wires=1, work_wire_type='borrowed')
        assert res[qp.Hadamard] == 2
        assert res[qp.RZ] == 2
        assert sum((v for k, v in res.items() if k not in (qp.Hadamard, qp.RZ))) == 2
        res = mod._controlled_ry_resource(None, num_control_wires=2, num_work_wires=1, work_wire_type='borrowed')
        assert res[qp.RY] == 2
        res = mod._controlled_rz_resource(None, num_control_wires=2, num_work_wires=1, work_wire_type='borrowed')
        assert res[qp.RZ] == 2

    def test_controlled_rot_resource_multi_control(self):
        res = mod._controlled_rot_resource(None, num_control_wires=2, num_work_wires=1, work_wire_type='borrowed')
        assert res[qp.RZ] == 3
        assert res[qp.RY] == 2

class TestEndToEnd:

    @pytest.mark.parametrize('cls', [RX, RY, RZ, PhaseShift, U1])
    def test_single_param_gate_state(self, cls):
        theta = 0.63
        dev = qp.device('default.qubit', wires=1)

        @qp.qnode(dev)
        def circ():
            cls(theta, wires=0)
            return qp.state()
        expected = cls.compute_matrix(theta) @ np.array([1.0, 0.0])
        assert np.allclose(circ(), expected, atol=1e-08)

    def test_u2_state(self):
        phi, delta = (0.1, 0.2)
        dev = qp.device('default.qubit', wires=1)

        @qp.qnode(dev)
        def circ():
            U2(phi, delta, wires=0)
            return qp.state()
        expected = U2.compute_matrix(phi, delta) @ np.array([1.0, 0.0])
        assert np.allclose(circ(), expected, atol=1e-08)

    def test_u3_state(self):
        theta, phi, delta = (0.1, 0.2, 0.3)
        dev = qp.device('default.qubit', wires=1)

        @qp.qnode(dev)
        def circ():
            U3(theta, phi, delta, wires=0)
            return qp.state()
        expected = U3.compute_matrix(theta, phi, delta) @ np.array([1.0, 0.0])
        assert np.allclose(circ(), expected, atol=1e-08)

    def test_rot_state(self):
        phi, theta, omega = (0.1, 0.2, 0.3)
        dev = qp.device('default.qubit', wires=1)

        @qp.qnode(dev)
        def circ():
            Rot(phi, theta, omega, wires=0)
            return qp.state()
        expected = Rot.compute_matrix(phi, theta, omega) @ np.array([1.0, 0.0])
        assert np.allclose(circ(), expected, atol=1e-08)

    @pytest.mark.parametrize('cls', [RX, RY, RZ])
    def test_controlled_decomposition_matches_controlled_matrix(self, cls):
        op = cls(0.53, wires=1)
        ctrled = qp.ctrl(op, control=0)
        decomp = ctrled.decomposition()
        assert decomp, 'controlled rotation should expose a decomposition'
        mat = np.eye(4, dtype=complex)
        for sub in decomp:
            mat = qp.matrix(sub, wire_order=[0, 1]) @ mat
        expected = np.eye(4, dtype=complex)
        expected[2:, 2:] = op.matrix()
        assert np.allclose(mat, expected, atol=1e-10)
        assert np.allclose(mat, qp.matrix(ctrled, wire_order=[0, 1]), atol=1e-10)

    def test_rot_identity_matches_matrix_for_random_params(self):
        for phi in (0.0, 0.3, 1.1):
            for theta in (0.0, 0.7):
                for omega in (0.0, 0.4):
                    m = Rot.compute_matrix(phi, theta, omega)
                    r = _expm(PAULI['Z'], omega) @ _expm(PAULI['Y'], theta) @ _expm(PAULI['Z'], phi)
                    assert np.allclose(m, r)

    def test_u2_simplify_matrix_equivalence(self):
        original = U2(0.0, 0.0, wires=0).matrix()
        simplified = U2(0.0, 0.0, wires=0).simplify().matrix()
        ratio = original @ simplified.conj().T
        assert np.allclose(ratio, np.exp(1j * np.angle(ratio[0, 0])) * np.eye(2), atol=1e-08)

# === Segment 1 ===
import math
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace, stack_last
import pennylane.ops.qubit.parametric_ops_single_qubit as mod
from pennylane.exceptions import DecompositionUndefinedError

def _rx_ref(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

def _ry_ref(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s], [s, c]], dtype=complex)

def _rz_ref(theta):
    return np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=complex)

def _ps_ref(phi):
    return np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)

def _rot_ref(phi, theta, omega):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _u1_ref(phi):
    return np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)

def _u2_ref(phi, delta):
    return np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def _u3_ref(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def _complex_state():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    return psi / np.linalg.norm(psi)

def _complex_rho(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _complex_unitary(seed=7, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r1_rx_matrix_complex_phase_s1_1():
    theta = 0.37
    op = RX(theta, wires=0)
    M = qp.matrix(op)
    np.testing.assert_allclose(M, _rx_ref(theta), rtol=1e-06, atol=1e-07)
    assert abs(M[0, 1].imag) > 0.001
    assert abs(M[0, 1].real) < 1e-12

def test_qsc_noobs_r1_rx_sparse_matches_dense_s1_2():
    theta = 0.73
    dense = RX.compute_matrix(theta)
    sparse = RX.compute_sparse_matrix(theta, format='csr')
    assert sps.issparse(sparse)
    np.testing.assert_allclose(sparse.toarray(), dense, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rx_adjoint_pow_and_action_s1_3():
    theta = 0.37
    op = RX(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
    p = op.pow(2.5)
    assert len(p) == 1 and isinstance(p[0], RX)
    np.testing.assert_allclose(p[0].data[0], theta * 2.5, rtol=1e-06, atol=1e-07)
    psi = _complex_state()
    out = qp.matrix(op) @ psi
    np.testing.assert_allclose(out, _rx_ref(theta) @ psi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rx_generator_and_rot_angles_s1_4():
    theta = 0.37
    op = RX(theta, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), -0.5 * qp.matrix(qp.PauliX(0)), rtol=1e-06, atol=1e-07)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[0], np.pi / 2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(angles[2], -np.pi / 2, rtol=1e-06, atol=1e-07)
    R = Rot(*angles, wires=0)
    np.testing.assert_allclose(qp.matrix(R), qp.matrix(op), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rx_simplify_and_decomp_undefined_s1_5():
    op0 = RX(4 * np.pi, wires=0)
    assert isinstance(op0.simplify(), qp.Identity)
    op = RX(0.37 + 4 * np.pi, wires=0)
    s = op.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], 0.37, rtol=1e-06, atol=1e-07)
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.37, wires=0)

def test_qsc_noobs_r1_rx_controlled_s1_6():
    theta = 0.37
    op = RX(theta, wires=1)
    c = op._controlled(qp.wires.Wires([0]))
    assert isinstance(c, qp.CRX)
    assert c.wires.tolist() == [0, 1]
    np.testing.assert_allclose(c.data[0], theta, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ry_matrix_and_sparse_s1_7():
    theta = 0.73
    op = RY(theta, wires=0)
    M = qp.matrix(op)
    np.testing.assert_allclose(M, _ry_ref(theta), rtol=1e-06, atol=1e-07)
    assert abs(M[0, 1]) > 0.001
    np.testing.assert_allclose(RY.compute_sparse_matrix(theta).toarray(), M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ry_adjoint_pow_generator_s1_8():
    theta = 0.37
    op = RY(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
    p = op.pow(3)
    np.testing.assert_allclose(p[0].data[0], 3 * theta, rtol=1e-06, atol=1e-07)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), -0.5 * qp.matrix(qp.PauliY(0)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ry_rot_angles_and_simplify_s1_9():
    theta = 0.37
    op = RY(theta, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.0, theta, 0.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(Rot(*angles, wires=0)), qp.matrix(op), rtol=1e-06, atol=1e-07)
    assert isinstance(RY(4 * np.pi, wires=0).simplify(), qp.Identity)
    s = RY(0.37 + 4 * np.pi, wires=0).simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], 0.37, rtol=1e-06, atol=1e-07)
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.37, wires=0)

def test_qsc_noobs_r1_ry_controlled_s1_10():
    theta = 0.37
    c = RY(theta, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(c, qp.CRY)
    assert c.wires.tolist() == [0, 1]
    np.testing.assert_allclose(c.data[0], theta, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rz_matrix_eigvals_sparse_s1_11():
    theta = 0.37
    op = RZ(theta, wires=0)
    M = qp.matrix(op)
    np.testing.assert_allclose(M, _rz_ref(theta), rtol=1e-06, atol=1e-07)
    assert abs(M[0, 0].imag) > 0.001
    assert abs(M[1, 1].imag) > 0.001
    ev = RZ.compute_eigvals(theta)
    np.testing.assert_allclose(ev, np.diag(M), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(RZ.compute_sparse_matrix(theta).toarray(), M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rz_batched_matrix_and_eigvals_s1_12():
    thetas = np.array([0.37, 0.73, 1.11])
    mats = RZ.compute_matrix(thetas)
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mats[i], _rz_ref(t), rtol=1e-06, atol=1e-07)
    evs = RZ.compute_eigvals(thetas)
    assert evs.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(evs[i], np.diag(_rz_ref(t)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rz_adjoint_pow_generator_angles_s1_13():
    theta = 0.37
    op = RZ(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
    p = op.pow(0.5)
    np.testing.assert_allclose(p[0].data[0], 0.5 * theta, rtol=1e-06, atol=1e-07)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), -0.5 * qp.matrix(qp.PauliZ(0)), rtol=1e-06, atol=1e-07)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [theta, 0.0, 0.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(Rot(*angles, wires=0)), qp.matrix(op), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rz_simplify_and_controlled_s1_14():
    assert isinstance(RZ(4 * np.pi, wires=0).simplify(), qp.Identity)
    s = RZ(0.37 + 4 * np.pi, wires=0).simplify()
    assert isinstance(s, RZ)
    np.testing.assert_allclose(s.data[0], 0.37, rtol=1e-06, atol=1e-07)
    c = RZ(0.37, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(c, qp.CRZ)
    assert c.wires.tolist() == [0, 1]
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.37, wires=0)

def test_qsc_noobs_r1_phaseshift_matrix_eigvals_label_s1_15():
    phi = 0.37
    op = PhaseShift(phi, wires=0)
    M = qp.matrix(op)
    np.testing.assert_allclose(M, _ps_ref(phi), rtol=1e-06, atol=1e-07)
    assert abs(M[1, 1].imag) > 0.001
    ev = PhaseShift.compute_eigvals(phi)
    np.testing.assert_allclose(ev, np.diag(M), rtol=1e-06, atol=1e-07)
    lbl = op.label()
    assert lbl.startswith('Rϕ')

def test_qsc_noobs_r1_phaseshift_batched_s1_16():
    phis = np.array([0.37, 0.73])
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (2, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mats[i], _ps_ref(p), rtol=1e-06, atol=1e-07)
    evs = PhaseShift.compute_eigvals(phis)
    assert evs.shape == (2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(evs[i], np.diag(_ps_ref(p)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_phaseshift_generator_simplify_controlled_s1_17():
    phi = 0.37
    op = PhaseShift(phi, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-06, atol=1e-07)
    assert isinstance(PhaseShift(2 * np.pi, wires=0).simplify(), qp.Identity)
    s = PhaseShift(0.37 + 2 * np.pi, wires=0).simplify()
    assert isinstance(s, PhaseShift)
    np.testing.assert_allclose(s.data[0], 0.37, rtol=1e-06, atol=1e-07)
    c = PhaseShift(phi, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(c, qp.ControlledPhaseShift)
    assert c.wires.tolist() == [0, 1]
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [phi, 0.0, 0.0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rot_matrix_and_decomp_s1_18():
    phi, theta, omega = (0.37, 0.73, 1.11)
    op = Rot(phi, theta, omega, wires=0)
    M = qp.matrix(op)
    np.testing.assert_allclose(M, _rot_ref(phi, theta, omega), rtol=1e-06, atol=1e-07)
    assert abs(M[0, 0].imag) > 0.001
    decomp = Rot.compute_decomposition(phi, theta, omega, wires=0)
    assert len(decomp) == 3
    U = np.eye(2, dtype=complex)
    for d in decomp:
        U = qp.matrix(d) @ U
    np.testing.assert_allclose(U, M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rot_adjoint_and_angles_s1_19():
    phi, theta, omega = (0.37, 0.73, 1.11)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.parameters, [-omega, -theta, -phi], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [phi, theta, omega], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rot_simplify_branches_s1_20():
    assert isinstance(Rot(0, 0, 0, wires=0).simplify(), qp.Identity)
    rx = Rot(np.pi / 2, 0.37, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(rx, RX)
    np.testing.assert_allclose(rx.data[0], 0.37, rtol=1e-06, atol=1e-07)
    ry = Rot(0, 0.37, 0, wires=0).simplify()
    assert isinstance(ry, RY)
    np.testing.assert_allclose(ry.data[0], 0.37, rtol=1e-06, atol=1e-07)
    rz = Rot(0.37, 0, 0.73, wires=0).simplify()
    assert isinstance(rz, RZ)
    np.testing.assert_allclose(rz.data[0], 1.1, rtol=1e-06, atol=1e-07)
    h = Rot(np.pi, np.pi / 2, 0, wires=0).simplify()
    assert isinstance(h, qp.Hadamard)
    g = Rot(0.37, 0.73, 1.11, wires=0).simplify()
    assert isinstance(g, Rot)
    np.testing.assert_allclose(g.parameters, [0.37, 0.73, 1.11], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rot_controlled_s1_21():
    c = Rot(0.37, 0.73, 1.11, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(c, qp.CRot)
    assert c.wires.tolist() == [0, 1]
    np.testing.assert_allclose(c.parameters, [0.37, 0.73, 1.11], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u1_matrix_batched_and_decomp_s1_22():
    phi = 0.37
    op = U1(phi, wires=0)
    M = qp.matrix(op)
    np.testing.assert_allclose(M, _u1_ref(phi), rtol=1e-06, atol=1e-07)
    assert abs(M[1, 1].imag) > 0.001
    phis = np.array([0.37, 0.73])
    mats = U1.compute_matrix(phis)
    assert mats.shape == (2, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mats[i], _u1_ref(p), rtol=1e-06, atol=1e-07)
    decomp = U1.compute_decomposition(phi, wires=0)
    assert len(decomp) == 1 and isinstance(decomp[0], PhaseShift)
    np.testing.assert_allclose(qp.matrix(decomp[0]), M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u1_adjoint_pow_simplify_generator_s1_23():
    phi = 0.37
    op = U1(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    np.testing.assert_allclose(adj.data[0], -phi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
    p = op.pow(2)
    np.testing.assert_allclose(p[0].data[0], 2 * phi, rtol=1e-06, atol=1e-07)
    assert isinstance(U1(2 * np.pi, wires=0).simplify(), qp.Identity)
    s = U1(0.37 + 2 * np.pi, wires=0).simplify()
    assert isinstance(s, U1)
    np.testing.assert_allclose(s.data[0], 0.37, rtol=1e-06, atol=1e-07)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u2_matrix_and_decomp_s1_24():
    phi, delta = (0.37, 0.73)
    op = U2(phi, delta, wires=0)
    M = qp.matrix(op)
    np.testing.assert_allclose(M, _u2_ref(phi, delta), rtol=1e-06, atol=1e-07)
    assert abs(M[0, 1].imag) > 0.001
    assert abs(M[1, 0].imag) > 0.001
    decomp = U2.compute_decomposition(phi, delta, wires=0)
    assert len(decomp) == 3
    U = np.eye(2, dtype=complex)
    for d in decomp:
        U = qp.matrix(d) @ U
    np.testing.assert_allclose(U, M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u2_adjoint_s1_25():
    phi, delta = (0.37, 0.73)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
    adj2 = adj.adjoint()
    np.testing.assert_allclose(qp.matrix(adj2), qp.matrix(op), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u2_simplify_branches_s1_26():
    ry = U2(0, 0, wires=0).simplify()
    assert isinstance(ry, RY)
    np.testing.assert_allclose(ry.data[0], np.pi / 2, rtol=1e-06, atol=1e-07)
    rx1 = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(rx1, RX)
    np.testing.assert_allclose(rx1.data[0], np.pi / 2, rtol=1e-06, atol=1e-07)
    rx2 = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(rx2, RX)
    np.testing.assert_allclose(rx2.data[0], 3 * np.pi / 2, rtol=1e-06, atol=1e-07)
    g = U2(0.37, 0.73, wires=0).simplify()
    assert isinstance(g, U2)
    np.testing.assert_allclose(g.parameters, [0.37, 0.73], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u3_matrix_and_decomp_s1_27():
    theta, phi, delta = (0.37, 0.73, 1.11)
    op = U3(theta, phi, delta, wires=0)
    M = qp.matrix(op)
    np.testing.assert_allclose(M, _u3_ref(theta, phi, delta), rtol=1e-06, atol=1e-07)
    assert abs(M[0, 1].imag) > 0.001
    assert abs(M[1, 0].imag) > 0.001
    decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
    assert len(decomp) == 3
    U = np.eye(2, dtype=complex)
    for d in decomp:
        U = qp.matrix(d) @ U
    np.testing.assert_allclose(U, M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u3_adjoint_s1_28():
    theta, phi, delta = (0.37, 0.73, 1.11)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
    adj2 = adj.adjoint()
    np.testing.assert_allclose(qp.matrix(adj2), qp.matrix(op), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u3_simplify_branches_s1_29():
    assert isinstance(U3(0, 0, 0, wires=0).simplify(), qp.Identity)
    ps = U3(0, 0.37, 0, wires=0).simplify()
    assert isinstance(ps, PhaseShift)
    np.testing.assert_allclose(ps.data[0], 0.37, rtol=1e-06, atol=1e-07)
    rx = U3(0.37, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(rx, RX)
    np.testing.assert_allclose(rx.data[0], 0.37, rtol=1e-06, atol=1e-07)
    ry = U3(0.37, 0, 0, wires=0).simplify()
    assert isinstance(ry, RY)
    np.testing.assert_allclose(ry.data[0], 0.37, rtol=1e-06, atol=1e-07)
    g = U3(0.37, 0.73, 1.11, wires=0).simplify()
    assert isinstance(g, U3)
    np.testing.assert_allclose(g.parameters, [0.37, 0.73, 1.11], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_can_replace_semantics_s1_30():
    assert _can_replace(0.0, 0.0) is True
    assert _can_replace(1e-12, 0.0) is True
    assert _can_replace(0.37, 0.0) is False
    assert _can_replace(np.pi, np.pi) is True
    assert _can_replace(np.pi, 0.0) is False

def test_qsc_noobs_r1_stack_last_axis_s1_31():
    a = np.array([1.0, 2.0])
    b = np.array([3.0, 4.0])
    out = stack_last([a, b])
    assert out.shape == (2, 2)
    np.testing.assert_allclose(out, np.array([[1.0, 3.0], [2.0, 4.0]]))
    c = np.array([1j, 2 + 1j])
    d = np.array([3 - 1j, 4j])
    out2 = stack_last([c, d])
    np.testing.assert_allclose(out2, np.stack([c, d], axis=-1))

def test_qsc_noobs_r1_u3_equals_rot_phaseshift_product_s1_32():
    theta, phi, delta = (0.37, 0.73, 1.11)
    U = qp.matrix(PhaseShift(phi, 0)) @ qp.matrix(PhaseShift(delta, 0)) @ qp.matrix(Rot(delta, theta, -delta, 0))
    np.testing.assert_allclose(U, qp.matrix(U3(theta, phi, delta, 0)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u2_equals_u3_at_pi_half_s1_33():
    phi, delta = (0.37, 0.73)
    np.testing.assert_allclose(qp.matrix(U2(phi, delta, 0)), qp.matrix(U3(np.pi / 2, phi, delta, 0)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rz_equals_phaseshift_globalphase_s1_34():
    phi = 0.37
    U = qp.matrix(PhaseShift(phi, 0)) * np.exp(-0.5j * phi)
    np.testing.assert_allclose(U, qp.matrix(RZ(phi, 0)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_adjoint_roundtrip_all_gates_s1_35():
    gates = [RX(0.37, 0), RY(0.73, 0), RZ(1.11, 0), PhaseShift(0.37, 0), Rot(0.37, 0.73, 1.11, 0), U1(0.37, 0), U2(0.37, 0.73, 0), U3(0.37, 0.73, 1.11, 0)]
    for g in gates:
        U = qp.matrix(g)
        Uadj = qp.matrix(g.adjoint())
        np.testing.assert_allclose(Uadj, U.conj().T, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(qp.matrix(g.adjoint().adjoint()), U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_action_on_complex_state_and_rho_s1_36():
    psi = _complex_state()
    rho = _complex_rho(seed=42)
    for g in [RX(0.37, 0), RY(0.73, 0), RZ(1.11, 0), U3(0.37, 0.73, 1.11, 0)]:
        U = qp.matrix(g)
        out = U @ psi
        np.testing.assert_allclose(np.linalg.norm(out), 1.0, rtol=1e-06, atol=1e-07)
        rho_out = U @ rho @ U.conj().T
        np.testing.assert_allclose(np.trace(rho_out), 1.0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_unitarity_all_gates_s1_37():
    gates = [RX(0.37, 0), RY(0.73, 0), RZ(1.11, 0), PhaseShift(0.37, 0), Rot(0.37, 0.73, 1.11, 0), U1(0.37, 0), U2(0.37, 0.73, 0), U3(0.37, 0.73, 1.11, 0)]
    for g in gates:
        U = qp.matrix(g)
        np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_parameter_frequencies_and_grad_method_s1_38():
    for cls in [RX, RY, RZ, PhaseShift, U1]:
        assert cls.grad_method == 'A'
        assert cls.parameter_frequencies == [(1,)]
    assert Rot.grad_method == 'A'
    assert Rot.parameter_frequencies == [(1,), (1,), (1,)]
    assert U2.parameter_frequencies == [(1,), (1,)]
    assert U3.parameter_frequencies == [(1,), (1,), (1,)]

def test_qsc_noobs_r1_basis_attributes_s1_39():
    assert RX.basis == 'X'
    assert RY.basis == 'Y'
    assert RZ.basis == 'Z'
    assert PhaseShift.basis == 'Z'

# === Segment 2 ===
import math
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace, stack_last
import pennylane.ops.qubit.parametric_ops_single_qubit as mod
from pennylane.exceptions import DecompositionUndefinedError

def _rx_ref_s2(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

def _ry_ref_s2(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s], [s, c]], dtype=complex)

def _rz_ref_s2(theta):
    return np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=complex)

def _ps_ref_s2(phi):
    return np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)

def _rot_ref_s2(phi, theta, omega):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _u1_ref_s2(phi):
    return np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)

def _u2_ref_s2(phi, delta):
    return np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def _u3_ref_s2(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def _complex_state_s2():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    return psi / np.linalg.norm(psi)

def _complex_rho_s2(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _complex_unitary_s2(seed=7, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r1_phaseshift_decomp_adjoint_pow_s2_1():
    phi = 0.37
    op = PhaseShift(phi, wires=0)
    decomp = PhaseShift.compute_decomposition(phi, wires=0)
    assert len(decomp) == 2
    U = np.eye(2, dtype=complex)
    for d in decomp:
        mat = qp.matrix(d)
        if np.ndim(mat) == 0:
            U = complex(mat) * U
        else:
            mat = np.asarray(mat, dtype=complex)
            if mat.shape == (2, 2):
                U = mat @ U
            else:
                U = complex(mat.reshape(-1)[0]) * U
    np.testing.assert_allclose(U, qp.matrix(op), rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    np.testing.assert_allclose(adj.data[0], -phi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
    p = op.pow(2.5)
    np.testing.assert_allclose(p[0].data[0], 2.5 * phi, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import math
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace, stack_last
import pennylane.ops.qubit.parametric_ops_single_qubit as mod
from pennylane.exceptions import DecompositionUndefinedError

def _ref_phaseshift(phi):
    return np.array([[1.0, 0.0], [0.0, np.exp(1j * phi)]], dtype=complex)

def _ref_rot(phi, theta, omega):
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _ref_u3(theta, phi, delta):
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def test_qsc_noobs_r2_phaseshift_compute_matrix_scalar_exact_s3_1():
    for phi in (0.0, 0.37, 1.23, -2.1, np.pi, 3 * np.pi / 2, 7.0):
        mat = PhaseShift.compute_matrix(phi)
        ref = _ref_phaseshift(phi)
        assert mat.shape == (2, 2)
        np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(mat[0, 0], 1.0 + 0j, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(mat[0, 1], 0.0 + 0j, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(mat[1, 0], 0.0 + 0j, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(mat[1, 1], np.exp(1j * phi), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_phaseshift_compute_matrix_batched_s3_2():
    phis = np.array([0.0, 0.37, 1.23, -2.1, np.pi], dtype=float)
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (5, 2, 2)
    for i, phi in enumerate(phis):
        np.testing.assert_allclose(mats[i], _ref_phaseshift(phi), rtol=1e-06, atol=1e-07)
    ev = PhaseShift.compute_eigvals(phis)
    assert ev.shape == (5, 2)
    for i, phi in enumerate(phis):
        np.testing.assert_allclose(ev[i], np.array([1.0, np.exp(1j * phi)]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_phaseshift_adjoint_pow_simplify_s3_3():
    phi = 0.37
    op = PhaseShift(phi, wires=[0])
    adj = op.adjoint()
    np.testing.assert_allclose(PhaseShift.compute_matrix(adj.data[0]), PhaseShift.compute_matrix(phi).conj().T, rtol=1e-06, atol=1e-07)
    pw = op.pow(2.5)
    assert len(pw) == 1
    np.testing.assert_allclose(PhaseShift.compute_matrix(pw[0].data[0]), np.linalg.matrix_power(PhaseShift.compute_matrix(phi), 1) * 0 + _ref_phaseshift(2.5 * phi), rtol=1e-06, atol=1e-07)
    ident = PhaseShift(2 * np.pi, wires=[0]).simplify()
    assert isinstance(ident, qp.Identity)
    simp = PhaseShift(2 * np.pi + 0.5, wires=[0]).simplify()
    assert isinstance(simp, PhaseShift)
    np.testing.assert_allclose(simp.data[0], 0.5, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rot_compute_matrix_scalar_exact_s3_4():
    cases = [(0.0, 0.0, 0.0), (0.37, 0.73, 1.11), (np.pi / 2, np.pi, 3 * np.pi / 2), (-1.2, 0.4, 2.7), (np.pi, np.pi / 2, 0.0)]
    for phi, theta, omega in cases:
        mat = Rot.compute_matrix(phi, theta, omega)
        ref = _ref_rot(phi, theta, omega)
        assert mat.shape == (2, 2)
        np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rot_compute_matrix_batched_s3_5():
    phis = np.array([0.0, 0.37, 1.11])
    thetas = np.array([0.2, 0.73, 1.9])
    omegas = np.array([1.5, -0.4, 2.2])
    mats = Rot.compute_matrix(phis, thetas, omegas)
    assert mats.shape == (3, 2, 2)
    for i in range(3):
        np.testing.assert_allclose(mats[i], _ref_rot(phis[i], thetas[i], omegas[i]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rot_matrix_matches_rz_ry_rz_decomposition_s3_6():
    phi, theta, omega = (0.37, 0.73, 1.11)
    mat = Rot.compute_matrix(phi, theta, omega)
    decomp = Rot.compute_decomposition(phi, theta, omega, wires=[0])
    assert len(decomp) == 3
    prod = RZ.compute_matrix(omega) @ RY.compute_matrix(theta) @ RZ.compute_matrix(phi)
    np.testing.assert_allclose(prod, mat, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rot_adjoint_and_simplify_branches_s3_7():
    phi, theta, omega = (0.37, 0.73, 1.11)
    op = Rot(phi, theta, omega, wires=[0])
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.data, [-omega, -theta, -phi], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Rot.compute_matrix(*adj.data), Rot.compute_matrix(phi, theta, omega).conj().T, rtol=1e-06, atol=1e-07)
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=[0]).simplify(), qp.Identity)
    rx_simp = Rot(np.pi / 2, 0.73, 7 * np.pi / 2, wires=[0]).simplify()
    assert isinstance(rx_simp, RX)
    np.testing.assert_allclose(rx_simp.data[0], 0.73, rtol=1e-06, atol=1e-07)
    ry_simp = Rot(0.0, 0.73, 0.0, wires=[0]).simplify()
    assert isinstance(ry_simp, RY)
    rz_simp = Rot(0.3, 0.0, 0.5, wires=[0]).simplify()
    assert isinstance(rz_simp, RZ)
    np.testing.assert_allclose(rz_simp.data[0], 0.8, rtol=1e-06, atol=1e-07)
    h_simp = Rot(np.pi, np.pi / 2, 0.0, wires=[0]).simplify()
    assert isinstance(h_simp, qp.Hadamard)
    gen = Rot(0.37, 0.73, 1.11, wires=[0]).simplify()
    assert isinstance(gen, Rot)
    np.testing.assert_allclose(gen.data, [0.37, 0.73, 1.11], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_compute_matrix_scalar_exact_s3_8():
    cases = [(0.0, 0.0, 0.0), (0.37, 0.73, 1.11), (np.pi, np.pi / 2, 3 * np.pi / 2), (-0.9, 2.1, -1.3), (np.pi / 2, 0.0, np.pi)]
    for theta, phi, delta in cases:
        mat = U3.compute_matrix(theta, phi, delta)
        ref = _ref_u3(theta, phi, delta)
        assert mat.shape == (2, 2)
        np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_compute_matrix_batched_s3_9():
    thetas = np.array([0.0, 0.37, 1.9])
    phis = np.array([0.2, 0.73, 1.11])
    deltas = np.array([1.5, -0.4, 2.2])
    mats = U3.compute_matrix(thetas, phis, deltas)
    assert mats.shape == (3, 2, 2)
    for i in range(3):
        np.testing.assert_allclose(mats[i], _ref_u3(thetas[i], phis[i], deltas[i]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_matrix_matches_decomposition_s3_10():
    theta, phi, delta = (0.37, 0.73, 1.11)
    mat = U3.compute_matrix(theta, phi, delta)
    decomp = U3.compute_decomposition(theta, phi, delta, wires=[0])
    assert len(decomp) == 3
    prod = PhaseShift.compute_matrix(phi) @ PhaseShift.compute_matrix(delta) @ Rot.compute_matrix(delta, theta, -delta)
    np.testing.assert_allclose(prod, mat, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_adjoint_and_simplify_branches_s3_11():
    theta, phi, delta = (0.37, 0.73, 1.11)
    op = U3(theta, phi, delta, wires=[0])
    adj = op.adjoint()
    assert isinstance(adj, U3)
    np.testing.assert_allclose(U3.compute_matrix(*adj.data), U3.compute_matrix(theta, phi, delta).conj().T, rtol=1e-06, atol=1e-07)
    assert isinstance(U3(0.0, 0.0, 0.0, wires=[0]).simplify(), qp.Identity)
    ps = U3(0.0, 0.73, 0.0, wires=[0]).simplify()
    assert isinstance(ps, PhaseShift)
    np.testing.assert_allclose(ps.data[0], 0.73, rtol=1e-06, atol=1e-07)
    rx = U3(0.37, 3 * np.pi / 2, np.pi / 2, wires=[0]).simplify()
    assert isinstance(rx, RX)
    np.testing.assert_allclose(rx.data[0], 0.37, rtol=1e-06, atol=1e-07)
    ry = U3(0.37, 0.0, 0.0, wires=[0]).simplify()
    assert isinstance(ry, RY)
    np.testing.assert_allclose(ry.data[0], 0.37, rtol=1e-06, atol=1e-07)
    gen = U3(0.37, 0.73, 1.11, wires=[0]).simplify()
    assert isinstance(gen, U3)
    np.testing.assert_allclose(gen.data, [0.37, 0.73, 1.11], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_rot_phaseshift_equivalence_s3_12():
    theta, phi, delta = (0.37, 0.73, 1.11)
    u3 = U3.compute_matrix(theta, phi, delta)
    rot = Rot.compute_matrix(delta, theta, -delta)
    ps_delta = PhaseShift.compute_matrix(delta)
    ps_phi = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(ps_phi @ ps_delta @ rot, u3, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u2_matches_u3_with_half_pi_theta_s3_13():
    phi, delta = (0.37, 0.73)
    u2 = U2.compute_matrix(phi, delta)
    u3 = U3.compute_matrix(np.pi / 2, phi, delta)
    np.testing.assert_allclose(u2, u3, rtol=1e-06, atol=1e-07)
    decomp = U2.compute_decomposition(phi, delta, wires=[0])
    assert len(decomp) == 3
    prod = PhaseShift.compute_matrix(phi) @ PhaseShift.compute_matrix(delta) @ Rot.compute_matrix(delta, np.pi / 2, -delta)
    np.testing.assert_allclose(prod, u2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u1_matches_phaseshift_s3_14():
    phi = 0.73
    np.testing.assert_allclose(U1.compute_matrix(phi), PhaseShift.compute_matrix(phi), rtol=1e-06, atol=1e-07)
    phis = np.array([0.0, 0.37, 1.23])
    u1_b = U1.compute_matrix(phis)
    ps_b = PhaseShift.compute_matrix(phis)
    assert u1_b.shape == (3, 2, 2)
    np.testing.assert_allclose(u1_b, ps_b, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_action_on_superposition_states_s3_15():
    plus = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
    plus_i = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    phi, theta, omega = (0.37, 0.73, 1.11)
    out = PhaseShift.compute_matrix(phi) @ plus
    expected = np.array([1.0, np.exp(1j * phi)], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    out_rot = Rot.compute_matrix(phi, theta, omega) @ plus_i
    np.testing.assert_allclose(out_rot, _ref_rot(phi, theta, omega) @ plus_i, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(out_rot), 1.0, rtol=1e-06, atol=1e-07)
    out_u3 = U3.compute_matrix(theta, phi, omega) @ plus
    np.testing.assert_allclose(out_u3, _ref_u3(theta, phi, omega) @ plus, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(out_u3), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_adjoint_roundtrip_identities_s3_16():
    phi, theta, omega = (0.37, 0.73, 1.11)
    m = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(PhaseShift.compute_matrix(-phi) @ m, np.eye(2), rtol=1e-06, atol=1e-07)
    m = Rot.compute_matrix(phi, theta, omega)
    adj = Rot(-omega, -theta, -phi, wires=[0])
    np.testing.assert_allclose(Rot.compute_matrix(*adj.data) @ m, np.eye(2), rtol=1e-06, atol=1e-07)
    m = U3.compute_matrix(theta, phi, omega)
    adj = U3(theta, phi, omega, wires=[0]).adjoint()
    np.testing.assert_allclose(U3.compute_matrix(*adj.data) @ m, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_can_replace_boundaries_s3_17():
    assert _can_replace(0, 0) is True
    assert _can_replace(0.0, 1e-12) is True
    assert _can_replace(0.0, 0.5) is False
    assert _can_replace(np.pi, np.pi) is True
    assert _can_replace(np.pi, 0.0) is False

def test_qsc_noobs_r2_sparse_dense_consistency_s3_18():
    theta = 0.73
    for cls in (RX, RY, RZ):
        dense = cls.compute_matrix(theta)
        sparse = cls.compute_sparse_matrix(theta)
        assert sps.issparse(sparse)
        np.testing.assert_allclose(sparse.toarray(), dense, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_generator_and_rot_angles_s3_19():
    phi = 0.37
    gen = PhaseShift(phi, wires=[0]).generator()
    np.testing.assert_allclose(gen.matrix(), np.diag([0.0, 1.0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(RX(phi, wires=[0]).generator().matrix(), -0.5 * np.array([[0, 1], [1, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(RY(phi, wires=[0]).generator().matrix(), -0.5 * np.array([[0, -1j], [1j, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(RZ(phi, wires=[0]).generator().matrix(), -0.5 * np.array([[1, 0], [0, -1]], dtype=complex), rtol=1e-06, atol=1e-07)
    angles = PhaseShift(phi, wires=[0]).single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles, [phi, 0.0, 0.0], rtol=1e-06, atol=1e-07)
    rot = Rot(0.37, 0.73, 1.11, wires=[0])
    np.testing.assert_allclose(rot.single_qubit_rot_angles(), [0.37, 0.73, 1.11], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_decomposition_undefined_contracts_s3_20():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.37, wires=[0])
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.37, wires=[0])
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.37, wires=[0])

def test_qsc_noobs_r2_controlled_construction_and_asymmetry_s3_21():
    phi = 0.37
    rx = RX(phi, wires=[1])
    crx = rx._controlled(qp.wires.Wires([0]))
    assert isinstance(crx, qp.CRX)
    assert crx.wires.tolist() == [0, 1]
    mat = crx.matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat[:2, :2], np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[2:, 2:], RX.compute_matrix(phi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[:2, 2:], np.zeros((2, 2)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[2:, :2], np.zeros((2, 2)), rtol=1e-06, atol=1e-07)
    ps = PhaseShift(phi, wires=[1])
    cps = ps._controlled(qp.wires.Wires([0]))
    assert isinstance(cps, qp.ControlledPhaseShift)
    assert cps.wires.tolist() == [0, 1]
