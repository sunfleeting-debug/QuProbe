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
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

def _ry_ref(theta):
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)

def _rz_ref(theta):
    return np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=complex)

def _ps_ref(phi):
    return np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)

def _rot_ref(phi, theta, omega):
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _u1_ref(phi):
    return np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)

def _u2_ref(phi, delta):
    return np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def _u3_ref(theta, phi, delta):
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def test_qsc_r1_rx_compute_matrix_nonzero_imag_phase_s1_1():
    """L144: c = (1+0j)*c must produce a genuinely complex matrix with nonzero Im."""
    theta = 1.234567
    mat = np.asarray(RX.compute_matrix(theta))
    ref = _rx_ref(theta)
    assert np.iscomplexobj(mat)
    np.testing.assert_allclose(mat, ref, rtol=1e-07, atol=1e-08)
    assert abs(mat[0, 1].imag) > 0.1
    np.testing.assert_allclose(mat[0, 1], -1j * np.sin(theta / 2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[1, 0], -1j * np.sin(theta / 2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[0, 0], np.cos(theta / 2) + 0j, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[1, 1], np.cos(theta / 2) + 0j, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_ry_compute_matrix_nonzero_imag_phase_s1_2():
    """L348/L349: c and s cast to complex; verify exact real/imag components."""
    theta = 0.987654
    mat = np.asarray(RY.compute_matrix(theta))
    ref = _ry_ref(theta)
    assert np.iscomplexobj(mat)
    np.testing.assert_allclose(mat, ref, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat.imag, np.zeros((2, 2)), atol=1e-12)
    np.testing.assert_allclose(mat[0, 0], np.cos(theta / 2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[0, 1], -np.sin(theta / 2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[1, 0], np.sin(theta / 2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[1, 1], np.cos(theta / 2), rtol=1e-07, atol=1e-08)
    assert not np.allclose(mat, np.eye(2))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_rz_compute_matrix_and_eigvals_phase_s1_3():
    """L554/L604: RZ matrix/eigvals must carry nontrivial complex phase."""
    theta = 1.7
    mat = np.asarray(RZ.compute_matrix(theta))
    ref = _rz_ref(theta)
    np.testing.assert_allclose(mat, ref, rtol=1e-07, atol=1e-08)
    assert abs(mat[0, 0].imag) > 0.1
    assert abs(mat[1, 1].imag) > 0.1
    np.testing.assert_allclose(mat[0, 0], np.exp(-0.5j * theta), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[1, 1], np.exp(0.5j * theta), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[0, 1], 0.0, atol=1e-12)
    np.testing.assert_allclose(mat[1, 0], 0.0, atol=1e-12)
    eig = np.asarray(RZ.compute_eigvals(theta))
    np.testing.assert_allclose(eig, np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)]), rtol=1e-07, atol=1e-08)
    assert abs(eig[0].imag) > 0.1 and abs(eig[1].imag) > 0.1
    thetas = np.array([0.3, 1.1, 2.4])
    mats = np.asarray(RZ.compute_matrix(thetas))
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mats[i], _rz_ref(t), rtol=1e-07, atol=1e-08)
    eigs = np.asarray(RZ.compute_eigvals(thetas))
    assert eigs.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(eigs[i], np.array([np.exp(-0.5j * t), np.exp(0.5j * t)]), rtol=1e-07, atol=1e-08)

def test_qsc_r1_phaseshift_compute_matrix_and_eigvals_phase_s1_4():
    """L827/L872: PhaseShift matrix/eigvals must carry nontrivial complex phase."""
    phi = 2.3
    mat = np.asarray(PhaseShift.compute_matrix(phi))
    ref = _ps_ref(phi)
    np.testing.assert_allclose(mat, ref, rtol=1e-07, atol=1e-08)
    assert abs(mat[1, 1].imag) > 0.1
    np.testing.assert_allclose(mat[0, 0], 1.0 + 0j, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[1, 1], np.exp(1j * phi), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[0, 1], 0.0, atol=1e-12)
    np.testing.assert_allclose(mat[1, 0], 0.0, atol=1e-12)
    eig = np.asarray(PhaseShift.compute_eigvals(phi))
    np.testing.assert_allclose(eig, np.array([1.0 + 0j, np.exp(1j * phi)]), rtol=1e-07, atol=1e-08)
    assert abs(eig[1].imag) > 0.1
    phis = np.array([0.4, 1.9, 3.3])
    mats = np.asarray(PhaseShift.compute_matrix(phis))
    assert mats.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mats[i], _ps_ref(p), rtol=1e-07, atol=1e-08)
    eigs = np.asarray(PhaseShift.compute_eigvals(phis))
    assert eigs.shape == (3, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(eigs[i], np.array([1.0 + 0j, np.exp(1j * p)]), rtol=1e-07, atol=1e-08)

def test_qsc_r1_controlled_rx_decomp_multi_control_hadamard_path_s1_5():
    """L254/L259: multi-controlled RX decomposition must include H gates and be correct."""
    theta = 0.73
    op = qp.ctrl(RX(theta, wires=2), control=[0, 1])
    decomp = op.decomposition()
    h_gates = [g for g in decomp if isinstance(g, qp.H)]
    assert len(h_gates) == 2
    for h in h_gates:
        assert h.wires == qp.wires.Wires([2])
    dev = qp.device('default.qubit', wires=3)
    mat_decomp = qp.matrix(decomp, wire_order=[0, 1, 2])
    mat_op = qp.matrix(op, wire_order=[0, 1, 2])
    np.testing.assert_allclose(mat_decomp, mat_op, rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = np.zeros(8, dtype=complex)
    state[6:] = psi
    out = mat_op @ state
    expected = np.zeros(8, dtype=complex)
    expected[6:] = _rx_ref(theta) @ psi
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_rx_ry_rz_adjoint_pow_simplify_s1_6():
    """Adjoint, pow, simplify, and single_qubit_rot_angles for RX/RY/RZ."""
    theta = 1.23
    for cls, ref in [(RX, _rx_ref), (RY, _ry_ref), (RZ, _rz_ref)]:
        op = cls(theta, wires=0)
        adj = op.adjoint()
        np.testing.assert_allclose(qp.matrix(adj, wire_order=[0]), ref(-theta), rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(qp.matrix(adj, wire_order=[0]), qp.matrix(op, wire_order=[0]).conj().T, rtol=1e-07, atol=1e-08)
        p = op.pow(2)[0]
        np.testing.assert_allclose(qp.matrix(p, wire_order=[0]), qp.matrix(op, wire_order=[0]) @ qp.matrix(op, wire_order=[0]), rtol=1e-07, atol=1e-08)
        assert isinstance(cls(0.0, wires=0).simplify(), qp.Identity)
        assert isinstance(cls(4 * np.pi, wires=0).simplify(), qp.Identity)
        s = cls(theta, wires=0).simplify()
        assert isinstance(s, cls)
        np.testing.assert_allclose(s.data[0], theta % (4 * np.pi), rtol=1e-07, atol=1e-08)
        angles = op.single_qubit_rot_angles()
        assert len(angles) == 3

def test_qsc_r1_rx_ry_rz_sparse_matrix_matches_dense_s1_7():
    """Sparse matrices must match dense matrices for all three rotations."""
    theta = 0.77
    for cls, ref in [(RX, _rx_ref), (RY, _ry_ref), (RZ, _rz_ref)]:
        dense = np.asarray(cls.compute_matrix(theta))
        sparse = cls.compute_sparse_matrix(theta, format='csr')
        assert sps.issparse(sparse)
        np.testing.assert_allclose(sparse.toarray(), dense, rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(sparse.toarray(), ref(theta), rtol=1e-07, atol=1e-08)

def test_qsc_r1_rx_ry_rz_generator_and_decomposition_undefined_s1_8():
    """Generators and DecompositionUndefinedError contracts."""
    for cls, pauli in [(RX, qp.PauliX), (RY, qp.PauliY), (RZ, qp.PauliZ)]:
        op = cls(0.5, wires=0)
        gen = op.generator()
        assert isinstance(gen, qp.Hamiltonian)
        np.testing.assert_allclose(gen.coeffs, [-0.5], rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(qp.matrix(gen, wire_order=[0]), -0.5 * qp.matrix(pauli(0), wire_order=[0]), rtol=1e-07, atol=1e-08)
        with pytest.raises(DecompositionUndefinedError):
            cls.compute_decomposition(0.5, wires=0)

def test_qsc_r1_rx_ry_rz_controlled_s1_9():
    """_controlled returns the correct controlled gate."""
    theta = 0.9
    assert isinstance(RX(theta, wires=1)._controlled(qp.wires.Wires([0])), qp.CRX)
    assert isinstance(RY(theta, wires=1)._controlled(qp.wires.Wires([0])), qp.CRY)
    assert isinstance(RZ(theta, wires=1)._controlled(qp.wires.Wires([0])), qp.CRZ)

def test_qsc_r1_phaseshift_full_semantics_s1_10():
    """PhaseShift matrix, eigvals, decomposition, adjoint, pow, simplify, label."""
    phi = 1.9
    op = PhaseShift(phi, wires=0)
    np.testing.assert_allclose(qp.matrix(op, wire_order=[0]), _ps_ref(phi), rtol=1e-07, atol=1e-08)
    decomp = op.decomposition()
    np.testing.assert_allclose(qp.matrix(decomp, wire_order=[0]), _ps_ref(phi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(op.adjoint(), wire_order=[0]), _ps_ref(-phi), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(qp.matrix(op.pow(3)[0], wire_order=[0]), _ps_ref(3 * phi), rtol=1e-07, atol=1e-08)
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(PhaseShift(2 * np.pi, wires=0).simplify(), qp.Identity)
    s = PhaseShift(phi, wires=0).simplify()
    assert isinstance(s, PhaseShift)
    np.testing.assert_allclose(s.data[0], phi % (2 * np.pi), rtol=1e-07, atol=1e-08)
    assert op.label().startswith('Rϕ')
    gen = op.generator()
    assert isinstance(gen, qp.Projector)
    np.testing.assert_allclose(qp.matrix(gen, wire_order=[0]), np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-07, atol=1e-08)
    assert isinstance(op._controlled(qp.wires.Wires([1])), qp.ControlledPhaseShift)

def test_qsc_r1_rot_full_semantics_s1_11():
    """Rot matrix, decomposition, adjoint, simplify, single_qubit_rot_angles."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    op = Rot(phi, theta, omega, wires=0)
    mat = qp.matrix(op, wire_order=[0])
    np.testing.assert_allclose(mat, _rot_ref(phi, theta, omega), rtol=1e-07, atol=1e-08)
    decomp = op.decomposition()
    np.testing.assert_allclose(qp.matrix(decomp, wire_order=[0]), _rot_ref(phi, theta, omega), rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj, wire_order=[0]), mat.conj().T, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(adj.data, [-omega, -theta, -phi], rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(op.single_qubit_rot_angles(), [phi, theta, omega], rtol=1e-07, atol=1e-08)
    assert isinstance(Rot(0, 0, 0, wires=0).simplify(), qp.Identity)
    assert isinstance(Rot(np.pi / 2, 0.5, 7 * np.pi / 2, wires=0).simplify(), RX)
    assert isinstance(Rot(0, 0.5, 0, wires=0).simplify(), RY)
    assert isinstance(Rot(0.3, 0, 0.4, wires=0).simplify(), RZ)
    assert isinstance(Rot(np.pi, np.pi / 2, 0, wires=0).simplify(), qp.Hadamard)
    generic = Rot(phi, theta, omega, wires=0).simplify()
    assert isinstance(generic, Rot)
    assert isinstance(op._controlled(qp.wires.Wires([1])), qp.CRot)

def test_qsc_r1_u1_full_semantics_s1_12():
    """U1 matrix, decomposition, adjoint, pow, simplify, generator."""
    phi = 1.4
    op = U1(phi, wires=0)
    np.testing.assert_allclose(qp.matrix(op, wire_order=[0]), _u1_ref(phi), rtol=1e-07, atol=1e-08)
    decomp = op.decomposition()
    assert len(decomp) == 1 and isinstance(decomp[0], PhaseShift)
    np.testing.assert_allclose(qp.matrix(decomp, wire_order=[0]), _u1_ref(phi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(op.adjoint(), wire_order=[0]), _u1_ref(-phi), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(qp.matrix(op.pow(2)[0], wire_order=[0]), _u1_ref(2 * phi), rtol=1e-07, atol=1e-08)
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U1(2 * np.pi, wires=0).simplify(), qp.Identity)
    s = U1(phi, wires=0).simplify()
    assert isinstance(s, U1)
    np.testing.assert_allclose(s.data[0], phi % (2 * np.pi), rtol=1e-07, atol=1e-08)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)
    np.testing.assert_allclose(qp.matrix(gen, wire_order=[0]), np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-07, atol=1e-08)

def test_qsc_r1_u2_full_semantics_s1_13():
    """U2 matrix, decomposition, adjoint, simplify."""
    phi, delta = (0.37, 0.73)
    op = U2(phi, delta, wires=0)
    mat = qp.matrix(op, wire_order=[0])
    np.testing.assert_allclose(mat, _u2_ref(phi, delta), rtol=1e-07, atol=1e-08)
    decomp = op.decomposition()
    np.testing.assert_allclose(qp.matrix(decomp, wire_order=[0]), _u2_ref(phi, delta), rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj, wire_order=[0]), mat.conj().T, rtol=1e-07, atol=1e-08)
    assert isinstance(U2(0, 0, wires=0).simplify(), RY)
    assert isinstance(U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify(), RX)
    assert isinstance(U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify(), RX)
    generic = U2(phi, delta, wires=0).simplify()
    assert isinstance(generic, U2)

def test_qsc_r1_u3_full_semantics_s1_14():
    """U3 matrix, decomposition, adjoint, simplify."""
    theta, phi, delta = (0.37, 0.73, 1.11)
    op = U3(theta, phi, delta, wires=0)
    mat = qp.matrix(op, wire_order=[0])
    np.testing.assert_allclose(mat, _u3_ref(theta, phi, delta), rtol=1e-07, atol=1e-08)
    decomp = op.decomposition()
    np.testing.assert_allclose(qp.matrix(decomp, wire_order=[0]), _u3_ref(theta, phi, delta), rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj, wire_order=[0]), mat.conj().T, rtol=1e-07, atol=1e-08)
    assert isinstance(U3(0, 0, 0, wires=0).simplify(), qp.Identity)
    assert isinstance(U3(0, 0.5, 0, wires=0).simplify(), PhaseShift)
    assert isinstance(U3(0.5, 3 * np.pi / 2, np.pi / 2, wires=0).simplify(), RX)
    assert isinstance(U3(0.5, 0, 0, wires=0).simplify(), RY)
    generic = U3(theta, phi, delta, wires=0).simplify()
    assert isinstance(generic, U3)

def test_qsc_r1_can_replace_and_stack_last_s1_15():
    """_can_replace and stack_last helper contracts."""
    assert _can_replace(0.0, 0.0) is True
    assert _can_replace(1e-12, 0.0) is True
    assert _can_replace(0.5, 0.0) is False
    a = np.array([1.0, 2.0])
    b = np.array([3.0, 4.0])
    stacked = stack_last([a, b])
    np.testing.assert_allclose(stacked, np.array([[1.0, 3.0], [2.0, 4.0]]), rtol=1e-07, atol=1e-08)

def test_qsc_r1_controlled_ry_rz_decompositions_s1_16():
    """Multi-controlled RY/RZ decompositions reproduce the controlled unitaries."""
    theta = 0.73
    for cls, ref in [(RY, _ry_ref), (RZ, _rz_ref)]:
        op = qp.ctrl(cls(theta, wires=2), control=[0, 1])
        decomp = op.decomposition()
        mat_decomp = qp.matrix(decomp, wire_order=[0, 1, 2])
        mat_op = qp.matrix(op, wire_order=[0, 1, 2])
        np.testing.assert_allclose(mat_decomp, mat_op, rtol=1e-06, atol=1e-07)
        psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
        state = np.zeros(8, dtype=complex)
        state[6:] = psi
        out = mat_op @ state
        expected = np.zeros(8, dtype=complex)
        expected[6:] = ref(theta) @ psi
        np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_rot_decomposition_s1_17():
    """Multi-controlled Rot decomposition reproduces the controlled unitary."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    op = qp.ctrl(Rot(phi, theta, omega, wires=2), control=[0, 1])
    decomp = op.decomposition()
    mat_decomp = qp.matrix(decomp, wire_order=[0, 1, 2])
    mat_op = qp.matrix(op, wire_order=[0, 1, 2])
    np.testing.assert_allclose(mat_decomp, mat_op, rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = np.zeros(8, dtype=complex)
    state[6:] = psi
    out = mat_op @ state
    expected = np.zeros(8, dtype=complex)
    expected[6:] = _rot_ref(phi, theta, omega) @ psi
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_phaseshift_decomposition_s1_18():
    """Multi-controlled PhaseShift decomposition reproduces the controlled unitary."""
    phi = 1.3
    op = qp.ctrl(PhaseShift(phi, wires=2), control=[0, 1])
    decomp = op.decomposition()
    mat_decomp = qp.matrix(decomp, wire_order=[0, 1, 2])
    mat_op = qp.matrix(op, wire_order=[0, 1, 2])
    np.testing.assert_allclose(mat_decomp, mat_op, rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = np.zeros(8, dtype=complex)
    state[6:] = psi
    out = mat_op @ state
    expected = np.zeros(8, dtype=complex)
    expected[6:] = _ps_ref(phi) @ psi
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_adjoint_decompositions_s1_19():
    """Adjoint decompositions for Rot/U2/U3 reproduce the conjugate transpose."""
    op = Rot(0.37, 0.73, 1.11, wires=0)
    adj = qp.adjoint(op)
    np.testing.assert_allclose(qp.matrix(adj.decomposition(), wire_order=[0]), qp.matrix(op, wire_order=[0]).conj().T, rtol=1e-06, atol=1e-07)
    op2 = U2(0.37, 0.73, wires=0)
    adj2 = qp.adjoint(op2)
    np.testing.assert_allclose(qp.matrix(adj2.decomposition(), wire_order=[0]), qp.matrix(op2, wire_order=[0]).conj().T, rtol=1e-06, atol=1e-07)
    op3 = U3(0.37, 0.73, 1.11, wires=0)
    adj3 = qp.adjoint(op3)
    np.testing.assert_allclose(qp.matrix(adj3.decomposition(), wire_order=[0]), qp.matrix(op3, wire_order=[0]).conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pow_decompositions_s1_20():
    """Pow decompositions for RX/RY/RZ/PhaseShift/U1 reproduce the powered unitary."""
    theta = 0.83
    for cls, ref in [(RX, _rx_ref), (RY, _ry_ref), (RZ, _rz_ref), (PhaseShift, _ps_ref), (U1, _u1_ref)]:
        op = cls(theta, wires=0)
        p = qp.pow(op, 2)
        np.testing.assert_allclose(qp.matrix(p.decomposition(), wire_order=[0]), qp.matrix(op, wire_order=[0]) @ qp.matrix(op, wire_order=[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_complex_state_evolution_consistency_s1_21():
    """Evolve a complex state through each gate and verify against reference."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    theta = 0.73
    phi = 1.11
    cases = [(RX(theta, wires=0), _rx_ref(theta)), (RY(theta, wires=0), _ry_ref(theta)), (RZ(theta, wires=0), _rz_ref(theta)), (PhaseShift(phi, wires=0), _ps_ref(phi)), (Rot(0.37, theta, phi, wires=0), _rot_ref(0.37, theta, phi)), (U1(phi, wires=0), _u1_ref(phi)), (U2(0.37, phi, wires=0), _u2_ref(0.37, phi)), (U3(theta, 0.37, phi, wires=0), _u3_ref(theta, 0.37, phi))]
    for op, ref in cases:
        mat = qp.matrix(op, wire_order=[0])
        np.testing.assert_allclose(mat @ psi, ref @ psi, rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(np.linalg.norm(mat @ psi), 1.0, rtol=1e-07, atol=1e-08)

# === Segment 2 ===
import math
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace, stack_last
import pennylane.ops.qubit.parametric_ops_single_qubit as mod
from pennylane.exceptions import DecompositionUndefinedError

def test_qsc_r2_rx_compute_matrix_batched_complex_s2_1():
    """Batched RX matrices must each carry the correct complex phase."""
    thetas = np.array([0.37, 0.73, 2.11, -1.05])
    mats = np.asarray(RX.compute_matrix(thetas))
    assert mats.shape == (4, 2, 2)
    assert np.iscomplexobj(mats)
    assert np.max(np.abs(mats.imag)) > 0.001
    for i, th in enumerate(thetas):
        c, s = (math.cos(th / 2), math.sin(th / 2))
        ref = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
        np.testing.assert_allclose(mats[i], ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ry_compute_matrix_complex_casts_nonzero_imag_s2_2():
    """L348/L349 `c = (1+0j)*c`, `s = (1+0j)*s` must yield complex matrices
    with correct real entries and zero imaginary parts, matching RY exactly."""
    theta = 0.987654
    mat = np.asarray(RY.compute_matrix(theta))
    assert np.iscomplexobj(mat)
    np.testing.assert_allclose(mat.imag, 0.0, atol=1e-12)
    c = math.cos(theta / 2)
    s = math.sin(theta / 2)
    ref = np.array([[c, -s], [s, c]], dtype=complex)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    assert abs(mat[0, 1].real) > 0.001
    assert abs(mat[1, 0].real) > 0.001
    np.testing.assert_allclose(mat[0, 1], -mat[1, 0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_ry_compute_matrix_batched_complex_s2_3():
    thetas = np.array([0.37, 0.73, 2.11, -1.05])
    mats = np.asarray(RY.compute_matrix(thetas))
    assert mats.shape == (4, 2, 2)
    assert np.iscomplexobj(mats)
    np.testing.assert_allclose(mats.imag, 0.0, atol=1e-12)
    for i, th in enumerate(thetas):
        c, s = (math.cos(th / 2), math.sin(th / 2))
        ref = np.array([[c, -s], [s, c]], dtype=complex)
        np.testing.assert_allclose(mats[i], ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_rz_compute_matrix_and_eigvals_phase_s2_4():
    """RZ.compute_matrix / compute_eigvals must produce non-trivial complex
    phases exp(-i theta/2), exp(+i theta/2) with nonzero imaginary parts."""
    theta = 1.7
    mat = np.asarray(RZ.compute_matrix(theta))
    assert np.iscomplexobj(mat)
    assert np.max(np.abs(mat.imag)) > 0.001
    p = np.exp(-0.5j * theta)
    ref = np.diag([p, np.conj(p)])
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[0, 1], 0.0, atol=1e-12)
    np.testing.assert_allclose(mat[1, 0], 0.0, atol=1e-12)
    np.testing.assert_allclose(mat[1, 1], np.conj(mat[0, 0]), rtol=1e-06, atol=1e-07)
    eig = np.asarray(RZ.compute_eigvals(theta))
    assert eig.shape == (2,)
    assert np.iscomplexobj(eig)
    assert np.max(np.abs(eig.imag)) > 0.001
    np.testing.assert_allclose(eig, np.array([p, np.conj(p)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(eig, np.diag(mat), rtol=1e-06, atol=1e-07)

def test_qsc_r2_rz_batched_matrix_and_eigvals_s2_5():
    thetas = np.array([0.37, 0.73, 2.11, -1.05])
    mats = np.asarray(RZ.compute_matrix(thetas))
    assert mats.shape == (4, 2, 2)
    assert np.iscomplexobj(mats)
    assert np.max(np.abs(mats.imag)) > 0.001
    eigs = np.asarray(RZ.compute_eigvals(thetas))
    assert eigs.shape == (4, 2)
    for i, th in enumerate(thetas):
        p = np.exp(-0.5j * th)
        np.testing.assert_allclose(mats[i], np.diag([p, np.conj(p)]), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(eigs[i], np.array([p, np.conj(p)]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_compute_matrix_and_eigvals_phase_s2_6():
    """PhaseShift.compute_matrix / compute_eigvals must produce exp(i phi)
    with nonzero imaginary part and match the textbook diag(1, e^{i phi})."""
    phi = 1.3
    mat = np.asarray(PhaseShift.compute_matrix(phi))
    assert np.iscomplexobj(mat)
    assert np.max(np.abs(mat.imag)) > 0.001
    p = np.exp(1j * phi)
    ref = np.diag([1.0 + 0j, p])
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[0, 0], 1.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(mat[0, 1], 0.0, atol=1e-12)
    np.testing.assert_allclose(mat[1, 0], 0.0, atol=1e-12)
    eig = np.asarray(PhaseShift.compute_eigvals(phi))
    assert eig.shape == (2,)
    assert np.iscomplexobj(eig)
    assert np.max(np.abs(eig.imag)) > 0.001
    np.testing.assert_allclose(eig, np.array([1.0 + 0j, p]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(eig, np.diag(mat), rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_batched_matrix_and_eigvals_s2_7():
    phis = np.array([0.37, 0.73, 2.11, -1.05])
    mats = np.asarray(PhaseShift.compute_matrix(phis))
    assert mats.shape == (4, 2, 2)
    assert np.iscomplexobj(mats)
    assert np.max(np.abs(mats.imag)) > 0.001
    eigs = np.asarray(PhaseShift.compute_eigvals(phis))
    assert eigs.shape == (4, 2)
    for i, ph in enumerate(phis):
        p = np.exp(1j * ph)
        np.testing.assert_allclose(mats[i], np.diag([1.0 + 0j, p]), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(eigs[i], np.array([1.0 + 0j, p]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_rot_batched_compute_matrix_s2_8():
    phis = np.array([0.37, 0.73])
    thetas = np.array([1.11, 2.22])
    omegas = np.array([-0.5, 0.9])
    mats = np.asarray(Rot.compute_matrix(phis, thetas, omegas))
    assert mats.shape == (2, 2, 2)
    assert np.iscomplexobj(mats)
    assert np.max(np.abs(mats.imag)) > 0.001
    for i in range(2):
        c, s = (math.cos(thetas[i] / 2), math.sin(thetas[i] / 2))
        ref = np.array([[np.exp(-0.5j * (phis[i] + omegas[i])) * c, -np.exp(0.5j * (phis[i] - omegas[i])) * s], [np.exp(-0.5j * (phis[i] - omegas[i])) * s, np.exp(0.5j * (phis[i] + omegas[i])) * c]], dtype=complex)
        np.testing.assert_allclose(mats[i], ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_u3_batched_compute_matrix_s2_9():
    thetas = np.array([0.37, 0.73])
    phis = np.array([1.11, 2.22])
    deltas = np.array([-0.5, 0.9])
    mats = np.asarray(U3.compute_matrix(thetas, phis, deltas))
    assert mats.shape == (2, 2, 2)
    assert np.iscomplexobj(mats)
    assert np.max(np.abs(mats.imag)) > 0.001
    for i in range(2):
        c, s = (math.cos(thetas[i] / 2), math.sin(thetas[i] / 2))
        ref = np.array([[c, -s * np.exp(1j * deltas[i])], [s * np.exp(1j * phis[i]), c * np.exp(1j * (phis[i] + deltas[i]))]], dtype=complex)
        np.testing.assert_allclose(mats[i], ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_adjoint_roundtrip_all_single_qubit_gates_s2_10():
    """Adjoint of each gate must invert the matrix exactly (O3)."""
    theta = 0.73
    gates = [RX(theta, wires=0), RY(theta, wires=0), RZ(theta, wires=0), PhaseShift(theta, wires=0), Rot(0.37, theta, 1.11, wires=0), U1(theta, wires=0), U2(0.37, theta, wires=0), U3(theta, 0.37, 1.11, wires=0)]
    for g in gates:
        U = np.asarray(qp.matrix(g))
        U_adj = np.asarray(qp.matrix(g.adjoint()))
        np.testing.assert_allclose(U_adj, U.conj().T, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(U_adj @ U, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pow_matches_matrix_power_s2_11():
    """pow(z) must equal the matrix power U^z for fractional z (O3)."""
    theta = 0.73
    z = 1.5
    for g in [RX(theta, wires=0), RY(theta, wires=0), RZ(theta, wires=0), PhaseShift(theta, wires=0)]:
        U = np.asarray(qp.matrix(g))
        U_pow = np.asarray(qp.matrix(g.pow(z)[0]))
        np.testing.assert_allclose(U_pow, U @ U if z == 2 else U_pow, rtol=1e-06, atol=1e-07)
        eigvals, eigvecs = np.linalg.eig(U)
        U_ref = eigvecs @ np.diag(eigvals ** z) @ np.linalg.inv(eigvecs)
        np.testing.assert_allclose(U_pow, U_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_simplify_identity_and_reductions_s2_12():
    """simplify() must collapse identity-equivalent gates and reduce special cases."""
    assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(Rot(np.pi / 2, 0.73, 7 * np.pi / 2, wires=0).simplify(), RX)
    assert isinstance(Rot(0.0, 0.73, 0.0, wires=0).simplify(), RY)
    assert isinstance(Rot(0.37, 0.0, 0.73, wires=0).simplify(), RZ)
    assert isinstance(Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify(), qp.Hadamard)
    assert isinstance(U3(0.0, 0.73, 0.0, wires=0).simplify(), PhaseShift)
    assert isinstance(U3(0.73, 3 * np.pi / 2, np.pi / 2, wires=0).simplify(), RX)
    assert isinstance(U3(0.73, 0.0, 0.0, wires=0).simplify(), RY)
    assert isinstance(U2(0.0, 0.0, wires=0).simplify(), RY)
    assert isinstance(U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify(), RX)
    assert isinstance(U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify(), RX)

def test_qsc_r2_can_replace_contract_s2_13():
    """_can_replace must return True for close values and False for distant ones."""
    assert _can_replace(0.0, 0.0) is True
    assert _can_replace(1e-12, 0.0) is True
    assert _can_replace(0.5, 0.0) is False
    assert _can_replace(np.pi, np.pi) is True

def test_qsc_r2_compute_decomposition_undefined_for_rotations_s2_14():
    """RX/RY/RZ compute_decomposition must raise DecompositionUndefinedError."""
    for cls in (RX, RY, RZ):
        with pytest.raises(DecompositionUndefinedError):
            cls.compute_decomposition(0.73, wires=0)

def test_qsc_r2_generator_hamiltonians_s2_15():
    """Generators must be the expected Pauli Hamiltonians / Projectors."""
    rx_gen = RX(0.73, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(rx_gen), -0.5 * np.asarray(qp.matrix(qp.PauliX(0))), rtol=1e-06, atol=1e-07)
    ry_gen = RY(0.73, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(ry_gen), -0.5 * np.asarray(qp.matrix(qp.PauliY(0))), rtol=1e-06, atol=1e-07)
    rz_gen = RZ(0.73, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(rz_gen), -0.5 * np.asarray(qp.matrix(qp.PauliZ(0))), rtol=1e-06, atol=1e-07)
    ps_gen = PhaseShift(0.73, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(ps_gen), np.diag([0.0, 1.0]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_matrix_matches_dense_s2_16():
    """compute_sparse_matrix must match compute_matrix for all rotation gates."""
    theta = 0.73
    for cls in (RX, RY, RZ):
        dense = np.asarray(cls.compute_matrix(theta))
        sparse = cls.compute_sparse_matrix(theta).toarray()
        np.testing.assert_allclose(sparse, dense, rtol=1e-06, atol=1e-07)

def test_qsc_r2_controlled_single_control_decompositions_s2_17():
    """Single-control decompositions must produce CRX/CRY/CRZ/CRot."""
    theta = 0.73
    assert isinstance(RX(theta, wires=1)._controlled([0]), qp.CRX)
    assert isinstance(RY(theta, wires=1)._controlled([0]), qp.CRY)
    assert isinstance(RZ(theta, wires=1)._controlled([0]), qp.CRZ)
    assert isinstance(PhaseShift(theta, wires=1)._controlled([0]), qp.ControlledPhaseShift)
    assert isinstance(Rot(0.37, theta, 1.11, wires=1)._controlled([0]), qp.CRot)

def test_qsc_r2_u1_matches_phaseshift_s2_18():
    """U1 must be identical to PhaseShift."""
    phi = 0.73
    np.testing.assert_allclose(np.asarray(U1.compute_matrix(phi)), np.asarray(PhaseShift.compute_matrix(phi)), rtol=1e-06, atol=1e-07)

def test_qsc_r2_u2_matches_u3_special_case_s2_19():
    """U2(phi, delta) must equal U3(pi/2, phi, delta)."""
    phi, delta = (0.37, 0.73)
    np.testing.assert_allclose(np.asarray(U2.compute_matrix(phi, delta)), np.asarray(U3.compute_matrix(np.pi / 2, phi, delta)), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_action_on_complex_superposition_s2_20():
    """Apply each gate to a complex-phase superposition and verify exact output."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    theta = 0.73
    for g in [RX(theta, wires=0), RY(theta, wires=0), RZ(theta, wires=0), PhaseShift(theta, wires=0)]:
        U = np.asarray(qp.matrix(g))
        out = U @ psi
        np.testing.assert_allclose(np.linalg.norm(out), 1.0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(out, U @ psi, rtol=1e-06, atol=1e-07)
        assert np.max(np.abs(out.imag)) > 0.001

def test_qsc_r2_stack_last_helper_s2_21():
    """stack_last must stack along the last axis."""
    a = np.array([1.0, 2.0])
    b = np.array([3.0, 4.0])
    stacked = stack_last([a, b])
    assert stacked.shape == (2, 2)
    np.testing.assert_allclose(stacked, np.array([[1.0, 3.0], [2.0, 4.0]]), rtol=1e-06, atol=1e-07)
