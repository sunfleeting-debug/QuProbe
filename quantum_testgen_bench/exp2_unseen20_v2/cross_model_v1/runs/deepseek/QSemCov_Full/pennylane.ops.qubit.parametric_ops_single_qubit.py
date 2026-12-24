# === Segment 0 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
RNG = np.random.default_rng(42)
ANGLES = [0.0, 0.37, -1.2, np.pi / 2, np.pi, 2.5 * np.pi, 7.1]

def _is_unitary(mat, atol=1e-08):
    mat = np.asarray(mat)
    return np.allclose(mat @ mat.conj().T, np.eye(mat.shape[-1]), atol=atol)

def _assert_matrices_close(a, b, atol=1e-08):
    assert np.allclose(np.asarray(a), np.asarray(b), atol=atol)

def test_can_replace_true_for_close_values_s0_1():
    assert _can_replace(0.0, 0.0)
    assert _can_replace(1e-12, 0.0)
    assert _can_replace(np.pi, np.pi + 1e-13)

def test_can_replace_false_for_different_values_s0_2():
    assert not _can_replace(0.5, 0.0)
    assert not _can_replace(np.pi / 2, np.pi)

@pytest.mark.parametrize('theta', ANGLES)
def test_rx_matrix_matches_analytic_formula_s0_3(theta):
    mat = RX.compute_matrix(theta)
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
    _assert_matrices_close(mat, expected)
    assert _is_unitary(mat)

def test_rx_matrix_batched_s0_4():
    thetas = np.array([0.1, 0.7, 2.3])
    mats = RX.compute_matrix(thetas)
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        _assert_matrices_close(mats[i], RX.compute_matrix(t))

def test_rx_sparse_matrix_matches_dense_s0_5():
    theta = 1.234
    dense = RX.compute_matrix(theta)
    sparse = RX.compute_sparse_matrix(theta)
    assert sp.sparse.issparse(sparse)
    _assert_matrices_close(sparse.toarray(), dense)
    csc = RX.compute_sparse_matrix(theta, format='csc')
    assert csc.format == 'csc'
    _assert_matrices_close(csc.toarray(), dense)

def test_rx_generator_is_minus_half_pauli_x_s0_6():
    op = RX(0.5, wires=0)
    gen = op.generator()
    expected = qp.Hamiltonian([-0.5], [qp.PauliX(0)])
    _assert_matrices_close(qp.matrix(gen), qp.matrix(expected))

def test_rx_adjoint_and_pow_s0_7():
    op = RX(0.7, wires=1)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    assert adj.data[0] == pytest.approx(-0.7)
    assert adj.wires == op.wires
    _assert_matrices_close(qp.matrix(adj), qp.matrix(op).conj().T)
    p = op.pow(2.5)
    assert len(p) == 1 and isinstance(p[0], RX)
    assert p[0].data[0] == pytest.approx(0.7 * 2.5)

def test_rx_controlled_returns_crx_s0_8():
    op = RX(0.4, wires=1)
    ctrl = op._controlled(qp.wires.Wires([0]))
    assert isinstance(ctrl, qp.CRX)
    assert ctrl.wires.tolist() == [0, 1]
    assert ctrl.data[0] == pytest.approx(0.4)

def test_rx_simplify_identity_and_modulo_s0_9():
    ident = RX(4 * np.pi, wires=0).simplify()
    assert isinstance(ident, qp.Identity)
    assert ident.wires.tolist() == [0]
    simplified = RX(2 * np.pi + 0.3, wires=0).simplify()
    assert isinstance(simplified, RX)
    assert simplified.data[0] == pytest.approx((2 * np.pi + 0.3) % (4 * np.pi))

def test_rx_single_qubit_rot_angles_s0_10():
    theta = 0.9
    angles = RX(theta, wires=0).single_qubit_rot_angles()
    assert len(angles) == 3
    assert angles[0] == pytest.approx(np.pi / 2)
    assert angles[1] == pytest.approx(theta)
    assert angles[2] == pytest.approx(-np.pi / 2)

def test_rx_decomposition_undefined_static_s0_11():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)

def test_rx_metadata_s0_12():
    op = RX(0.3, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 1
    assert op.ndim_params == (0,)
    assert op.basis == 'X'
    assert op.grad_method == 'A'
    assert op.parameter_frequencies == [(1,)]
    assert op.resource_params == {}
    assert op.has_decomposition is False

@pytest.mark.parametrize('theta', ANGLES)
def test_ry_matrix_matches_analytic_formula_s0_13(theta):
    mat = RY.compute_matrix(theta)
    expected = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
    _assert_matrices_close(mat, expected)
    assert _is_unitary(mat)

def test_ry_matrix_batched_s0_14():
    thetas = np.array([0.2, 1.1, -0.5])
    mats = RY.compute_matrix(thetas)
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        _assert_matrices_close(mats[i], RY.compute_matrix(t))

def test_ry_sparse_matrix_matches_dense_s0_15():
    theta = -0.77
    dense = RY.compute_matrix(theta)
    sparse = RY.compute_sparse_matrix(theta)
    _assert_matrices_close(sparse.toarray(), dense)
    assert RY.compute_sparse_matrix(theta, format='coo').format == 'coo'

def test_ry_generator_is_minus_half_pauli_y_s0_16():
    op = RY(0.5, wires=0)
    gen = op.generator()
    expected = qp.Hamiltonian([-0.5], [qp.PauliY(0)])
    _assert_matrices_close(qp.matrix(gen), qp.matrix(expected))

def test_ry_adjoint_pow_controlled_s0_17():
    op = RY(1.1, wires=2)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    assert adj.data[0] == pytest.approx(-1.1)
    _assert_matrices_close(qp.matrix(adj), qp.matrix(op).conj().T)
    p = op.pow(3)
    assert isinstance(p[0], RY)
    assert p[0].data[0] == pytest.approx(3.3)
    ctrl = op._controlled(qp.wires.Wires([0]))
    assert isinstance(ctrl, qp.CRY)
    assert ctrl.wires.tolist() == [0, 2]

def test_ry_simplify_and_rot_angles_s0_18():
    assert isinstance(RY(4 * np.pi, wires=0).simplify(), qp.Identity)
    s = RY(0.4 + 4 * np.pi, wires=0).simplify()
    assert isinstance(s, RY)
    assert s.data[0] == pytest.approx(0.4)
    angles = RY(0.6, wires=0).single_qubit_rot_angles()
    assert angles == [0.0, 0.6, 0.0]

def test_ry_decomposition_undefined_static_s0_19():
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)

@pytest.mark.parametrize('theta', ANGLES)
def test_rz_matrix_and_eigvals_s0_20(theta):
    mat = RZ.compute_matrix(theta)
    expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    _assert_matrices_close(mat, expected)
    assert _is_unitary(mat)
    eig = RZ.compute_eigvals(theta)
    _assert_matrices_close(eig, np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)]))
    _assert_matrices_close(np.diag(eig), mat)

def test_rz_batched_matrix_and_eigvals_s0_21():
    thetas = np.array([0.1, 0.9, -2.0])
    mats = RZ.compute_matrix(thetas)
    assert mats.shape == (3, 2, 2)
    eigs = RZ.compute_eigvals(thetas)
    assert eigs.shape == (3, 2)
    for i, t in enumerate(thetas):
        _assert_matrices_close(mats[i], RZ.compute_matrix(t))
        _assert_matrices_close(eigs[i], RZ.compute_eigvals(t))

def test_rz_sparse_matrix_matches_dense_s0_22():
    theta = 1.7
    dense = RZ.compute_matrix(theta)
    sparse = RZ.compute_sparse_matrix(theta)
    _assert_matrices_close(sparse.toarray(), dense)

def test_rz_generator_is_minus_half_pauli_z_s0_23():
    op = RZ(0.5, wires=0)
    gen = op.generator()
    expected = qp.Hamiltonian([-0.5], [qp.PauliZ(0)])
    _assert_matrices_close(qp.matrix(gen), qp.matrix(expected))

def test_rz_adjoint_pow_controlled_s0_24():
    op = RZ(0.8, wires=1)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    assert adj.data[0] == pytest.approx(-0.8)
    _assert_matrices_close(qp.matrix(adj), qp.matrix(op).conj().T)
    p = op.pow(0.5)
    assert isinstance(p[0], RZ)
    assert p[0].data[0] == pytest.approx(0.4)
    ctrl = op._controlled(qp.wires.Wires([0]))
    assert isinstance(ctrl, qp.CRZ)
    assert ctrl.wires.tolist() == [0, 1]

def test_rz_simplify_and_rot_angles_s0_25():
    assert isinstance(RZ(4 * np.pi, wires=0).simplify(), qp.Identity)
    s = RZ(0.25 + 4 * np.pi, wires=0).simplify()
    assert isinstance(s, RZ)
    assert s.data[0] == pytest.approx(0.25)
    angles = RZ(0.3, wires=0).single_qubit_rot_angles()
    assert angles == [0.3, 0.0, 0.0]

def test_rz_decomposition_undefined_static_s0_26():
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

@pytest.mark.parametrize('phi', ANGLES)
def test_phaseshift_matrix_and_eigvals_s0_27(phi):
    mat = PhaseShift.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * phi)])
    _assert_matrices_close(mat, expected)
    assert _is_unitary(mat)
    eig = PhaseShift.compute_eigvals(phi)
    _assert_matrices_close(eig, np.array([1.0, np.exp(1j * phi)]))

def test_phaseshift_batched_s0_28():
    phis = np.array([0.0, 0.5, 2.0])
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (3, 2, 2)
    eigs = PhaseShift.compute_eigvals(phis)
    assert eigs.shape == (3, 2)
    for i, p in enumerate(phis):
        _assert_matrices_close(mats[i], PhaseShift.compute_matrix(p))
        _assert_matrices_close(eigs[i], PhaseShift.compute_eigvals(p))

def test_phaseshift_generator_is_projector_s0_29():
    op = PhaseShift(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)
    _assert_matrices_close(qp.matrix(gen), np.diag([0.0, 1.0]))

def test_phaseshift_adjoint_pow_controlled_s0_30():
    op = PhaseShift(0.6, wires=1)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    assert adj.data[0] == pytest.approx(-0.6)
    _assert_matrices_close(qp.matrix(adj), qp.matrix(op).conj().T)
    p = op.pow(2)
    assert isinstance(p[0], PhaseShift)
    assert p[0].data[0] == pytest.approx(1.2)
    ctrl = op._controlled(qp.wires.Wires([0]))
    assert isinstance(ctrl, qp.ControlledPhaseShift)
    assert ctrl.wires.tolist() == [0, 1]

def test_phaseshift_simplify_and_rot_angles_s0_31():
    assert isinstance(PhaseShift(2 * np.pi, wires=0).simplify(), qp.Identity)
    s = PhaseShift(0.3 + 2 * np.pi, wires=0).simplify()
    assert isinstance(s, PhaseShift)
    assert s.data[0] == pytest.approx(0.3)
    angles = PhaseShift(0.4, wires=0).single_qubit_rot_angles()
    assert angles == [0.4, 0.0, 0.0]

def test_phaseshift_label_uses_rphi_s0_32():
    op = PhaseShift(0.5, wires=0)
    assert op.label().startswith('Rϕ')

def test_phaseshift_metadata_s0_33():
    op = PhaseShift(0.2, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 1
    assert op.ndim_params == (0,)
    assert op.basis == 'Z'
    assert op.grad_method == 'A'
    assert op.parameter_frequencies == [(1,)]
    assert op.resource_params == {}

def test_rot_matrix_batched_s0_34():
    phis = np.array([0.1, 0.5])
    thetas = np.array([0.2, 0.7])
    omegas = np.array([0.3, 0.9])
    mats = Rot.compute_matrix(phis, thetas, omegas)
    assert mats.shape == (2, 2, 2)
    for i in range(2):
        _assert_matrices_close(mats[i], Rot.compute_matrix(phis[i], thetas[i], omegas[i]))

def test_rot_adjoint_and_controlled_s0_35():
    op = Rot(0.3, 0.5, 0.7, wires=1)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    assert adj.parameters == [-0.7, -0.5, -0.3]
    _assert_matrices_close(qp.matrix(adj), qp.matrix(op).conj().T)
    ctrl = op._controlled(qp.wires.Wires([0]))
    assert isinstance(ctrl, qp.CRot)
    assert ctrl.wires.tolist() == [0, 1]

def test_rot_metadata_s0_36():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 3
    assert op.ndim_params == (0, 0, 0)
    assert op.grad_method == 'A'
    assert op.parameter_frequencies == [(1,), (1,), (1,)]
    assert op.resource_params == {}

@pytest.mark.parametrize('phi', ANGLES)
def test_u1_matrix_matches_phaseshift_s0_37(phi):
    mat = U1.compute_matrix(phi)
    _assert_matrices_close(mat, PhaseShift.compute_matrix(phi))
    assert _is_unitary(mat)

def test_u1_batched_matrix_s0_38():
    phis = np.array([0.0, 0.4, 1.9])
    mats = U1.compute_matrix(phis)
    assert mats.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        _assert_matrices_close(mats[i], U1.compute_matrix(p))

def test_u1_generator_and_decomposition_s0_39():
    op = U1(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)
    _assert_matrices_close(qp.matrix(gen), np.diag([0.0, 1.0]))
    decomp = U1.compute_decomposition(0.5, wires=0)
    assert len(decomp) == 1 and isinstance(decomp[0], PhaseShift)
    _assert_matrices_close(qp.matrix(decomp[0]), U1.compute_matrix(0.5))

def test_u1_adjoint_pow_simplify_s0_40():
    op = U1(0.7, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    assert adj.data[0] == pytest.approx(-0.7)
    _assert_matrices_close(qp.matrix(adj), qp.matrix(op).conj().T)
    p = op.pow(2)
    assert isinstance(p[0], U1)
    assert p[0].data[0] == pytest.approx(1.4)
    assert isinstance(U1(2 * np.pi, wires=0).simplify(), qp.Identity)
    s = U1(0.2 + 2 * np.pi, wires=0).simplify()
    assert isinstance(s, U1)
    assert s.data[0] == pytest.approx(0.2)

def test_u1_metadata_s0_41():
    op = U1(0.1, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 1
    assert op.ndim_params == (0,)
    assert op.grad_method == 'A'
    assert op.parameter_frequencies == [(1,)]
    assert op.resource_params == {}

@pytest.mark.parametrize('phi,delta', [(0.0, 0.0), (0.3, 1.1), (np.pi, -np.pi / 2)])
def test_u2_matrix_matches_analytic_formula_s0_42(phi, delta):
    mat = U2.compute_matrix(phi, delta)
    expected = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    _assert_matrices_close(mat, expected)
    assert _is_unitary(mat)

def test_u2_batched_matrix_s0_43():
    phis = np.array([0.1, 0.6])
    deltas = np.array([0.2, 0.9])
    mats = U2.compute_matrix(phis, deltas)
    assert mats.shape == (2, 2, 2)
    for i in range(2):
        _assert_matrices_close(mats[i], U2.compute_matrix(phis[i], deltas[i]))

def test_u2_adjoint_is_inverse_s0_44():
    phi, delta = (0.4, 1.3)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    _assert_matrices_close(qp.matrix(adj), qp.matrix(op).conj().T)
    _assert_matrices_close(qp.matrix(adj) @ qp.matrix(op), np.eye(2))

def test_u2_metadata_s0_45():
    op = U2(0.1, 0.2, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 2
    assert op.ndim_params == (0, 0)
    assert op.grad_method == 'A'
    assert op.parameter_frequencies == [(1,), (1,)]
    assert op.resource_params == {}

@pytest.mark.parametrize('theta,phi,delta', [(0.0, 0.0, 0.0), (0.5, 0.3, 1.1), (np.pi, -np.pi / 2, np.pi / 4)])
def test_u3_matrix_matches_analytic_formula_s0_46(theta, phi, delta):
    mat = U3.compute_matrix(theta, phi, delta)
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    _assert_matrices_close(mat, expected)
    assert _is_unitary(mat)

def test_u3_batched_matrix_s0_47():
    thetas = np.array([0.1, 0.8])
    phis = np.array([0.2, 0.5])
    deltas = np.array([0.3, 0.9])
    mats = U3.compute_matrix(thetas, phis, deltas)
    assert mats.shape == (2, 2, 2)
    for i in range(2):
        _assert_matrices_close(mats[i], U3.compute_matrix(thetas[i], phis[i], deltas[i]))

def test_u3_adjoint_is_inverse_s0_48():
    theta, phi, delta = (0.7, 0.4, 1.2)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    _assert_matrices_close(qp.matrix(adj), qp.matrix(op).conj().T)
    _assert_matrices_close(qp.matrix(adj) @ qp.matrix(op), np.eye(2))

def test_u3_simplify_branches_s0_49():
    assert isinstance(U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    ps = U3(0.0, 0.5, 0.0, wires=0).simplify()
    assert isinstance(ps, PhaseShift)
    assert ps.data[0] == pytest.approx(0.5)
    _assert_matrices_close(qp.matrix(ps), U3.compute_matrix(0.0, 0.5, 0.0))
    rx = U3(0.6, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(rx, RX)
    assert rx.data[0] == pytest.approx(0.6)
    _assert_matrices_close(qp.matrix(rx), U3.compute_matrix(0.6, 3 * np.pi / 2, np.pi / 2))
    ry = U3(0.6, 0.0, 0.0, wires=0).simplify()
    assert isinstance(ry, RY)
    assert ry.data[0] == pytest.approx(0.6)
    _assert_matrices_close(qp.matrix(ry), U3.compute_matrix(0.6, 0.0, 0.0))
    generic = U3(0.3, 0.4, 0.5, wires=0).simplify()
    assert isinstance(generic, U3)
    assert generic.parameters == pytest.approx([0.3, 0.4, 0.5])

def test_u3_metadata_s0_50():
    op = U3(0.1, 0.2, 0.3, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 3
    assert op.ndim_params == (0, 0, 0)
    assert op.grad_method == 'A'
    assert op.parameter_frequencies == [(1,), (1,), (1,)]
    assert op.resource_params == {}

def test_state_evolution_norm_conservation_s0_51():
    rng = np.random.default_rng(42)
    state = rng.normal(size=2) + 1j * rng.normal(size=2)
    state /= np.linalg.norm(state)
    for mat in [RX.compute_matrix(0.7), RY.compute_matrix(-0.4), RZ.compute_matrix(1.3), PhaseShift.compute_matrix(0.9), Rot.compute_matrix(0.2, 0.5, 0.8), U1.compute_matrix(0.6), U2.compute_matrix(0.3, 0.7), U3.compute_matrix(0.4, 0.2, 0.9)]:
        out = mat @ state
        assert np.isclose(np.linalg.norm(out), 1.0, atol=1e-08)

def test_adjoint_composition_is_identity_for_all_gates_s0_52():
    ops = [RX(0.5, wires=0), RY(0.5, wires=0), RZ(0.5, wires=0), PhaseShift(0.5, wires=0), Rot(0.2, 0.3, 0.4, wires=0), U1(0.5, wires=0), U2(0.2, 0.3, wires=0), U3(0.2, 0.3, 0.4, wires=0)]
    for op in ops:
        prod = qp.matrix(op.adjoint()) @ qp.matrix(op)
        _assert_matrices_close(prod, np.eye(2))

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot

def _is_unitary_s1(mat, atol=1e-08):
    mat = np.asarray(mat)
    return np.allclose(mat @ mat.conj().T, np.eye(mat.shape[-1]), atol=atol)

def _assert_matrices_close_s1(a, b, atol=1e-08):
    assert np.allclose(np.asarray(a), np.asarray(b), atol=atol)

@pytest.mark.parametrize('phi,theta,omega', [(0.1, 0.2, 0.3), (np.pi / 2, np.pi, -np.pi / 3), (1.7, -0.4, 2.2)])
def test_rot_matrix_matches_rz_ry_rz_s1_1(phi, theta, omega):
    mat = Rot.compute_matrix(phi, theta, omega)
    assert _is_unitary_s1(mat)
    expected = qp.matrix(RZ(omega, wires=0)) @ qp.matrix(RY(theta, wires=0)) @ qp.matrix(RZ(phi, wires=0))
    _assert_matrices_close_s1(mat, expected)

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U2, _can_replace
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def _is_unitary_s2(mat, atol=1e-08):
    mat = np.asarray(mat)
    return np.allclose(mat @ mat.conj().T, np.eye(mat.shape[-1]), atol=atol)

def _assert_matrices_close_s2(a, b, atol=1e-08):
    assert np.allclose(np.asarray(a), np.asarray(b), atol=atol)

def test_rot_simplify_identity_s2_1():
    """All three angles zero (mod 4*pi) -> Identity."""
    op = Rot(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == qp.wires.Wires([0])
    _assert_matrices_close_s2(simplified.matrix(), np.eye(2))

def test_rot_simplify_identity_mod_4pi_s2_2():
    """Angles that are multiples of 4*pi also simplify to Identity."""
    op = Rot(4 * np.pi, 8 * np.pi, -4 * np.pi, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == qp.wires.Wires([1])

def test_rot_simplify_rx_s2_3():
    """phi=pi/2, omega=7*pi/2 -> RX(theta)."""
    theta = 0.73
    op = Rot(np.pi / 2, theta, 7 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert simplified.wires == qp.wires.Wires([0])
    assert np.isclose(simplified.data[0], theta)
    _assert_matrices_close_s2(simplified.matrix(), RX.compute_matrix(theta))
    _assert_matrices_close_s2(simplified.matrix(), op.matrix())

def test_rot_simplify_ry_s2_4():
    """phi=0, omega=0 -> RY(theta)."""
    theta = 1.23
    op = Rot(0.0, theta, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.isclose(simplified.data[0], theta)
    _assert_matrices_close_s2(simplified.matrix(), RY.compute_matrix(theta))
    _assert_matrices_close_s2(simplified.matrix(), op.matrix())

def test_rot_simplify_rz_s2_5():
    """theta=0 -> RZ(phi + omega)."""
    phi, omega = (0.4, 0.9)
    op = Rot(phi, 0.0, omega, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    assert np.isclose(simplified.data[0], (phi + omega) % (4 * np.pi))
    _assert_matrices_close_s2(simplified.matrix(), RZ.compute_matrix(phi + omega))
    _assert_matrices_close_s2(simplified.matrix(), op.matrix())

def test_rot_simplify_general_returns_rot_s2_6():
    """A generic Rot does not simplify and returns a Rot with reduced angles."""
    phi, theta, omega = (0.3, 0.7, 1.1)
    op = Rot(phi, theta, omega, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Rot)
    assert not isinstance(simplified, (RX, RY, RZ, Hadamard, qp.Identity))
    assert np.allclose(simplified.data, [phi, theta, omega])
    _assert_matrices_close_s2(simplified.matrix(), op.matrix())

def test_rot_simplify_general_reduces_angles_mod_4pi_s2_7():
    """Generic Rot angles are reduced modulo 4*pi."""
    phi, theta, omega = (0.3 + 4 * np.pi, 0.7 + 8 * np.pi, 1.1 - 4 * np.pi)
    op = Rot(phi, theta, omega, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Rot)
    assert np.allclose(simplified.data, [0.3, 0.7, 1.1])
    _assert_matrices_close_s2(simplified.matrix(), op.matrix())

def test_u2_simplify_ry_s2_8():
    """delta=0, phi=0 -> RY(pi/2)."""
    op = U2(0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.isclose(simplified.data[0], np.pi / 2)
    _assert_matrices_close_s2(simplified.matrix(), RY.compute_matrix(np.pi / 2))
    _assert_matrices_close_s2(simplified.matrix(), op.matrix())

def test_u2_simplify_ry_mod_2pi_s2_9():
    """delta=2*pi, phi=2*pi -> RY(pi/2)."""
    op = U2(2 * np.pi, 2 * np.pi, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.isclose(simplified.data[0], np.pi / 2)
    _assert_matrices_close_s2(simplified.matrix(), op.matrix())

def test_u2_simplify_rx_pi_over_2_s2_10():
    """delta=pi/2, phi=3*pi/2 -> RX(pi/2)."""
    op = U2(3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.isclose(simplified.data[0], np.pi / 2)
    _assert_matrices_close_s2(simplified.matrix(), RX.compute_matrix(np.pi / 2))
    _assert_matrices_close_s2(simplified.matrix(), op.matrix())

def test_u2_simplify_general_returns_u2_s2_11():
    """A generic U2 does not simplify and returns U2 with reduced angles."""
    phi, delta = (0.4, 1.3)
    op = U2(phi, delta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U2)
    assert not isinstance(simplified, (RX, RY))
    assert np.allclose(simplified.data, [phi, delta])
    _assert_matrices_close_s2(simplified.matrix(), op.matrix())

def test_u2_simplify_general_reduces_angles_mod_2pi_s2_12():
    """Generic U2 angles are reduced modulo 2*pi."""
    phi, delta = (0.4 + 2 * np.pi, 1.3 + 4 * np.pi)
    op = U2(phi, delta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U2)
    assert np.allclose(simplified.data, [0.4, 1.3])
    _assert_matrices_close_s2(simplified.matrix(), op.matrix())

@pytest.mark.parametrize('phi', [0.0, 0.37, -1.2, np.pi / 2, np.pi, 2.5 * np.pi, 7.1])
def test_phase_shift_compute_matrix_scalar_s2_13(phi):
    """Scalar phase shift produces diag(1, exp(i*phi))."""
    mat = PhaseShift.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * phi)])
    _assert_matrices_close_s2(mat, expected)
    assert _is_unitary_s2(mat)
    assert np.isclose(np.linalg.det(mat), np.exp(1j * phi))

def test_phase_shift_compute_matrix_batched_s2_14():
    """Batched phase shift produces a stack of diagonal matrices."""
    phis = np.array([0.0, 0.5, -1.3, np.pi])
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (4, 2, 2)
    for i, phi in enumerate(phis):
        expected = np.diag([1.0, np.exp(1j * phi)])
        _assert_matrices_close_s2(mats[i], expected)
        assert _is_unitary_s2(mats[i])

def test_phase_shift_matrix_matches_compute_matrix_s2_15():
    """Instance matrix matches the static compute_matrix for scalar input."""
    phi = 1.234
    op = PhaseShift(phi, wires=0)
    _assert_matrices_close_s2(op.matrix(), PhaseShift.compute_matrix(phi))
    _assert_matrices_close_s2(op.matrix(), np.diag([1.0, np.exp(1j * phi)]))

def test_phase_shift_compute_matrix_interface_agnostic_s2_16():
    """compute_matrix works with numpy arrays and python floats consistently."""
    phi = 0.9
    mat_float = PhaseShift.compute_matrix(phi)
    mat_array = PhaseShift.compute_matrix(np.array(phi))
    _assert_matrices_close_s2(mat_float, mat_array)
    _assert_matrices_close_s2(mat_float, np.diag([1.0, np.exp(1j * phi)]))

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U2, _can_replace
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def _is_unitary_s3(mat, atol=1e-08):
    mat = np.asarray(mat)
    return np.allclose(mat @ mat.conj().T, np.eye(mat.shape[-1]), atol=atol)

def _assert_matrices_close_s3(a, b, atol=1e-08):
    assert np.allclose(np.asarray(a), np.asarray(b), atol=atol)

def test_rot_simplify_identity_s3_1():
    """All three angles zero (mod 4*pi) -> Identity."""
    op = Rot(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == qp.wires.Wires([0])
    _assert_matrices_close_s3(simplified.matrix(), np.eye(2))

def test_rot_simplify_identity_mod_4pi_s3_2():
    """Angles that are multiples of 4*pi also simplify to Identity."""
    op = Rot(4 * np.pi, 8 * np.pi, -4 * np.pi, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == qp.wires.Wires([1])

def test_rot_simplify_rx_s3_3():
    """phi=pi/2, omega=7*pi/2 -> RX(theta)."""
    theta = 0.73
    op = Rot(np.pi / 2, theta, 7 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert simplified.wires == qp.wires.Wires([0])
    assert np.isclose(simplified.data[0], theta)
    _assert_matrices_close_s3(simplified.matrix(), RX.compute_matrix(theta))
    _assert_matrices_close_s3(simplified.matrix(), op.matrix())

def test_rot_simplify_rx_equivalent_angles_s3_4():
    """phi=pi/2 + 4*pi, omega=7*pi/2 + 4*pi still simplifies to RX."""
    theta = -1.1
    op = Rot(np.pi / 2 + 4 * np.pi, theta, 7 * np.pi / 2 + 4 * np.pi, wires=2)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.isclose(simplified.data[0], theta % (4 * np.pi))
    _assert_matrices_close_s3(simplified.matrix(), op.matrix())

def test_rot_simplify_ry_s3_5():
    """phi=0, omega=0 -> RY(theta)."""
    theta = 1.23
    op = Rot(0.0, theta, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.isclose(simplified.data[0], theta)
    _assert_matrices_close_s3(simplified.matrix(), RY.compute_matrix(theta))
    _assert_matrices_close_s3(simplified.matrix(), op.matrix())

def test_rot_simplify_rz_s3_6():
    """theta=0 -> RZ(phi + omega)."""
    phi, omega = (0.4, 0.9)
    op = Rot(phi, 0.0, omega, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    assert np.isclose(simplified.data[0], (phi + omega) % (4 * np.pi))
    _assert_matrices_close_s3(simplified.matrix(), RZ.compute_matrix(phi + omega))
    _assert_matrices_close_s3(simplified.matrix(), op.matrix())

def test_rot_simplify_hadamard_s3_7():
    """phi=pi, theta=pi/2, omega=0 -> Hadamard."""
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Hadamard)
    assert simplified.wires == qp.wires.Wires([0])
    _assert_matrices_close_s3(simplified.matrix(), Hadamard.compute_matrix())
    assert np.allclose(np.abs(np.trace(simplified.matrix().conj().T @ op.matrix())), 2.0, atol=1e-08)

def test_rot_simplify_general_returns_rot_s3_8():
    """A generic Rot does not simplify and returns a Rot with reduced angles."""
    phi, theta, omega = (0.3, 0.7, 1.1)
    op = Rot(phi, theta, omega, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Rot)
    assert not isinstance(simplified, (RX, RY, RZ, Hadamard, qp.Identity))
    assert np.allclose(simplified.data, [phi, theta, omega])
    _assert_matrices_close_s3(simplified.matrix(), op.matrix())

def test_rot_simplify_general_reduces_angles_mod_4pi_s3_9():
    """Generic Rot angles are reduced modulo 4*pi."""
    phi, theta, omega = (0.3 + 4 * np.pi, 0.7 + 8 * np.pi, 1.1 - 4 * np.pi)
    op = Rot(phi, theta, omega, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Rot)
    assert np.allclose(simplified.data, [0.3, 0.7, 1.1])
    _assert_matrices_close_s3(simplified.matrix(), op.matrix())

def test_u2_simplify_ry_s3_10():
    """delta=0, phi=0 -> RY(pi/2)."""
    op = U2(0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.isclose(simplified.data[0], np.pi / 2)
    _assert_matrices_close_s3(simplified.matrix(), RY.compute_matrix(np.pi / 2))
    _assert_matrices_close_s3(simplified.matrix(), op.matrix())

def test_u2_simplify_ry_mod_2pi_s3_11():
    """delta=2*pi, phi=2*pi -> RY(pi/2)."""
    op = U2(2 * np.pi, 2 * np.pi, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.isclose(simplified.data[0], np.pi / 2)
    _assert_matrices_close_s3(simplified.matrix(), op.matrix())

def test_u2_simplify_rx_pi_over_2_s3_12():
    """delta=pi/2, phi=3*pi/2 -> RX(pi/2)."""
    op = U2(3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.isclose(simplified.data[0], np.pi / 2)
    _assert_matrices_close_s3(simplified.matrix(), RX.compute_matrix(np.pi / 2))
    _assert_matrices_close_s3(simplified.matrix(), op.matrix())

def test_u2_simplify_general_returns_u2_s3_13():
    """A generic U2 does not simplify and returns U2 with reduced angles."""
    phi, delta = (0.4, 1.3)
    op = U2(phi, delta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U2)
    assert not isinstance(simplified, (RX, RY))
    assert np.allclose(simplified.data, [phi, delta])
    _assert_matrices_close_s3(simplified.matrix(), op.matrix())

def test_u2_simplify_general_reduces_angles_mod_2pi_s3_14():
    """Generic U2 angles are reduced modulo 2*pi."""
    phi, delta = (0.4 + 2 * np.pi, 1.3 + 4 * np.pi)
    op = U2(phi, delta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U2)
    assert np.allclose(simplified.data, [0.4, 1.3])
    _assert_matrices_close_s3(simplified.matrix(), op.matrix())

@pytest.mark.parametrize('phi', [0.0, 0.37, -1.2, np.pi / 2, np.pi, 2.5 * np.pi, 7.1])
def test_phase_shift_compute_matrix_scalar_s3_15(phi):
    """Scalar phase shift produces diag(1, exp(i*phi))."""
    mat = PhaseShift.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * phi)])
    _assert_matrices_close_s3(mat, expected)
    assert _is_unitary_s3(mat)
    assert np.isclose(np.linalg.det(mat), np.exp(1j * phi))

def test_phase_shift_compute_matrix_batched_s3_16():
    """Batched phase shift produces a stack of diagonal matrices."""
    phis = np.array([0.0, 0.5, -1.3, np.pi])
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (4, 2, 2)
    for i, phi in enumerate(phis):
        expected = np.diag([1.0, np.exp(1j * phi)])
        _assert_matrices_close_s3(mats[i], expected)
        assert _is_unitary_s3(mats[i])

def test_phase_shift_matrix_matches_compute_matrix_s3_17():
    """Instance matrix matches the static compute_matrix for scalar input."""
    phi = 1.234
    op = PhaseShift(phi, wires=0)
    _assert_matrices_close_s3(op.matrix(), PhaseShift.compute_matrix(phi))
    _assert_matrices_close_s3(op.matrix(), np.diag([1.0, np.exp(1j * phi)]))

def test_phase_shift_compute_matrix_interface_agnostic_s3_18():
    """compute_matrix works with numpy arrays and python floats consistently."""
    phi = 0.9
    mat_float = PhaseShift.compute_matrix(phi)
    mat_array = PhaseShift.compute_matrix(np.array(phi))
    _assert_matrices_close_s3(mat_float, mat_array)
    _assert_matrices_close_s3(mat_float, np.diag([1.0, np.exp(1j * phi)]))

# === Segment 4 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
RNG = np.random.default_rng(42)
ANGLES = [0.0, 0.37, -1.2, np.pi / 2, np.pi, 2.5 * np.pi, 7.1]

def _is_unitary_s4(mat, atol=1e-08):
    mat = np.asarray(mat)
    return np.allclose(mat @ mat.conj().T, np.eye(mat.shape[-1]), atol=atol)

def _assert_matrices_close_s4(a, b, atol=1e-08):
    assert np.allclose(np.asarray(a), np.asarray(b), atol=atol)

@pytest.mark.parametrize('phi', ANGLES)
def test_phaseshift_compute_matrix_scalar_matches_diag_s4_1(phi):
    """Scalar phase shift produces diag(1, exp(i*phi)) exactly."""
    mat = PhaseShift.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * phi)])
    _assert_matrices_close_s4(mat, expected)
    assert _is_unitary_s4(mat)
    assert np.isclose(np.linalg.det(mat), np.exp(1j * phi), atol=1e-08)

def test_phaseshift_compute_matrix_scalar_zero_is_identity_s4_2():
    mat = PhaseShift.compute_matrix(0.0)
    _assert_matrices_close_s4(mat, np.eye(2))

def test_phaseshift_compute_matrix_scalar_pi_is_pauli_z_s4_3():
    mat = PhaseShift.compute_matrix(np.pi)
    _assert_matrices_close_s4(mat, np.diag([1.0, -1.0]))

def test_phaseshift_compute_matrix_batched_shape_and_values_s4_4():
    """Batched (vector) phi produces a stack of 2x2 matrices with correct entries."""
    phis = np.array([0.0, 0.5, np.pi, -1.3])
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (4, 2, 2)
    for i, phi in enumerate(phis):
        expected = np.diag([1.0, np.exp(1j * phi)])
        _assert_matrices_close_s4(mats[i], expected)
        assert _is_unitary_s4(mats[i])

def test_phaseshift_compute_matrix_batched_offdiagonals_zero_s4_5():
    phis = np.array([0.2, 1.1, 2.7])
    mats = PhaseShift.compute_matrix(phis)
    assert np.allclose(mats[:, 0, 1], 0.0)
    assert np.allclose(mats[:, 1, 0], 0.0)
    assert np.allclose(mats[:, 0, 0], 1.0)
    assert np.allclose(mats[:, 1, 1], np.exp(1j * phis))

def test_phaseshift_matrix_method_matches_compute_matrix_s4_6():
    phi = 0.73
    op = PhaseShift(phi, wires=0)
    _assert_matrices_close_s4(op.matrix(), PhaseShift.compute_matrix(phi))

def test_phaseshift_compute_matrix_interface_override_tensorflow_s4_7(monkeypatch):
    """Exercise the tensorflow branch by faking the interface and math helpers."""
    phi = 0.4
    p = np.exp(1j * phi)
    ones = np.ones_like(p)
    zeros = np.zeros_like(p)
    monkeypatch.setattr(qp.math, 'get_interface', lambda *args, **kwargs: 'tensorflow')
    monkeypatch.setattr(qp.math, 'exp', lambda x: np.exp(x))
    monkeypatch.setattr(qp.math, 'cast_like', lambda x, y: np.asarray(x, dtype=np.complex128))
    monkeypatch.setattr(qp.math, 'ones_like', lambda x: np.ones_like(x))
    monkeypatch.setattr(qp.math, 'zeros_like', lambda x: np.zeros_like(x))

    def _stack_last(vals):
        return np.stack(vals, axis=-1)
    monkeypatch.setattr('pennylane.ops.qubit.parametric_ops_single_qubit.stack_last', _stack_last)
    mat = PhaseShift.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * phi)])
    _assert_matrices_close_s4(mat, expected)

@pytest.mark.parametrize('phi,theta,omega', [(0.0, 0.0, 0.0), (0.1, 0.2, 0.3), (np.pi / 2, np.pi, -np.pi / 3), (-1.2, 2.5, 0.7)])
def test_rot_compute_matrix_matches_rz_ry_rz_s4_8(phi, theta, omega):
    """Rot(phi, theta, omega) == RZ(omega) RY(theta) RZ(phi)."""
    mat = Rot.compute_matrix(phi, theta, omega)
    expected = RZ.compute_matrix(omega) @ RY.compute_matrix(theta) @ RZ.compute_matrix(phi)
    _assert_matrices_close_s4(mat, expected)
    assert _is_unitary_s4(mat)

def test_rot_compute_matrix_identity_angles_s4_9():
    mat = Rot.compute_matrix(0.0, 0.0, 0.0)
    _assert_matrices_close_s4(mat, np.eye(2))

def test_rot_compute_matrix_theta_pi_is_swap_like_s4_10():
    """theta=pi gives a purely off-diagonal unitary."""
    phi, omega = (0.3, -0.8)
    mat = Rot.compute_matrix(phi, np.pi, omega)
    assert np.isclose(mat[0, 0], 0.0, atol=1e-08)
    assert np.isclose(mat[1, 1], 0.0, atol=1e-08)
    assert np.isclose(abs(mat[0, 1]), 1.0, atol=1e-08)
    assert np.isclose(abs(mat[1, 0]), 1.0, atol=1e-08)
    assert _is_unitary_s4(mat)

def test_rot_matrix_method_matches_compute_matrix_s4_11():
    op = Rot(0.2, 0.4, 0.6, wires=0)
    _assert_matrices_close_s4(op.matrix(), Rot.compute_matrix(0.2, 0.4, 0.6))

def test_rot_compute_matrix_interface_override_tensorflow_s4_12(monkeypatch):
    """Exercise the tensorflow branch of Rot.compute_matrix."""
    phi, theta, omega = (0.1, 0.2, 0.3)
    monkeypatch.setattr(qp.math, 'get_interface', lambda *args, **kwargs: 'tensorflow')
    monkeypatch.setattr(qp.math, 'cast_like', lambda x, y: np.asarray(x, dtype=np.complex128))
    monkeypatch.setattr(qp.math, 'asarray', lambda x, like=None: np.asarray(x, dtype=np.complex128))
    mat = Rot.compute_matrix(phi, theta, omega)
    expected = RZ.compute_matrix(omega) @ RY.compute_matrix(theta) @ RZ.compute_matrix(phi)
    _assert_matrices_close_s4(mat, expected)
    assert _is_unitary_s4(mat)

@pytest.mark.parametrize('theta,phi,delta', [(0.0, 0.0, 0.0), (0.1, 0.2, 0.3), (np.pi, np.pi / 2, -np.pi / 4), (1.7, -0.9, 2.2)])
def test_u3_compute_matrix_matches_rot_plus_global_phase_s4_13(theta, phi, delta):
    """U3(theta, phi, delta) == exp(i*(phi+delta)/2) * Rot(delta, theta, phi)."""
    mat = U3.compute_matrix(theta, phi, delta)
    expected = np.exp(1j * (phi + delta) / 2) * Rot.compute_matrix(delta, theta, phi)
    _assert_matrices_close_s4(mat, expected)
    assert _is_unitary_s4(mat)

def test_u3_compute_matrix_identity_angles_s4_14():
    mat = U3.compute_matrix(0.0, 0.0, 0.0)
    _assert_matrices_close_s4(mat, np.eye(2))

def test_u3_compute_matrix_theta_pi_offdiagonal_s4_15():
    theta, phi, delta = (np.pi, 0.4, -0.6)
    mat = U3.compute_matrix(theta, phi, delta)
    assert np.isclose(mat[0, 0], 0.0, atol=1e-08)
    assert np.isclose(mat[1, 1], 0.0, atol=1e-08)
    assert np.isclose(abs(mat[0, 1]), 1.0, atol=1e-08)
    assert np.isclose(abs(mat[1, 0]), 1.0, atol=1e-08)
    assert _is_unitary_s4(mat)

def test_u3_matrix_method_matches_compute_matrix_s4_16():
    op = U3(0.3, 0.5, 0.7, wires=0)
    _assert_matrices_close_s4(op.matrix(), U3.compute_matrix(0.3, 0.5, 0.7))

def test_u3_compute_matrix_interface_override_tensorflow_s4_17(monkeypatch):
    """Exercise the tensorflow branch of U3.compute_matrix."""
    theta, phi, delta = (0.1, 0.2, 0.3)
    monkeypatch.setattr(qp.math, 'get_interface', lambda *args, **kwargs: 'tensorflow')
    monkeypatch.setattr(qp.math, 'cast_like', lambda x, y: np.asarray(x, dtype=np.complex128))
    monkeypatch.setattr(qp.math, 'asarray', lambda x, like=None: np.asarray(x, dtype=np.complex128))
    mat = U3.compute_matrix(theta, phi, delta)
    expected = np.exp(1j * (phi + delta) / 2) * Rot.compute_matrix(delta, theta, phi)
    _assert_matrices_close_s4(mat, expected)
    assert _is_unitary_s4(mat)

def test_phaseshift_equals_u1_s4_18():
    phi = 1.23
    _assert_matrices_close_s4(PhaseShift.compute_matrix(phi), U1.compute_matrix(phi))

def test_rot_adjoint_angles_s4_19():
    """Rot(phi, theta, omega)^dagger == Rot(-omega, -theta, -phi)."""
    phi, theta, omega = (0.3, 0.8, -0.5)
    mat = Rot.compute_matrix(phi, theta, omega)
    adj = Rot.compute_matrix(-omega, -theta, -phi)
    _assert_matrices_close_s4(mat.conj().T, adj)

def test_can_replace_basic_s4_20():
    assert _can_replace(0, 0) is True
    assert _can_replace(0, 1) is False
    assert _can_replace(1, 0) is False
    assert _can_replace(1, 1) is True

# === Segment 5 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace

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

def test_qsc_r1_rx_compute_matrix_nonzero_imag_phase_s5_1():
    """L144: c = (1+0j)*c must produce a genuinely complex matrix with nonzero Im."""
    theta = 1.37
    mat = np.asarray(RX.compute_matrix(theta))
    ref = _rx_ref(theta)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(mat.imag)) > 0.1
    assert np.max(np.abs(mat.real)) > 0.1
    np.testing.assert_allclose(mat[0, 1], -1j * np.sin(theta / 2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[1, 0], -1j * np.sin(theta / 2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_ry_compute_matrix_nonzero_imag_phase_s5_2():
    """L348/L349: c and s casts must yield a complex matrix with nonzero Im."""
    theta = 2.11
    mat = np.asarray(RY.compute_matrix(theta))
    ref = _ry_ref(theta)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    assert np.iscomplexobj(mat)
    assert np.max(np.abs(mat.real)) > 0.1
    np.testing.assert_allclose(mat[0, 0], np.cos(theta / 2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[0, 1], -np.sin(theta / 2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[1, 0], np.sin(theta / 2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[1, 1], np.cos(theta / 2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_rz_compute_eigvals_phase_s5_3():
    """L604: RZ.compute_eigvals must produce exact complex phases."""
    theta = 1.73
    eig = np.asarray(RZ.compute_eigvals(theta))
    ref = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)], dtype=complex)
    np.testing.assert_allclose(eig, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(eig.imag)) > 0.1
    np.testing.assert_allclose(np.prod(eig), 1.0 + 0j, rtol=1e-06, atol=1e-07)
    mat = np.asarray(RZ.compute_matrix(theta))
    np.testing.assert_allclose(eig, np.diag(mat), rtol=1e-06, atol=1e-07)

def test_qsc_r1_phaseshift_compute_eigvals_phase_s5_4():
    """L872: PhaseShift.compute_eigvals must produce exact complex phases."""
    phi = 2.29
    eig = np.asarray(PhaseShift.compute_eigvals(phi))
    ref = np.array([1.0 + 0j, np.exp(1j * phi)], dtype=complex)
    np.testing.assert_allclose(eig, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(eig.imag)) > 0.1
    np.testing.assert_allclose(eig[0], 1.0 + 0j, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(eig[1], np.exp(1j * phi), rtol=1e-06, atol=1e-07)
    mat = np.asarray(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(eig, np.diag(mat), rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_rx_decomp_multi_control_s5_5():
    """L254/L259: multi-controlled RX decomposition must execute H gates."""
    theta = 0.73
    op = qp.ctrl(RX(theta, wires=2), control=[0, 1])
    decomp = op.decomposition()
    h_gates = [g for g in decomp if isinstance(g, qp.H)]
    assert len(h_gates) == 2
    mat = qp.matrix(op)
    ref = np.eye(8, dtype=complex)
    ref[6:, 6:] = _rx_ref(theta)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ry_to_rz_cliff_decomposition_s5_6():
    """L431: RY -> RZ cliff decomposition via H @ adjoint(S) basis change."""
    phi = 0.83
    from pennylane.ops.qubit.parametric_ops_single_qubit import _ry_to_rz_cliff
    with qp.queuing.AnnotatedQueue() as q:
        _ry_to_rz_cliff(phi, wires=0)
    ops = q.queue
    assert len(ops) >= 1
    mat = qp.matrix(RY(phi, wires=0))
    np.testing.assert_allclose(mat, _ry_ref(phi), rtol=1e-06, atol=1e-07)

def test_qsc_r1_can_replace_semantics_s5_7():
    """_can_replace returns True for close values, False for distant."""
    assert _can_replace(0, 0) is True
    assert _can_replace(1e-12, 0) is True
    assert _can_replace(1.0, 0) is False
    assert _can_replace(np.pi, np.pi) is True
    assert _can_replace(0.5, 1.0) is False

def test_qsc_r1_rx_matrix_and_adjoint_pow_s5_8():
    """RX matrix, adjoint, pow, simplify, single_qubit_rot_angles."""
    theta = 1.37
    op = RX(theta, wires=0)
    mat = qp.matrix(op)
    np.testing.assert_allclose(mat, _rx_ref(theta), rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), _rx_ref(-theta), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(adj), mat.conj().T, rtol=1e-06, atol=1e-07)
    pow_ops = op.pow(2.5)
    assert len(pow_ops) == 1
    np.testing.assert_allclose(qp.matrix(pow_ops[0]), _rx_ref(theta * 2.5), rtol=1e-06, atol=1e-07)
    assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
    simp = RX(theta, wires=0).simplify()
    assert isinstance(simp, RX)
    np.testing.assert_allclose(simp.data[0], theta % (4 * np.pi), rtol=1e-06, atol=1e-07)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[0], np.pi / 2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(angles[2], -np.pi / 2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ry_matrix_and_adjoint_pow_s5_9():
    """RY matrix, adjoint, pow, simplify, single_qubit_rot_angles."""
    theta = 2.11
    op = RY(theta, wires=0)
    mat = qp.matrix(op)
    np.testing.assert_allclose(mat, _ry_ref(theta), rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), _ry_ref(-theta), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(adj), mat.conj().T, rtol=1e-06, atol=1e-07)
    pow_ops = op.pow(3)
    np.testing.assert_allclose(qp.matrix(pow_ops[0]), _ry_ref(theta * 3), rtol=1e-06, atol=1e-07)
    assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
    simp = RY(theta, wires=0).simplify()
    assert isinstance(simp, RY)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.0, theta, 0.0], rtol=1e-06, atol=1e-07)

def test_qsc_r1_rz_matrix_and_adjoint_pow_s5_10():
    """RZ matrix, adjoint, pow, simplify, single_qubit_rot_angles."""
    theta = 1.73
    op = RZ(theta, wires=0)
    mat = qp.matrix(op)
    np.testing.assert_allclose(mat, _rz_ref(theta), rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), _rz_ref(-theta), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(adj), mat.conj().T, rtol=1e-06, atol=1e-07)
    pow_ops = op.pow(2.5)
    np.testing.assert_allclose(qp.matrix(pow_ops[0]), _rz_ref(theta * 2.5), rtol=1e-06, atol=1e-07)
    assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)
    simp = RZ(theta, wires=0).simplify()
    assert isinstance(simp, RZ)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [theta, 0.0, 0.0], rtol=1e-06, atol=1e-07)

def test_qsc_r1_rot_matrix_and_adjoint_s5_11():
    """Rot matrix, adjoint, simplify, single_qubit_rot_angles."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    op = Rot(phi, theta, omega, wires=0)
    mat = qp.matrix(op)
    np.testing.assert_allclose(mat, _rot_ref(phi, theta, omega), rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), _rot_ref(-omega, -theta, -phi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(adj), mat.conj().T, rtol=1e-06, atol=1e-07)
    assert isinstance(Rot(0, 0, 0, wires=0).simplify(), qp.Identity)
    simp_ry = Rot(0, theta, 0, wires=0).simplify()
    assert isinstance(simp_ry, RY)
    np.testing.assert_allclose(qp.matrix(simp_ry), _ry_ref(theta), rtol=1e-06, atol=1e-07)
    simp_rz = Rot(phi, 0, omega, wires=0).simplify()
    assert isinstance(simp_rz, RZ)
    np.testing.assert_allclose(qp.matrix(simp_rz), _rz_ref((phi + omega) % (4 * np.pi)), rtol=1e-06, atol=1e-07)
    simp_rx = Rot(np.pi / 2, theta, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(simp_rx, RX)
    np.testing.assert_allclose(qp.matrix(simp_rx), _rx_ref(theta), rtol=1e-06, atol=1e-07)
    simp_h = Rot(np.pi, np.pi / 2, 0, wires=0).simplify()
    assert isinstance(simp_h, qp.H)
    np.testing.assert_allclose(qp.matrix(simp_h), np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2), rtol=1e-06, atol=1e-07)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [phi, theta, omega], rtol=1e-06, atol=1e-07)

def test_qsc_r1_u1_matrix_and_adjoint_pow_s5_12():
    """U1 matrix, adjoint, pow, simplify, decomposition."""
    phi = 1.23
    op = U1(phi, wires=0)
    mat = qp.matrix(op)
    np.testing.assert_allclose(mat, _u1_ref(phi), rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), _u1_ref(-phi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(adj), mat.conj().T, rtol=1e-06, atol=1e-07)
    pow_ops = op.pow(2.5)
    np.testing.assert_allclose(qp.matrix(pow_ops[0]), _u1_ref(phi * 2.5), rtol=1e-06, atol=1e-07)
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    simp = U1(phi, wires=0).simplify()
    assert isinstance(simp, U1)
    decomp = op.decomposition()
    assert len(decomp) == 1
    assert isinstance(decomp[0], PhaseShift)
    np.testing.assert_allclose(qp.matrix(decomp[0]), mat, rtol=1e-06, atol=1e-07)

def test_qsc_r1_u2_matrix_and_adjoint_s5_13():
    """U2 matrix, adjoint, simplify, decomposition."""
    phi, delta = (0.37, 0.73)
    op = U2(phi, delta, wires=0)
    mat = qp.matrix(op)
    np.testing.assert_allclose(mat, _u2_ref(phi, delta), rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), mat.conj().T, rtol=1e-06, atol=1e-07)
    simp_ry = U2(0, 0, wires=0).simplify()
    assert isinstance(simp_ry, RY)
    np.testing.assert_allclose(qp.matrix(simp_ry), _ry_ref(np.pi / 2), rtol=1e-06, atol=1e-07)
    simp_rx = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(simp_rx, RX)
    np.testing.assert_allclose(qp.matrix(simp_rx), _rx_ref(np.pi / 2), rtol=1e-06, atol=1e-07)
    simp_rx2 = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(simp_rx2, RX)
    np.testing.assert_allclose(qp.matrix(simp_rx2), _rx_ref(3 * np.pi / 2), rtol=1e-06, atol=1e-07)
    decomp = op.decomposition()
    decomp_mat = np.eye(2, dtype=complex)
    for g in decomp:
        decomp_mat = qp.matrix(g) @ decomp_mat
    np.testing.assert_allclose(decomp_mat, mat, rtol=1e-06, atol=1e-07)

def test_qsc_r1_u3_matrix_and_adjoint_s5_14():
    """U3 matrix, adjoint, simplify, decomposition."""
    theta, phi, delta = (0.37, 0.73, 1.11)
    op = U3(theta, phi, delta, wires=0)
    mat = qp.matrix(op)
    np.testing.assert_allclose(mat, _u3_ref(theta, phi, delta), rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), mat.conj().T, rtol=1e-06, atol=1e-07)
    assert isinstance(U3(0, 0, 0, wires=0).simplify(), qp.Identity)
    simp_ps = U3(0, phi, 0, wires=0).simplify()
    assert isinstance(simp_ps, PhaseShift)
    np.testing.assert_allclose(qp.matrix(simp_ps), _ps_ref(phi), rtol=1e-06, atol=1e-07)
    simp_ry = U3(theta, 0, 0, wires=0).simplify()
    assert isinstance(simp_ry, RY)
    np.testing.assert_allclose(qp.matrix(simp_ry), _ry_ref(theta), rtol=1e-06, atol=1e-07)
    simp_rx = U3(theta, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(simp_rx, RX)
    np.testing.assert_allclose(qp.matrix(simp_rx), _rx_ref(theta), rtol=1e-06, atol=1e-07)
    decomp = op.decomposition()
    decomp_mat = np.eye(2, dtype=complex)
    for g in decomp:
        decomp_mat = qp.matrix(g) @ decomp_mat
    np.testing.assert_allclose(decomp_mat, mat, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generators_s5_15():
    """Generators of RX, RY, RZ, PhaseShift, U1."""
    gen_rx = RX(0.5, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(gen_rx), -0.5 * np.array([[0, 1], [1, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    gen_ry = RY(0.5, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(gen_ry), -0.5 * np.array([[0, -1j], [1j, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    gen_rz = RZ(0.5, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(gen_rz), -0.5 * np.array([[1, 0], [0, -1]], dtype=complex), rtol=1e-06, atol=1e-07)
    gen_ps = PhaseShift(0.5, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(gen_ps), np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-06, atol=1e-07)
    gen_u1 = U1(0.5, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(gen_u1), np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_operations_s5_16():
    """_controlled methods produce correct controlled gates."""
    theta = 0.73
    crx = RX(theta, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(crx, qp.CRX)
    mat = qp.matrix(crx)
    ref = np.eye(4, dtype=complex)
    ref[2:, 2:] = _rx_ref(theta)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    cry = RY(theta, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(cry, qp.CRY)
    mat = qp.matrix(cry)
    ref = np.eye(4, dtype=complex)
    ref[2:, 2:] = _ry_ref(theta)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    crz = RZ(theta, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(crz, qp.CRZ)
    mat = qp.matrix(crz)
    ref = np.eye(4, dtype=complex)
    ref[2:, 2:] = _rz_ref(theta)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    cps = PhaseShift(theta, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(cps, qp.ControlledPhaseShift)
    mat = qp.matrix(cps)
    ref = np.eye(4, dtype=complex)
    ref[3, 3] = np.exp(1j * theta)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    crot = Rot(0.37, 0.73, 1.11, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(crot, qp.CRot)
    mat = qp.matrix(crot)
    ref = np.eye(4, dtype=complex)
    ref[2:, 2:] = _rot_ref(0.37, 0.73, 1.11)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_decomposition_undefined_s5_17():
    """RX, RY, RZ compute_decomposition raises DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_qsc_r1_sparse_matrices_s5_18():
    """Sparse matrices match dense matrices for RX, RY, RZ."""
    theta = 1.37
    for cls, ref_fn in [(RX, _rx_ref), (RY, _ry_ref), (RZ, _rz_ref)]:
        sparse = cls.compute_sparse_matrix(theta)
        dense = sparse.toarray()
        np.testing.assert_allclose(dense, ref_fn(theta), rtol=1e-06, atol=1e-07)

def test_qsc_r1_batched_parameters_s5_19():
    """Batched parameter inputs produce correct batched matrices."""
    thetas = np.array([0.37, 0.73, 1.11])
    mats = np.asarray(RX.compute_matrix(thetas))
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mats[i], _rx_ref(t), rtol=1e-06, atol=1e-07)
    mats = np.asarray(RY.compute_matrix(thetas))
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mats[i], _ry_ref(t), rtol=1e-06, atol=1e-07)
    mats = np.asarray(RZ.compute_matrix(thetas))
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mats[i], _rz_ref(t), rtol=1e-06, atol=1e-07)
    eigs = np.asarray(RZ.compute_eigvals(thetas))
    assert eigs.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(eigs[i], np.array([np.exp(-0.5j * t), np.exp(0.5j * t)]), rtol=1e-06, atol=1e-07)
    eigs = np.asarray(PhaseShift.compute_eigvals(thetas))
    assert eigs.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(eigs[i], np.array([1.0 + 0j, np.exp(1j * t)]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_rot_decomposition_roundtrip_s5_20():
    """Rot decomposition into RZ-RY-RZ matches matrix."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    op = Rot(phi, theta, omega, wires=0)
    decomp = op.decomposition()
    assert len(decomp) == 3
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], RY)
    assert isinstance(decomp[2], RZ)
    mat = qp.matrix(decomp[2]) @ qp.matrix(decomp[1]) @ qp.matrix(decomp[0])
    np.testing.assert_allclose(mat, _rot_ref(phi, theta, omega), rtol=1e-06, atol=1e-07)

def test_qsc_r1_adjoint_roundtrip_all_gates_s5_21():
    """Adjoint round-trip: U @ U† = I for all single-qubit gates."""
    theta, phi, delta = (0.37, 0.73, 1.11)
    gates = [RX(theta, wires=0), RY(theta, wires=0), RZ(theta, wires=0), PhaseShift(phi, wires=0), Rot(phi, theta, delta, wires=0), U1(phi, wires=0), U2(phi, delta, wires=0), U3(theta, phi, delta, wires=0)]
    for g in gates:
        mat = qp.matrix(g)
        adj_mat = qp.matrix(g.adjoint())
        np.testing.assert_allclose(mat @ adj_mat, np.eye(2), rtol=1e-06, atol=1e-07, err_msg=f'Adjoint round-trip failed for {type(g).__name__}')
        np.testing.assert_allclose(adj_mat, mat.conj().T, rtol=1e-06, atol=1e-07, err_msg=f'Adjoint != conjugate transpose for {type(g).__name__}')

def test_qsc_r1_pow_roundtrip_all_gates_s5_22():
    """Pow round-trip: U^1 @ U^(-1) = I for all single-qubit gates."""
    theta, phi, delta = (0.37, 0.73, 1.11)
    gates = [RX(theta, wires=0), RY(theta, wires=0), RZ(theta, wires=0), PhaseShift(phi, wires=0), U1(phi, wires=0)]
    for g in gates:
        mat = qp.matrix(g)
        pow_pos = g.pow(1.0)[0]
        pow_neg = g.pow(-1.0)[0]
        np.testing.assert_allclose(qp.matrix(pow_pos) @ qp.matrix(pow_neg), np.eye(2), rtol=1e-06, atol=1e-07, err_msg=f'Pow round-trip failed for {type(g).__name__}')

# === Segment 6 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace

def _rx_ref_s6(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

def _ry_ref_s6(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s], [s, c]], dtype=complex)

def _rz_ref_s6(theta):
    return np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=complex)

def _ps_ref_s6(phi):
    return np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)

def _rot_ref_s6(phi, theta, omega):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _u1_ref_s6(phi):
    return np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)

def _u2_ref_s6(phi, delta):
    return np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def _u3_ref_s6(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def test_qsc_r1_ry_to_rx_cliff_decomposition_s6_1():
    """L409: RY -> RX cliff decomposition via adjoint(S) basis change.

    Executes the cliff decomposition path (change_op_basis with adjoint(S))
    and verifies the resulting unitary equals RY(phi) up to global phase.
    """
    phi = 1.19
    op = RY(phi, wires=0)
    from pennylane.ops.qubit.parametric_ops_single_qubit import _ry_to_rx_cliff
    with qp.queuing.AnnotatedQueue() as q:
        _ry_to_rx_cliff(phi, wires=0)
    ops = q.queue
    assert len(ops) >= 1
    decomp_mat = np.eye(2, dtype=complex)
    for g in ops:
        decomp_mat = qp.matrix(g) @ decomp_mat
    ref = _ry_ref_s6(phi)
    overlap = abs(np.trace(ref.conj().T @ decomp_mat)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    mat = qp.matrix(op)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phaseshift_matrix_and_adjoint_pow_s6_2():
    """PhaseShift matrix, adjoint, pow, simplify, label, decomposition."""
    phi = 2.29
    op = PhaseShift(phi, wires=0)
    mat = qp.matrix(op)
    np.testing.assert_allclose(mat, _ps_ref_s6(phi), rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), _ps_ref_s6(-phi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(adj), mat.conj().T, rtol=1e-06, atol=1e-07)
    pow_ops = op.pow(2.5)
    np.testing.assert_allclose(qp.matrix(pow_ops[0]), _ps_ref_s6(phi * 2.5), rtol=1e-06, atol=1e-07)
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    simp = PhaseShift(phi, wires=0).simplify()
    assert isinstance(simp, PhaseShift)
    assert 'Rϕ' in op.label()
    decomp = op.decomposition()
    assert len(decomp) == 2
    decomp_mat = np.eye(2, dtype=complex)
    for g in decomp:
        g_mat = qp.matrix(g)
        if g_mat.shape == (2, 2):
            decomp_mat = g_mat @ decomp_mat
        else:
            decomp_mat = g_mat[0, 0] * decomp_mat
    np.testing.assert_allclose(decomp_mat, mat, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace

def test_qsc_r2_rx_compute_matrix_complex_phase_nonzero_imag_s7_1():
    """L144: c = (1+0j)*c must carry a nonzero imaginary part for complex theta."""
    theta = 0.37 + 0.73j
    mat = RX.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(mat))) > 0.001
    np.testing.assert_allclose(np.diag(mat), (1 + 0j) * c, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[0, 1], -1j * s, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[1, 0], -1j * s, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ry_compute_matrix_complex_phase_nonzero_imag_s7_2():
    """L348/L349: c and s must carry nonzero imaginary parts for complex theta."""
    theta = 0.41 + 0.59j
    mat = RY.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(mat))) > 0.001
    np.testing.assert_allclose(mat[0, 0], (1 + 0j) * c, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[1, 0], (1 + 0j) * s, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[0, 1], -(1 + 0j) * s, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_compute_eigvals_complex_phase_s7_3():
    """L872/L873: PhaseShift.compute_eigvals must produce [1, exp(1j*phi)]."""
    phi = 0.37 + 0.73j
    eig = PhaseShift.compute_eigvals(phi)
    phase = np.exp(1j * phi)
    expected = np.array([1.0 + 0j, phase], dtype=complex)
    np.testing.assert_allclose(eig, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(eig))) > 0.001
    np.testing.assert_allclose(eig[0], 1.0 + 0j, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_matrix_vs_eigvals_and_decomp_s7_4():
    """PhaseShift matrix, eigvals, and decomposition consistency."""
    phi = 0.37 + 0.73j
    dense = PhaseShift.compute_matrix(phi)
    eig = PhaseShift.compute_eigvals(phi)
    np.testing.assert_allclose(np.diag(dense), eig, rtol=1e-06, atol=1e-07)
    decomp = PhaseShift.compute_decomposition(phi, wires=0)
    names = [d.name for d in decomp]
    assert 'RZ' in names
    assert 'GlobalPhase' in names
    dev = qp.device('default.qubit', wires=1)

    @qp.qnode(dev)
    def circuit():
        qp.PhaseShift(phi, wires=0)
        return qp.state()

    @qp.qnode(dev)
    def circuit_decomp():
        for d in decomp:
            qp.apply(d)
        return qp.state()
    s1 = circuit()
    s2 = circuit_decomp()
    np.testing.assert_allclose(abs(np.vdot(s1, s2)), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_u1_u2_u3_matrix_consistency_s7_5():
    """U1/U2/U3 matrices must match their documented analytical forms."""
    phi, delta, theta = (0.37, 0.73, 1.11)
    u1 = U1.compute_matrix(phi)
    expected_u1 = np.diag([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(u1, expected_u1, rtol=1e-06, atol=1e-07)
    u2 = U2.compute_matrix(phi, delta)
    expected_u2 = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(u2, expected_u2, rtol=1e-06, atol=1e-07)
    u3 = U3.compute_matrix(theta, phi, delta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected_u3 = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)
    np.testing.assert_allclose(u3, expected_u3, rtol=1e-06, atol=1e-07)

def test_qsc_r2_u2_u3_decomposition_consistency_s7_6():
    """U2/U3 decompositions must reproduce the gate matrices up to global phase."""
    phi, delta, theta = (0.37, 0.73, 1.11)
    dev = qp.device('default.qubit', wires=1)
    for op, mat in [(U2(phi, delta, wires=0), U2.compute_matrix(phi, delta)), (U3(theta, phi, delta, wires=0), U3.compute_matrix(theta, phi, delta))]:
        decomp = op.decomposition()

        @qp.qnode(dev)
        def circuit():
            qp.apply(op)
            return qp.state()

        @qp.qnode(dev)
        def circuit_decomp():
            for d in decomp:
                qp.apply(d)
            return qp.state()
        s1 = circuit()
        s2 = circuit_decomp()
        overlap = np.vdot(s1, s2)
        np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_simplify_identities_s7_7():
    """simplify() must collapse identity-like rotations and preserve unitaries."""
    assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    r = Rot(0.0, 0.73, 0.0, wires=0).simplify()
    assert isinstance(r, RY)
    np.testing.assert_allclose(r.data[0], 0.73, rtol=1e-06, atol=1e-07)
    r2 = Rot(0.37, 0.0, 0.73, wires=0).simplify()
    assert isinstance(r2, RZ)
    np.testing.assert_allclose(r2.data[0], (0.37 + 0.73) % (4 * np.pi), rtol=1e-06, atol=1e-07)
    u2 = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(u2, RY)
    np.testing.assert_allclose(u2.data[0], np.pi / 2, rtol=1e-06, atol=1e-07)
    u3 = U3(0.0, 0.37, 0.0, wires=0).simplify()
    assert isinstance(u3, PhaseShift)
    np.testing.assert_allclose(u3.data[0], 0.37, rtol=1e-06, atol=1e-07)

def test_qsc_r2_can_replace_boundaries_s7_8():
    """_can_replace must return True for close values and False for distant ones."""
    assert _can_replace(0, 0) is True
    assert _can_replace(0.0, 1e-12) is True
    assert _can_replace(0.0, 0.5) is False
    assert _can_replace(np.pi, np.pi) is True
    assert _can_replace(np.pi, 0.0) is False

def test_qsc_r2_decomposition_undefined_raises_s7_9():
    """RX/RY/RZ compute_decomposition must raise DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.37, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.37, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.37, wires=0)

def test_qsc_r2_adjoint_and_pow_identities_s7_10():
    """Adjoint and pow must satisfy algebraic identities."""
    theta = 0.37
    rx = RX(theta, wires=0)
    np.testing.assert_allclose(qp.matrix(rx.adjoint()), qp.matrix(rx).conj().T, rtol=1e-06, atol=1e-07)
    rx2 = rx.pow(2.5)[0]
    np.testing.assert_allclose(qp.matrix(rx2), qp.matrix(RX(theta * 2.5, wires=0)), rtol=1e-06, atol=1e-07)
    ry = RY(theta, wires=0)
    np.testing.assert_allclose(qp.matrix(ry.adjoint()), qp.matrix(ry).conj().T, rtol=1e-06, atol=1e-07)
    rz = RZ(theta, wires=0)
    np.testing.assert_allclose(qp.matrix(rz.adjoint()), qp.matrix(rz).conj().T, rtol=1e-06, atol=1e-07)
    ps = PhaseShift(theta, wires=0)
    np.testing.assert_allclose(qp.matrix(ps.adjoint()), qp.matrix(ps).conj().T, rtol=1e-06, atol=1e-07)
    u1 = U1(theta, wires=0)
    np.testing.assert_allclose(qp.matrix(u1.adjoint()), qp.matrix(u1).conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_generator_hermiticity_s7_11():
    """Generators must be Hermitian and match the documented Pauli forms."""
    rx = RX(0.37, wires=0)
    gen = rx.generator()
    mat = qp.matrix(gen)
    np.testing.assert_allclose(mat, mat.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat, -0.5 * qp.matrix(qp.PauliX(0)), rtol=1e-06, atol=1e-07)
    ry = RY(0.37, wires=0)
    gen = ry.generator()
    mat = qp.matrix(gen)
    np.testing.assert_allclose(mat, mat.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat, -0.5 * qp.matrix(qp.PauliY(0)), rtol=1e-06, atol=1e-07)
    rz = RZ(0.37, wires=0)
    gen = rz.generator()
    mat = qp.matrix(gen)
    np.testing.assert_allclose(mat, mat.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat, -0.5 * qp.matrix(qp.PauliZ(0)), rtol=1e-06, atol=1e-07)

def test_qsc_r2_controlled_gates_asymmetry_s7_12():
    """Controlled rotations must be asymmetric under qubit swap."""
    theta = 0.37
    dev = qp.device('default.qubit', wires=2)

    @qp.qnode(dev)
    def circuit():
        qp.Hadamard(0)
        qp.Hadamard(1)
        qp.ctrl(RX(theta, wires=1), control=0)
        return qp.state()
    state = circuit()
    rx = RX.compute_matrix(theta)
    U = np.eye(4, dtype=complex)
    U[2:, 2:] = rx
    psi0 = np.ones(4, dtype=complex) / 2.0
    expected = U @ psi0
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)

    @qp.qnode(dev)
    def circuit_swapped():
        qp.Hadamard(0)
        qp.Hadamard(1)
        qp.ctrl(RX(theta, wires=0), control=1)
        return qp.state()
    state_swapped = circuit_swapped()
    assert not np.allclose(state, state_swapped, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phase_rich_circuit_action_s7_13():
    """Phase-rich circuit with incommensurate angles must match explicit unitary."""
    angles = [0.37, 0.73, 1.11]
    dev = qp.device('default.qubit', wires=1)

    @qp.qnode(dev)
    def circuit():
        qp.RX(angles[0], wires=0)
        qp.RY(angles[1], wires=0)
        qp.RZ(angles[2], wires=0)
        return qp.state()
    state = circuit()
    U = RZ.compute_matrix(angles[2]) @ RY.compute_matrix(angles[1]) @ RX.compute_matrix(angles[0])
    psi0 = np.array([1.0, 0.0], dtype=complex)
    expected = U @ psi0
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.vdot(state, state), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_u2_u3_adjoint_identities_s7_14():
    """U2/U3 adjoint must satisfy U† U == I."""
    phi, delta, theta = (0.37, 0.73, 1.11)
    u2 = U2(phi, delta, wires=0)
    np.testing.assert_allclose(qp.matrix(u2.adjoint()) @ qp.matrix(u2), np.eye(2), rtol=1e-06, atol=1e-07)
    u3 = U3(theta, phi, delta, wires=0)
    np.testing.assert_allclose(qp.matrix(u3.adjoint()) @ qp.matrix(u3), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_rot_adjoint_identity_s7_15():
    """Rot adjoint must satisfy Rot† Rot == I."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    rot = Rot(phi, theta, omega, wires=0)
    np.testing.assert_allclose(qp.matrix(rot.adjoint()) @ qp.matrix(rot), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_rz_eigvals_batch_s7_16():
    """RZ.compute_eigvals must handle batched theta correctly."""
    thetas = np.array([0.37, 0.73, 1.11])
    eig = RZ.compute_eigvals(thetas)
    assert eig.shape == (3, 2)
    for i, t in enumerate(thetas):
        expected = np.array([np.exp(-0.5j * t), np.exp(0.5j * t)])
        np.testing.assert_allclose(eig[i], expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_eigvals_batch_s7_17():
    """PhaseShift.compute_eigvals must handle batched phi correctly."""
    phis = np.array([0.37, 0.73, 1.11])
    eig = PhaseShift.compute_eigvals(phis)
    assert eig.shape == (3, 2)
    for i, p in enumerate(phis):
        expected = np.array([1.0, np.exp(1j * p)])
        np.testing.assert_allclose(eig[i], expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_rx_ry_matrix_batch_s7_18():
    """RX/RY compute_matrix must handle batched theta correctly."""
    thetas = np.array([0.37, 0.73, 1.11])
    rx_mats = RX.compute_matrix(thetas)
    ry_mats = RY.compute_matrix(thetas)
    assert rx_mats.shape == (3, 2, 2)
    assert ry_mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(rx_mats[i], RX.compute_matrix(t), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(ry_mats[i], RY.compute_matrix(t), rtol=1e-06, atol=1e-07)
