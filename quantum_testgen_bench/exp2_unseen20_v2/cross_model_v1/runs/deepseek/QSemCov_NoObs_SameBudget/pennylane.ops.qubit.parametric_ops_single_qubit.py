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
    return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)]).astype(complex)

def _ps_ref(phi):
    return np.diag([1.0, np.exp(1j * phi)]).astype(complex)

def _rot_ref(phi, theta, omega):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _u1_ref(phi):
    return np.diag([1.0, np.exp(1j * phi)]).astype(complex)

def _u2_ref(phi, delta):
    return np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def _u3_ref(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def test_qsc_noobs_r1_can_replace_basic_and_negative_s5_1():
    assert _can_replace(0, 0) is True
    assert _can_replace(1.0, 1.0 + 1e-12) is True
    assert _can_replace(0.0, 0.5) is False
    assert _can_replace(np.pi, 0.0) is False
    assert _can_replace(1.0 + 0.3j, 1.0) is False

def test_qsc_noobs_r1_rx_matrix_matches_reference_complex_phase_s5_2():
    theta = 0.73
    mat = RX.compute_matrix(theta)
    np.testing.assert_allclose(mat, _rx_ref(theta), rtol=1e-06, atol=1e-07)
    assert abs(mat[0, 1].imag) > 0.001
    assert abs(mat[1, 0].imag) > 0.001
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rx_sparse_matches_dense_s5_3():
    theta = 1.37
    dense = RX.compute_matrix(theta)
    sparse = RX.compute_sparse_matrix(theta, format='csr').toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rx_adjoint_pow_and_roundtrip_s5_4():
    theta = 0.37
    op = RX(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(RX.compute_matrix(theta) @ RX.compute_matrix(-theta), np.eye(2), rtol=1e-06, atol=1e-07)
    p = op.pow(2.5)
    assert len(p) == 1 and isinstance(p[0], RX)
    np.testing.assert_allclose(p[0].data[0], theta * 2.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(RX.compute_matrix(p[0].data[0]), _rx_ref(theta * 2.5), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rx_controlled_and_simplify_and_angles_s5_5():
    theta = 0.9
    op = RX(theta, wires=1)
    ctrl = op._controlled(qp.wires.Wires([0]))
    assert isinstance(ctrl, qp.CRX)
    assert ctrl.wires.tolist() == [0, 1]
    np.testing.assert_allclose(ctrl.data[0], theta, rtol=1e-06, atol=1e-07)
    ident = RX(4 * np.pi, wires=0).simplify()
    assert isinstance(ident, qp.Identity)
    s = RX(theta + 4 * np.pi, wires=0).simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], theta, rtol=1e-06, atol=1e-07)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[0], np.pi / 2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(angles[2], -np.pi / 2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rx_generator_and_decomposition_undefined_s5_6():
    op = RX(0.5, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), -0.5 * np.array([[0, 1], [1, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)

def test_qsc_noobs_r1_ry_matrix_and_sparse_s5_7():
    theta = 0.73
    mat = RY.compute_matrix(theta)
    np.testing.assert_allclose(mat, _ry_ref(theta), rtol=1e-06, atol=1e-07)
    assert abs(mat[0, 1].imag) < 1e-12
    assert mat[0, 1].real < 0 < mat[1, 0].real
    sparse = RY.compute_sparse_matrix(theta, format='csr').toarray()
    np.testing.assert_allclose(sparse, mat, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ry_adjoint_pow_controlled_simplify_s5_8():
    theta = 0.37
    op = RY(theta, wires=2)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(RY.compute_matrix(theta) @ RY.compute_matrix(-theta), np.eye(2), rtol=1e-06, atol=1e-07)
    p = op.pow(3)
    assert len(p) == 1 and isinstance(p[0], RY)
    np.testing.assert_allclose(p[0].data[0], theta * 3, rtol=1e-06, atol=1e-07)
    ctrl = op._controlled(qp.wires.Wires([0]))
    assert isinstance(ctrl, qp.CRY)
    assert ctrl.wires.tolist() == [0, 2]
    assert isinstance(RY(4 * np.pi, wires=0).simplify(), qp.Identity)
    s = RY(theta + 4 * np.pi, wires=0).simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], theta, rtol=1e-06, atol=1e-07)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.0, theta, 0.0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ry_generator_and_decomp_undefined_s5_9():
    op = RY(0.5, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), -0.5 * np.array([[0, -1j], [1j, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)

def test_qsc_noobs_r1_rz_matrix_eigvals_sparse_s5_10():
    theta = 0.73
    mat = RZ.compute_matrix(theta)
    np.testing.assert_allclose(mat, _rz_ref(theta), rtol=1e-06, atol=1e-07)
    assert abs(mat[0, 0].imag) > 0.001
    assert abs(mat[1, 1].imag) > 0.001
    eig = RZ.compute_eigvals(theta)
    np.testing.assert_allclose(eig, np.diag(mat), rtol=1e-06, atol=1e-07)
    sparse = RZ.compute_sparse_matrix(theta, format='csr').toarray()
    np.testing.assert_allclose(sparse, mat, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rz_batched_matrix_and_eigvals_s5_11():
    thetas = np.array([0.37, 0.73, 1.11])
    mats = RZ.compute_matrix(thetas)
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mats[i], _rz_ref(t), rtol=1e-06, atol=1e-07)
    eigs = RZ.compute_eigvals(thetas)
    assert eigs.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(eigs[i], np.diag(_rz_ref(t)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rz_adjoint_pow_controlled_simplify_s5_12():
    theta = 0.37
    op = RZ(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(RZ.compute_matrix(theta) @ RZ.compute_matrix(-theta), np.eye(2), rtol=1e-06, atol=1e-07)
    p = op.pow(2.5)
    assert len(p) == 1 and isinstance(p[0], RZ)
    np.testing.assert_allclose(p[0].data[0], theta * 2.5, rtol=1e-06, atol=1e-07)
    ctrl = op._controlled(qp.wires.Wires([1]))
    assert isinstance(ctrl, qp.CRZ)
    assert ctrl.wires.tolist() == [1, 0]
    assert isinstance(RZ(4 * np.pi, wires=0).simplify(), qp.Identity)
    s = RZ(theta + 4 * np.pi, wires=0).simplify()
    assert isinstance(s, RZ)
    np.testing.assert_allclose(s.data[0], theta, rtol=1e-06, atol=1e-07)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [theta, 0.0, 0.0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rz_generator_and_decomp_undefined_s5_13():
    op = RZ(0.5, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), -0.5 * np.array([[1, 0], [0, -1]], dtype=complex), rtol=1e-06, atol=1e-07)
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_qsc_noobs_r1_phaseshift_matrix_eigvals_sparse_s5_14():
    phi = 0.73
    mat = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(mat, _ps_ref(phi), rtol=1e-06, atol=1e-07)
    assert abs(mat[1, 1].imag) > 0.001
    eig = PhaseShift.compute_eigvals(phi)
    np.testing.assert_allclose(eig, np.array([1.0, np.exp(1j * phi)]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_phaseshift_batched_s5_15():
    phis = np.array([0.37, 0.73, 1.11])
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mats[i], _ps_ref(p), rtol=1e-06, atol=1e-07)
    eigs = PhaseShift.compute_eigvals(phis)
    assert eigs.shape == (3, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(eigs[i], [1.0, np.exp(1j * p)], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_phaseshift_controlled_simplify_label_generator_s5_16():
    phi = 0.37
    op = PhaseShift(phi, wires=0)
    ctrl = op._controlled(qp.wires.Wires([1]))
    assert isinstance(ctrl, qp.ControlledPhaseShift)
    assert ctrl.wires.tolist() == [1, 0]
    assert isinstance(PhaseShift(2 * np.pi, wires=0).simplify(), qp.Identity)
    s = PhaseShift(phi + 2 * np.pi, wires=0).simplify()
    assert isinstance(s, PhaseShift)
    np.testing.assert_allclose(s.data[0], phi, rtol=1e-06, atol=1e-07)
    lbl = op.label()
    assert lbl.startswith('Rϕ')
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-06, atol=1e-07)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [phi, 0.0, 0.0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rot_adjoint_controlled_angles_s5_17():
    phi, theta, omega = (0.37, 0.73, 1.11)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.data, [-omega, -theta, -phi], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Rot.compute_matrix(phi, theta, omega) @ Rot.compute_matrix(-omega, -theta, -phi), np.eye(2), rtol=1e-06, atol=1e-07)
    ctrl = op._controlled(qp.wires.Wires([1]))
    assert isinstance(ctrl, qp.CRot)
    assert ctrl.wires.tolist() == [1, 0]
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [phi, theta, omega], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rot_simplify_branches_s5_18():
    assert isinstance(Rot(0, 0, 0, wires=0).simplify(), qp.Identity)
    s_rx = Rot(np.pi / 2, 0.73, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(s_rx, RX)
    np.testing.assert_allclose(s_rx.data[0], 0.73, rtol=1e-06, atol=1e-07)
    s_ry = Rot(0, 0.73, 0, wires=0).simplify()
    assert isinstance(s_ry, RY)
    np.testing.assert_allclose(s_ry.data[0], 0.73, rtol=1e-06, atol=1e-07)
    s_rz = Rot(0.37, 0, 0.73, wires=0).simplify()
    assert isinstance(s_rz, RZ)
    np.testing.assert_allclose(s_rz.data[0], (0.37 + 0.73) % (4 * np.pi), rtol=1e-06, atol=1e-07)
    s_h = Rot(np.pi, np.pi / 2, 0, wires=0).simplify()
    assert isinstance(s_h, qp.Hadamard)
    s_gen = Rot(0.37, 0.73, 1.11, wires=0).simplify()
    assert isinstance(s_gen, Rot)
    np.testing.assert_allclose(s_gen.data, [0.37, 0.73, 1.11], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u1_matrix_decomp_adjoint_pow_s5_19():
    phi = 0.73
    mat = U1.compute_matrix(phi)
    np.testing.assert_allclose(mat, _u1_ref(phi), rtol=1e-06, atol=1e-07)
    assert abs(mat[1, 1].imag) > 0.001
    decomp = U1.compute_decomposition(phi, wires=0)
    assert len(decomp) == 1 and isinstance(decomp[0], PhaseShift)
    np.testing.assert_allclose(qp.matrix(decomp[0]), mat, rtol=1e-06, atol=1e-07)
    op = U1(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    np.testing.assert_allclose(adj.data[0], -phi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U1.compute_matrix(phi) @ U1.compute_matrix(-phi), np.eye(2), rtol=1e-06, atol=1e-07)
    p = op.pow(2.5)
    assert len(p) == 1 and isinstance(p[0], U1)
    np.testing.assert_allclose(p[0].data[0], phi * 2.5, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u1_simplify_and_generator_s5_20():
    assert isinstance(U1(2 * np.pi, wires=0).simplify(), qp.Identity)
    s = U1(0.73 + 2 * np.pi, wires=0).simplify()
    assert isinstance(s, U1)
    np.testing.assert_allclose(s.data[0], 0.73, rtol=1e-06, atol=1e-07)
    gen = U1(0.5, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(gen), np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u2_adjoint_roundtrip_s5_21():
    phi, delta = (0.37, 0.73)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    expected_phi = (np.pi - delta) % (2 * np.pi)
    expected_delta = (np.pi - phi) % (2 * np.pi)
    np.testing.assert_allclose(adj.data[0], expected_phi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(adj.data[1], expected_delta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U2.compute_matrix(phi, delta) @ U2.compute_matrix(*adj.data), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u2_simplify_branches_s5_22():
    s_ry = U2(0, 0, wires=0).simplify()
    assert isinstance(s_ry, RY)
    np.testing.assert_allclose(s_ry.data[0], np.pi / 2, rtol=1e-06, atol=1e-07)
    s_rx1 = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(s_rx1, RX)
    np.testing.assert_allclose(s_rx1.data[0], np.pi / 2, rtol=1e-06, atol=1e-07)
    s_rx2 = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(s_rx2, RX)
    np.testing.assert_allclose(s_rx2.data[0], 3 * np.pi / 2, rtol=1e-06, atol=1e-07)
    s_gen = U2(0.37, 0.73, wires=0).simplify()
    assert isinstance(s_gen, U2)
    np.testing.assert_allclose(s_gen.data, [0.37, 0.73], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u3_adjoint_roundtrip_s5_23():
    theta, phi, delta = (0.37, 0.73, 1.11)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    expected_phi = (np.pi - delta) % (2 * np.pi)
    expected_delta = (np.pi - phi) % (2 * np.pi)
    np.testing.assert_allclose(adj.data[0], theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(adj.data[1], expected_phi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(adj.data[2], expected_delta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U3.compute_matrix(theta, phi, delta) @ U3.compute_matrix(*adj.data), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u3_simplify_branches_s5_24():
    assert isinstance(U3(0, 0, 0, wires=0).simplify(), qp.Identity)
    s_ps = U3(0, 0.73, 0, wires=0).simplify()
    assert isinstance(s_ps, PhaseShift)
    np.testing.assert_allclose(s_ps.data[0], 0.73, rtol=1e-06, atol=1e-07)
    s_rx = U3(0.37, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(s_rx, RX)
    np.testing.assert_allclose(s_rx.data[0], 0.37, rtol=1e-06, atol=1e-07)
    s_ry = U3(0.37, 0, 0, wires=0).simplify()
    assert isinstance(s_ry, RY)
    np.testing.assert_allclose(s_ry.data[0], 0.37, rtol=1e-06, atol=1e-07)
    s_gen = U3(0.37, 0.73, 1.11, wires=0).simplify()
    assert isinstance(s_gen, U3)
    np.testing.assert_allclose(s_gen.data, [0.37, 0.73, 1.11], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rz_phaseshift_global_phase_relation_s5_25():
    phi = 0.73
    U_rz = RZ.compute_matrix(phi)
    U_ps = PhaseShift.compute_matrix(phi)
    gp = np.exp(-0.5j * phi) * np.eye(2)
    np.testing.assert_allclose(U_rz, U_ps @ gp, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u1_equals_phaseshift_s5_26():
    phi = 0.73
    np.testing.assert_allclose(U1.compute_matrix(phi), PhaseShift.compute_matrix(phi), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u2_equals_u3_at_pi_half_s5_27():
    phi, delta = (0.37, 0.73)
    np.testing.assert_allclose(U2.compute_matrix(phi, delta), U3.compute_matrix(np.pi / 2, phi, delta), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rx_ry_rz_are_special_rot_cases_s5_28():
    theta = 0.73
    np.testing.assert_allclose(RX.compute_matrix(theta), Rot.compute_matrix(np.pi / 2, theta, -np.pi / 2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(RY.compute_matrix(theta), Rot.compute_matrix(0, theta, 0), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(RZ.compute_matrix(theta), Rot.compute_matrix(theta, 0, 0), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_adjoint_equivariance_on_complex_state_s5_29():
    rng = np.random.default_rng(42)
    psi = rng.normal(size=2) + 1j * rng.normal(size=2)
    psi = psi / np.linalg.norm(psi)
    for op, mat in [(RX(0.37, wires=0), RX.compute_matrix(0.37)), (RY(0.73, wires=0), RY.compute_matrix(0.73)), (RZ(1.11, wires=0), RZ.compute_matrix(1.11)), (PhaseShift(0.37, wires=0), PhaseShift.compute_matrix(0.37)), (Rot(0.37, 0.73, 1.11, wires=0), Rot.compute_matrix(0.37, 0.73, 1.11)), (U1(0.37, wires=0), U1.compute_matrix(0.37)), (U2(0.37, 0.73, wires=0), U2.compute_matrix(0.37, 0.73)), (U3(0.37, 0.73, 1.11, wires=0), U3.compute_matrix(0.37, 0.73, 1.11))]:
        adj = op.adjoint()
        U_adj = qp.matrix(adj)
        np.testing.assert_allclose(U_adj, mat.conj().T, rtol=1e-06, atol=1e-07)
        out = U_adj @ (mat @ psi)
        np.testing.assert_allclose(out, psi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pow_matches_matrix_power_s5_30():
    theta = 0.37
    z = 2.5
    for op, mat in [(RX(theta, wires=0), RX.compute_matrix(theta)), (RY(theta, wires=0), RY.compute_matrix(theta)), (RZ(theta, wires=0), RZ.compute_matrix(theta)), (PhaseShift(theta, wires=0), PhaseShift.compute_matrix(theta)), (U1(theta, wires=0), U1.compute_matrix(theta))]:
        p = op.pow(z)
        assert len(p) == 1
        U_pow = qp.matrix(p[0])
        eigvals, eigvecs = np.linalg.eig(mat)
        U_ref = eigvecs @ np.diag(eigvals ** z) @ np.linalg.inv(eigvecs)
        np.testing.assert_allclose(U_pow, U_ref, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace

def test_qsc_noobs_r2_rx_compute_matrix_batched_and_scalar_s6_1():
    """RX.compute_matrix must handle both scalar and batched (vector) theta,
    matching the closed-form cos/sin formula elementwise."""
    thetas = np.array([0.0, 0.37, 0.73, np.pi, 2.5, -1.1], dtype=float)
    mats = RX.compute_matrix(thetas)
    assert mats.shape == (len(thetas), 2, 2)
    for i, th in enumerate(thetas):
        c = np.cos(th / 2)
        s = np.sin(th / 2)
        ref = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
        np.testing.assert_allclose(mats[i], ref, rtol=1e-06, atol=1e-07)
    for th in thetas:
        scalar = RX.compute_matrix(th)
        assert scalar.shape == (2, 2)
        np.testing.assert_allclose(scalar, RX.compute_matrix(np.array([th]))[0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rx_matrix_unitary_and_action_on_superposition_s6_2():
    """RX matrix is unitary, Hermitian-symmetric in structure, and acts on |+>
    with the expected complex amplitudes."""
    theta = 0.73
    U = RX.compute_matrix(theta)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U, U.T, rtol=1e-06, atol=1e-07)
    plus = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
    out = U @ plus
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    ref = np.array([c - 1j * s, c - 1j * s], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(RX.compute_matrix(theta) @ RX.compute_matrix(-theta), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rx_sparse_matches_dense_s6_3():
    """RX sparse matrix must equal the dense matrix for scalar and batched theta."""
    for th in (0.37, 0.73, np.pi):
        dense = RX.compute_matrix(th)
        sparse = RX.compute_sparse_matrix(th).toarray()
        np.testing.assert_allclose(sparse, dense, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rz_compute_eigvals_scalar_and_batched_s6_4():
    """RZ.compute_eigvals returns exp(-i theta/2), exp(+i theta/2) for scalars
    and a (n, 2) array for batched theta."""
    thetas = np.array([0.0, 0.37, 0.73, np.pi, -2.1], dtype=float)
    ev = RZ.compute_eigvals(thetas)
    assert ev.shape == (len(thetas), 2)
    for i, th in enumerate(thetas):
        ref = np.array([np.exp(-0.5j * th), np.exp(0.5j * th)], dtype=complex)
        np.testing.assert_allclose(ev[i], ref, rtol=1e-06, atol=1e-07)
    for th in thetas:
        scalar = RZ.compute_eigvals(th)
        assert scalar.shape == (2,)
        np.testing.assert_allclose(scalar, RZ.compute_eigvals(np.array([th]))[0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rz_eigvals_match_diagonal_of_matrix_s6_5():
    """Eigenvalues of RZ must equal the diagonal entries of its matrix, and
    their product must be 1 (det = 1)."""
    for th in (0.37, 0.73, np.pi, 2.5):
        ev = RZ.compute_eigvals(th)
        mat = RZ.compute_matrix(th)
        np.testing.assert_allclose(ev, np.diag(mat), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.prod(ev), 1.0 + 0j, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.abs(ev), np.ones(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rz_eigvals_adjoint_conjugates_s6_6():
    """RZ(-theta) eigenvalues are the complex conjugates of RZ(theta) eigenvalues."""
    th = 0.73
    ev_pos = RZ.compute_eigvals(th)
    ev_neg = RZ.compute_eigvals(-th)
    np.testing.assert_allclose(ev_neg, np.conj(ev_pos), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_phaseshift_compute_eigvals_scalar_and_batched_s6_7():
    """PhaseShift.compute_eigvals returns [1, exp(i phi)] for scalars and a
    (n, 2) array for batched phi."""
    phis = np.array([0.0, 0.37, 0.73, np.pi, -1.4], dtype=float)
    ev = PhaseShift.compute_eigvals(phis)
    assert ev.shape == (len(phis), 2)
    for i, ph in enumerate(phis):
        ref = np.array([1.0 + 0j, np.exp(1j * ph)], dtype=complex)
        np.testing.assert_allclose(ev[i], ref, rtol=1e-06, atol=1e-07)
    for ph in phis:
        scalar = PhaseShift.compute_eigvals(ph)
        assert scalar.shape == (2,)
        np.testing.assert_allclose(scalar, PhaseShift.compute_eigvals(np.array([ph]))[0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_phaseshift_eigvals_match_matrix_diagonal_s6_8():
    """PhaseShift eigenvalues equal the diagonal of its matrix; first eigenvalue
    is exactly 1 and second has unit modulus."""
    for ph in (0.37, 0.73, np.pi, 2.5):
        ev = PhaseShift.compute_eigvals(ph)
        mat = PhaseShift.compute_matrix(ph)
        np.testing.assert_allclose(ev, np.diag(mat), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(ev[0], 1.0 + 0j, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.abs(ev[1]), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_phaseshift_eigvals_adjoint_conjugates_s6_9():
    """PhaseShift(-phi) eigenvalues are the complex conjugates of PhaseShift(phi)."""
    ph = 0.73
    np.testing.assert_allclose(PhaseShift.compute_eigvals(-ph), np.conj(PhaseShift.compute_eigvals(ph)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rz_equals_phaseshift_times_global_phase_s6_10():
    """RZ(phi) == PhaseShift(phi) * exp(-i phi/2) as matrices (differential
    cross-path check between the two parametric single-qubit ops)."""
    for ph in (0.37, 0.73, np.pi, -1.4):
        rz = RZ.compute_matrix(ph)
        ps = PhaseShift.compute_matrix(ph)
        gp = np.exp(-0.5j * ph) * np.eye(2)
        np.testing.assert_allclose(rz, ps @ gp, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rz_eigvals_consistent_with_phaseshift_eigvals_s6_11():
    """RZ eigenvalues equal PhaseShift eigenvalues times the global phase
    exp(-i phi/2)."""
    for ph in (0.37, 0.73, 2.5):
        rz_ev = RZ.compute_eigvals(ph)
        ps_ev = PhaseShift.compute_eigvals(ph)
        np.testing.assert_allclose(rz_ev, ps_ev * np.exp(-0.5j * ph), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u1_matches_phaseshift_s6_12():
    """U1(phi) == PhaseShift(phi) as matrices."""
    for ph in (0.37, 0.73, np.pi):
        np.testing.assert_allclose(U1.compute_matrix(ph), PhaseShift.compute_matrix(ph), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_adjoint_roundtrip_all_rotations_s6_13():
    """Applying a rotation then its adjoint returns identity for RX, RY, RZ,
    PhaseShift, Rot, U1, U2, U3."""
    theta = 0.73
    for op in (RX(theta, wires=0), RY(theta, wires=0), RZ(theta, wires=0), PhaseShift(theta, wires=0), U1(theta, wires=0)):
        U = qp.matrix(op)
        U_adj = qp.matrix(op.adjoint())
        np.testing.assert_allclose(U @ U_adj, np.eye(2), rtol=1e-06, atol=1e-07)
    rot = Rot(0.37, 0.73, 1.1, wires=0)
    np.testing.assert_allclose(qp.matrix(rot) @ qp.matrix(rot.adjoint()), np.eye(2), rtol=1e-06, atol=1e-07)
    u2 = U2(0.37, 1.1, wires=0)
    np.testing.assert_allclose(qp.matrix(u2) @ qp.matrix(u2.adjoint()), np.eye(2), rtol=1e-06, atol=1e-07)
    u3 = U3(0.73, 0.37, 1.1, wires=0)
    np.testing.assert_allclose(qp.matrix(u3) @ qp.matrix(u3.adjoint()), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pow_matches_matrix_power_s6_14():
    """op.pow(z) matrix equals the z-th matrix power for RX, RY, RZ, PhaseShift."""
    theta = 0.73
    z = 2.5
    for op in (RX(theta, wires=0), RY(theta, wires=0), RZ(theta, wires=0), PhaseShift(theta, wires=0)):
        U = qp.matrix(op)
        U_pow = qp.matrix(op.pow(z)[0])
        np.testing.assert_allclose(U_pow, sp.linalg.expm(z * sp.linalg.logm(U)), rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_simplify_identity_and_rotations_s6_15():
    """simplify() returns Identity for zero-angle rotations and preserves the
    matrix for generic angles."""
    for op in (RX(0.0, wires=0), RY(0.0, wires=0), RZ(0.0, wires=0), PhaseShift(0.0, wires=0), U1(0.0, wires=0)):
        simplified = op.simplify()
        assert isinstance(simplified, qp.Identity)
        np.testing.assert_allclose(qp.matrix(simplified), np.eye(2), rtol=1e-06, atol=1e-07)
    for op in (RX(0.73, wires=0), RY(0.73, wires=0), RZ(0.73, wires=0), PhaseShift(0.73, wires=0)):
        simplified = op.simplify()
        np.testing.assert_allclose(qp.matrix(simplified), qp.matrix(op), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_simplify_rot_special_cases_s6_16():
    """Rot.simplify() maps special parameter combinations to RX, RY, RZ, Hadamard."""
    r = Rot(0.0, 0.73, 0.0, wires=0).simplify()
    assert isinstance(r, RY)
    np.testing.assert_allclose(qp.matrix(r), RY.compute_matrix(0.73), rtol=1e-06, atol=1e-07)
    r = Rot(0.37, 0.0, 0.36, wires=0).simplify()
    assert isinstance(r, RZ)
    np.testing.assert_allclose(qp.matrix(r), RZ.compute_matrix(0.37 + 0.36), rtol=1e-06, atol=1e-07)
    r = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
    assert isinstance(r, qp.Hadamard)
    np.testing.assert_allclose(qp.matrix(r), qp.matrix(qp.Hadamard(wires=0)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_simplify_u2_u3_special_cases_s6_17():
    """U2/U3 simplify to RX/RY/PhaseShift/Identity for special parameter values."""
    r = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(r, RY)
    np.testing.assert_allclose(qp.matrix(r), RY.compute_matrix(np.pi / 2), rtol=1e-06, atol=1e-07)
    r = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(r, RX)
    np.testing.assert_allclose(qp.matrix(r), RX.compute_matrix(np.pi / 2), rtol=1e-06, atol=1e-07)
    r = U3(0.0, 0.0, 0.0, wires=0).simplify()
    assert isinstance(r, qp.Identity)
    r = U3(0.0, 0.73, 0.0, wires=0).simplify()
    assert isinstance(r, PhaseShift)
    np.testing.assert_allclose(qp.matrix(r), PhaseShift.compute_matrix(0.73), rtol=1e-06, atol=1e-07)
    r = U3(0.73, 0.0, 0.0, wires=0).simplify()
    assert isinstance(r, RY)
    np.testing.assert_allclose(qp.matrix(r), RY.compute_matrix(0.73), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_can_replace_boundaries_s6_18():
    """_can_replace returns True for close values and False for distant ones."""
    assert _can_replace(0, 0) is True
    assert _can_replace(0.0, 1e-12) is True
    assert _can_replace(0.0, 0.5) is False
    assert _can_replace(np.pi, np.pi) is True
    assert _can_replace(np.pi, 0.0) is False

def test_qsc_noobs_r2_compute_decomposition_raises_s6_19():
    """RX/RY/RZ compute_decomposition must raise DecompositionUndefinedError."""
    for cls in (RX, RY, RZ):
        with pytest.raises(DecompositionUndefinedError):
            cls.compute_decomposition(0.5, wires=0)

def test_qsc_noobs_r2_generators_match_pauli_s6_20():
    """Generators of RX/RY/RZ are -0.5 * PauliX/Y/Z respectively."""
    for cls, pauli in ((RX, qp.PauliX), (RY, qp.PauliY), (RZ, qp.PauliZ)):
        gen = cls(0.5, wires=0).generator()
        expected = -0.5 * qp.matrix(pauli(wires=0))
        np.testing.assert_allclose(qp.matrix(gen), expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_controlled_construction_s6_21():
    """_controlled produces the correct controlled gate type and matrix."""
    rx = RX(0.73, wires=1)
    crx = rx._controlled(qp.wires.Wires([0]))
    assert isinstance(crx, qp.CRX)
    assert crx.wires == qp.wires.Wires([0, 1])
    ry = RY(0.73, wires=1)
    cry = ry._controlled(qp.wires.Wires([0]))
    assert isinstance(cry, qp.CRY)
    rz = RZ(0.73, wires=1)
    crz = rz._controlled(qp.wires.Wires([0]))
    assert isinstance(crz, qp.CRZ)
    ps = PhaseShift(0.73, wires=1)
    cps = ps._controlled(qp.wires.Wires([0]))
    assert isinstance(cps, qp.ControlledPhaseShift)

def test_qsc_noobs_r2_rz_phaseshift_u1_batched_matrices_s6_22():
    """RZ, PhaseShift, U1 compute_matrix handle batched parameters."""
    thetas = np.array([0.37, 0.73, np.pi])
    rz_mats = RZ.compute_matrix(thetas)
    assert rz_mats.shape == (3, 2, 2)
    for i, th in enumerate(thetas):
        np.testing.assert_allclose(rz_mats[i], RZ.compute_matrix(th), rtol=1e-06, atol=1e-07)
    ps_mats = PhaseShift.compute_matrix(thetas)
    assert ps_mats.shape == (3, 2, 2)
    for i, th in enumerate(thetas):
        np.testing.assert_allclose(ps_mats[i], PhaseShift.compute_matrix(th), rtol=1e-06, atol=1e-07)
    u1_mats = U1.compute_matrix(thetas)
    assert u1_mats.shape == (3, 2, 2)
    for i, th in enumerate(thetas):
        np.testing.assert_allclose(u1_mats[i], U1.compute_matrix(th), rtol=1e-06, atol=1e-07)
