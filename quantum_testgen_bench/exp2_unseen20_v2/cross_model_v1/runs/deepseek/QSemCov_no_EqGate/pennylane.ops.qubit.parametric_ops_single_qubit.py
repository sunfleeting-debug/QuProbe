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
    return _rz_ref(phi) @ _ry_ref(theta) @ _rz_ref(omega)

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
    mat = RX.compute_matrix(theta)
    ref = _rx_ref(theta)
    np.testing.assert_allclose(mat, ref, rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(np.imag(mat))) > 0.1
    np.testing.assert_allclose(np.imag(mat[0, 1]), -np.sin(theta / 2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.imag(mat[1, 0]), -np.sin(theta / 2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.imag(mat[0, 0]), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.imag(mat[1, 1]), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.real(mat[0, 0]), np.cos(theta / 2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_ry_compute_matrix_nonzero_imag_phase_s5_2():
    """L348/L349: c and s cast to complex; verify exact real/imag components."""
    theta = 2.11
    mat = RY.compute_matrix(theta)
    ref = _ry_ref(theta)
    np.testing.assert_allclose(mat, ref, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.imag(mat), 0.0, atol=1e-12)
    np.testing.assert_allclose(mat[0, 0], np.cos(theta / 2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[0, 1], -np.sin(theta / 2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[1, 0], np.sin(theta / 2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[1, 1], np.cos(theta / 2), rtol=1e-07, atol=1e-08)
    assert np.iscomplexobj(mat)

def test_qsc_r1_ry_compute_matrix_batched_complex_s5_3():
    """Batched RY with fractional angles: verify complex cast and exact values."""
    thetas = np.array([0.37, 1.23, 2.71])
    mats = RY.compute_matrix(thetas)
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mats[i], _ry_ref(t), rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(np.imag(mats[i]), 0.0, atol=1e-12)

def test_qsc_r1_rz_compute_eigvals_exact_phase_s5_4():
    """RZ.compute_eigvals: exact complex phase values, not just shape."""
    theta = 1.73
    ev = RZ.compute_eigvals(theta)
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(ev, expected, rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(np.imag(ev))) > 0.1
    np.testing.assert_allclose(np.prod(ev), 1.0 + 0j, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(ev, np.diag(RZ.compute_matrix(theta)), rtol=1e-07, atol=1e-08)

def test_qsc_r1_rz_compute_eigvals_batched_s5_5():
    thetas = np.array([0.37, 1.73, 2.91])
    ev = RZ.compute_eigvals(thetas)
    assert ev.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(ev[i], [np.exp(-0.5j * t), np.exp(0.5j * t)], rtol=1e-07, atol=1e-08)

def test_qsc_r1_phaseshift_compute_eigvals_exact_phase_s5_6():
    """PhaseShift.compute_eigvals: exact complex phase values."""
    phi = 2.29
    ev = PhaseShift.compute_eigvals(phi)
    expected = np.array([1.0 + 0j, np.exp(1j * phi)])
    np.testing.assert_allclose(ev, expected, rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(np.imag(ev))) > 0.1
    np.testing.assert_allclose(ev[0], 1.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(ev[1], np.exp(1j * phi), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(ev, np.diag(PhaseShift.compute_matrix(phi)), rtol=1e-07, atol=1e-08)

def test_qsc_r1_phaseshift_compute_eigvals_batched_s5_7():
    phis = np.array([0.37, 1.73, 2.91])
    ev = PhaseShift.compute_eigvals(phis)
    assert ev.shape == (3, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(ev[i], [1.0, np.exp(1j * p)], rtol=1e-07, atol=1e-08)

def test_qsc_r1_can_replace_semantics_s5_8():
    assert _can_replace(0, 0) is True
    assert _can_replace(0.0, 1e-12) is True
    assert _can_replace(0.0, 1.0) is False
    assert _can_replace(np.pi, np.pi) is True
    assert _can_replace(np.pi, 0.0) is False

def test_qsc_r1_rx_matrix_and_sparse_consistency_s5_9():
    theta = 1.37
    dense = RX.compute_matrix(theta)
    sparse = RX.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(dense, sparse, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(dense, _rx_ref(theta), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(dense @ dense.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_ry_matrix_and_sparse_consistency_s5_10():
    theta = 2.11
    dense = RY.compute_matrix(theta)
    sparse = RY.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(dense, sparse, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(dense, _ry_ref(theta), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(dense @ dense.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_rz_matrix_and_sparse_consistency_s5_11():
    theta = 1.73
    dense = RZ.compute_matrix(theta)
    sparse = RZ.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(dense, sparse, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(dense, _rz_ref(theta), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(dense @ dense.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_rz_matrix_batched_s5_12():
    thetas = np.array([0.37, 1.73, 2.91])
    mats = RZ.compute_matrix(thetas)
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mats[i], _rz_ref(t), rtol=1e-07, atol=1e-08)

def test_qsc_r1_phaseshift_matrix_and_eigvals_s5_13():
    phi = 2.29
    mat = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(mat, _ps_ref(phi), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)
    ev = PhaseShift.compute_eigvals(phi)
    np.testing.assert_allclose(ev, np.diag(mat), rtol=1e-07, atol=1e-08)

def test_qsc_r1_phaseshift_matrix_batched_s5_14():
    phis = np.array([0.37, 1.73, 2.91])
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mats[i], _ps_ref(p), rtol=1e-07, atol=1e-08)

def test_qsc_r1_rot_adjoint_roundtrip_s5_15():
    phi, theta, omega = (0.37, 1.23, 2.71)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.parameters, (-omega, -theta, -phi))
    mat = qp.matrix(op)
    adj_mat = qp.matrix(adj)
    np.testing.assert_allclose(adj_mat, mat.conj().T, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat @ adj_mat, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_u1_matrix_and_decomposition_s5_16():
    phi = 1.37
    mat = U1.compute_matrix(phi)
    np.testing.assert_allclose(mat, _u1_ref(phi), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)
    decomp = U1.compute_decomposition(phi, wires=0)
    decomp_mat = qp.matrix(qp.tape.QuantumScript(decomp))
    np.testing.assert_allclose(decomp_mat, mat, rtol=1e-06, atol=1e-07)

def test_qsc_r1_u1_matrix_batched_s5_17():
    phis = np.array([0.37, 1.73, 2.91])
    mats = U1.compute_matrix(phis)
    assert mats.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mats[i], _u1_ref(p), rtol=1e-07, atol=1e-08)

def test_qsc_r1_u2_matrix_and_decomposition_s5_18():
    phi, delta = (0.37, 1.23)
    mat = U2.compute_matrix(phi, delta)
    np.testing.assert_allclose(mat, _u2_ref(phi, delta), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)
    decomp = U2.compute_decomposition(phi, delta, wires=0)
    decomp_mat = qp.matrix(qp.tape.QuantumScript(decomp))
    np.testing.assert_allclose(decomp_mat, mat, rtol=1e-06, atol=1e-07)

def test_qsc_r1_u2_adjoint_roundtrip_s5_19():
    phi, delta = (0.37, 1.23)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    mat = qp.matrix(op)
    adj_mat = qp.matrix(adj)
    np.testing.assert_allclose(adj_mat, mat.conj().T, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat @ adj_mat, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_u3_matrix_and_decomposition_s5_20():
    theta, phi, delta = (1.23, 0.37, 2.71)
    mat = U3.compute_matrix(theta, phi, delta)
    np.testing.assert_allclose(mat, _u3_ref(theta, phi, delta), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)
    decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
    decomp_mat = qp.matrix(qp.tape.QuantumScript(decomp))
    np.testing.assert_allclose(decomp_mat, mat, rtol=1e-06, atol=1e-07)

def test_qsc_r1_u3_adjoint_roundtrip_s5_21():
    theta, phi, delta = (1.23, 0.37, 2.71)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    mat = qp.matrix(op)
    adj_mat = qp.matrix(adj)
    np.testing.assert_allclose(adj_mat, mat.conj().T, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat @ adj_mat, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_rx_adjoint_pow_simplify_s5_22():
    theta = 1.37
    op = RX(theta, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(adj.parameters, (-theta,))
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-07, atol=1e-08)
    p = op.pow(2.5)
    assert len(p) == 1
    np.testing.assert_allclose(p[0].parameters, (theta * 2.5,))
    assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
    s = RX(theta, wires=0).simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.parameters, (theta % (4 * np.pi),))

def test_qsc_r1_ry_adjoint_pow_simplify_s5_23():
    theta = 2.11
    op = RY(theta, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(adj.parameters, (-theta,))
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-07, atol=1e-08)
    p = op.pow(3)
    assert len(p) == 1
    np.testing.assert_allclose(p[0].parameters, (theta * 3,))
    assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
    s = RY(theta, wires=0).simplify()
    assert isinstance(s, RY)

def test_qsc_r1_rz_adjoint_pow_simplify_s5_24():
    theta = 1.73
    op = RZ(theta, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(adj.parameters, (-theta,))
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-07, atol=1e-08)
    p = op.pow(2.5)
    assert len(p) == 1
    np.testing.assert_allclose(p[0].parameters, (theta * 2.5,))
    assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)
    s = RZ(theta, wires=0).simplify()
    assert isinstance(s, RZ)

def test_qsc_r1_phaseshift_adjoint_pow_simplify_s5_25():
    phi = 2.29
    op = PhaseShift(phi, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(adj.parameters, (-phi,))
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-07, atol=1e-08)
    p = op.pow(2.5)
    assert len(p) == 1
    np.testing.assert_allclose(p[0].parameters, (phi * 2.5,))
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    s = PhaseShift(phi, wires=0).simplify()
    assert isinstance(s, PhaseShift)

def test_qsc_r1_u1_adjoint_pow_simplify_s5_26():
    phi = 1.37
    op = U1(phi, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(adj.parameters, (-phi,))
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-07, atol=1e-08)
    p = op.pow(2.5)
    assert len(p) == 1
    np.testing.assert_allclose(p[0].parameters, (phi * 2.5,))
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    s = U1(phi, wires=0).simplify()
    assert isinstance(s, U1)

def test_qsc_r1_single_qubit_rot_angles_s5_27():
    theta = 1.37
    angles = RX(theta, wires=0).single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles, [np.pi / 2, theta, -np.pi / 2], rtol=1e-07, atol=1e-08)
    rot_mat = Rot.compute_matrix(*angles)
    np.testing.assert_allclose(rot_mat, _rx_ref(theta), rtol=1e-06, atol=1e-07)
    angles_ry = RY(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles_ry, [0.0, theta, 0.0], rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(Rot.compute_matrix(*angles_ry), _ry_ref(theta), rtol=1e-06, atol=1e-07)
    angles_rz = RZ(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles_rz, [theta, 0.0, 0.0], rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(Rot.compute_matrix(*angles_rz), _rz_ref(theta), rtol=1e-06, atol=1e-07)
    angles_ps = PhaseShift(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles_ps, [theta, 0.0, 0.0], rtol=1e-07, atol=1e-08)

def test_qsc_r1_generators_s5_28():
    g_rx = RX(1.0, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(g_rx), -0.5 * qp.matrix(qp.PauliX(0)), rtol=1e-07, atol=1e-08)
    g_ry = RY(1.0, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(g_ry), -0.5 * qp.matrix(qp.PauliY(0)), rtol=1e-07, atol=1e-08)
    g_rz = RZ(1.0, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(g_rz), -0.5 * qp.matrix(qp.PauliZ(0)), rtol=1e-07, atol=1e-08)
    g_ps = PhaseShift(1.0, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(g_ps), np.diag([0.0, 1.0]), rtol=1e-07, atol=1e-08)
    g_u1 = U1(1.0, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(g_u1), np.diag([0.0, 1.0]), rtol=1e-07, atol=1e-08)

def test_qsc_r1_decomposition_undefined_s5_29():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(1.0, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(1.0, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(1.0, wires=0)

def test_qsc_r1_controlled_ops_s5_30():
    theta = 1.37
    crx = RX(theta, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(crx, qp.CRX)
    np.testing.assert_allclose(crx.parameters, (theta,))
    cry = RY(theta, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(cry, qp.CRY)
    crz = RZ(theta, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(crz, qp.CRZ)
    cps = PhaseShift(theta, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(cps, qp.ControlledPhaseShift)
    crot = Rot(0.37, 1.23, 2.71, wires=1)._controlled(qp.wires.Wires([0]))
    assert isinstance(crot, qp.CRot)

def test_qsc_r1_rot_simplify_paths_s5_31():
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    s_rx = Rot(np.pi / 2, 1.23, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(s_rx, RX)
    np.testing.assert_allclose(s_rx.parameters, (1.23,))
    s_ry = Rot(0.0, 1.23, 0.0, wires=0).simplify()
    assert isinstance(s_ry, RY)
    s_rz = Rot(0.37, 0.0, 0.73, wires=0).simplify()
    assert isinstance(s_rz, RZ)
    np.testing.assert_allclose(s_rz.parameters, ((0.37 + 0.73) % (4 * np.pi),))
    s_h = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
    assert isinstance(s_h, qp.H)
    s_gen = Rot(0.37, 1.23, 2.71, wires=0).simplify()
    assert isinstance(s_gen, Rot)

def test_qsc_r1_u2_simplify_paths_s5_32():
    s_ry = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(s_ry, RY)
    np.testing.assert_allclose(s_ry.parameters, (np.pi / 2,))
    s_rx = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(s_rx, RX)
    np.testing.assert_allclose(s_rx.parameters, (np.pi / 2,))
    s_rx2 = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(s_rx2, RX)
    np.testing.assert_allclose(s_rx2.parameters, (3 * np.pi / 2,))
    s_gen = U2(0.37, 1.23, wires=0).simplify()
    assert isinstance(s_gen, U2)

def test_qsc_r1_u3_simplify_paths_s5_33():
    assert isinstance(U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    s_ps = U3(0.0, 1.23, 0.0, wires=0).simplify()
    assert isinstance(s_ps, PhaseShift)
    np.testing.assert_allclose(s_ps.parameters, (1.23,))
    s_rx = U3(1.23, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(s_rx, RX)
    np.testing.assert_allclose(s_rx.parameters, (1.23,))
    s_ry = U3(1.23, 0.0, 0.0, wires=0).simplify()
    assert isinstance(s_ry, RY)
    np.testing.assert_allclose(s_ry.parameters, (1.23,))
    s_gen = U3(1.23, 0.37, 2.71, wires=0).simplify()
    assert isinstance(s_gen, U3)

def test_qsc_r1_phaseshift_label_s5_34():
    op = PhaseShift(1.37, wires=0)
    lbl = op.label()
    assert 'Rϕ' in lbl

def test_qsc_r1_phaseshift_decomposition_s5_35():
    phi = 2.29
    decomp = PhaseShift.compute_decomposition(phi, wires=0)
    decomp_mat = qp.matrix(qp.tape.QuantumScript(decomp))
    np.testing.assert_allclose(decomp_mat, _ps_ref(phi), rtol=1e-06, atol=1e-07)

def test_qsc_r1_rx_ry_rz_decompositions_s5_36():
    theta = 1.37
    from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rz_ry
    with qp.queuing.AnnotatedQueue() as q:
        _rx_to_rz_ry(theta, wires=0)
    mat = qp.matrix(qp.tape.QuantumScript(q.queue))
    np.testing.assert_allclose(mat, _rx_ref(theta), rtol=1e-06, atol=1e-07)
    from pennylane.ops.qubit.parametric_ops_single_qubit import _ry_to_rz_rx
    with qp.queuing.AnnotatedQueue() as q:
        _ry_to_rz_rx(theta, wires=0)
    mat = qp.matrix(qp.tape.QuantumScript(q.queue))
    np.testing.assert_allclose(mat, _ry_ref(theta), rtol=1e-06, atol=1e-07)
    from pennylane.ops.qubit.parametric_ops_single_qubit import _rz_to_ry_rx
    with qp.queuing.AnnotatedQueue() as q:
        _rz_to_ry_rx(theta, wires=0)
    mat = qp.matrix(qp.tape.QuantumScript(q.queue))
    np.testing.assert_allclose(mat, _rz_ref(theta), rtol=1e-06, atol=1e-07)

def test_qsc_r1_rx_ry_rz_cliff_decompositions_s5_37():
    theta = 1.37
    from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_ry_cliff, _rx_to_rz_cliff, _rz_to_rx_cliff, _rz_to_ry_cliff
    with qp.queuing.AnnotatedQueue() as q:
        _rx_to_ry_cliff(theta, wires=0)
    np.testing.assert_allclose(qp.matrix(qp.tape.QuantumScript(q.queue)), _rx_ref(theta), rtol=1e-06, atol=1e-07)
    with qp.queuing.AnnotatedQueue() as q:
        _rx_to_rz_cliff(theta, wires=0)
    np.testing.assert_allclose(qp.matrix(qp.tape.QuantumScript(q.queue)), _rx_ref(theta), rtol=1e-06, atol=1e-07)
    with qp.queuing.AnnotatedQueue() as q:
        _rz_to_rx_cliff(theta, wires=0)
    np.testing.assert_allclose(qp.matrix(qp.tape.QuantumScript(q.queue)), _rz_ref(theta), rtol=1e-06, atol=1e-07)
    with qp.queuing.AnnotatedQueue() as q:
        _rz_to_ry_cliff(theta, wires=0)
    np.testing.assert_allclose(qp.matrix(qp.tape.QuantumScript(q.queue)), _rz_ref(theta), rtol=1e-06, atol=1e-07)

def test_qsc_r1_rx_ry_rz_ppr_decompositions_s5_38():
    theta = 1.37
    from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_ppr, _ry_to_ppr, _rz_to_ppr
    with qp.queuing.AnnotatedQueue() as q:
        _rx_to_ppr(theta, wires=0)
    np.testing.assert_allclose(qp.matrix(qp.tape.QuantumScript(q.queue)), _rx_ref(theta), rtol=1e-06, atol=1e-07)
    with qp.queuing.AnnotatedQueue() as q:
        _ry_to_ppr(theta, wires=0)
    np.testing.assert_allclose(qp.matrix(qp.tape.QuantumScript(q.queue)), _ry_ref(theta), rtol=1e-06, atol=1e-07)
    with qp.queuing.AnnotatedQueue() as q:
        _rz_to_ppr(theta, wires=0)
    np.testing.assert_allclose(qp.matrix(qp.tape.QuantumScript(q.queue)), _rz_ref(theta), rtol=1e-06, atol=1e-07)

def test_qsc_r1_rx_ry_rz_to_rot_decompositions_s5_39():
    theta = 1.37
    from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rot, _ry_to_rot, _rz_to_rot
    with qp.queuing.AnnotatedQueue() as q:
        _rx_to_rot(theta, wires=0)
    np.testing.assert_allclose(qp.matrix(qp.tape.QuantumScript(q.queue)), _rx_ref(theta), rtol=1e-06, atol=1e-07)
    with qp.queuing.AnnotatedQueue() as q:
        _ry_to_rot(theta, wires=0)
    np.testing.assert_allclose(qp.matrix(qp.tape.QuantumScript(q.queue)), _ry_ref(theta), rtol=1e-06, atol=1e-07)
    with qp.queuing.AnnotatedQueue() as q:
        _rz_to_rot(theta, wires=0)
    np.testing.assert_allclose(qp.matrix(qp.tape.QuantumScript(q.queue)), _rz_ref(theta), rtol=1e-06, atol=1e-07)

def test_qsc_r1_rz_to_ps_decomposition_s5_40():
    theta = 1.37
    from pennylane.ops.qubit.parametric_ops_single_qubit import _rz_to_ps
    with qp.queuing.AnnotatedQueue() as q:
        _rz_to_ps(theta, wires=0)
    np.testing.assert_allclose(qp.matrix(qp.tape.QuantumScript(q.queue)), _rz_ref(theta), rtol=1e-06, atol=1e-07)

def test_qsc_r1_u1_phaseshift_decomposition_s5_41():
    phi = 1.37
    from pennylane.ops.qubit.parametric_ops_single_qubit import _u1_phaseshift
    with qp.queuing.AnnotatedQueue() as q:
        _u1_phaseshift(phi, wires=0)
    np.testing.assert_allclose(qp.matrix(qp.tape.QuantumScript(q.queue)), _u1_ref(phi), rtol=1e-06, atol=1e-07)

def test_qsc_r1_u2_u3_phaseshift_rot_decompositions_s5_42():
    phi, delta = (0.37, 1.23)
    theta = 1.23
    from pennylane.ops.qubit.parametric_ops_single_qubit import _u2_phaseshift_rot, _u3_phaseshift_rot
    with qp.queuing.AnnotatedQueue() as q:
        _u2_phaseshift_rot(phi, delta, wires=0)
    np.testing.assert_allclose(qp.matrix(qp.tape.QuantumScript(q.queue)), _u2_ref(phi, delta), rtol=1e-06, atol=1e-07)
    with qp.queuing.AnnotatedQueue() as q:
        _u3_phaseshift_rot(theta, phi, delta, wires=0)
    np.testing.assert_allclose(qp.matrix(qp.tape.QuantumScript(q.queue)), _u3_ref(theta, phi, delta), rtol=1e-06, atol=1e-07)

def test_qsc_r1_rx_ry_rz_parameter_frequencies_s5_43():
    assert RX.parameter_frequencies == [(1,)]
    assert RY.parameter_frequencies == [(1,)]
    assert RZ.parameter_frequencies == [(1,)]
    assert PhaseShift.parameter_frequencies == [(1,)]
    assert U1.parameter_frequencies == [(1,)]
    assert U2.parameter_frequencies == [(1,), (1,)]
    assert U3.parameter_frequencies == [(1,), (1,), (1,)]
    assert Rot.parameter_frequencies == [(1,), (1,), (1,)]

def test_qsc_r1_basis_attributes_s5_44():
    assert RX.basis == 'X'
    assert RY.basis == 'Y'
    assert RZ.basis == 'Z'
    assert PhaseShift.basis == 'Z'

def test_qsc_r1_grad_methods_s5_45():
    for cls in (RX, RY, RZ, PhaseShift, Rot, U1, U2, U3):
        assert cls.grad_method == 'A'

def test_qsc_r1_resource_params_empty_s5_46():
    for op in (RX(1.0, wires=0), RY(1.0, wires=0), RZ(1.0, wires=0), PhaseShift(1.0, wires=0), Rot(0.37, 1.23, 2.71, wires=0), U1(1.0, wires=0), U2(0.37, 1.23, wires=0), U3(1.23, 0.37, 2.71, wires=0)):
        assert op.resource_params == {}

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
    return _rz_ref_s6(phi) @ _ry_ref_s6(theta) @ _rz_ref_s6(omega)

def _u1_ref_s6(phi):
    return np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)

def _u2_ref_s6(phi, delta):
    return np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def _u3_ref_s6(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def _tape_matrix(ops, wire_order):
    """Compute the matrix of a sequence of ops with an explicit wire order."""
    return qp.matrix(qp.tape.QuantumScript(ops), wire_order=wire_order)

def test_qsc_r1_controlled_rx_decomp_multi_control_s6_1():
    """L254/L259: _controlled_rx_decomp with >1 control wires must execute H gates."""
    phi = 1.37
    op = qp.ctrl(RX(phi, wires=2), control=[0, 1])
    decomp = op.decomposition()
    h_gates = [g for g in decomp if isinstance(g, qp.H)]
    assert len(h_gates) == 2
    wire_order = [0, 1, 2]
    mat = qp.matrix(op, wire_order=wire_order)
    decomp_mat = _tape_matrix(decomp, wire_order)
    np.testing.assert_allclose(decomp_mat, mat, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(mat))) > 0.1

def test_qsc_r1_controlled_ry_rz_decomp_multi_control_s6_2():
    theta = 1.37
    wire_order = [0, 1, 2]
    op_ry = qp.ctrl(RY(theta, wires=2), control=[0, 1])
    decomp_ry = op_ry.decomposition()
    mat_ry = qp.matrix(op_ry, wire_order=wire_order)
    decomp_mat_ry = _tape_matrix(decomp_ry, wire_order)
    np.testing.assert_allclose(decomp_mat_ry, mat_ry, rtol=1e-06, atol=1e-07)
    op_rz = qp.ctrl(RZ(theta, wires=2), control=[0, 1])
    decomp_rz = op_rz.decomposition()
    mat_rz = qp.matrix(op_rz, wire_order=wire_order)
    decomp_mat_rz = _tape_matrix(decomp_rz, wire_order)
    np.testing.assert_allclose(decomp_mat_rz, mat_rz, rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_rot_decomp_multi_control_s6_3():
    phi, theta, omega = (0.37, 1.23, 2.71)
    wire_order = [0, 1, 2]
    op = qp.ctrl(Rot(phi, theta, omega, wires=2), control=[0, 1])
    decomp = op.decomposition()
    mat = qp.matrix(op, wire_order=wire_order)
    decomp_mat = _tape_matrix(decomp, wire_order)
    np.testing.assert_allclose(decomp_mat, mat, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace

def _rx_ref_s7(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

def _ry_ref_s7(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s], [s, c]], dtype=complex)

def _rz_ref_s7(theta):
    return np.array([[np.exp(-0.5j * theta), 0.0], [0.0, np.exp(0.5j * theta)]], dtype=complex)

def _ps_ref_s7(phi):
    return np.array([[1.0, 0.0], [0.0, np.exp(1j * phi)]], dtype=complex)

def _rot_ref_s7(phi, theta, omega):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _u3_ref_s7(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def _u2_ref_s7(phi, delta):
    return np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def test_qsc_r2_rx_compute_matrix_nonzero_imaginary_part_s7_1():
    """L144 `c = (1 + 0j) * c` must produce a genuinely complex matrix."""
    theta = 0.73
    mat = np.asarray(RX.compute_matrix(theta))
    assert mat.dtype == np.complex128 or np.iscomplexobj(mat)
    assert np.max(np.abs(np.imag(mat))) > 0.1
    assert np.max(np.abs(np.imag(np.diag(mat)))) < 1e-12
    np.testing.assert_allclose(mat, _rx_ref_s7(theta), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[0, 1], -1j * np.sin(theta / 2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[1, 0], -1j * np.sin(theta / 2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_ry_compute_matrix_nonzero_imaginary_part_s7_2():
    """L348/L349 `c = (1+0j)*c`, `s = (1+0j)*s` must yield complex dtype with real entries."""
    theta = 1.37
    mat = np.asarray(RY.compute_matrix(theta))
    assert np.iscomplexobj(mat)
    assert np.max(np.abs(np.imag(mat))) < 1e-12
    np.testing.assert_allclose(mat, _ry_ref_s7(theta), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[0, 1], -np.sin(theta / 2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[1, 0], np.sin(theta / 2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_rx_ry_batched_complex_parameters_s7_3():
    """Batched (vector) parameters exercise the stack_last path with complex output."""
    thetas = np.array([0.37, 0.73, 1.91])
    rx_mats = np.asarray(RX.compute_matrix(thetas))
    ry_mats = np.asarray(RY.compute_matrix(thetas))
    assert rx_mats.shape == (3, 2, 2)
    assert ry_mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(rx_mats[i], _rx_ref_s7(t), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(ry_mats[i], _ry_ref_s7(t), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(rx_mats))) > 0.1

def test_qsc_r2_rz_compute_eigvals_scalar_and_batch_s7_4():
    """L604 `phase = exp(-0.5j * theta)` path: verify eigenvalues quantitatively."""
    theta = 0.73
    eig = np.asarray(RZ.compute_eigvals(theta))
    assert eig.shape == (2,)
    assert np.iscomplexobj(eig)
    np.testing.assert_allclose(eig, np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)]), rtol=1e-06, atol=1e-07)
    assert abs(np.imag(eig[0])) > 0.1
    np.testing.assert_allclose(eig, np.diag(np.asarray(RZ.compute_matrix(theta))), rtol=1e-06, atol=1e-07)
    thetas = np.array([0.37, 0.73, 2.11])
    eig_b = np.asarray(RZ.compute_eigvals(thetas))
    assert eig_b.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(eig_b[i], np.array([np.exp(-0.5j * t), np.exp(0.5j * t)]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_compute_eigvals_scalar_and_batch_s7_5():
    """L872 `phase = exp(1j * phi)` path: verify eigenvalues quantitatively."""
    phi = 1.13
    eig = np.asarray(PhaseShift.compute_eigvals(phi))
    assert eig.shape == (2,)
    assert np.iscomplexobj(eig)
    np.testing.assert_allclose(eig, np.array([1.0 + 0j, np.exp(1j * phi)]), rtol=1e-06, atol=1e-07)
    assert abs(np.imag(eig[1])) > 0.1
    np.testing.assert_allclose(eig, np.diag(np.asarray(PhaseShift.compute_matrix(phi))), rtol=1e-06, atol=1e-07)
    phis = np.array([0.37, 1.13, 2.71])
    eig_b = np.asarray(PhaseShift.compute_eigvals(phis))
    assert eig_b.shape == (3, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(eig_b[i], np.array([1.0 + 0j, np.exp(1j * p)]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_rx_ry_rz_adjoint_and_pow_identities_s7_6():
    """Adjoint and pow must satisfy U(theta)† = U(-theta) and U(theta)^z = U(z*theta)."""
    theta = 0.73
    for cls, ref in [(RX, _rx_ref_s7), (RY, _ry_ref_s7), (RZ, _rz_ref_s7)]:
        op = cls(theta, wires=0)
        adj = op.adjoint()
        np.testing.assert_allclose(qp.matrix(adj), ref(-theta), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
        z = 2.5
        powed = op.pow(z)[0]
        np.testing.assert_allclose(qp.matrix(powed), ref(theta * z), rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_adjoint_pow_and_decomposition_s7_7():
    """PhaseShift adjoint/pow and RZ+GlobalPhase decomposition."""
    phi = 1.13
    op = PhaseShift(phi, wires=0)
    np.testing.assert_allclose(qp.matrix(op.adjoint()), _ps_ref_s7(-phi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(op.pow(3)[0]), _ps_ref_s7(3 * phi), rtol=1e-06, atol=1e-07)
    decomp = op.decomposition()
    decomp_mat = qp.matrix(qp.tape.QuantumScript(decomp), wire_order=[0])
    np.testing.assert_allclose(decomp_mat, _ps_ref_s7(phi), rtol=1e-06, atol=1e-07)

def test_qsc_r2_rot_matrix_and_decomposition_consistency_s7_8():
    """Rot matrix must equal RZ(phi) RY(theta) RZ(omega) and its decomposition."""
    phi, theta, omega = (0.37, 0.73, 1.91)
    op = Rot(phi, theta, omega, wires=0)
    mat = qp.matrix(op)
    np.testing.assert_allclose(mat, _rot_ref_s7(phi, theta, omega), rtol=1e-06, atol=1e-07)
    decomp = op.decomposition()
    decomp_mat = qp.matrix(qp.tape.QuantumScript(decomp), wire_order=[0])
    np.testing.assert_allclose(decomp_mat, mat, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(op.adjoint()), mat.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_u1_u2_u3_matrix_and_decomposition_consistency_s7_9():
    """U1/U2/U3 matrices must match reference formulas and decompositions."""
    phi, delta, theta = (0.37, 0.73, 1.91)
    u1 = U1(phi, wires=0)
    np.testing.assert_allclose(qp.matrix(u1), _ps_ref_s7(phi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(qp.tape.QuantumScript(u1.decomposition()), wire_order=[0]), _ps_ref_s7(phi), rtol=1e-06, atol=1e-07)
    u2 = U2(phi, delta, wires=0)
    np.testing.assert_allclose(qp.matrix(u2), _u2_ref_s7(phi, delta), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(qp.tape.QuantumScript(u2.decomposition()), wire_order=[0]), _u2_ref_s7(phi, delta), rtol=1e-06, atol=1e-07)
    u3 = U3(theta, phi, delta, wires=0)
    np.testing.assert_allclose(qp.matrix(u3), _u3_ref_s7(theta, phi, delta), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(qp.tape.QuantumScript(u3.decomposition()), wire_order=[0]), _u3_ref_s7(theta, phi, delta), rtol=1e-06, atol=1e-07)

def test_qsc_r2_u2_u3_adjoint_identities_s7_10():
    """U2/U3 adjoint must equal the conjugate transpose of the matrix."""
    phi, delta, theta = (0.37, 0.73, 1.91)
    u2 = U2(phi, delta, wires=0)
    np.testing.assert_allclose(qp.matrix(u2.adjoint()), qp.matrix(u2).conj().T, rtol=1e-06, atol=1e-07)
    u3 = U3(theta, phi, delta, wires=0)
    np.testing.assert_allclose(qp.matrix(u3.adjoint()), qp.matrix(u3).conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_simplify_identities_s7_11():
    """simplify() must return Identity for zero rotations and preserve the unitary otherwise."""
    for cls in (RX, RY, RZ, PhaseShift, U1):
        op = cls(0.0, wires=0)
        simp = op.simplify()
        assert simp.name == 'Identity'
        np.testing.assert_allclose(qp.matrix(simp), np.eye(2), rtol=1e-06, atol=1e-07)
    theta = 0.73
    for cls, ref in [(RX, _rx_ref_s7), (RY, _ry_ref_s7), (RZ, _rz_ref_s7)]:
        op = cls(theta, wires=0)
        simp = op.simplify()
        np.testing.assert_allclose(qp.matrix(simp), ref(theta), rtol=1e-06, atol=1e-07)
    rot = Rot(0.0, theta, 0.0, wires=0)
    simp = rot.simplify()
    assert simp.name == 'RY'
    np.testing.assert_allclose(qp.matrix(simp), _ry_ref_s7(theta), rtol=1e-06, atol=1e-07)
    rot2 = Rot(0.37, 0.0, 0.73, wires=0)
    simp2 = rot2.simplify()
    assert simp2.name == 'RZ'
    np.testing.assert_allclose(qp.matrix(simp2), _rz_ref_s7(0.37 + 0.73), rtol=1e-06, atol=1e-07)

def test_qsc_r2_controlled_operations_s7_12():
    """_controlled must produce the correct controlled unitary."""
    theta = 0.73
    for cls, ref in [(RX, _rx_ref_s7), (RY, _ry_ref_s7), (RZ, _rz_ref_s7)]:
        op = cls(theta, wires=1)
        ctrl = op._controlled(qp.wires.Wires([0]))
        mat = qp.matrix(ctrl, wire_order=[0, 1])
        expected = np.block([[np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), ref(theta)]])
        np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
    phi = 1.13
    ps = PhaseShift(phi, wires=1)
    cps = ps._controlled(qp.wires.Wires([0]))
    mat = qp.matrix(cps, wire_order=[0, 1])
    expected = np.block([[np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), _ps_ref_s7(phi)]])
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_can_replace_boundary_s7_13():
    """_can_replace must return True for close values and False for distant ones."""
    assert _can_replace(0, 0) is True
    assert _can_replace(1e-10, 0) is True
    assert _can_replace(0.5, 0) is False
    assert _can_replace(np.pi, np.pi) is True

def test_qsc_r2_compute_decomposition_raises_s7_14():
    """RX/RY/RZ compute_decomposition must raise DecompositionUndefinedError."""
    for cls in (RX, RY, RZ):
        with pytest.raises(DecompositionUndefinedError):
            cls.compute_decomposition(0.5, wires=0)

def test_qsc_r2_sparse_matrix_consistency_s7_15():
    """compute_sparse_matrix must match compute_matrix for all rotation gates."""
    theta = 0.73
    for cls in (RX, RY, RZ):
        dense = np.asarray(cls.compute_matrix(theta))
        sparse = cls.compute_sparse_matrix(theta).toarray()
        np.testing.assert_allclose(sparse, dense, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.asarray(PhaseShift.compute_matrix(theta)), _ps_ref_s7(theta), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_action_on_superposition_states_s7_16():
    """Apply gates to |+> and |+i> and verify against reference matrices."""
    plus = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
    plus_i = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    theta = 0.73
    for cls, ref in [(RX, _rx_ref_s7), (RY, _ry_ref_s7), (RZ, _rz_ref_s7)]:
        mat = ref(theta)
        for state in (plus, plus_i):
            expected = mat @ state
            dev = qp.device('default.qubit', wires=1)

            @qp.qnode(dev)
            def circuit():
                qp.StatePrep(state, wires=0)
                cls(theta, wires=0)
                return qp.state()
            out = circuit()
            np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(np.linalg.norm(out), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 8 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace

def _rx_ref_s8(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

def _ry_ref_s8(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s], [s, c]], dtype=complex)

def _rz_ref_s8(theta):
    return np.array([[np.exp(-0.5j * theta), 0.0], [0.0, np.exp(0.5j * theta)]], dtype=complex)

def _ps_ref_s8(phi):
    return np.array([[1.0, 0.0], [0.0, np.exp(1j * phi)]], dtype=complex)

def _rot_ref_s8(phi, theta, omega):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _u3_ref_s8(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def _u2_ref_s8(phi, delta):
    return np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def test_qsc_r2_single_qubit_rot_angles_roundtrip_s8_1():
    """single_qubit_rot_angles must reproduce the original unitary via Rot."""
    theta = 0.73
    for cls in (RX, RY, RZ, PhaseShift):
        op = cls(theta, wires=0)
        angles = op.single_qubit_rot_angles()
        assert len(angles) == 3
        rot = Rot(*angles, wires=0)
        u_op = qp.matrix(op)
        u_rot = qp.matrix(rot)
        overlap = abs(np.trace(u_op.conj().T @ u_rot)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
