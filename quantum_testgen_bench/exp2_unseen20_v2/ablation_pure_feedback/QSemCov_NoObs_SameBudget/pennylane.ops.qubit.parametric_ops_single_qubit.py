# === Segment 0 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def _unitary(op):
    return qp.matrix(op)

def _assert_unitary(mat, tol=1e-08):
    mat = np.asarray(mat)
    eye = np.eye(mat.shape[-1], dtype=mat.dtype)
    assert np.allclose(mat @ np.conj(mat.T), eye, atol=tol)

def test_can_replace_true_for_close_values_s0_1():
    assert _can_replace(0.0, 1e-12) is True
    assert _can_replace(np.pi, np.pi + 1e-13) is True

def test_can_replace_false_for_distant_values_s0_2():
    assert _can_replace(0.0, 0.5) is False
    assert _can_replace(1.0, 2.0) is False

def test_rx_matrix_matches_analytic_formula_s0_3():
    theta = 0.7
    mat = RX.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]])
    assert np.allclose(mat, expected, atol=1e-10)

def test_rx_matrix_is_unitary_and_special_s0_4():
    for theta in [0.0, 0.3, np.pi / 2, np.pi, 2.5, -1.1]:
        mat = RX.compute_matrix(theta)
        _assert_unitary(mat)
        assert np.isclose(np.linalg.det(mat), 1.0, atol=1e-10)

def test_rx_sparse_matrix_matches_dense_s0_5():
    theta = 1.234
    dense = RX.compute_matrix(theta)
    sparse = RX.compute_sparse_matrix(theta).toarray()
    assert np.allclose(dense, sparse, atol=1e-10)

def test_rx_generator_is_negative_half_pauli_x_s0_6():
    op = RX(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    assert np.allclose(qp.matrix(gen), -0.5 * qp.matrix(qp.PauliX(0)), atol=1e-10)

def test_rx_adjoint_negates_parameter_s0_7():
    op = RX(0.9, wires=2)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    assert np.isclose(adj.data[0], -0.9)
    assert adj.wires == op.wires
    assert np.allclose(qp.matrix(op) @ qp.matrix(adj), np.eye(2), atol=1e-10)

def test_rx_pow_scales_parameter_s0_8():
    op = RX(0.4, wires=0)
    powered = op.pow(3)
    assert len(powered) == 1
    assert isinstance(powered[0], RX)
    assert np.isclose(powered[0].data[0], 1.2)
    assert np.allclose(qp.matrix(powered[0]), qp.matrix(op) @ qp.matrix(op) @ qp.matrix(op), atol=1e-10)

def test_rx_controlled_returns_crx_s0_9():
    op = RX(0.3, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.CRX)
    assert ctrl.wires.tolist() == [0, 1]

def test_rx_simplify_identity_and_wrap_s0_10():
    assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RX(4 * np.pi, wires=0).simplify(), qp.Identity)
    simplified = RX(0.5 + 4 * np.pi, wires=0).simplify()
    assert isinstance(simplified, RX)
    assert np.isclose(simplified.data[0], 0.5, atol=1e-10)

def test_rx_single_qubit_rot_angles_s0_11():
    op = RX(0.77, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    assert np.isclose(angles[0], np.pi / 2)
    assert np.isclose(angles[1], 0.77)
    assert np.isclose(angles[2], -np.pi / 2)

def test_rx_decomposition_undefined_s0_12():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)

def test_rx_resource_params_empty_s0_13():
    assert RX(0.1, wires=0).resource_params == {}

def test_ry_matrix_matches_analytic_formula_s0_14():
    theta = 1.1
    mat = RY.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]])
    assert np.allclose(mat, expected, atol=1e-10)

def test_ry_matrix_is_unitary_and_special_s0_15():
    for theta in [0.0, 0.4, np.pi, -2.0, 3.3]:
        mat = RY.compute_matrix(theta)
        _assert_unitary(mat)
        assert np.isclose(np.linalg.det(mat), 1.0, atol=1e-10)

def test_ry_sparse_matrix_matches_dense_s0_16():
    theta = -0.6
    assert np.allclose(RY.compute_matrix(theta), RY.compute_sparse_matrix(theta).toarray(), atol=1e-10)

def test_ry_generator_is_negative_half_pauli_y_s0_17():
    op = RY(0.2, wires=0)
    gen = op.generator()
    assert np.allclose(qp.matrix(gen), -0.5 * qp.matrix(qp.PauliY(0)), atol=1e-10)

def test_ry_adjoint_and_pow_s0_18():
    op = RY(0.8, wires=1)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    assert np.isclose(adj.data[0], -0.8)
    assert np.allclose(qp.matrix(op) @ qp.matrix(adj), np.eye(2), atol=1e-10)
    powered = op.pow(2)
    assert np.isclose(powered[0].data[0], 1.6)
    assert np.allclose(qp.matrix(powered[0]), qp.matrix(op) @ qp.matrix(op), atol=1e-10)

def test_ry_controlled_returns_cry_s0_19():
    ctrl = RY(0.3, wires=2)._controlled(1)
    assert isinstance(ctrl, qp.CRY)
    assert ctrl.wires.tolist() == [1, 2]

def test_ry_simplify_s0_20():
    assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
    simplified = RY(0.3 + 4 * np.pi, wires=0).simplify()
    assert isinstance(simplified, RY)
    assert np.isclose(simplified.data[0], 0.3, atol=1e-10)

def test_ry_single_qubit_rot_angles_s0_21():
    angles = RY(0.9, wires=0).single_qubit_rot_angles()
    assert angles[0] == 0.0
    assert np.isclose(angles[1], 0.9)
    assert angles[2] == 0.0

def test_ry_decomposition_undefined_s0_22():
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)

def test_rz_matrix_matches_analytic_formula_s0_23():
    theta = 0.9
    mat = RZ.compute_matrix(theta)
    expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    assert np.allclose(mat, expected, atol=1e-10)

def test_rz_matrix_is_unitary_and_special_s0_24():
    for theta in [0.0, 0.5, np.pi, -1.7, 4.0]:
        mat = RZ.compute_matrix(theta)
        _assert_unitary(mat)
        assert np.isclose(np.linalg.det(mat), 1.0, atol=1e-10)

def test_rz_sparse_matrix_matches_dense_s0_25():
    theta = 2.2
    assert np.allclose(RZ.compute_matrix(theta), RZ.compute_sparse_matrix(theta).toarray(), atol=1e-10)

def test_rz_eigvals_match_diagonal_s0_26():
    for theta in [0.0, 0.7, np.pi, -2.3]:
        eig = RZ.compute_eigvals(theta)
        diag = np.diag(RZ.compute_matrix(theta))
        assert np.allclose(eig, diag, atol=1e-10)

def test_rz_eigvals_batched_s0_27():
    thetas = np.array([0.1, 0.5, 1.2])
    eig = RZ.compute_eigvals(thetas)
    assert eig.shape == (3, 2)
    for i, t in enumerate(thetas):
        assert np.allclose(eig[i], RZ.compute_eigvals(t), atol=1e-10)

def test_rz_generator_is_negative_half_pauli_z_s0_28():
    gen = RZ(0.4, wires=0).generator()
    assert np.allclose(qp.matrix(gen), -0.5 * qp.matrix(qp.PauliZ(0)), atol=1e-10)

def test_rz_adjoint_and_pow_s0_29():
    op = RZ(1.3, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    assert np.isclose(adj.data[0], -1.3)
    assert np.allclose(qp.matrix(op) @ qp.matrix(adj), np.eye(2), atol=1e-10)
    powered = op.pow(0.5)
    assert np.isclose(powered[0].data[0], 0.65)

def test_rz_controlled_returns_crz_s0_30():
    ctrl = RZ(0.3, wires=1)._controlled(0)
    assert isinstance(ctrl, qp.CRZ)
    assert ctrl.wires.tolist() == [0, 1]

def test_rz_simplify_s0_31():
    assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)
    simplified = RZ(0.25 + 4 * np.pi, wires=0).simplify()
    assert isinstance(simplified, RZ)
    assert np.isclose(simplified.data[0], 0.25, atol=1e-10)

def test_rz_single_qubit_rot_angles_s0_32():
    angles = RZ(0.6, wires=0).single_qubit_rot_angles()
    assert np.isclose(angles[0], 0.6)
    assert angles[1] == 0.0
    assert angles[2] == 0.0

def test_rz_decomposition_undefined_s0_33():
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_phaseshift_matrix_matches_analytic_formula_s0_34():
    phi = 0.8
    mat = PhaseShift.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * phi)])
    assert np.allclose(mat, expected, atol=1e-10)

def test_phaseshift_matrix_is_unitary_s0_35():
    for phi in [0.0, 0.3, np.pi, -1.4, 5.0]:
        _assert_unitary(PhaseShift.compute_matrix(phi))

def test_phaseshift_eigvals_match_diagonal_s0_36():
    for phi in [0.0, 0.9, np.pi, -2.0]:
        eig = PhaseShift.compute_eigvals(phi)
        diag = np.diag(PhaseShift.compute_matrix(phi))
        assert np.allclose(eig, diag, atol=1e-10)

def test_phaseshift_eigvals_batched_s0_37():
    phis = np.array([0.2, 0.7, 1.5])
    eig = PhaseShift.compute_eigvals(phis)
    assert eig.shape == (3, 2)
    for i, p in enumerate(phis):
        assert np.allclose(eig[i], PhaseShift.compute_eigvals(p), atol=1e-10)

def test_phaseshift_generator_is_projector_s0_38():
    gen = PhaseShift(0.5, wires=0).generator()
    assert isinstance(gen, qp.Projector)
    assert np.allclose(qp.matrix(gen), np.diag([0.0, 1.0]), atol=1e-10)

def test_phaseshift_adjoint_and_pow_s0_39():
    op = PhaseShift(0.6, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    assert np.isclose(adj.data[0], -0.6)
    assert np.allclose(qp.matrix(op) @ qp.matrix(adj), np.eye(2), atol=1e-10)
    powered = op.pow(2)
    assert np.isclose(powered[0].data[0], 1.2)

def test_phaseshift_controlled_returns_controlled_phase_shift_s0_40():
    ctrl = PhaseShift(0.3, wires=1)._controlled(0)
    assert isinstance(ctrl, qp.ControlledPhaseShift)
    assert ctrl.wires.tolist() == [0, 1]

def test_phaseshift_simplify_s0_41():
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    simplified = PhaseShift(0.4 + 2 * np.pi, wires=0).simplify()
    assert isinstance(simplified, PhaseShift)
    assert np.isclose(simplified.data[0], 0.4, atol=1e-10)

def test_phaseshift_single_qubit_rot_angles_s0_42():
    angles = PhaseShift(0.5, wires=0).single_qubit_rot_angles()
    assert np.isclose(angles[0], 0.5)
    assert angles[1] == 0.0
    assert angles[2] == 0.0

def test_phaseshift_label_uses_Rphi_s0_43():
    label = PhaseShift(0.5, wires=0).label()
    assert 'Rϕ' in label

def test_rot_matrix_matches_analytic_formula_s0_44():
    phi, theta, omega = (0.3, 0.7, 1.1)
    mat = Rot.compute_matrix(phi, theta, omega)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    assert np.allclose(mat, expected, atol=1e-10)

def test_rot_matrix_is_unitary_and_special_s0_45():
    for params in [(0.0, 0.0, 0.0), (0.3, 0.7, 1.1), (np.pi, np.pi / 2, 0.0), (-1.0, 2.0, -0.5)]:
        mat = Rot.compute_matrix(*params)
        _assert_unitary(mat)
        assert np.isclose(np.linalg.det(mat), 1.0, atol=1e-10)

def test_rot_adjoint_swaps_and_negates_s0_46():
    op = Rot(0.3, 0.7, 1.1, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    assert np.allclose(adj.data, [-1.1, -0.7, -0.3])
    assert np.allclose(qp.matrix(op) @ qp.matrix(adj), np.eye(2), atol=1e-10)

def test_rot_controlled_returns_crot_s0_47():
    ctrl = Rot(0.1, 0.2, 0.3, wires=1)._controlled(0)
    assert isinstance(ctrl, qp.CRot)
    assert ctrl.wires.tolist() == [0, 1]

def test_rot_single_qubit_rot_angles_returns_data_s0_48():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    angles = op.single_qubit_rot_angles()
    assert np.allclose(angles, [0.1, 0.2, 0.3])

def test_rot_simplify_identity_s0_49():
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(Rot(4 * np.pi, 0.0, 4 * np.pi, wires=0).simplify(), qp.Identity)

def test_rot_simplify_to_rx_s0_50():
    op = Rot(np.pi / 2, 0.5, 7 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.isclose(simplified.data[0], 0.5)

def test_rot_simplify_to_ry_s0_51():
    op = Rot(0.0, 0.5, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.isclose(simplified.data[0], 0.5)

def test_rot_simplify_to_rz_s0_52():
    op = Rot(0.3, 0.0, 0.4, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    assert np.isclose(simplified.data[0], 0.7, atol=1e-10)

def test_rot_simplify_to_hadamard_s0_53():
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Hadamard)

def test_rot_simplify_generic_returns_rot_s0_54():
    op = Rot(0.3, 0.7, 1.1, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Rot)
    assert np.allclose(simplified.data, [0.3, 0.7, 1.1])

def test_u1_matrix_matches_phaseshift_s0_55():
    phi = 0.9
    assert np.allclose(U1.compute_matrix(phi), PhaseShift.compute_matrix(phi), atol=1e-10)

def test_u1_matrix_is_unitary_s0_56():
    for phi in [0.0, 0.5, np.pi, -1.2]:
        _assert_unitary(U1.compute_matrix(phi))

def test_u1_generator_is_projector_s0_57():
    gen = U1(0.5, wires=0).generator()
    assert isinstance(gen, qp.Projector)
    assert np.allclose(qp.matrix(gen), np.diag([0.0, 1.0]), atol=1e-10)

def test_u1_decomposition_is_phaseshift_s0_58():
    phi = 0.6
    decomp = U1.compute_decomposition(phi, wires=0)
    assert len(decomp) == 1
    assert isinstance(decomp[0], PhaseShift)
    assert np.allclose(qp.matrix(decomp[0]), U1.compute_matrix(phi), atol=1e-10)

def test_u1_adjoint_and_pow_s0_59():
    op = U1(0.7, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    assert np.isclose(adj.data[0], -0.7)
    assert np.allclose(qp.matrix(op) @ qp.matrix(adj), np.eye(2), atol=1e-10)
    powered = op.pow(3)
    assert np.isclose(powered[0].data[0], 2.1)

def test_u1_simplify_s0_60():
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    simplified = U1(0.3 + 2 * np.pi, wires=0).simplify()
    assert isinstance(simplified, U1)
    assert np.isclose(simplified.data[0], 0.3, atol=1e-10)

def test_u2_matrix_matches_analytic_formula_s0_61():
    phi, delta = (0.4, 0.9)
    mat = U2.compute_matrix(phi, delta)
    expected = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    assert np.allclose(mat, expected, atol=1e-10)

def test_u2_matrix_is_unitary_s0_62():
    for phi, delta in [(0.0, 0.0), (0.3, 0.7), (np.pi, np.pi / 2), (-1.0, 2.0)]:
        _assert_unitary(U2.compute_matrix(phi, delta))

def test_u2_adjoint_is_inverse_s0_63():
    op = U2(0.4, 0.9, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    assert np.allclose(qp.matrix(op) @ qp.matrix(adj), np.eye(2), atol=1e-10)

def test_u2_simplify_identity_like_to_ry_s0_64():
    op = U2(0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.isclose(simplified.data[0], np.pi / 2)

def test_u2_simplify_to_rx_s0_65():
    op = U2(3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.isclose(simplified.data[0], np.pi / 2)
    op2 = U2(np.pi / 2, 3 * np.pi / 2, wires=0)
    simplified2 = op2.simplify()
    assert isinstance(simplified2, RX)
    assert np.isclose(simplified2.data[0], 3 * np.pi / 2)

def test_u2_simplify_generic_returns_u2_s0_66():
    op = U2(0.4, 0.9, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U2)
    assert np.allclose(simplified.data, [0.4, 0.9])

def test_u3_matrix_matches_analytic_formula_s0_67():
    theta, phi, delta = (0.6, 0.4, 0.9)
    mat = U3.compute_matrix(theta, phi, delta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    assert np.allclose(mat, expected, atol=1e-10)

def test_u3_matrix_is_unitary_s0_68():
    for params in [(0.0, 0.0, 0.0), (0.6, 0.4, 0.9), (np.pi, np.pi / 2, 0.0), (-1.0, 2.0, -0.5)]:
        _assert_unitary(U3.compute_matrix(*params))

def test_u3_adjoint_is_inverse_s0_69():
    op = U3(0.6, 0.4, 0.9, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    assert np.allclose(qp.matrix(op) @ qp.matrix(adj), np.eye(2), atol=1e-10)

def test_u3_simplify_identity_s0_70():
    op = U3(0.0, 0.0, 0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_u3_simplify_to_phaseshift_s0_71():
    op = U3(0.0, 0.5, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    assert np.isclose(simplified.data[0], 0.5)

def test_u3_simplify_to_rx_s0_72():
    op = U3(0.7, 3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.isclose(simplified.data[0], 0.7)

def test_u3_simplify_to_ry_s0_73():
    op = U3(0.7, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.isclose(simplified.data[0], 0.7)

def test_u3_simplify_generic_returns_u3_s0_74():
    op = U3(0.6, 0.4, 0.9, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U3)
    assert np.allclose(simplified.data, [0.6, 0.4, 0.9])

def test_u2_equals_u3_with_theta_pi_half_s0_75():
    phi, delta = (0.4, 0.9)
    u2 = qp.matrix(U2(phi, delta, wires=0))
    u3 = qp.matrix(U3(np.pi / 2, phi, delta, wires=0))
    assert np.allclose(u2, u3, atol=1e-10)

def test_u1_equals_phaseshift_s0_76():
    phi = 0.7
    assert np.allclose(qp.matrix(U1(phi, wires=0)), qp.matrix(PhaseShift(phi, wires=0)), atol=1e-10)

def test_rx_batched_matrix_shape_and_values_s0_77():
    thetas = np.array([0.0, 0.5, 1.0])
    mats = RX.compute_matrix(thetas)
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        assert np.allclose(mats[i], RX.compute_matrix(t), atol=1e-10)

def test_rz_batched_matrix_shape_and_values_s0_78():
    thetas = np.array([0.1, 0.4, 0.9])
    mats = RZ.compute_matrix(thetas)
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        assert np.allclose(mats[i], RZ.compute_matrix(t), atol=1e-10)

def test_phaseshift_batched_matrix_shape_and_values_s0_79():
    phis = np.array([0.0, 0.3, 0.8])
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        assert np.allclose(mats[i], PhaseShift.compute_matrix(p), atol=1e-10)

def test_rot_batched_matrix_shape_and_values_s0_80():
    phis = np.array([0.1, 0.2])
    thetas = np.array([0.3, 0.4])
    omegas = np.array([0.5, 0.6])
    mats = Rot.compute_matrix(phis, thetas, omegas)
    assert mats.shape == (2, 2, 2)
    for i in range(2):
        assert np.allclose(mats[i], Rot.compute_matrix(phis[i], thetas[i], omegas[i]), atol=1e-10)

@pytest.mark.parametrize('op_cls, num_params', [(RX, 1), (RY, 1), (RZ, 1), (PhaseShift, 1), (Rot, 3), (U1, 1), (U2, 2), (U3, 3)])
def test_num_params_and_wires_s0_81(op_cls, num_params):
    assert op_cls.num_params == num_params
    assert op_cls.num_wires == 1

def test_parameter_frequencies_s0_82():
    assert RX.parameter_frequencies == [(1,)]
    assert RY.parameter_frequencies == [(1,)]
    assert RZ.parameter_frequencies == [(1,)]
    assert PhaseShift.parameter_frequencies == [(1,)]
    assert Rot.parameter_frequencies == [(1,), (1,), (1,)]
    assert U1.parameter_frequencies == [(1,)]
    assert U2.parameter_frequencies == [(1,), (1,)]
    assert U3.parameter_frequencies == [(1,), (1,), (1,)]

def test_grad_method_is_A_s0_83():
    for op_cls in [RX, RY, RZ, PhaseShift, Rot, U1, U2, U3]:
        assert op_cls.grad_method == 'A'

def test_basis_attributes_s0_84():
    assert RX.basis == 'X'
    assert RY.basis == 'Y'
    assert RZ.basis == 'Z'
    assert PhaseShift.basis == 'Z'

def test_resource_params_empty_for_all_s0_85():
    assert RX(0.1, wires=0).resource_params == {}
    assert RY(0.1, wires=0).resource_params == {}
    assert RZ(0.1, wires=0).resource_params == {}
    assert PhaseShift(0.1, wires=0).resource_params == {}
    assert Rot(0.1, 0.2, 0.3, wires=0).resource_params == {}
    assert U1(0.1, wires=0).resource_params == {}
    assert U2(0.1, 0.2, wires=0).resource_params == {}
    assert U3(0.1, 0.2, 0.3, wires=0).resource_params == {}

# === Segment 1 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def _unitary_s1(op):
    return qp.matrix(op)

def _assert_unitary_s1(mat, tol=1e-08):
    mat = np.asarray(mat)
    eye = np.eye(mat.shape[-1], dtype=mat.dtype)
    assert np.allclose(mat @ np.conj(mat.T), eye, atol=tol)

def test_phaseshift_decomposition_matches_matrix_s1_1():
    phi = 0.7
    decomp = PhaseShift.compute_decomposition(phi, wires=0)
    assert len(decomp) == 2
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], qp.GlobalPhase)
    total = qp.matrix(decomp[0]) * qp.matrix(decomp[1])[0, 0]
    assert np.allclose(total, PhaseShift.compute_matrix(phi), atol=1e-10)

def test_rot_equals_rz_ry_rz_product_s1_2():
    phi, theta, omega = (0.3, 0.8, 1.4)
    rot = qp.matrix(Rot(phi, theta, omega, wires=0))
    product = qp.matrix(RZ(omega, wires=0)) @ qp.matrix(RY(theta, wires=0)) @ qp.matrix(RZ(phi, wires=0))
    assert np.allclose(rot, product, atol=1e-10)

# === Segment 2 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def _unitary_s2(op):
    return qp.matrix(op)

def _assert_unitary_s2(mat, tol=1e-08):
    mat = np.asarray(mat)
    eye = np.eye(mat.shape[-1], dtype=mat.dtype)
    assert np.allclose(mat @ np.conj(mat.T), eye, atol=tol)

def test_rot_decomposition_matches_matrix_s2_1():
    phi, theta, omega = (0.4, 0.9, 1.3)
    decomp = Rot.compute_decomposition(phi, theta, omega, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], RY)
    assert isinstance(decomp[2], RZ)
    total = qp.matrix(decomp[2]) @ qp.matrix(decomp[1]) @ qp.matrix(decomp[0])
    assert np.allclose(total, Rot.compute_matrix(phi, theta, omega), atol=1e-10)

def test_u2_decomposition_matches_matrix_s2_2():
    phi, delta = (0.5, 1.2)
    decomp = U2.compute_decomposition(phi, delta, wires=0)
    assert len(decomp) == 3
    total = qp.matrix(decomp[2]) @ qp.matrix(decomp[1]) @ qp.matrix(decomp[0])
    assert np.allclose(total, U2.compute_matrix(phi, delta), atol=1e-10)

def test_u3_decomposition_matches_matrix_s2_3():
    theta, phi, delta = (0.6, 0.4, 0.9)
    decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
    assert len(decomp) == 3
    total = qp.matrix(decomp[2]) @ qp.matrix(decomp[1]) @ qp.matrix(decomp[0])
    assert np.allclose(total, U3.compute_matrix(theta, phi, delta), atol=1e-10)

# === Segment 3 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def _assert_unitary_s3(mat, tol=1e-08):
    mat = np.asarray(mat)
    eye = np.eye(mat.shape[-1], dtype=mat.dtype)
    assert np.allclose(mat @ np.conj(mat.T), eye, atol=tol)

def test_phaseshift_compute_matrix_scalar_matches_expected_s3_1():
    phi = 0.5
    mat = PhaseShift.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * phi)])
    assert np.allclose(mat, expected, atol=1e-12)
    _assert_unitary_s3(mat)

def test_phaseshift_compute_matrix_scalar_zero_is_identity_s3_2():
    mat = PhaseShift.compute_matrix(0.0)
    assert np.allclose(mat, np.eye(2), atol=1e-12)

def test_phaseshift_compute_matrix_batched_shape_and_values_s3_3():
    phis = np.array([0.0, 0.5, 1.0, -0.7])
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (4, 2, 2)
    for i, phi in enumerate(phis):
        expected = np.diag([1.0, np.exp(1j * phi)])
        assert np.allclose(mats[i], expected, atol=1e-12)
        _assert_unitary_s3(mats[i])

def test_phaseshift_compute_matrix_batched_diagonal_structure_s3_4():
    phis = np.array([0.1, 0.2, 0.3])
    mats = PhaseShift.compute_matrix(phis)
    for m in mats:
        assert np.allclose(np.diag(np.diag(m)), m, atol=1e-12)
        assert np.isclose(m[0, 0], 1.0, atol=1e-12)

def test_phaseshift_matrix_via_operation_matches_static_s3_5():
    op = PhaseShift(0.7, wires=0)
    assert np.allclose(qp.matrix(op), PhaseShift.compute_matrix(0.7), atol=1e-12)

def test_rot_compute_matrix_matches_rz_ry_rz_product_s3_6():
    phi, theta, omega = (0.1, 0.2, 0.3)
    mat = Rot.compute_matrix(phi, theta, omega)
    expected = RZ.compute_matrix(omega) @ RY.compute_matrix(theta) @ RZ.compute_matrix(phi)
    assert np.allclose(mat, expected, atol=1e-12)
    _assert_unitary_s3(mat)

def test_rot_compute_matrix_known_values_s3_7():
    phi, theta, omega = (0.1, 0.2, 0.3)
    mat = Rot.compute_matrix(phi, theta, omega)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    assert np.allclose(mat, expected, atol=1e-12)

def test_rot_compute_matrix_zero_angles_is_identity_s3_8():
    mat = Rot.compute_matrix(0.0, 0.0, 0.0)
    assert np.allclose(mat, np.eye(2), atol=1e-12)

def test_rot_compute_matrix_batched_shape_and_values_s3_9():
    phis = np.array([0.1, 0.2, 0.3])
    thetas = np.array([0.4, 0.5, 0.6])
    omegas = np.array([0.7, 0.8, 0.9])
    mats = Rot.compute_matrix(phis, thetas, omegas)
    assert mats.shape == (3, 2, 2)
    for i in range(3):
        expected = Rot.compute_matrix(phis[i], thetas[i], omegas[i])
        assert np.allclose(mats[i], expected, atol=1e-12)
        _assert_unitary_s3(mats[i])

def test_rot_matrix_via_operation_matches_static_s3_10():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    assert np.allclose(qp.matrix(op), Rot.compute_matrix(0.1, 0.2, 0.3), atol=1e-12)

def test_u1_compute_matrix_scalar_matches_expected_s3_11():
    phi = 0.5
    mat = U1.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * phi)])
    assert np.allclose(mat, expected, atol=1e-12)
    _assert_unitary_s3(mat)

def test_u1_compute_matrix_scalar_zero_is_identity_s3_12():
    mat = U1.compute_matrix(0.0)
    assert np.allclose(mat, np.eye(2), atol=1e-12)

def test_u1_compute_matrix_batched_shape_and_values_s3_13():
    phis = np.array([0.0, 0.5, 1.0, -0.7])
    mats = U1.compute_matrix(phis)
    assert mats.shape == (4, 2, 2)
    for i, phi in enumerate(phis):
        expected = np.diag([1.0, np.exp(1j * phi)])
        assert np.allclose(mats[i], expected, atol=1e-12)
        _assert_unitary_s3(mats[i])

def test_u1_compute_matrix_batched_diagonal_structure_s3_14():
    phis = np.array([0.1, 0.2, 0.3])
    mats = U1.compute_matrix(phis)
    for m in mats:
        assert np.allclose(np.diag(np.diag(m)), m, atol=1e-12)
        assert np.isclose(m[0, 0], 1.0, atol=1e-12)

def test_u1_matrix_via_operation_matches_static_s3_15():
    op = U1(0.7, wires=0)
    assert np.allclose(qp.matrix(op), U1.compute_matrix(0.7), atol=1e-12)

def test_u1_equals_phaseshift_matrix_s3_16():
    phi = 0.9
    assert np.allclose(U1.compute_matrix(phi), PhaseShift.compute_matrix(phi), atol=1e-12)

def test_phaseshift_u1_batched_consistency_s3_17():
    phis = np.array([0.0, 0.3, 0.6, 0.9])
    assert np.allclose(PhaseShift.compute_matrix(phis), U1.compute_matrix(phis), atol=1e-12)

def test_rot_composition_identity_s3_18():
    theta = 0.6
    assert np.allclose(Rot.compute_matrix(0.0, theta, 0.0), RY.compute_matrix(theta), atol=1e-12)

def test_rot_adjoint_relation_s3_19():
    phi, theta, omega = (0.2, 0.4, 0.6)
    mat = Rot.compute_matrix(phi, theta, omega)
    adj = Rot.compute_matrix(-omega, -theta, -phi)
    assert np.allclose(mat @ adj, np.eye(2), atol=1e-12)

def test_phaseshift_pow_consistency_s3_20():
    phi = 0.4
    mat = PhaseShift.compute_matrix(phi)
    mat2 = PhaseShift.compute_matrix(2 * phi)
    assert np.allclose(mat @ mat, mat2, atol=1e-12)

def test_u1_pow_consistency_s3_21():
    phi = 0.4
    mat = U1.compute_matrix(phi)
    mat2 = U1.compute_matrix(2 * phi)
    assert np.allclose(mat @ mat, mat2, atol=1e-12)

def test_phaseshift_batched_interface_numpy_s3_22():
    phis = np.linspace(0.0, 1.0, 5)
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (5, 2, 2)
    for m in mats:
        _assert_unitary_s3(m)

def test_u1_batched_interface_numpy_s3_23():
    phis = np.linspace(0.0, 1.0, 5)
    mats = U1.compute_matrix(phis)
    assert mats.shape == (5, 2, 2)
    for m in mats:
        _assert_unitary_s3(m)

def test_rot_batched_interface_numpy_s3_24():
    phis = np.linspace(0.0, 1.0, 4)
    thetas = np.linspace(0.1, 0.5, 4)
    omegas = np.linspace(0.2, 0.6, 4)
    mats = Rot.compute_matrix(phis, thetas, omegas)
    assert mats.shape == (4, 2, 2)
    for m in mats:
        _assert_unitary_s3(m)

# === Segment 4 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def test_qsc_noobs_r1_can_replace_basic_s4_1():
    assert _can_replace(0, 1e-12) is True
    assert _can_replace(0.0, 0.0) is True
    assert _can_replace(1.0, 1.0 + 1e-15) is True
    assert _can_replace(1.0, 2.0) is False
    assert _can_replace(np.pi, np.pi) is True

def test_qsc_noobs_r1_rx_matrix_exact_complex_s4_2():
    theta = 0.37
    m = RX.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(m, ref, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(m[0, 1])) > 0.001

def test_qsc_noobs_r1_rx_sparse_matches_dense_s4_3():
    theta = 0.73
    dense = RX.compute_matrix(theta)
    sparse = RX.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_rx_adjoint_changes_and_inverts_s4_4():
    op = RX(0.37, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    assert adj.data[0] == -0.37
    np.testing.assert_allclose(adj.matrix(), op.matrix().conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(adj.adjoint().matrix(), op.matrix(), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_rx_pow_s4_5():
    op = RX(0.37, wires=0)
    p = op.pow(3)
    assert len(p) == 1
    assert isinstance(p[0], RX)
    assert p[0].data[0] == pytest.approx(0.37 * 3)
    np.testing.assert_allclose(p[0].matrix(), op.matrix() @ op.matrix() @ op.matrix(), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_rx_controlled_s4_6():
    op = RX(0.37, wires=1)
    c = op._controlled(0)
    assert isinstance(c, qp.CRX)
    assert c.wires.tolist() == [0, 1]
    m = c.matrix()
    rx = RX.compute_matrix(0.37)
    np.testing.assert_allclose(m[:2, :2], np.eye(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m[2:, 2:], rx, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_rx_simplify_identity_and_keep_s4_7():
    assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RX(4 * np.pi, wires=0).simplify(), qp.Identity)
    s = RX(0.37, wires=0).simplify()
    assert isinstance(s, RX)
    assert s.data[0] == pytest.approx(0.37)

def test_qsc_noobs_r1_rx_single_qubit_rot_angles_s4_8():
    op = RX(0.37, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    assert angles[0] == pytest.approx(np.pi / 2)
    assert angles[1] == pytest.approx(0.37)
    assert angles[2] == pytest.approx(-np.pi / 2)

def test_qsc_noobs_r1_rx_generator_s4_9():
    op = RX(0.37, wires=0)
    g = op.generator()
    m = qp.matrix(g)
    np.testing.assert_allclose(m, -0.5 * np.array([[0, 1], [1, 0]]), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_rx_decomposition_undefined_s4_10():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.37, wires=0)

def test_qsc_noobs_r1_ry_matrix_exact_s4_11():
    theta = 0.73
    m = RY.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([[c, -s], [s, c]], dtype=complex)
    np.testing.assert_allclose(m, ref, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_ry_sparse_matches_dense_s4_12():
    theta = 0.37
    np.testing.assert_allclose(RY.compute_sparse_matrix(theta).toarray(), RY.compute_matrix(theta), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_ry_adjoint_and_pow_s4_13():
    op = RY(0.37, wires=0)
    adj = op.adjoint()
    assert adj.data[0] == -0.37
    np.testing.assert_allclose(adj.matrix(), op.matrix().conj().T, rtol=1e-12, atol=1e-12)
    p = op.pow(2)
    assert p[0].data[0] == pytest.approx(0.74)
    np.testing.assert_allclose(p[0].matrix(), op.matrix() @ op.matrix(), rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_ry_controlled_s4_14():
    op = RY(0.37, wires=2)
    c = op._controlled(1)
    assert isinstance(c, qp.CRY)
    assert c.wires.tolist() == [1, 2]
    m = c.matrix()
    np.testing.assert_allclose(m[:2, :2], np.eye(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m[2:, 2:], RY.compute_matrix(0.37), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_ry_simplify_s4_15():
    assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
    s = RY(0.37, wires=0).simplify()
    assert isinstance(s, RY)
    assert s.data[0] == pytest.approx(0.37)

def test_qsc_noobs_r1_ry_rot_angles_and_generator_s4_16():
    op = RY(0.37, wires=0)
    assert op.single_qubit_rot_angles() == [0.0, 0.37, 0.0]
    g = op.generator()
    m = qp.matrix(g)
    Y = np.array([[0, -1j], [1j, 0]])
    np.testing.assert_allclose(m, -0.5 * Y, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_ry_decomposition_undefined_s4_17():
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.37, wires=0)

def test_qsc_noobs_r1_rz_matrix_and_eigvals_s4_18():
    theta = 0.37
    m = RZ.compute_matrix(theta)
    ref = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(m, ref, rtol=1e-12, atol=1e-12)
    ev = RZ.compute_eigvals(theta)
    np.testing.assert_allclose(ev, np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)]), rtol=1e-12, atol=1e-12)
    assert abs(np.imag(m[0, 0])) > 0.001

def test_qsc_noobs_r1_rz_sparse_matches_dense_s4_19():
    theta = 0.73
    np.testing.assert_allclose(RZ.compute_sparse_matrix(theta).toarray(), RZ.compute_matrix(theta), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_rz_adjoint_pow_controlled_s4_20():
    op = RZ(0.37, wires=0)
    adj = op.adjoint()
    assert adj.data[0] == -0.37
    np.testing.assert_allclose(adj.matrix(), op.matrix().conj().T, rtol=1e-12, atol=1e-12)
    p = op.pow(3)
    assert p[0].data[0] == pytest.approx(1.11)
    c = op._controlled(1)
    assert isinstance(c, qp.CRZ)
    assert c.wires.tolist() == [1, 0]

def test_qsc_noobs_r1_rz_simplify_and_angles_s4_21():
    assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)
    s = RZ(0.37, wires=0).simplify()
    assert isinstance(s, RZ)
    assert s.data[0] == pytest.approx(0.37)
    assert RZ(0.37, wires=0).single_qubit_rot_angles() == [0.37, 0.0, 0.0]

def test_qsc_noobs_r1_rz_generator_s4_22():
    g = RZ(0.37, wires=0).generator()
    m = qp.matrix(g)
    Z = np.array([[1, 0], [0, -1]])
    np.testing.assert_allclose(m, -0.5 * Z, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_rz_decomposition_undefined_s4_23():
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.37, wires=0)

def test_qsc_noobs_r1_phaseshift_matrix_eigvals_s4_24():
    phi = 0.37
    m = PhaseShift.compute_matrix(phi)
    ref = np.diag([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(m, ref, rtol=1e-12, atol=1e-12)
    ev = PhaseShift.compute_eigvals(phi)
    np.testing.assert_allclose(ev, np.array([1.0, np.exp(1j * phi)]), rtol=1e-12, atol=1e-12)
    assert abs(np.imag(m[1, 1])) > 0.001

def test_qsc_noobs_r1_phaseshift_adjoint_pow_controlled_s4_25():
    op = PhaseShift(0.37, wires=0)
    adj = op.adjoint()
    assert adj.data[0] == -0.37
    np.testing.assert_allclose(adj.matrix(), op.matrix().conj().T, rtol=1e-12, atol=1e-12)
    p = op.pow(2)
    assert p[0].data[0] == pytest.approx(0.74)
    c = op._controlled(1)
    assert isinstance(c, qp.ControlledPhaseShift)
    assert c.wires.tolist() == [1, 0]

def test_qsc_noobs_r1_phaseshift_simplify_and_angles_s4_26():
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(PhaseShift(2 * np.pi, wires=0).simplify(), qp.Identity)
    s = PhaseShift(0.37, wires=0).simplify()
    assert isinstance(s, PhaseShift)
    assert s.data[0] == pytest.approx(0.37)
    assert PhaseShift(0.37, wires=0).single_qubit_rot_angles() == [0.37, 0.0, 0.0]

def test_qsc_noobs_r1_phaseshift_generator_s4_27():
    g = PhaseShift(0.37, wires=0).generator()
    m = qp.matrix(g)
    ref = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(m, ref, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_rot_matrix_exact_s4_28():
    phi, theta, omega = (0.37, 0.73, 1.11)
    m = Rot.compute_matrix(phi, theta, omega)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    np.testing.assert_allclose(m, ref, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(m[0, 1])) > 0.001

def test_qsc_noobs_r1_rot_adjoint_s4_29():
    op = Rot(0.37, 0.73, 1.11, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    assert adj.data[0] == pytest.approx(-1.11)
    assert adj.data[1] == pytest.approx(-0.73)
    assert adj.data[2] == pytest.approx(-0.37)
    np.testing.assert_allclose(adj.matrix(), op.matrix().conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_rot_controlled_s4_30():
    op = Rot(0.37, 0.73, 1.11, wires=2)
    c = op._controlled(1)
    assert isinstance(c, qp.CRot)
    assert c.wires.tolist() == [1, 2]

def test_qsc_noobs_r1_rot_simplify_branches_s4_31():
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    s = Rot(np.pi / 2, 0.37, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(s, RX)
    assert s.data[0] == pytest.approx(0.37)
    s = Rot(0.0, 0.37, 0.0, wires=0).simplify()
    assert isinstance(s, RY)
    s = Rot(0.37, 0.0, 0.73, wires=0).simplify()
    assert isinstance(s, RZ)
    assert s.data[0] == pytest.approx((0.37 + 0.73) % (4 * np.pi))
    s = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
    assert isinstance(s, qp.Hadamard)
    s = Rot(0.37, 0.73, 1.11, wires=0).simplify()
    assert isinstance(s, Rot)

def test_qsc_noobs_r1_u1_matrix_s4_32():
    phi = 0.37
    m = U1.compute_matrix(phi)
    ref = np.diag([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(m, ref, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(m[1, 1])) > 0.001

def test_qsc_noobs_r1_u1_decomposition_s4_33():
    phi = 0.37
    decomp = U1.compute_decomposition(phi, wires=0)
    assert len(decomp) == 1
    assert isinstance(decomp[0], PhaseShift)
    np.testing.assert_allclose(qp.matrix(decomp[0]), U1.compute_matrix(phi), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_u1_adjoint_pow_simplify_s4_34():
    op = U1(0.37, wires=0)
    adj = op.adjoint()
    assert adj.data[0] == -0.37
    np.testing.assert_allclose(adj.matrix(), op.matrix().conj().T, rtol=1e-12, atol=1e-12)
    p = op.pow(2)
    assert p[0].data[0] == pytest.approx(0.74)
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    s = U1(0.37, wires=0).simplify()
    assert isinstance(s, U1)
    assert s.data[0] == pytest.approx(0.37)

def test_qsc_noobs_r1_u1_generator_s4_35():
    g = U1(0.37, wires=0).generator()
    m = qp.matrix(g)
    ref = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(m, ref, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_u2_matrix_exact_s4_36():
    phi, delta = (0.37, 0.73)
    m = U2.compute_matrix(phi, delta)
    ref = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    np.testing.assert_allclose(m, ref, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(m[0, 1])) > 0.001

def test_qsc_noobs_r1_u2_adjoint_s4_37():
    phi, delta = (0.37, 0.73)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    np.testing.assert_allclose(adj.matrix(), op.matrix().conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_u2_simplify_branches_s4_38():
    s = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(s, RY)
    assert s.data[0] == pytest.approx(np.pi / 2)
    s = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(s, RX)
    assert s.data[0] == pytest.approx(np.pi / 2)
    s = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(s, RX)
    assert s.data[0] == pytest.approx(3 * np.pi / 2)
    s = U2(0.37, 0.73, wires=0).simplify()
    assert isinstance(s, U2)

def test_qsc_noobs_r1_u3_matrix_exact_s4_39():
    theta, phi, delta = (0.37, 0.73, 1.11)
    m = U3.compute_matrix(theta, phi, delta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    np.testing.assert_allclose(m, ref, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(m[0, 1])) > 0.001

def test_qsc_noobs_r1_u3_adjoint_s4_40():
    theta, phi, delta = (0.37, 0.73, 1.11)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    np.testing.assert_allclose(adj.matrix(), op.matrix().conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_u3_simplify_branches_s4_41():
    assert isinstance(U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    s = U3(0.0, 0.37, 0.0, wires=0).simplify()
    assert isinstance(s, PhaseShift)
    assert s.data[0] == pytest.approx(0.37)
    s = U3(0.37, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(s, RX)
    assert s.data[0] == pytest.approx(0.37)
    s = U3(0.37, 0.0, 0.0, wires=0).simplify()
    assert isinstance(s, RY)
    assert s.data[0] == pytest.approx(0.37)
    s = U3(0.37, 0.73, 1.11, wires=0).simplify()
    assert isinstance(s, U3)

def test_qsc_noobs_r1_u2_equals_u3_special_s4_42():
    phi, delta = (0.37, 0.73)
    np.testing.assert_allclose(U2.compute_matrix(phi, delta), U3.compute_matrix(np.pi / 2, phi, delta), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_phaseshift_equals_u1_s4_43():
    phi = 0.37
    np.testing.assert_allclose(PhaseShift.compute_matrix(phi), U1.compute_matrix(phi), rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('mat', [RX.compute_matrix(0.37), RY.compute_matrix(0.73), RZ.compute_matrix(1.11), PhaseShift.compute_matrix(0.37), Rot.compute_matrix(0.37, 0.73, 1.11), U1.compute_matrix(0.37), U2.compute_matrix(0.37, 0.73), U3.compute_matrix(0.37, 0.73, 1.11)])
def test_qsc_noobs_r1_all_gates_unitary_s4_44(mat):
    d = mat.shape[0]
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), rtol=1e-12, atol=1e-12)
    assert abs(abs(np.linalg.det(mat)) - 1.0) < 1e-10

def test_qsc_noobs_r1_rx_batched_matrix_s4_45():
    thetas = np.array([0.37, 0.73, 1.11])
    m = RX.compute_matrix(thetas)
    assert m.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(m[i], RX.compute_matrix(t), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_rz_batched_eigvals_s4_46():
    thetas = np.array([0.37, 0.73])
    ev = RZ.compute_eigvals(thetas)
    assert ev.shape == (2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(ev[i], RZ.compute_eigvals(t), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_phaseshift_batched_matrix_s4_47():
    phis = np.array([0.37, 0.73])
    m = PhaseShift.compute_matrix(phis)
    assert m.shape == (2, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(m[i], PhaseShift.compute_matrix(p), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_u3_batched_matrix_s4_48():
    thetas = np.array([0.37, 0.73])
    phis = np.array([0.11, 0.22])
    deltas = np.array([0.33, 0.44])
    m = U3.compute_matrix(thetas, phis, deltas)
    assert m.shape == (2, 2, 2)
    for i in range(2):
        np.testing.assert_allclose(m[i], U3.compute_matrix(thetas[i], phis[i], deltas[i]), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_rx_action_on_complex_state_s4_49():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    theta = 0.37
    out = RX.compute_matrix(theta) @ psi
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([c * psi[0] - 1j * s * psi[1], -1j * s * psi[0] + c * psi[1]])
    np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12)
    assert abs(np.linalg.norm(out) - 1.0) < 1e-12

# === Segment 5 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def _apply_decomp(decomp):
    """Compose a decomposition into a single 2x2 unitary, handling GlobalPhase."""
    U = np.eye(2, dtype=complex)
    for op in decomp:
        m = qp.matrix(op)
        if m.shape == (1, 1):
            U = U * m[0, 0]
        else:
            U = U @ m
    return U

def test_qsc_noobs_r1_phaseshift_decomposition_s5_1():
    phi = 0.37
    decomp = PhaseShift.compute_decomposition(phi, wires=0)
    assert len(decomp) == 2
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], qp.GlobalPhase)
    U = _apply_decomp(decomp)
    np.testing.assert_allclose(U, PhaseShift.compute_matrix(phi), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_phaseshift_label_s5_2():
    op = PhaseShift(0.37, wires=0)
    assert op.label() == 'Rϕ'

def test_qsc_noobs_r1_rot_angles_s5_3():
    op = Rot(0.37, 0.73, 1.11, wires=0)
    angles = op.single_qubit_rot_angles()
    assert list(angles) == [0.37, 0.73, 1.11]

# === Segment 6 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def _rot_reference(phi, theta, omega):
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _u3_reference(theta, phi, delta):
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def test_qsc_noobs_r2_phaseshift_matrix_scalar_exact_s6_1():
    """Scalar phi: exact diag(1, exp(i phi)) with complex off-diagonal zero."""
    phi = 0.37
    M = PhaseShift.compute_matrix(phi)
    expected = np.diag([1.0 + 0j, np.exp(1j * phi)])
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert M[0, 1] == 0
    assert M[1, 0] == 0
    np.testing.assert_allclose(M @ M.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_phaseshift_matrix_batched_exact_s6_2():
    """Batched phi: shape (n,2,2), each slice diag(1, exp(i phi_k))."""
    phis = np.array([0.0, 0.37, 0.73, np.pi / 3, -1.1])
    M = PhaseShift.compute_matrix(phis)
    assert M.shape == (5, 2, 2)
    for k, phi in enumerate(phis):
        expected = np.diag([1.0 + 0j, np.exp(1j * phi)])
        np.testing.assert_allclose(M[k], expected, rtol=1e-12, atol=1e-12)
        assert M[k, 0, 1] == 0
        assert M[k, 1, 0] == 0

def test_qsc_noobs_r2_phaseshift_matrix_batched_offdiag_zero_and_unitary_s6_3():
    """Batched: off-diagonals zero, each slice unitary, top-left exactly 1."""
    phis = np.array([0.1, 0.5, 1.3, 2.7])
    M = PhaseShift.compute_matrix(phis)
    np.testing.assert_allclose(M[:, 0, 1], 0.0, atol=1e-14)
    np.testing.assert_allclose(M[:, 1, 0], 0.0, atol=1e-14)
    np.testing.assert_allclose(M[:, 0, 0], 1.0 + 0j, atol=1e-14)
    for k in range(len(phis)):
        np.testing.assert_allclose(M[k] @ M[k].conj().T, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_phaseshift_matrix_matches_eigvals_s6_4():
    """compute_matrix diagonal must equal compute_eigvals."""
    phis = np.array([0.0, 0.37, 1.9, -0.6])
    M = PhaseShift.compute_matrix(phis)
    ev = PhaseShift.compute_eigvals(phis)
    for k in range(len(phis)):
        np.testing.assert_allclose(np.diag(M[k]), ev[k], rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_phaseshift_matrix_action_on_plus_state_s6_5():
    """PhaseShift(phi)|+> = (|0> + e^{i phi}|1>)/sqrt(2)."""
    phi = 0.73
    M = PhaseShift.compute_matrix(phi)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    out = M @ plus
    expected = np.array([1, np.exp(1j * phi)], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_phaseshift_matrix_zero_phase_identity_s6_6():
    """phi=0 -> identity exactly."""
    M = PhaseShift.compute_matrix(0.0)
    np.testing.assert_allclose(M, np.eye(2, dtype=complex), rtol=1e-14, atol=1e-14)

def test_qsc_noobs_r2_phaseshift_matrix_2pi_identity_s6_7():
    """phi=2pi -> identity (up to numerical)."""
    M = PhaseShift.compute_matrix(2 * np.pi)
    np.testing.assert_allclose(M, np.eye(2, dtype=complex), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_phaseshift_matrix_adjoint_roundtrip_s6_8():
    """M(phi) @ M(-phi) == I."""
    phi = 1.234
    M = PhaseShift.compute_matrix(phi)
    Minv = PhaseShift.compute_matrix(-phi)
    np.testing.assert_allclose(M @ Minv, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_phaseshift_matrix_operator_consistency_s6_9():
    """Operator matrix matches static compute_matrix for scalar and batched."""
    op = PhaseShift(0.37, wires=0)
    np.testing.assert_allclose(op.matrix(), PhaseShift.compute_matrix(0.37), rtol=1e-12, atol=1e-12)
    phis = np.array([0.1, 0.9])
    op_b = PhaseShift(phis, wires=0)
    np.testing.assert_allclose(op_b.matrix(), PhaseShift.compute_matrix(phis), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_rot_matrix_scalar_exact_s6_10():
    """Scalar Rot matrix matches first-principles reference."""
    phi, theta, omega = (0.37, 0.73, 1.1)
    M = Rot.compute_matrix(phi, theta, omega)
    np.testing.assert_allclose(M, _rot_reference(phi, theta, omega), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_rot_matrix_batched_exact_s6_11():
    """Batched Rot matrix: shape (n,2,2), each slice matches reference."""
    phis = np.array([0.1, 0.5, 1.3])
    thetas = np.array([0.2, 0.9, 2.1])
    omegas = np.array([0.7, 1.4, 2.9])
    M = Rot.compute_matrix(phis, thetas, omegas)
    assert M.shape == (3, 2, 2)
    for k in range(3):
        np.testing.assert_allclose(M[k], _rot_reference(phis[k], thetas[k], omegas[k]), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_rot_matrix_unitary_scalar_and_batched_s6_12():
    """Rot is unitary for scalar and batched inputs."""
    M = Rot.compute_matrix(0.37, 0.73, 1.1)
    np.testing.assert_allclose(M @ M.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)
    phis = np.array([0.1, 0.5, 1.3])
    thetas = np.array([0.2, 0.9, 2.1])
    omegas = np.array([0.7, 1.4, 2.9])
    Mb = Rot.compute_matrix(phis, thetas, omegas)
    for k in range(3):
        np.testing.assert_allclose(Mb[k] @ Mb[k].conj().T, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_rot_matrix_theta_zero_is_phase_diag_s6_13():
    """theta=0 -> diag(e^{-i(phi+omega)/2}, e^{i(phi+omega)/2})."""
    phi, omega = (0.37, 0.73)
    M = Rot.compute_matrix(phi, 0.0, omega)
    expected = np.diag([np.exp(-0.5j * (phi + omega)), np.exp(0.5j * (phi + omega))])
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_rot_matrix_phi_omega_zero_is_ry_s6_14():
    """phi=omega=0 -> RY(theta)."""
    theta = 0.73
    M = Rot.compute_matrix(0.0, theta, 0.0)
    np.testing.assert_allclose(M, RY.compute_matrix(theta), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_rot_matrix_theta_pi_is_offdiag_s6_15():
    """theta=pi -> off-diagonal structure with phases."""
    phi, omega = (0.37, 0.73)
    M = Rot.compute_matrix(phi, np.pi, omega)
    expected = np.array([[0.0 + 0j, -np.exp(0.5j * (phi - omega))], [np.exp(-0.5j * (phi - omega)), 0.0 + 0j]])
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_rot_matrix_adjoint_roundtrip_s6_16():
    """Rot(phi,theta,omega) @ Rot(-omega,-theta,-phi) == I."""
    phi, theta, omega = (0.37, 0.73, 1.1)
    M = Rot.compute_matrix(phi, theta, omega)
    Madj = Rot.compute_matrix(-omega, -theta, -phi)
    np.testing.assert_allclose(M @ Madj, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_rot_matrix_action_on_plus_state_s6_17():
    """Rot action on |+> matches reference."""
    phi, theta, omega = (0.37, 0.73, 1.1)
    M = Rot.compute_matrix(phi, theta, omega)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    out = M @ plus
    expected = _rot_reference(phi, theta, omega) @ plus
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_rot_matrix_operator_consistency_s6_18():
    """Operator matrix matches static compute_matrix for scalar and batched."""
    op = Rot(0.37, 0.73, 1.1, wires=0)
    np.testing.assert_allclose(op.matrix(), Rot.compute_matrix(0.37, 0.73, 1.1), rtol=1e-12, atol=1e-12)
    phis = np.array([0.1, 0.5])
    thetas = np.array([0.2, 0.9])
    omegas = np.array([0.7, 1.4])
    op_b = Rot(phis, thetas, omegas, wires=0)
    np.testing.assert_allclose(op_b.matrix(), Rot.compute_matrix(phis, thetas, omegas), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_u3_matrix_scalar_exact_s6_19():
    """Scalar U3 matrix matches first-principles reference."""
    theta, phi, delta = (0.37, 0.73, 1.1)
    M = U3.compute_matrix(theta, phi, delta)
    np.testing.assert_allclose(M, _u3_reference(theta, phi, delta), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_u3_matrix_batched_exact_s6_20():
    """Batched U3 matrix: shape (n,2,2), each slice matches reference."""
    thetas = np.array([0.1, 0.5, 1.3])
    phis = np.array([0.2, 0.9, 2.1])
    deltas = np.array([0.7, 1.4, 2.9])
    M = U3.compute_matrix(thetas, phis, deltas)
    assert M.shape == (3, 2, 2)
    for k in range(3):
        np.testing.assert_allclose(M[k], _u3_reference(thetas[k], phis[k], deltas[k]), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_u3_matrix_unitary_scalar_and_batched_s6_21():
    """U3 is unitary for scalar and batched inputs."""
    M = U3.compute_matrix(0.37, 0.73, 1.1)
    np.testing.assert_allclose(M @ M.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)
    thetas = np.array([0.1, 0.5, 1.3])
    phis = np.array([0.2, 0.9, 2.1])
    deltas = np.array([0.7, 1.4, 2.9])
    Mb = U3.compute_matrix(thetas, phis, deltas)
    for k in range(3):
        np.testing.assert_allclose(Mb[k] @ Mb[k].conj().T, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_u3_matrix_theta_zero_is_phaseshift_s6_22():
    """theta=0 -> diag(1, e^{i(phi+delta)})."""
    phi, delta = (0.37, 0.73)
    M = U3.compute_matrix(0.0, phi, delta)
    expected = np.diag([1.0 + 0j, np.exp(1j * (phi + delta))])
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_u3_matrix_phi_delta_zero_is_ry_s6_23():
    """phi=delta=0 -> RY(theta)."""
    theta = 0.73
    M = U3.compute_matrix(theta, 0.0, 0.0)
    np.testing.assert_allclose(M, RY.compute_matrix(theta), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_u3_matrix_theta_pi_offdiag_s6_24():
    """theta=pi -> off-diagonal with phases."""
    phi, delta = (0.37, 0.73)
    M = U3.compute_matrix(np.pi, phi, delta)
    expected = np.array([[0.0 + 0j, -np.exp(1j * delta)], [np.exp(1j * phi), 0.0 + 0j]])
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_u3_matrix_adjoint_roundtrip_s6_25():
    """U3(theta,phi,delta) @ U3(theta, pi-delta, pi-phi) == I."""
    theta, phi, delta = (0.37, 0.73, 1.1)
    M = U3.compute_matrix(theta, phi, delta)
    new_delta = (np.pi - phi) % (2 * np.pi)
    new_phi = (np.pi - delta) % (2 * np.pi)
    Madj = U3.compute_matrix(theta, new_phi, new_delta)
    np.testing.assert_allclose(M @ Madj, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_u3_matrix_action_on_plus_state_s6_26():
    """U3 action on |+> matches reference."""
    theta, phi, delta = (0.37, 0.73, 1.1)
    M = U3.compute_matrix(theta, phi, delta)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    out = M @ plus
    expected = _u3_reference(theta, phi, delta) @ plus
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_u3_matrix_operator_consistency_s6_27():
    """Operator matrix matches static compute_matrix for scalar and batched."""
    op = U3(0.37, 0.73, 1.1, wires=0)
    np.testing.assert_allclose(op.matrix(), U3.compute_matrix(0.37, 0.73, 1.1), rtol=1e-12, atol=1e-12)
    thetas = np.array([0.1, 0.5])
    phis = np.array([0.2, 0.9])
    deltas = np.array([0.7, 1.4])
    op_b = U3(thetas, phis, deltas, wires=0)
    np.testing.assert_allclose(op_b.matrix(), U3.compute_matrix(thetas, phis, deltas), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_u3_equals_u2_when_theta_pi_half_s6_28():
    """U3(pi/2, phi, delta) == U2(phi, delta)."""
    phi, delta = (0.37, 0.73)
    M3 = U3.compute_matrix(np.pi / 2, phi, delta)
    M2 = U2.compute_matrix(phi, delta)
    np.testing.assert_allclose(M3, M2, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_u3_equals_u1_when_theta_phi_zero_s6_29():
    """U3(0, 0, delta) == U1(delta)."""
    delta = 0.73
    M3 = U3.compute_matrix(0.0, 0.0, delta)
    M1 = U1.compute_matrix(delta)
    np.testing.assert_allclose(M3, M1, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_phaseshift_equals_u1_s6_30():
    """PhaseShift(phi) == U1(phi)."""
    phi = 0.73
    np.testing.assert_allclose(PhaseShift.compute_matrix(phi), U1.compute_matrix(phi), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_phaseshift_rz_globalphase_relation_s6_31():
    """PhaseShift(phi) == RZ(phi) * e^{i phi/2} (global phase)."""
    phi = 0.73
    M_ps = PhaseShift.compute_matrix(phi)
    M_rz = RZ.compute_matrix(phi)
    np.testing.assert_allclose(M_ps, np.exp(0.5j * phi) * M_rz, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_batched_consistency_all_gates_s6_32():
    """Batched matrices: each slice equals scalar computation."""
    phis = np.array([0.1, 0.5, 1.3, 2.7])
    thetas = np.array([0.2, 0.9, 2.1, 3.0])
    omegas = np.array([0.7, 1.4, 2.9, 0.3])
    M_ps = PhaseShift.compute_matrix(phis)
    M_rot = Rot.compute_matrix(phis, thetas, omegas)
    M_u3 = U3.compute_matrix(thetas, phis, omegas)
    for k in range(len(phis)):
        np.testing.assert_allclose(M_ps[k], PhaseShift.compute_matrix(phis[k]), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(M_rot[k], Rot.compute_matrix(phis[k], thetas[k], omegas[k]), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(M_u3[k], U3.compute_matrix(thetas[k], phis[k], omegas[k]), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_batched_offdiag_phases_exact_s6_33():
    """Batched U3: off-diagonal entries carry exact phases."""
    thetas = np.array([0.5, 1.0])
    phis = np.array([0.3, 0.8])
    deltas = np.array([0.6, 1.2])
    M = U3.compute_matrix(thetas, phis, deltas)
    for k in range(2):
        c = np.cos(thetas[k] / 2)
        s = np.sin(thetas[k] / 2)
        np.testing.assert_allclose(M[k, 0, 0], c, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(M[k, 0, 1], -s * np.exp(1j * deltas[k]), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(M[k, 1, 0], s * np.exp(1j * phis[k]), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(M[k, 1, 1], c * np.exp(1j * (phis[k] + deltas[k])), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_rx_decomposition_undefined_s6_34():
    """RX.compute_decomposition raises DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)

def test_qsc_noobs_r2_ry_decomposition_undefined_s6_35():
    """RY.compute_decomposition raises DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)

def test_qsc_noobs_r2_rz_decomposition_undefined_s6_36():
    """RZ.compute_decomposition raises DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_qsc_noobs_r2_can_replace_boundary_s6_37():
    """_can_replace: True for close values, False for far values."""
    assert _can_replace(0, 1e-12) is True
    assert _can_replace(0.0, 0.0) is True
    assert _can_replace(0.0, 1.0) is False
    assert _can_replace(1.0, 1.0 + 1e-12) is True

def test_qsc_noobs_r2_phaseshift_simplify_zero_identity_s6_38():
    """PhaseShift(0).simplify() -> Identity."""
    op = PhaseShift(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_noobs_r2_phaseshift_simplify_2pi_identity_s6_39():
    """PhaseShift(2pi).simplify() -> Identity."""
    op = PhaseShift(2 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_noobs_r2_rot_simplify_identity_s6_40():
    """Rot(0,0,0).simplify() -> Identity."""
    op = Rot(0.0, 0.0, 0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_qsc_noobs_r2_rot_simplify_ry_s6_41():
    """Rot(0, theta, 0).simplify() -> RY(theta)."""
    op = Rot(0.0, 0.73, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(simplified.data[0], 0.73, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_rot_simplify_rz_s6_42():
    """Rot(phi, 0, omega).simplify() -> RZ(phi+omega)."""
    op = Rot(0.37, 0.0, 0.73, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    np.testing.assert_allclose(simplified.data[0], (0.37 + 0.73) % (4 * np.pi), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_u3_simplify_identity_s6_43():
    """U3(0,0,0).simplify() -> Identity."""
    op = U3(0.0, 0.0, 0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_qsc_noobs_r2_u3_simplify_phaseshift_s6_44():
    """U3(0, phi, 0).simplify() -> PhaseShift(phi)."""
    op = U3(0.0, 0.73, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    np.testing.assert_allclose(simplified.data[0], 0.73, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_u3_simplify_ry_s6_45():
    """U3(theta, 0, 0).simplify() -> RY(theta)."""
    op = U3(0.73, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(simplified.data[0], 0.73, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_phaseshift_adjoint_matrix_s6_46():
    """PhaseShift(phi).adjoint() matrix == M(phi)^dagger."""
    phi = 0.73
    op = PhaseShift(phi, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(adj.matrix(), PhaseShift.compute_matrix(phi).conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_rot_adjoint_matrix_s6_47():
    """Rot.adjoint() matrix == M^dagger."""
    phi, theta, omega = (0.37, 0.73, 1.1)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(adj.matrix(), Rot.compute_matrix(phi, theta, omega).conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_u3_adjoint_matrix_s6_48():
    """U3.adjoint() matrix == M^dagger."""
    theta, phi, delta = (0.37, 0.73, 1.1)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(adj.matrix(), U3.compute_matrix(theta, phi, delta).conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_phaseshift_pow_matrix_s6_49():
    """PhaseShift(phi).pow(3) matrix == M(phi)^3."""
    phi = 0.73
    op = PhaseShift(phi, wires=0)
    powed = op.pow(3)[0]
    np.testing.assert_allclose(powed.matrix(), np.linalg.matrix_power(PhaseShift.compute_matrix(phi), 3), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_rz_sparse_matches_dense_s6_50():
    """RZ sparse matrix matches dense."""
    theta = 0.73
    dense = RZ.compute_matrix(theta)
    sparse = RZ.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_rx_sparse_matches_dense_s6_51():
    """RX sparse matrix matches dense."""
    theta = 0.73
    dense = RX.compute_matrix(theta)
    sparse = RX.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_ry_sparse_matches_dense_s6_52():
    """RY sparse matrix matches dense."""
    theta = 0.73
    dense = RY.compute_matrix(theta)
    sparse = RY.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_rot_noncommuting_with_phaseshift_s6_53():
    """Rot and PhaseShift generally do not commute."""
    phi, theta, omega = (0.37, 0.73, 1.1)
    M_rot = Rot.compute_matrix(phi, theta, omega)
    M_ps = PhaseShift.compute_matrix(0.5)
    comm = M_rot @ M_ps - M_ps @ M_rot
    assert np.linalg.norm(comm) > 0.001

def test_qsc_noobs_r2_u3_noncommuting_with_phaseshift_s6_54():
    """U3 and PhaseShift generally do not commute."""
    theta, phi, delta = (0.37, 0.73, 1.1)
    M_u3 = U3.compute_matrix(theta, phi, delta)
    M_ps = PhaseShift.compute_matrix(0.5)
    comm = M_u3 @ M_ps - M_ps @ M_u3
    assert np.linalg.norm(comm) > 0.001

def test_qsc_noobs_r2_phaseshift_action_on_complex_state_s6_55():
    """PhaseShift action on complex-phase statevector matches reference."""
    phi = 0.73
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    M = PhaseShift.compute_matrix(phi)
    out = M @ psi
    expected = np.array([psi[0], np.exp(1j * phi) * psi[1]], dtype=complex)
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_rot_action_on_complex_state_s6_56():
    """Rot action on complex-phase statevector matches reference."""
    phi, theta, omega = (0.37, 0.73, 1.1)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    M = Rot.compute_matrix(phi, theta, omega)
    out = M @ psi
    expected = _rot_reference(phi, theta, omega) @ psi
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_u3_action_on_complex_state_s6_57():
    """U3 action on complex-phase statevector matches reference."""
    theta, phi, delta = (0.37, 0.73, 1.1)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    M = U3.compute_matrix(theta, phi, delta)
    out = M @ psi
    expected = _u3_reference(theta, phi, delta) @ psi
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_phaseshift_determinant_s6_58():
    """det(PhaseShift(phi)) == exp(i phi)."""
    phi = 0.73
    M = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(np.linalg.det(M), np.exp(1j * phi), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_rot_determinant_s6_59():
    """det(Rot) == 1 (SU(2))."""
    phi, theta, omega = (0.37, 0.73, 1.1)
    M = Rot.compute_matrix(phi, theta, omega)
    np.testing.assert_allclose(np.linalg.det(M), 1.0 + 0j, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_u3_determinant_s6_60():
    """det(U3) == exp(i(phi+delta))."""
    theta, phi, delta = (0.37, 0.73, 1.1)
    M = U3.compute_matrix(theta, phi, delta)
    np.testing.assert_allclose(np.linalg.det(M), np.exp(1j * (phi + delta)), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_batched_determinants_s6_61():
    """Batched determinants match per-slice scalar determinants."""
    phis = np.array([0.1, 0.5, 1.3])
    thetas = np.array([0.2, 0.9, 2.1])
    omegas = np.array([0.7, 1.4, 2.9])
    M_ps = PhaseShift.compute_matrix(phis)
    M_rot = Rot.compute_matrix(phis, thetas, omegas)
    M_u3 = U3.compute_matrix(thetas, phis, omegas)
    for k in range(3):
        np.testing.assert_allclose(np.linalg.det(M_ps[k]), np.exp(1j * phis[k]), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(M_rot[k]), 1.0 + 0j, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(M_u3[k]), np.exp(1j * (phis[k] + omegas[k])), rtol=1e-12, atol=1e-12)
