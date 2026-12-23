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
    return _rz_ref(phi) @ _ry_ref(theta) @ _rz_ref(omega)

def _u1_ref(phi):
    return np.diag([1.0 + 0j, np.exp(1j * phi)]).astype(complex)

def _u2_ref(phi, delta):
    return np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def _u3_ref(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def test_qsc_r1_rz_compute_matrix_and_eigvals_complex_phase_s4_1():
    """L554/L604: RZ matrix/eigvals must have nonzero imaginary phase."""
    theta = 1.37
    mat = np.asarray(RZ.compute_matrix(theta))
    eig = np.asarray(RZ.compute_eigvals(theta))
    assert np.max(np.abs(np.imag(mat))) > 0.001
    assert np.max(np.abs(np.imag(eig))) > 0.001
    np.testing.assert_allclose(mat, _rz_ref(theta), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(eig, np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.abs(eig), np.ones(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(eig[1], np.conj(eig[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_rz_batched_matrix_and_eigvals_s4_2():
    """Batched RZ: verify complex phase for each batch element."""
    thetas = np.array([0.37, 1.73, 2.91])
    mats = np.asarray(RZ.compute_matrix(thetas))
    eigs = np.asarray(RZ.compute_eigvals(thetas))
    assert mats.shape == (3, 2, 2)
    assert eigs.shape == (3, 2)
    assert np.max(np.abs(np.imag(mats))) > 0.001
    assert np.max(np.abs(np.imag(eigs))) > 0.001
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mats[i], _rz_ref(t), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(eigs[i], [np.exp(-0.5j * t), np.exp(0.5j * t)], rtol=1e-06, atol=1e-07)

def test_qsc_r1_phaseshift_compute_matrix_and_eigvals_complex_phase_s4_3():
    """L827/L872: PhaseShift matrix/eigvals must have nonzero imaginary phase."""
    phi = 1.19
    mat = np.asarray(PhaseShift.compute_matrix(phi))
    eig = np.asarray(PhaseShift.compute_eigvals(phi))
    assert np.max(np.abs(np.imag(mat))) > 0.001
    assert np.max(np.abs(np.imag(eig))) > 0.001
    np.testing.assert_allclose(mat, _ps_ref(phi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(eig, np.array([1.0 + 0j, np.exp(1j * phi)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(eig[0], 1.0 + 0j, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(abs(eig[1]), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phaseshift_batched_matrix_and_eigvals_s4_4():
    """Batched PhaseShift: verify complex phase for each batch element."""
    phis = np.array([0.41, 1.57, 2.83])
    mats = np.asarray(PhaseShift.compute_matrix(phis))
    eigs = np.asarray(PhaseShift.compute_eigvals(phis))
    assert mats.shape == (3, 2, 2)
    assert eigs.shape == (3, 2)
    assert np.max(np.abs(np.imag(mats))) > 0.001
    assert np.max(np.abs(np.imag(eigs))) > 0.001
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mats[i], _ps_ref(p), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(eigs[i], [1.0 + 0j, np.exp(1j * p)], rtol=1e-06, atol=1e-07)

def test_qsc_r1_can_replace_semantics_s4_5():
    assert _can_replace(0, 1e-12) is True
    assert _can_replace(1.0, 1.0 + 1e-12) is True
    assert _can_replace(1.0, 2.0) is False
    assert _can_replace(np.pi, np.pi + 1e-13) is True

def test_qsc_r1_rx_adjoint_pow_simplify_controlled_s4_6():
    theta = 0.73
    op = RX(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.asarray(adj.matrix()), np.asarray(op.matrix()).conj().T, rtol=1e-06, atol=1e-07)
    powed = op.pow(3)
    assert len(powed) == 1
    np.testing.assert_allclose(powed[0].data[0], 3 * theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.asarray(powed[0].matrix()), np.linalg.matrix_power(np.asarray(op.matrix()), 3), rtol=1e-06, atol=1e-07)
    assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
    simp = RX(4 * np.pi + 0.5, wires=0).simplify()
    assert isinstance(simp, RX)
    np.testing.assert_allclose(simp.data[0], 0.5, rtol=1e-06, atol=1e-07)
    ctrl = op._controlled(qp.wires.Wires([1]))
    assert isinstance(ctrl, qp.CRX)
    assert ctrl.wires == qp.wires.Wires([1, 0])

def test_qsc_r1_rx_single_qubit_rot_angles_and_generator_s4_7():
    theta = 0.73
    op = RX(theta, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[0], np.pi / 2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(angles[2], -np.pi / 2, rtol=1e-06, atol=1e-07)
    gen = op.generator()
    np.testing.assert_allclose(np.asarray(qp.matrix(gen)), -0.5 * np.array([[0, 1], [1, 0]], dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r1_ry_adjoint_pow_simplify_controlled_s4_8():
    theta = 0.61
    op = RY(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.asarray(adj.matrix()), np.asarray(op.matrix()).conj().T, rtol=1e-06, atol=1e-07)
    powed = op.pow(2)
    assert len(powed) == 1
    np.testing.assert_allclose(powed[0].data[0], 2 * theta, rtol=1e-06, atol=1e-07)
    assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
    simp = RY(4 * np.pi + 0.25, wires=0).simplify()
    assert isinstance(simp, RY)
    np.testing.assert_allclose(simp.data[0], 0.25, rtol=1e-06, atol=1e-07)
    ctrl = op._controlled(qp.wires.Wires([1]))
    assert isinstance(ctrl, qp.CRY)
    assert ctrl.wires == qp.wires.Wires([1, 0])
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.0, theta, 0.0], rtol=1e-06, atol=1e-07)

def test_qsc_r1_rz_adjoint_pow_simplify_controlled_s4_9():
    theta = 0.91
    op = RZ(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.asarray(adj.matrix()), np.asarray(op.matrix()).conj().T, rtol=1e-06, atol=1e-07)
    powed = op.pow(2)
    np.testing.assert_allclose(powed[0].data[0], 2 * theta, rtol=1e-06, atol=1e-07)
    assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)
    simp = RZ(4 * np.pi + 0.33, wires=0).simplify()
    assert isinstance(simp, RZ)
    np.testing.assert_allclose(simp.data[0], 0.33, rtol=1e-06, atol=1e-07)
    ctrl = op._controlled(qp.wires.Wires([1]))
    assert isinstance(ctrl, qp.CRZ)
    assert ctrl.wires == qp.wires.Wires([1, 0])
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [theta, 0.0, 0.0], rtol=1e-06, atol=1e-07)

def test_qsc_r1_u1_matrix_decomp_adjoint_simplify_s4_10():
    phi = 0.83
    op = U1(phi, wires=0)
    mat = np.asarray(op.matrix())
    np.testing.assert_allclose(mat, _u1_ref(phi), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(mat))) > 0.001
    decomp = U1.compute_decomposition(phi, wires=qp.wires.Wires([0]))
    assert len(decomp) == 1
    assert isinstance(decomp[0], PhaseShift)
    np.testing.assert_allclose(np.asarray(decomp[0].matrix()), mat, rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    np.testing.assert_allclose(adj.data[0], -phi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.asarray(adj.matrix()), mat.conj().T, rtol=1e-06, atol=1e-07)
    powed = op.pow(3)
    np.testing.assert_allclose(powed[0].data[0], 3 * phi, rtol=1e-06, atol=1e-07)
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    simp = U1(2 * np.pi + 0.2, wires=0).simplify()
    assert isinstance(simp, U1)
    np.testing.assert_allclose(simp.data[0], 0.2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_u2_matrix_decomp_adjoint_simplify_s4_11():
    phi, delta = (0.37, 0.73)
    op = U2(phi, delta, wires=0)
    mat = np.asarray(op.matrix())
    np.testing.assert_allclose(mat, _u2_ref(phi, delta), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(mat))) > 0.001
    decomp = U2.compute_decomposition(phi, delta, wires=qp.wires.Wires([0]))
    prod = np.eye(2, dtype=complex)
    for g in decomp:
        prod = np.asarray(g.matrix()) @ prod
    np.testing.assert_allclose(prod, mat, rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    np.testing.assert_allclose(np.asarray(adj.matrix()), mat.conj().T, rtol=1e-06, atol=1e-07)
    ry_simp = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(ry_simp, RY)
    np.testing.assert_allclose(ry_simp.data[0], np.pi / 2, rtol=1e-06, atol=1e-07)
    rx_simp = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(rx_simp, RX)
    np.testing.assert_allclose(rx_simp.data[0], np.pi / 2, rtol=1e-06, atol=1e-07)
    rx_simp2 = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(rx_simp2, RX)
    np.testing.assert_allclose(rx_simp2.data[0], 3 * np.pi / 2, rtol=1e-06, atol=1e-07)
    gen = U2(0.37, 0.73, wires=0).simplify()
    assert isinstance(gen, U2)

def test_qsc_r1_u3_matrix_decomp_adjoint_simplify_s4_12():
    theta, phi, delta = (0.37, 0.73, 1.11)
    op = U3(theta, phi, delta, wires=0)
    mat = np.asarray(op.matrix())
    np.testing.assert_allclose(mat, _u3_ref(theta, phi, delta), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(mat))) > 0.001
    decomp = U3.compute_decomposition(theta, phi, delta, wires=qp.wires.Wires([0]))
    prod = np.eye(2, dtype=complex)
    for g in decomp:
        prod = np.asarray(g.matrix()) @ prod
    np.testing.assert_allclose(prod, mat, rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    np.testing.assert_allclose(np.asarray(adj.matrix()), mat.conj().T, rtol=1e-06, atol=1e-07)
    assert isinstance(U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    ps_simp = U3(0.0, 0.5, 0.0, wires=0).simplify()
    assert isinstance(ps_simp, PhaseShift)
    np.testing.assert_allclose(ps_simp.data[0], 0.5, rtol=1e-06, atol=1e-07)
    rx_simp = U3(0.5, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(rx_simp, RX)
    np.testing.assert_allclose(rx_simp.data[0], 0.5, rtol=1e-06, atol=1e-07)
    ry_simp = U3(0.5, 0.0, 0.0, wires=0).simplify()
    assert isinstance(ry_simp, RY)
    np.testing.assert_allclose(ry_simp.data[0], 0.5, rtol=1e-06, atol=1e-07)
    gen = U3(0.37, 0.73, 1.11, wires=0).simplify()
    assert isinstance(gen, U3)

def test_qsc_r1_compute_decomposition_undefined_for_rotations_s4_13():
    for cls in (RX, RY, RZ):
        with pytest.raises(DecompositionUndefinedError):
            cls.compute_decomposition(0.5, wires=qp.wires.Wires([0]))

def test_qsc_r1_sparse_matrices_match_dense_s4_14():
    theta = 0.73
    for cls, ref in ((RX, _rx_ref), (RY, _ry_ref), (RZ, _rz_ref)):
        dense = np.asarray(cls.compute_matrix(theta))
        sparse = cls.compute_sparse_matrix(theta, format='csr').toarray()
        np.testing.assert_allclose(sparse, dense, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(sparse, ref(theta), rtol=1e-06, atol=1e-07)

def test_qsc_r1_generators_match_expected_hamiltonians_s4_15():
    gen_x = RX(0.5, wires=0).generator()
    np.testing.assert_allclose(np.asarray(qp.matrix(gen_x)), -0.5 * np.array([[0, 1], [1, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    gen_y = RY(0.5, wires=0).generator()
    np.testing.assert_allclose(np.asarray(qp.matrix(gen_y)), -0.5 * np.array([[0, -1j], [1j, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    gen_z = RZ(0.5, wires=0).generator()
    np.testing.assert_allclose(np.asarray(qp.matrix(gen_z)), -0.5 * np.array([[1, 0], [0, -1]], dtype=complex), rtol=1e-06, atol=1e-07)
    gen_ps = PhaseShift(0.5, wires=0).generator()
    np.testing.assert_allclose(np.asarray(qp.matrix(gen_ps)), np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-06, atol=1e-07)
    gen_u1 = U1(0.5, wires=0).generator()
    np.testing.assert_allclose(np.asarray(qp.matrix(gen_u1)), np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_decompositions_match_controlled_unitaries_s4_16():
    """Verify multi-controlled RX/RY/RZ/Rot decompositions reproduce the controlled gates."""
    theta = 0.73
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    def c_rx_decomp():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(RX(theta, wires=2), control=[0, 1])
        return qp.state()

    @qp.qnode(dev)
    def c_rx_ref():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(qp.ctrl(RX(theta, wires=2), control=1), control=0)
        return qp.state()
    np.testing.assert_allclose(c_rx_decomp(), c_rx_ref(), rtol=1e-06, atol=1e-07)

    @qp.qnode(dev)
    def c_ry_decomp():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(RY(theta, wires=2), control=[0, 1])
        return qp.state()

    @qp.qnode(dev)
    def c_ry_ref():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(qp.ctrl(RY(theta, wires=2), control=1), control=0)
        return qp.state()
    np.testing.assert_allclose(c_ry_decomp(), c_ry_ref(), rtol=1e-06, atol=1e-07)

    @qp.qnode(dev)
    def c_rz_decomp():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(RZ(theta, wires=2), control=[0, 1])
        return qp.state()

    @qp.qnode(dev)
    def c_rz_ref():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(qp.ctrl(RZ(theta, wires=2), control=1), control=0)
        return qp.state()
    np.testing.assert_allclose(c_rz_decomp(), c_rz_ref(), rtol=1e-06, atol=1e-07)
    phi, omega = (0.37, 1.11)

    @qp.qnode(dev)
    def c_rot_decomp():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(Rot(phi, theta, omega, wires=2), control=[0, 1])
        return qp.state()

    @qp.qnode(dev)
    def c_rot_ref():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(qp.ctrl(Rot(phi, theta, omega, wires=2), control=1), control=0)
        return qp.state()
    np.testing.assert_allclose(c_rot_decomp(), c_rot_ref(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_phaseshift_decomposition_s4_17():
    """Multi-controlled PhaseShift decomposition via PauliRot + GlobalPhase."""
    phi = 0.73
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    def c_ps_decomp():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(PhaseShift(phi, wires=2), control=[0, 1])
        return qp.state()

    @qp.qnode(dev)
    def c_ps_ref():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(qp.ctrl(PhaseShift(phi, wires=2), control=1), control=0)
        return qp.state()
    np.testing.assert_allclose(c_ps_decomp(), c_ps_ref(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_complex_state_evolution_phase_sensitive_s4_18():
    """Apply phase-rich rotations to a complex state and verify exact amplitudes."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    theta = 0.73
    dev = qp.device('default.qubit', wires=1)

    @qp.qnode(dev)
    def circuit():
        qp.StatePrep(psi, wires=0)
        qp.RX(theta, wires=0)
        qp.RY(0.37, wires=0)
        qp.RZ(1.11, wires=0)
        return qp.state()
    expected = _rz_ref(1.11) @ _ry_ref(0.37) @ _rx_ref(theta) @ psi
    np.testing.assert_allclose(circuit(), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(circuit()), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def _rx_ref_s5(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

def _ry_ref_s5(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s], [s, c]], dtype=complex)

def _rz_ref_s5(theta):
    return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)]).astype(complex)

def _ps_ref_s5(phi):
    return np.diag([1.0 + 0j, np.exp(1j * phi)]).astype(complex)

def _rot_ref_s5(phi, theta, omega):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _u3_ref_s5(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def _u2_ref_s5(phi, delta):
    return _u3_ref_s5(np.pi / 2, phi, delta)

def test_qsc_r2_rx_compute_matrix_complex_imag_nonzero_s5_1():
    """L144 `c = (1 + 0j) * c` must produce genuinely complex entries with nonzero Im."""
    theta = 1.234567
    mat = np.asarray(RX.compute_matrix(theta))
    assert np.iscomplexobj(mat)
    assert np.max(np.abs(np.imag(mat))) > 0.1
    np.testing.assert_allclose(mat, _rx_ref_s5(theta), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.imag(mat[0, 1]), -np.sin(theta / 2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.imag(mat[1, 0]), -np.sin(theta / 2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.real(np.diag(mat)), np.cos(theta / 2), rtol=1e-07, atol=1e-08)

def test_qsc_r2_ry_compute_matrix_complex_imag_nonzero_s5_2():
    """L348/L349 `c = (1+0j)*c`, `s = (1+0j)*s` must yield complex dtype with correct values."""
    theta = 2.345678
    mat = np.asarray(RY.compute_matrix(theta))
    assert np.iscomplexobj(mat)
    np.testing.assert_allclose(mat, _ry_ref_s5(theta), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[0, 0], np.cos(theta / 2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[0, 1], -np.sin(theta / 2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[1, 0], np.sin(theta / 2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[1, 1], np.cos(theta / 2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.imag(mat), 0.0, atol=1e-12)

def test_qsc_r2_rx_ry_complex_phase_action_on_superposition_s5_3():
    """Apply RX/RY to |+i> and verify complex amplitudes quantitatively."""
    psi = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    theta = 0.73
    out_rx = np.asarray(RX.compute_matrix(theta)) @ psi
    out_ry = np.asarray(RY.compute_matrix(theta)) @ psi
    np.testing.assert_allclose(out_rx, _rx_ref_s5(theta) @ psi, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(out_ry, _ry_ref_s5(theta) @ psi, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.vdot(out_rx, out_rx), 1.0, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.vdot(out_ry, out_ry), 1.0, rtol=1e-07, atol=1e-08)

def test_qsc_r2_rz_compute_matrix_and_eigvals_phase_s5_4():
    """L554/L604 exp() paths: verify RZ matrix and eigvals with nontrivial phase."""
    theta = 1.37
    mat = np.asarray(RZ.compute_matrix(theta))
    np.testing.assert_allclose(mat, _rz_ref_s5(theta), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[0, 0], np.exp(-0.5j * theta), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[1, 1], np.exp(0.5j * theta), rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(np.imag(mat))) > 0.1
    eig = np.asarray(RZ.compute_eigvals(theta))
    np.testing.assert_allclose(eig, np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)]), rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(np.imag(eig))) > 0.1

def test_qsc_r2_rz_batched_phase_s5_5():
    """Batched RZ matrix/eigvals exercise outer-product branch with complex phases."""
    thetas = np.array([0.37, 1.11, 2.73])
    mats = np.asarray(RZ.compute_matrix(thetas))
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mats[i], _rz_ref_s5(t), rtol=1e-07, atol=1e-08)
    eigs = np.asarray(RZ.compute_eigvals(thetas))
    assert eigs.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(eigs[i], [np.exp(-0.5j * t), np.exp(0.5j * t)], rtol=1e-07, atol=1e-08)

def test_qsc_r2_phaseshift_compute_matrix_and_eigvals_phase_s5_6():
    """L827/L872 exp() paths: verify PhaseShift matrix and eigvals with nontrivial phase."""
    phi = 0.91
    mat = np.asarray(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(mat, _ps_ref_s5(phi), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[0, 0], 1.0 + 0j, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[1, 1], np.exp(1j * phi), rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(np.imag(mat))) > 0.1
    eig = np.asarray(PhaseShift.compute_eigvals(phi))
    np.testing.assert_allclose(eig, np.array([1.0 + 0j, np.exp(1j * phi)]), rtol=1e-07, atol=1e-08)

def test_qsc_r2_phaseshift_batched_phase_s5_7():
    """Batched PhaseShift matrix/eigvals exercise outer-product branch."""
    phis = np.array([0.21, 1.57, 3.14])
    mats = np.asarray(PhaseShift.compute_matrix(phis))
    assert mats.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mats[i], _ps_ref_s5(p), rtol=1e-07, atol=1e-08)
    eigs = np.asarray(PhaseShift.compute_eigvals(phis))
    assert eigs.shape == (3, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(eigs[i], [1.0 + 0j, np.exp(1j * p)], rtol=1e-07, atol=1e-08)

def test_qsc_r2_rot_compute_matrix_complex_s5_8():
    """Rot.compute_matrix with nontrivial complex phases."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    mat = np.asarray(Rot.compute_matrix(phi, theta, omega))
    np.testing.assert_allclose(mat, _rot_ref_s5(phi, theta, omega), rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(np.imag(mat))) > 0.1
    decomp = Rot.compute_decomposition(phi, theta, omega, wires=0)
    decomp_mat = np.eye(2, dtype=complex)
    for o in decomp:
        decomp_mat = qp.matrix(o, wire_order=[0]) @ decomp_mat
    np.testing.assert_allclose(decomp_mat, mat, rtol=1e-06, atol=1e-07)

def test_qsc_r2_u3_compute_matrix_complex_s5_9():
    """U3.compute_matrix with nontrivial complex phases."""
    theta, phi, delta = (0.73, 1.11, 2.37)
    mat = np.asarray(U3.compute_matrix(theta, phi, delta))
    np.testing.assert_allclose(mat, _u3_ref_s5(theta, phi, delta), rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(np.imag(mat))) > 0.1
    decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
    decomp_mat = np.eye(2, dtype=complex)
    for o in decomp:
        decomp_mat = qp.matrix(o, wire_order=[0]) @ decomp_mat
    np.testing.assert_allclose(decomp_mat, mat, rtol=1e-06, atol=1e-07)

def test_qsc_r2_u2_compute_matrix_complex_s5_10():
    """U2.compute_matrix with nontrivial complex phases."""
    phi, delta = (0.37, 1.11)
    mat = np.asarray(U2.compute_matrix(phi, delta))
    np.testing.assert_allclose(mat, _u2_ref_s5(phi, delta), rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(np.imag(mat))) > 0.1

def test_qsc_r2_u1_compute_matrix_complex_s5_11():
    """U1.compute_matrix with nontrivial complex phase."""
    phi = 1.37
    mat = np.asarray(U1.compute_matrix(phi))
    np.testing.assert_allclose(mat, _ps_ref_s5(phi), rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(np.imag(mat))) > 0.1

def test_qsc_r2_rx_adjoint_pow_simplify_s5_12():
    """RX adjoint, pow, simplify algebraic identities."""
    theta = 0.73
    op = RX(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(qp.matrix(adj, wire_order=[0]) @ qp.matrix(op, wire_order=[0]), np.eye(2), rtol=1e-06, atol=1e-07)
    powed = op.pow(3)
    assert len(powed) == 1
    np.testing.assert_allclose(powed[0].data[0], 3 * theta, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(qp.matrix(powed[0], wire_order=[0]), np.linalg.matrix_power(qp.matrix(op, wire_order=[0]), 3), rtol=1e-06, atol=1e-07)
    ident = RX(4 * np.pi, wires=0).simplify()
    assert isinstance(ident, qp.Identity)

def test_qsc_r2_ry_adjoint_pow_simplify_s5_13():
    """RY adjoint, pow, simplify algebraic identities."""
    theta = 1.11
    op = RY(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(qp.matrix(adj, wire_order=[0]) @ qp.matrix(op, wire_order=[0]), np.eye(2), rtol=1e-06, atol=1e-07)
    powed = op.pow(2)
    np.testing.assert_allclose(powed[0].data[0], 2 * theta, rtol=1e-07, atol=1e-08)
    ident = RY(4 * np.pi, wires=0).simplify()
    assert isinstance(ident, qp.Identity)

def test_qsc_r2_rz_adjoint_pow_simplify_s5_14():
    """RZ adjoint, pow, simplify algebraic identities."""
    theta = 0.91
    op = RZ(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(qp.matrix(adj, wire_order=[0]) @ qp.matrix(op, wire_order=[0]), np.eye(2), rtol=1e-06, atol=1e-07)
    powed = op.pow(2)
    np.testing.assert_allclose(powed[0].data[0], 2 * theta, rtol=1e-07, atol=1e-08)
    ident = RZ(4 * np.pi, wires=0).simplify()
    assert isinstance(ident, qp.Identity)

def test_qsc_r2_phaseshift_adjoint_pow_simplify_s5_15():
    """PhaseShift adjoint, pow, simplify algebraic identities."""
    phi = 1.37
    op = PhaseShift(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    np.testing.assert_allclose(adj.data[0], -phi, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(qp.matrix(adj, wire_order=[0]) @ qp.matrix(op, wire_order=[0]), np.eye(2), rtol=1e-06, atol=1e-07)
    powed = op.pow(2)
    np.testing.assert_allclose(powed[0].data[0], 2 * phi, rtol=1e-07, atol=1e-08)
    ident = PhaseShift(2 * np.pi, wires=0).simplify()
    assert isinstance(ident, qp.Identity)

def test_qsc_r2_rot_adjoint_and_simplify_s5_16():
    """Rot adjoint and simplify branches."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.data, [-omega, -theta, -phi], rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(qp.matrix(adj, wire_order=[0]) @ qp.matrix(op, wire_order=[0]), np.eye(2), rtol=1e-06, atol=1e-07)
    ident = Rot(0, 0, 0, wires=0).simplify()
    assert isinstance(ident, qp.Identity)
    rx = Rot(np.pi / 2, 0.73, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(rx, RX)
    ry = Rot(0, 0.73, 0, wires=0).simplify()
    assert isinstance(ry, RY)
    rz = Rot(0.37, 0, 0.73, wires=0).simplify()
    assert isinstance(rz, RZ)
    h = Rot(np.pi, np.pi / 2, 0, wires=0).simplify()
    assert isinstance(h, qp.Hadamard)

def test_qsc_r2_u2_adjoint_and_simplify_s5_17():
    """U2 adjoint and simplify branches."""
    phi, delta = (0.37, 1.11)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    np.testing.assert_allclose(qp.matrix(adj, wire_order=[0]) @ qp.matrix(op, wire_order=[0]), np.eye(2), rtol=1e-06, atol=1e-07)
    ry = U2(0, 0, wires=0).simplify()
    assert isinstance(ry, RY)
    rx = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(rx, RX)
    rx2 = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(rx2, RX)

def test_qsc_r2_u3_adjoint_and_simplify_s5_18():
    """U3 adjoint and simplify branches."""
    theta, phi, delta = (0.73, 1.11, 2.37)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    np.testing.assert_allclose(qp.matrix(adj, wire_order=[0]) @ qp.matrix(op, wire_order=[0]), np.eye(2), rtol=1e-06, atol=1e-07)
    ident = U3(0, 0, 0, wires=0).simplify()
    assert isinstance(ident, qp.Identity)
    ps = U3(0, 0.73, 0, wires=0).simplify()
    assert isinstance(ps, PhaseShift)
    rx = U3(0.73, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(rx, RX)
    ry = U3(0.73, 0, 0, wires=0).simplify()
    assert isinstance(ry, RY)

def test_qsc_r2_u1_adjoint_pow_simplify_s5_19():
    """U1 adjoint, pow, simplify branches."""
    phi = 1.37
    op = U1(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    np.testing.assert_allclose(adj.data[0], -phi, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(qp.matrix(adj, wire_order=[0]) @ qp.matrix(op, wire_order=[0]), np.eye(2), rtol=1e-06, atol=1e-07)
    powed = op.pow(2)
    np.testing.assert_allclose(powed[0].data[0], 2 * phi, rtol=1e-07, atol=1e-08)
    ident = U1(2 * np.pi, wires=0).simplify()
    assert isinstance(ident, qp.Identity)

def test_qsc_r2_generators_s5_20():
    """Verify generator Hamiltonians for RX, RY, RZ, PhaseShift, U1."""
    rx_gen = RX(0.73, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(rx_gen, wire_order=[0]), -0.5 * qp.matrix(qp.PauliX(0), wire_order=[0]), rtol=1e-07, atol=1e-08)
    ry_gen = RY(0.73, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(ry_gen, wire_order=[0]), -0.5 * qp.matrix(qp.PauliY(0), wire_order=[0]), rtol=1e-07, atol=1e-08)
    rz_gen = RZ(0.73, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(rz_gen, wire_order=[0]), -0.5 * qp.matrix(qp.PauliZ(0), wire_order=[0]), rtol=1e-07, atol=1e-08)
    ps_gen = PhaseShift(0.73, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(ps_gen, wire_order=[0]), np.diag([0.0, 1.0]), rtol=1e-07, atol=1e-08)
    u1_gen = U1(0.73, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(u1_gen, wire_order=[0]), np.diag([0.0, 1.0]), rtol=1e-07, atol=1e-08)

def test_qsc_r2_single_qubit_rot_angles_s5_21():
    """Verify single_qubit_rot_angles for RX, RY, RZ, PhaseShift, Rot."""
    theta = 0.73
    rx_angles = RX(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(rx_angles, [np.pi / 2, theta, -np.pi / 2], rtol=1e-07, atol=1e-08)
    ry_angles = RY(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(ry_angles, [0.0, theta, 0.0], rtol=1e-07, atol=1e-08)
    rz_angles = RZ(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(rz_angles, [theta, 0.0, 0.0], rtol=1e-07, atol=1e-08)
    ps_angles = PhaseShift(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(ps_angles, [theta, 0.0, 0.0], rtol=1e-07, atol=1e-08)
    rot_angles = Rot(0.37, 0.73, 1.11, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(rot_angles, [0.37, 0.73, 1.11], rtol=1e-07, atol=1e-08)

def test_qsc_r2_can_replace_s5_22():
    """_can_replace boundary behavior."""
    assert _can_replace(0, 1e-12) is True
    assert _can_replace(0, 0.001) is False
    assert _can_replace(1.0, 1.0 + 1e-12) is True

def test_qsc_r2_decomposition_undefined_s5_23():
    """RX/RY/RZ compute_decomposition raises DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.73, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.73, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.73, wires=0)

def test_qsc_r2_controlled_phaseshift_decomp_s5_24():
    """Controlled PhaseShift decomposition matches ControlledPhaseShift."""
    phi = 0.73
    op = qp.ctrl(qp.PhaseShift(phi, wires=1), control=[0])
    decomp = op.decomposition()
    assert len(decomp) >= 1
    mat = qp.matrix(op, wire_order=[0, 1])
    ref = qp.matrix(qp.ControlledPhaseShift(phi, wires=[0, 1]), wire_order=[0, 1])
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_decomposition_matches_matrix_s5_25():
    """Verify PhaseShift decomposition matches its matrix."""
    phi = 0.91
    op = PhaseShift(phi, wires=0)
    decomp = op.decomposition()
    decomp_mat = np.eye(2, dtype=complex)
    for o in decomp:
        decomp_mat = qp.matrix(o, wire_order=[0]) @ decomp_mat
    np.testing.assert_allclose(decomp_mat, _ps_ref_s5(phi), rtol=1e-06, atol=1e-07)

def test_qsc_r2_u1_u2_u3_decompositions_match_matrix_s5_26():
    """Verify U1/U2/U3 decompositions match their matrices."""
    phi, delta = (0.37, 1.11)
    theta = 0.73
    for op, ref in [(U1(phi, wires=0), _ps_ref_s5(phi)), (U2(phi, delta, wires=0), _u2_ref_s5(phi, delta)), (U3(theta, phi, delta, wires=0), _u3_ref_s5(theta, phi, delta))]:
        decomp = op.decomposition()
        decomp_mat = np.eye(2, dtype=complex)
        for o in decomp:
            decomp_mat = qp.matrix(o, wire_order=[0]) @ decomp_mat
        np.testing.assert_allclose(decomp_mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sparse_matrix_consistency_s5_27():
    """Sparse matrices match dense matrices for RX, RY, RZ."""
    theta = 0.73
    for op_cls in [RX, RY, RZ]:
        dense = np.asarray(op_cls.compute_matrix(theta))
        sparse = op_cls.compute_sparse_matrix(theta).toarray()
        np.testing.assert_allclose(sparse, dense, rtol=1e-07, atol=1e-08)

def test_qsc_r2_phaseshift_label_s5_28():
    """PhaseShift.label uses Rϕ base label."""
    op = PhaseShift(0.73, wires=0)
    label = op.label()
    assert 'Rϕ' in label
    label_dec = op.label(decimals=2)
    assert 'Rϕ' in label_dec

def test_qsc_r2_rx_ry_rz_commutator_nonzero_s5_29():
    """RX and RY do not commute; verify non-commuting pair behavior."""
    theta = 0.73
    rx = qp.matrix(RX(theta, wires=0), wire_order=[0])
    ry = qp.matrix(RY(theta, wires=0), wire_order=[0])
    comm = rx @ ry - ry @ rx
    assert np.linalg.norm(comm) > 0.1
    assert not np.allclose(rx @ ry, ry @ rx, atol=1e-06)

def test_qsc_r2_rz_phaseshift_global_phase_relation_s5_30():
    """RZ(phi) and PhaseShift(phi) differ only by a global phase."""
    phi = 0.91
    rz = qp.matrix(RZ(phi, wires=0), wire_order=[0])
    ps = qp.matrix(PhaseShift(phi, wires=0), wire_order=[0])
    np.testing.assert_allclose(rz, np.exp(-0.5j * phi) * ps, rtol=1e-07, atol=1e-08)

def test_qsc_r2_u1_phaseshift_equivalence_s5_31():
    """U1(phi) == PhaseShift(phi)."""
    phi = 1.37
    u1 = qp.matrix(U1(phi, wires=0), wire_order=[0])
    ps = qp.matrix(PhaseShift(phi, wires=0), wire_order=[0])
    np.testing.assert_allclose(u1, ps, rtol=1e-07, atol=1e-08)

def test_qsc_r2_u2_u3_relation_s5_32():
    """U2(phi, delta) == U3(pi/2, phi, delta)."""
    phi, delta = (0.37, 1.11)
    u2 = qp.matrix(U2(phi, delta, wires=0), wire_order=[0])
    u3 = qp.matrix(U3(np.pi / 2, phi, delta, wires=0), wire_order=[0])
    np.testing.assert_allclose(u2, u3, rtol=1e-07, atol=1e-08)

def test_qsc_r2_rx_ry_rz_unitarity_s5_33():
    """All single-qubit rotations are unitary."""
    theta = 0.73
    for op_cls in [RX, RY, RZ]:
        mat = np.asarray(op_cls.compute_matrix(theta))
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(mat.conj().T @ mat, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r2_phaseshift_u1_u2_u3_unitarity_s5_34():
    """PhaseShift, U1, U2, U3 are unitary."""
    phi, delta, theta = (0.37, 1.11, 0.73)
    for mat in [np.asarray(PhaseShift.compute_matrix(phi)), np.asarray(U1.compute_matrix(phi)), np.asarray(U2.compute_matrix(phi, delta)), np.asarray(U3.compute_matrix(theta, phi, delta))]:
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r2_rot_unitarity_s5_35():
    """Rot is unitary."""
    mat = np.asarray(Rot.compute_matrix(0.37, 0.73, 1.11))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r2_rx_ry_rz_parameter_frequencies_s5_36():
    """Verify parameter_frequencies for RX, RY, RZ, PhaseShift, U1, U2, U3."""
    assert RX.parameter_frequencies == [(1,)]
    assert RY.parameter_frequencies == [(1,)]
    assert RZ.parameter_frequencies == [(1,)]
    assert PhaseShift.parameter_frequencies == [(1,)]
    assert U1.parameter_frequencies == [(1,)]
    assert U2.parameter_frequencies == [(1,), (1,)]
    assert U3.parameter_frequencies == [(1,), (1,), (1,)]

def test_qsc_r2_rx_ry_rz_basis_s5_37():
    """Verify basis attributes."""
    assert RX.basis == 'X'
    assert RY.basis == 'Y'
    assert RZ.basis == 'Z'
    assert PhaseShift.basis == 'Z'

def test_qsc_r2_rx_ry_rz_grad_method_s5_38():
    """Verify grad_method attributes."""
    assert RX.grad_method == 'A'
    assert RY.grad_method == 'A'
    assert RZ.grad_method == 'A'
    assert PhaseShift.grad_method == 'A'
    assert Rot.grad_method == 'A'
    assert U1.grad_method == 'A'
    assert U2.grad_method == 'A'
    assert U3.grad_method == 'A'

def test_qsc_r2_rx_ry_rz_ndim_params_s5_39():
    """Verify ndim_params attributes."""
    assert RX.ndim_params == (0,)
    assert RY.ndim_params == (0,)
    assert RZ.ndim_params == (0,)
    assert PhaseShift.ndim_params == (0,)
    assert Rot.ndim_params == (0, 0, 0)
    assert U1.ndim_params == (0,)
    assert U2.ndim_params == (0, 0)
    assert U3.ndim_params == (0, 0, 0)

def test_qsc_r2_rx_ry_rz_num_params_s5_40():
    """Verify num_params attributes."""
    assert RX.num_params == 1
    assert RY.num_params == 1
    assert RZ.num_params == 1
    assert PhaseShift.num_params == 1
    assert Rot.num_params == 3
    assert U1.num_params == 1
    assert U2.num_params == 2
    assert U3.num_params == 3

def test_qsc_r2_rx_ry_rz_num_wires_s5_41():
    """Verify num_wires attributes."""
    for op_cls in [RX, RY, RZ, PhaseShift, Rot, U1, U2, U3]:
        assert op_cls.num_wires == 1

def test_qsc_r2_rx_ry_rz_resource_params_s5_42():
    """Verify resource_params returns empty dict."""
    for op in [RX(0.73, wires=0), RY(0.73, wires=0), RZ(0.73, wires=0), PhaseShift(0.73, wires=0), Rot(0.37, 0.73, 1.11, wires=0), U1(0.73, wires=0), U2(0.37, 1.11, wires=0), U3(0.73, 0.37, 1.11, wires=0)]:
        assert op.resource_params == {}

def test_qsc_r2_rx_ry_rz_has_decomposition_s5_43():
    """RX/RY/RZ have_decomposition is False."""
    assert RX.has_decomposition is False
    assert RY.has_decomposition is False
    assert RZ.has_decomposition is False

def test_qsc_r2_rx_ry_rz_controlled_method_s5_44():
    """Verify _controlled method returns CRX/CRY/CRZ."""
    theta = 0.73
    assert isinstance(RX(theta, wires=1)._controlled(0), qp.CRX)
    assert isinstance(RY(theta, wires=1)._controlled(0), qp.CRY)
    assert isinstance(RZ(theta, wires=1)._controlled(0), qp.CRZ)
    assert isinstance(PhaseShift(theta, wires=1)._controlled(0), qp.ControlledPhaseShift)
    assert isinstance(Rot(0.37, theta, 1.11, wires=1)._controlled(0), qp.CRot)

def test_qsc_r2_rx_ry_rz_adjoint_roundtrip_s5_45():
    """Adjoint round-trip: adjoint(adjoint(op)) == op."""
    theta = 0.73
    for op_cls in [RX, RY, RZ, PhaseShift, U1]:
        op = op_cls(theta, wires=0)
        adj2 = op.adjoint().adjoint()
        np.testing.assert_allclose(adj2.data[0], theta, rtol=1e-07, atol=1e-08)
    rot = Rot(0.37, 0.73, 1.11, wires=0)
    rot_adj2 = rot.adjoint().adjoint()
    np.testing.assert_allclose(rot_adj2.data, [0.37, 0.73, 1.11], rtol=1e-07, atol=1e-08)

def test_qsc_r2_u2_u3_adjoint_roundtrip_s5_46():
    """Adjoint round-trip for U2 and U3."""
    phi, delta = (0.37, 1.11)
    u2 = U2(phi, delta, wires=0)
    u2_adj2 = u2.adjoint().adjoint()
    np.testing.assert_allclose(qp.matrix(u2_adj2, wire_order=[0]), qp.matrix(u2, wire_order=[0]), rtol=1e-06, atol=1e-07)
    theta = 0.73
    u3 = U3(theta, phi, delta, wires=0)
    u3_adj2 = u3.adjoint().adjoint()
    np.testing.assert_allclose(qp.matrix(u3_adj2, wire_order=[0]), qp.matrix(u3, wire_order=[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_rx_ry_rz_pow_roundtrip_s5_47():
    """Pow round-trip: pow(pow(op, 2), 0.5) == op."""
    theta = 0.73
    for op_cls in [RX, RY, RZ, PhaseShift, U1]:
        op = op_cls(theta, wires=0)
        powed = op.pow(2)[0]
        powed_back = powed.pow(0.5)[0]
        np.testing.assert_allclose(powed_back.data[0], theta, rtol=1e-07, atol=1e-08)

def test_qsc_r2_rx_ry_rz_simplify_modulo_s5_48():
    """Simplify wraps parameters modulo 4*pi (or 2*pi for PhaseShift)."""
    theta = 0.73
    rx = RX(theta + 4 * np.pi, wires=0).simplify()
    assert isinstance(rx, RX)
    np.testing.assert_allclose(rx.data[0], theta, rtol=1e-07, atol=1e-08)
    ry = RY(theta + 4 * np.pi, wires=0).simplify()
    assert isinstance(ry, RY)
    np.testing.assert_allclose(ry.data[0], theta, rtol=1e-07, atol=1e-08)
    rz = RZ(theta + 4 * np.pi, wires=0).simplify()
    assert isinstance(rz, RZ)
    np.testing.assert_allclose(rz.data[0], theta, rtol=1e-07, atol=1e-08)
    ps = PhaseShift(theta + 2 * np.pi, wires=0).simplify()
    assert isinstance(ps, PhaseShift)
    np.testing.assert_allclose(ps.data[0], theta, rtol=1e-07, atol=1e-08)

def test_qsc_r2_u1_simplify_modulo_s5_49():
    """U1 simplify wraps parameter modulo 2*pi."""
    phi = 1.37
    u1 = U1(phi + 2 * np.pi, wires=0).simplify()
    assert isinstance(u1, U1)
    np.testing.assert_allclose(u1.data[0], phi, rtol=1e-07, atol=1e-08)

def test_qsc_r2_u2_simplify_modulo_s5_50():
    """U2 simplify wraps parameters modulo 2*pi."""
    phi, delta = (0.37, 1.11)
    u2 = U2(phi + 2 * np.pi, delta + 2 * np.pi, wires=0).simplify()
    assert isinstance(u2, U2)
    np.testing.assert_allclose(u2.data, [phi, delta], rtol=1e-07, atol=1e-08)

def test_qsc_r2_u3_simplify_modulo_s5_51():
    """U3 simplify wraps theta modulo 4*pi and phi/delta modulo 2*pi."""
    theta, phi, delta = (0.73, 1.11, 2.37)
    u3 = U3(theta + 4 * np.pi, phi + 2 * np.pi, delta + 2 * np.pi, wires=0).simplify()
    assert isinstance(u3, U3)
    np.testing.assert_allclose(u3.data, [theta, phi, delta], rtol=1e-07, atol=1e-08)

def test_qsc_r2_rot_simplify_modulo_s5_52():
    """Rot simplify wraps parameters modulo 4*pi."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    rot = Rot(phi + 4 * np.pi, theta + 4 * np.pi, omega + 4 * np.pi, wires=0).simplify()
    assert isinstance(rot, Rot)
    np.testing.assert_allclose(rot.data, [phi, theta, omega], rtol=1e-07, atol=1e-08)

def test_qsc_r2_rx_ry_rz_identity_at_zero_s5_53():
    """RX/RY/RZ at theta=0 simplify to Identity."""
    for op_cls in [RX, RY, RZ]:
        ident = op_cls(0.0, wires=0).simplify()
        assert isinstance(ident, qp.Identity)

def test_qsc_r2_phaseshift_u1_identity_at_zero_s5_54():
    """PhaseShift/U1 at phi=0 simplify to Identity."""
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)

def test_qsc_r2_rx_ry_rz_matrix_at_zero_s5_55():
    """RX/RY/RZ at theta=0 equal identity matrix."""
    for op_cls in [RX, RY, RZ]:
        mat = np.asarray(op_cls.compute_matrix(0.0))
        np.testing.assert_allclose(mat, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r2_phaseshift_u1_matrix_at_zero_s5_56():
    """PhaseShift/U1 at phi=0 equal identity matrix."""
    np.testing.assert_allclose(np.asarray(PhaseShift.compute_matrix(0.0)), np.eye(2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.asarray(U1.compute_matrix(0.0)), np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r2_rx_ry_rz_matrix_at_pi_s5_57():
    """RX/RY/RZ at theta=pi equal -i*Pauli (up to global phase)."""
    pi = np.pi
    np.testing.assert_allclose(np.asarray(RX.compute_matrix(pi)), -1j * qp.matrix(qp.PauliX(0), wire_order=[0]), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.asarray(RY.compute_matrix(pi)), -1j * qp.matrix(qp.PauliY(0), wire_order=[0]), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.asarray(RZ.compute_matrix(pi)), -1j * qp.matrix(qp.PauliZ(0), wire_order=[0]), rtol=1e-07, atol=1e-08)

def test_qsc_r2_phaseshift_matrix_at_pi_s5_58():
    """PhaseShift at phi=pi equals diag(1, -1) = PauliZ."""
    np.testing.assert_allclose(np.asarray(PhaseShift.compute_matrix(np.pi)), qp.matrix(qp.PauliZ(0), wire_order=[0]), rtol=1e-07, atol=1e-08)

def test_qsc_r2_rx_ry_rz_matrix_at_pi_half_s5_59():
    """RX/RY/RZ at theta=pi/2 equal sqrt(1/2) * (I - i*Pauli)."""
    pi_half = np.pi / 2
    I = np.eye(2, dtype=complex)
    np.testing.assert_allclose(np.asarray(RX.compute_matrix(pi_half)), (I - 1j * qp.matrix(qp.PauliX(0), wire_order=[0])) / np.sqrt(2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.asarray(RY.compute_matrix(pi_half)), (I - 1j * qp.matrix(qp.PauliY(0), wire_order=[0])) / np.sqrt(2), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.asarray(RZ.compute_matrix(pi_half)), (I - 1j * qp.matrix(qp.PauliZ(0), wire_order=[0])) / np.sqrt(2), rtol=1e-07, atol=1e-08)

def test_qsc_r2_rx_ry_rz_matrix_at_2pi_s5_60():
    """RX/RY/RZ at theta=2*pi equal -I (global phase -1)."""
    for op_cls in [RX, RY, RZ]:
        mat = np.asarray(op_cls.compute_matrix(2 * np.pi))
        np.testing.assert_allclose(mat, -np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r2_phaseshift_matrix_at_2pi_s5_61():
    """PhaseShift at phi=2*pi equals I."""
    np.testing.assert_allclose(np.asarray(PhaseShift.compute_matrix(2 * np.pi)), np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r2_rx_ry_rz_matrix_at_4pi_s5_62():
    """RX/RY/RZ at theta=4*pi equal I."""
    for op_cls in [RX, RY, RZ]:
        mat = np.asarray(op_cls.compute_matrix(4 * np.pi))
        np.testing.assert_allclose(mat, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r2_rx_ry_rz_negative_theta_s5_63():
    """RX/RY/RZ at negative theta equal adjoint."""
    theta = 0.73
    for op_cls in [RX, RY, RZ]:
        pos = np.asarray(op_cls.compute_matrix(theta))
        neg = np.asarray(op_cls.compute_matrix(-theta))
        np.testing.assert_allclose(neg, pos.conj().T, rtol=1e-07, atol=1e-08)

def test_qsc_r2_phaseshift_negative_phi_s5_64():
    """PhaseShift at negative phi equals adjoint."""
    phi = 0.91
    pos = np.asarray(PhaseShift.compute_matrix(phi))
    neg = np.asarray(PhaseShift.compute_matrix(-phi))
    np.testing.assert_allclose(neg, pos.conj().T, rtol=1e-07, atol=1e-08)

def test_qsc_r2_rx_ry_rz_batched_matrix_s5_65():
    """Batched RX/RY/RZ matrices match per-element references."""
    thetas = np.array([0.37, 1.11, 2.73])
    for op_cls, ref_fn in [(RX, _rx_ref_s5), (RY, _ry_ref_s5), (RZ, _rz_ref_s5)]:
        mats = np.asarray(op_cls.compute_matrix(thetas))
        assert mats.shape == (3, 2, 2)
        for i, t in enumerate(thetas):
            np.testing.assert_allclose(mats[i], ref_fn(t), rtol=1e-07, atol=1e-08)

def test_qsc_r2_rot_batched_matrix_s5_66():
    """Batched Rot matrices match per-element references."""
    phis = np.array([0.37, 1.11, 2.73])
    thetas = np.array([0.73, 1.37, 2.11])
    omegas = np.array([1.11, 2.37, 0.91])
    mats = np.asarray(Rot.compute_matrix(phis, thetas, omegas))
    assert mats.shape == (3, 2, 2)
    for i in range(3):
        np.testing.assert_allclose(mats[i], _rot_ref_s5(phis[i], thetas[i], omegas[i]), rtol=1e-07, atol=1e-08)

def test_qsc_r2_u3_batched_matrix_s5_67():
    """Batched U3 matrices match per-element references."""
    thetas = np.array([0.73, 1.37, 2.11])
    phis = np.array([0.37, 1.11, 2.73])
    deltas = np.array([1.11, 2.37, 0.91])
    mats = np.asarray(U3.compute_matrix(thetas, phis, deltas))
    assert mats.shape == (3, 2, 2)
    for i in range(3):
        np.testing.assert_allclose(mats[i], _u3_ref_s5(thetas[i], phis[i], deltas[i]), rtol=1e-07, atol=1e-08)

def test_qsc_r2_u2_batched_matrix_s5_68():
    """Batched U2 matrices match per-element references."""
    phis = np.array([0.37, 1.11, 2.73])
    deltas = np.array([1.11, 2.37, 0.91])
    mats = np.asarray(U2.compute_matrix(phis, deltas))
    assert mats.shape == (3, 2, 2)
    for i in range(3):
        np.testing.assert_allclose(mats[i], _u2_ref_s5(phis[i], deltas[i]), rtol=1e-07, atol=1e-08)

def test_qsc_r2_u1_batched_matrix_s5_69():
    """Batched U1 matrices match per-element references."""
    phis = np.array([0.37, 1.11, 2.73])
    mats = np.asarray(U1.compute_matrix(phis))
    assert mats.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mats[i], _ps_ref_s5(p), rtol=1e-07, atol=1e-08)

def test_qsc_r2_rx_ry_rz_parameter_frequencies_consistency_s5_70():
    """Parameter frequencies match generator eigenvalues."""
    rx_gen = qp.matrix(RX(0.73, wires=0).generator(), wire_order=[0])
    eigs = np.linalg.eigvalsh(rx_gen)
    np.testing.assert_allclose(np.sort(eigs), [-0.5, 0.5], rtol=1e-07, atol=1e-08)
    ry_gen = qp.matrix(RY(0.73, wires=0).generator(), wire_order=[0])
    eigs = np.linalg.eigvalsh(ry_gen)
    np.testing.assert_allclose(np.sort(eigs), [-0.5, 0.5], rtol=1e-07, atol=1e-08)
    rz_gen = qp.matrix(RZ(0.73, wires=0).generator(), wire_order=[0])
    eigs = np.linalg.eigvalsh(rz_gen)
    np.testing.assert_allclose(np.sort(eigs), [-0.5, 0.5], rtol=1e-07, atol=1e-08)

def test_qsc_r2_phaseshift_generator_eigenvalues_s5_71():
    """PhaseShift generator eigenvalues are 0 and 1."""
    ps_gen = qp.matrix(PhaseShift(0.73, wires=0).generator(), wire_order=[0])
    eigs = np.linalg.eigvalsh(ps_gen)
    np.testing.assert_allclose(np.sort(eigs), [0.0, 1.0], rtol=1e-07, atol=1e-08)

def test_qsc_r2_rx_ry_rz_hermitian_generators_s5_72():
    """Generators of RX/RY/RZ are Hermitian."""
    for op_cls in [RX, RY, RZ]:
        gen = qp.matrix(op_cls(0.73, wires=0).generator(), wire_order=[0])
        np.testing.assert_allclose(gen, gen.conj().T, rtol=1e-07, atol=1e-08)

def test_qsc_r2_phaseshift_hermitian_generator_s5_73():
    """Generator of PhaseShift is Hermitian (projector)."""
    gen = qp.matrix(PhaseShift(0.73, wires=0).generator(), wire_order=[0])
    np.testing.assert_allclose(gen, gen.conj().T, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(gen @ gen, gen, rtol=1e-07, atol=1e-08)

def test_qsc_r2_rx_ry_rz_identity_operator_s5_74():
    """RX/RY/RZ at theta=0 produce Identity operator via simplify."""
    for op_cls in [RX, RY, RZ]:
        op = op_cls(0.0, wires=0)
        simplified = op.simplify()
        assert isinstance(simplified, qp.Identity)
        np.testing.assert_allclose(qp.matrix(simplified, wire_order=[0]), np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_r2_rx_ry_rz_controlled_matrix_equivalence_s5_75():
    """Controlled RX/RY/RZ matrices match CRX/CRY/CRZ."""
    theta = 0.73
    for op_cls, ctrl_cls in [(RX, qp.CRX), (RY, qp.CRY), (RZ, qp.CRZ)]:
        ctrl_op = qp.ctrl(op_cls(theta, wires=1), control=[0])
        np.testing.assert_allclose(qp.matrix(ctrl_op, wire_order=[0, 1]), qp.matrix(ctrl_cls(theta, wires=[0, 1]), wire_order=[0, 1]), rtol=1e-06, atol=1e-07)
