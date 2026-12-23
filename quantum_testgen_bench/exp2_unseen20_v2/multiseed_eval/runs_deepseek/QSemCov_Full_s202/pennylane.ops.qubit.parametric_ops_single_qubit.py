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

def test_qsc_r1_rx_compute_matrix_nonzero_imaginary_phase_s4_1():
    """[PCV-COLLAPSED] L144: RX.compute_matrix must produce nonzero imaginary parts."""
    theta = 1.37
    mat = np.asarray(RX.compute_matrix(theta))
    assert mat.shape == (2, 2)
    assert np.max(np.abs(mat.imag)) > 0.1
    np.testing.assert_allclose(mat, _rx_ref(theta), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[0, 0].imag, 0.0, atol=1e-12)
    np.testing.assert_allclose(mat[1, 1].imag, 0.0, atol=1e-12)
    np.testing.assert_allclose(mat[0, 1].real, 0.0, atol=1e-12)
    np.testing.assert_allclose(mat[1, 0].real, 0.0, atol=1e-12)
    np.testing.assert_allclose(mat[0, 1], -1j * np.sin(theta / 2), rtol=1e-07, atol=1e-08)

def test_qsc_r1_rz_compute_matrix_and_eigvals_phase_s4_2():
    """[PCV-UNREACHED] L554/L604: RZ.compute_matrix/eigvals must produce nontrivial phases."""
    theta = 1.73
    mat = np.asarray(RZ.compute_matrix(theta))
    np.testing.assert_allclose(mat, _rz_ref(theta), rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(mat.imag)) > 0.1
    np.testing.assert_allclose(mat[0, 0], np.exp(-0.5j * theta), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat[1, 1], np.exp(0.5j * theta), rtol=1e-07, atol=1e-08)
    eig = np.asarray(RZ.compute_eigvals(theta))
    np.testing.assert_allclose(eig, np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)]), rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(eig.imag)) > 0.1

def test_qsc_r1_phaseshift_compute_matrix_and_eigvals_phase_s4_3():
    """[PCV-UNREACHED] L827/L872: PhaseShift.compute_matrix/eigvals must produce nontrivial phases."""
    phi = 2.41
    mat = np.asarray(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(mat, _ps_ref(phi), rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(mat.imag)) > 0.1
    np.testing.assert_allclose(mat[0, 0], 1.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(mat[1, 1], np.exp(1j * phi), rtol=1e-07, atol=1e-08)
    eig = np.asarray(PhaseShift.compute_eigvals(phi))
    np.testing.assert_allclose(eig, np.array([1.0 + 0j, np.exp(1j * phi)]), rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(eig.imag)) > 0.1

def test_qsc_r1_ry_to_rz_cliff_decomposition_s4_4():
    """[AIC-UNREACHED] L431: RY->RZ cliff decomposition must execute Hadamard @ adjoint(S)."""
    phi = 0.91
    from pennylane.ops.qubit.parametric_ops_single_qubit import _ry_to_rz_cliff
    with qp.tape.QuantumTape() as tape:
        _ry_to_rz_cliff(phi, wires=0)
    assert len(tape.operations) >= 1
    U = qp.matrix(tape)
    np.testing.assert_allclose(U, _ry_ref(phi), rtol=1e-06, atol=1e-07)

def test_qsc_r1_can_replace_contract_s4_5():
    """_can_replace returns True for close values, False for distant values."""
    assert _can_replace(0, 1e-12) is True
    assert _can_replace(1.0, 1.0 + 1e-13) is True
    assert _can_replace(0.0, 1.0) is False
    assert _can_replace(np.pi, 0.0) is False

def test_qsc_r1_rx_generator_adjoint_pow_controlled_simplify_s4_6():
    """RX algebraic methods: generator, adjoint, pow, controlled, simplify, rot angles."""
    phi = 0.61
    op = RX(phi, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), -0.5 * qp.matrix(qp.PauliX(0)), rtol=1e-07, atol=1e-08)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    np.testing.assert_allclose(qp.matrix(adj), _rx_ref(-phi), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-07, atol=1e-08)
    p = op.pow(3)
    assert len(p) == 1
    np.testing.assert_allclose(qp.matrix(p[0]), _rx_ref(3 * phi), rtol=1e-07, atol=1e-08)
    ctrl = op._controlled(1)
    assert isinstance(ctrl, qp.CRX)
    assert ctrl.wires.tolist() == [1, 0]
    assert isinstance(RX(4 * np.pi, wires=0).simplify(), qp.Identity)
    assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
    s = RX(phi + 4 * np.pi, wires=0).simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], phi, rtol=1e-07, atol=1e-08)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[0], np.pi / 2, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(angles[1], phi, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(angles[2], -np.pi / 2, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(qp.matrix(Rot(*angles, wires=0)), _rx_ref(phi), rtol=1e-06, atol=1e-07)

def test_qsc_r1_ry_algebraic_methods_s4_7():
    """RY algebraic methods: generator, adjoint, pow, controlled, simplify, rot angles."""
    phi = 1.07
    op = RY(phi, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), -0.5 * qp.matrix(qp.PauliY(0)), rtol=1e-07, atol=1e-08)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    np.testing.assert_allclose(qp.matrix(adj), _ry_ref(-phi), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-07, atol=1e-08)
    p = op.pow(2)
    np.testing.assert_allclose(qp.matrix(p[0]), _ry_ref(2 * phi), rtol=1e-07, atol=1e-08)
    ctrl = op._controlled(1)
    assert isinstance(ctrl, qp.CRY)
    assert isinstance(RY(4 * np.pi, wires=0).simplify(), qp.Identity)
    s = RY(phi + 4 * np.pi, wires=0).simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], phi, rtol=1e-07, atol=1e-08)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.0, phi, 0.0], rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(qp.matrix(Rot(*angles, wires=0)), _ry_ref(phi), rtol=1e-06, atol=1e-07)

def test_qsc_r1_rz_algebraic_methods_s4_8():
    """RZ algebraic methods: generator, adjoint, pow, controlled, simplify, rot angles."""
    phi = 0.83
    op = RZ(phi, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), -0.5 * qp.matrix(qp.PauliZ(0)), rtol=1e-07, atol=1e-08)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(qp.matrix(adj), _rz_ref(-phi), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-07, atol=1e-08)
    p = op.pow(2)
    np.testing.assert_allclose(qp.matrix(p[0]), _rz_ref(2 * phi), rtol=1e-07, atol=1e-08)
    ctrl = op._controlled(1)
    assert isinstance(ctrl, qp.CRZ)
    assert isinstance(RZ(4 * np.pi, wires=0).simplify(), qp.Identity)
    s = RZ(phi + 4 * np.pi, wires=0).simplify()
    assert isinstance(s, RZ)
    np.testing.assert_allclose(s.data[0], phi, rtol=1e-07, atol=1e-08)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [phi, 0.0, 0.0], rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(qp.matrix(Rot(*angles, wires=0)), _rz_ref(phi), rtol=1e-06, atol=1e-07)

def test_qsc_r1_u1_matrix_and_methods_s4_9():
    """U1: matrix, decomposition, adjoint, pow, simplify."""
    phi = 1.53
    op = U1(phi, wires=0)
    mat = np.asarray(U1.compute_matrix(phi))
    np.testing.assert_allclose(mat, _u1_ref(phi), rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(mat.imag)) > 0.1
    decomp = op.decomposition()
    assert len(decomp) == 1
    assert isinstance(decomp[0], PhaseShift)
    np.testing.assert_allclose(qp.matrix(decomp[0]), _u1_ref(phi), rtol=1e-07, atol=1e-08)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    np.testing.assert_allclose(qp.matrix(adj), _u1_ref(-phi), rtol=1e-07, atol=1e-08)
    p = op.pow(2)
    np.testing.assert_allclose(qp.matrix(p[0]), _u1_ref(2 * phi), rtol=1e-07, atol=1e-08)
    assert isinstance(U1(2 * np.pi, wires=0).simplify(), qp.Identity)
    s = U1(phi + 2 * np.pi, wires=0).simplify()
    assert isinstance(s, U1)
    np.testing.assert_allclose(s.data[0], phi, rtol=1e-07, atol=1e-08)

def test_qsc_r1_u2_matrix_and_methods_s4_10():
    """U2: matrix, decomposition, adjoint, simplify."""
    phi, delta = (0.41, 1.27)
    op = U2(phi, delta, wires=0)
    mat = np.asarray(U2.compute_matrix(phi, delta))
    np.testing.assert_allclose(mat, _u2_ref(phi, delta), rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(mat.imag)) > 0.1
    decomp = op.decomposition()
    names = [d.name for d in decomp]
    assert names.count('PhaseShift') == 2
    assert 'Rot' in names
    U = np.eye(2, dtype=complex)
    for d in decomp:
        U = qp.matrix(d) @ U
    np.testing.assert_allclose(U, _u2_ref(phi, delta), rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
    assert isinstance(U2(0, 0, wires=0).simplify(), RY)
    assert isinstance(U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify(), RX)
    assert isinstance(U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify(), RX)
    generic = U2(phi, delta, wires=0).simplify()
    assert isinstance(generic, U2)

def test_qsc_r1_u3_matrix_and_methods_s4_11():
    """U3: matrix, decomposition, adjoint, simplify."""
    theta, phi, delta = (0.61, 1.13, 0.29)
    op = U3(theta, phi, delta, wires=0)
    mat = np.asarray(U3.compute_matrix(theta, phi, delta))
    np.testing.assert_allclose(mat, _u3_ref(theta, phi, delta), rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(mat.imag)) > 0.1
    decomp = op.decomposition()
    names = [d.name for d in decomp]
    assert names.count('PhaseShift') == 2
    assert 'Rot' in names
    U = np.eye(2, dtype=complex)
    for d in decomp:
        U = qp.matrix(d) @ U
    np.testing.assert_allclose(U, _u3_ref(theta, phi, delta), rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
    assert isinstance(U3(0, 0, 0, wires=0).simplify(), qp.Identity)
    assert isinstance(U3(0, 0.7, 0, wires=0).simplify(), PhaseShift)
    assert isinstance(U3(0.5, 3 * np.pi / 2, np.pi / 2, wires=0).simplify(), RX)
    assert isinstance(U3(0.5, 0, 0, wires=0).simplify(), RY)
    generic = U3(theta, phi, delta, wires=0).simplify()
    assert isinstance(generic, U3)

def test_qsc_r1_decomposition_undefined_contracts_s4_12():
    """RX/RY/RZ compute_decomposition raise DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_qsc_r1_sparse_matrices_match_dense_s4_13():
    """Sparse matrices must match dense matrices for RX, RY, RZ."""
    theta = 1.23
    for op_cls, ref in [(RX, _rx_ref), (RY, _ry_ref), (RZ, _rz_ref)]:
        dense = np.asarray(op_cls.compute_matrix(theta))
        sparse = op_cls.compute_sparse_matrix(theta).toarray()
        np.testing.assert_allclose(sparse, dense, rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(sparse, ref(theta), rtol=1e-07, atol=1e-08)

def test_qsc_r1_batched_parameters_s4_14():
    """Batched parameter inputs produce batched matrices with correct entries."""
    thetas = np.array([0.37, 0.73, 1.11])
    rx_batch = np.asarray(RX.compute_matrix(thetas))
    assert rx_batch.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(rx_batch[i], _rx_ref(t), rtol=1e-07, atol=1e-08)
    ry_batch = np.asarray(RY.compute_matrix(thetas))
    assert ry_batch.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(ry_batch[i], _ry_ref(t), rtol=1e-07, atol=1e-08)
    rz_batch = np.asarray(RZ.compute_matrix(thetas))
    assert rz_batch.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(rz_batch[i], _rz_ref(t), rtol=1e-07, atol=1e-08)
    rz_eig_batch = np.asarray(RZ.compute_eigvals(thetas))
    assert rz_eig_batch.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(rz_eig_batch[i], [np.exp(-0.5j * t), np.exp(0.5j * t)], rtol=1e-07, atol=1e-08)
    ps_batch = np.asarray(PhaseShift.compute_matrix(thetas))
    assert ps_batch.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(ps_batch[i], _ps_ref(t), rtol=1e-07, atol=1e-08)
    ps_eig_batch = np.asarray(PhaseShift.compute_eigvals(thetas))
    assert ps_eig_batch.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(ps_eig_batch[i], [1.0 + 0j, np.exp(1j * t)], rtol=1e-07, atol=1e-08)

def test_qsc_r1_controlled_decompositions_multi_control_s4_15():
    """Multi-controlled RY and RZ decompositions reproduce the controlled unitary."""
    phi = 0.73
    dev = qp.device('default.qubit', wires=3)
    for gate_cls in (RY, RZ):
        op = qp.ctrl(gate_cls(phi, wires=2), control=[0, 1])
        decomp = op.decomposition()

        @qp.qnode(dev)
        def c1():
            qp.Hadamard(0)
            qp.Hadamard(1)
            qp.apply(op)
            return qp.state()

        @qp.qnode(dev)
        def c2():
            qp.Hadamard(0)
            qp.Hadamard(1)
            for d in decomp:
                qp.apply(d)
            return qp.state()
        np.testing.assert_allclose(c1(), c2(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_rot_decomposition_s4_16():
    """Multi-controlled Rot decomposition reproduces the controlled unitary."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    op = qp.ctrl(Rot(phi, theta, omega, wires=2), control=[0, 1])
    decomp = op.decomposition()
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    def c1():
        qp.Hadamard(0)
        qp.Hadamard(1)
        qp.apply(op)
        return qp.state()

    @qp.qnode(dev)
    def c2():
        qp.Hadamard(0)
        qp.Hadamard(1)
        for d in decomp:
            qp.apply(d)
        return qp.state()
    np.testing.assert_allclose(c1(), c2(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_controlled_phaseshift_decomposition_s4_17():
    """Multi-controlled PhaseShift decomposition reproduces the controlled unitary."""
    phi = 1.29
    op = qp.ctrl(PhaseShift(phi, wires=2), control=[0, 1])
    decomp = op.decomposition()
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    def c1():
        qp.Hadamard(0)
        qp.Hadamard(1)
        qp.apply(op)
        return qp.state()

    @qp.qnode(dev)
    def c2():
        qp.Hadamard(0)
        qp.Hadamard(1)
        for d in decomp:
            qp.apply(d)
        return qp.state()
    np.testing.assert_allclose(c1(), c2(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_adjoint_decompositions_s4_18():
    """Adjoint decompositions for RX, RY, RZ, PhaseShift, Rot, U1, U2, U3."""
    phi = 0.73
    for op in [RX(phi, wires=0), RY(phi, wires=0), RZ(phi, wires=0), PhaseShift(phi, wires=0), U1(phi, wires=0), Rot(0.37, 0.73, 1.11, wires=0), U2(0.41, 1.27, wires=0), U3(0.61, 1.13, 0.29, wires=0)]:
        adj = qp.adjoint(op)
        decomp = adj.decomposition()
        U = np.eye(2, dtype=complex)
        for d in decomp:
            U = qp.matrix(d) @ U
        ref = qp.matrix(op).conj().T
        overlap = abs(np.trace(ref.conj().T @ U)) / 2
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pow_decompositions_s4_19():
    """Pow decompositions for RX, RY, RZ, PhaseShift, U1."""
    phi = 0.73
    z = 2
    for op in [RX(phi, wires=0), RY(phi, wires=0), RZ(phi, wires=0), PhaseShift(phi, wires=0), U1(phi, wires=0)]:
        p = qp.pow(op, z)
        decomp = p.decomposition()
        U = np.eye(2, dtype=complex)
        for d in decomp:
            U = qp.matrix(d) @ U
        ref = np.linalg.matrix_power(qp.matrix(op), z)
        overlap = abs(np.trace(ref.conj().T @ U)) / 2
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_rich_circuit_observables_s4_20():
    """[I6] Phase-rich circuit with incommensurate angles and odd-Y Pauli observable."""
    dev = qp.device('default.qubit', wires=2)

    @qp.qnode(dev)
    def circuit():
        qp.RX(0.37, wires=0)
        qp.RY(0.73, wires=1)
        qp.RZ(1.11, wires=0)
        qp.PhaseShift(0.29, wires=1)
        qp.CNOT(wires=[0, 1])
        return qp.state()
    state = circuit()
    U = np.kron(_rx_ref(0.37), _ry_ref(0.73))
    U = np.kron(_rz_ref(1.11), np.eye(2)) @ U
    U = np.kron(np.eye(2), _ps_ref(0.29)) @ U
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    U = cnot @ U
    expected = U @ np.array([1, 0, 0, 0], dtype=complex)
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)
    obs = qp.PauliY(0) @ qp.PauliZ(1)
    exp_val = qp.expval(obs)(circuit) if False else None
    psi = state
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    YZ = np.kron(Y, Z)
    expected_exp = np.real(np.vdot(psi, YZ @ psi))

    @qp.qnode(dev)
    def circuit_expval():
        qp.RX(0.37, wires=0)
        qp.RY(0.73, wires=1)
        qp.RZ(1.11, wires=0)
        qp.PhaseShift(0.29, wires=1)
        qp.CNOT(wires=[0, 1])
        return qp.expval(qp.PauliY(0) @ qp.PauliZ(1))
    np.testing.assert_allclose(circuit_expval(), expected_exp, rtol=1e-06, atol=1e-07)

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
    return _rz_ref_s5(phi) @ _ry_ref_s5(theta) @ _rz_ref_s5(omega)

def _u1_ref_s5(phi):
    return np.diag([1.0 + 0j, np.exp(1j * phi)]).astype(complex)

def _u2_ref_s5(phi, delta):
    return np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def _u3_ref_s5(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def test_qsc_r1_phaseshift_algebraic_methods_s5_1():
    """PhaseShift algebraic methods: generator, adjoint, pow, controlled, simplify, label."""
    phi = 1.29
    op = PhaseShift(phi, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), np.diag([0.0, 1.0]), rtol=1e-07, atol=1e-08)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    np.testing.assert_allclose(qp.matrix(adj), _ps_ref_s5(-phi), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-07, atol=1e-08)
    p = op.pow(2)
    np.testing.assert_allclose(qp.matrix(p[0]), _ps_ref_s5(2 * phi), rtol=1e-07, atol=1e-08)
    ctrl = op._controlled(1)
    assert isinstance(ctrl, qp.ControlledPhaseShift)
    assert isinstance(PhaseShift(2 * np.pi, wires=0).simplify(), qp.Identity)
    s = PhaseShift(phi + 2 * np.pi, wires=0).simplify()
    assert isinstance(s, PhaseShift)
    np.testing.assert_allclose(s.data[0], phi, rtol=1e-07, atol=1e-08)
    lbl = op.label()
    assert lbl.startswith('Rϕ')
    decomp = op.decomposition()
    names = [d.name for d in decomp]
    assert 'RZ' in names
    assert 'GlobalPhase' in names
    U = np.eye(2, dtype=complex)
    global_phase = 1.0 + 0j
    for d in decomp:
        if d.name == 'GlobalPhase':
            global_phase *= np.exp(1j * float(d.data[0]))
        else:
            U = qp.matrix(d) @ U
    U = global_phase * U
    overlap = abs(np.trace(_ps_ref_s5(phi).conj().T @ U)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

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

def _u3_ref_s6(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def _u2_ref_s6(phi, delta):
    return np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def test_qsc_r2_rx_compute_matrix_complex_phase_nonzero_imag_s6_1():
    """L144 `c = (1 + 0j) * c` must produce a genuinely complex (nonzero-imag) array."""
    theta = 0.73
    mat = np.asarray(RX.compute_matrix(theta))
    assert mat.dtype == np.complex128
    assert np.max(np.abs(np.imag(mat))) > 0.1
    np.testing.assert_allclose(mat, _rx_ref_s6(theta), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.imag(mat[0, 1]), -np.sin(theta / 2), rtol=1e-12)
    np.testing.assert_allclose(np.real(mat[0, 0]), np.cos(theta / 2), rtol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_ry_compute_matrix_complex_cast_nonzero_imag_s6_2():
    """L348/L349 `c = (1+0j)*c`, `s = (1+0j)*s` must yield complex dtype with exact entries."""
    theta = 1.37
    mat = np.asarray(RY.compute_matrix(theta))
    assert mat.dtype == np.complex128
    np.testing.assert_allclose(mat, _ry_ref_s6(theta), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mat[0, 0], np.cos(theta / 2), rtol=1e-12)
    np.testing.assert_allclose(mat[0, 1], -np.sin(theta / 2), rtol=1e-12)
    np.testing.assert_allclose(mat[1, 0], np.sin(theta / 2), rtol=1e-12)
    np.testing.assert_allclose(mat[1, 1], np.cos(theta / 2), rtol=1e-12)
    psi = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    out = mat @ psi
    expected = _ry_ref_s6(theta) @ psi
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_controlled_rx_decomp_multi_control_reaches_hadamard_s6_3():
    """L254/L259: multi-controlled RX decomposition must include H on target wire."""
    theta = 0.73
    op = qp.ctrl(RX(theta, wires=2), control=[0, 1])
    decomp = op.decomposition()
    h_gates = [g for g in decomp if isinstance(g, qp.H)]
    assert len(h_gates) == 2
    for h in h_gates:
        assert h.wires == qp.wires.Wires([2])
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    def circ_full():
        qp.Hadamard(0)
        qp.Hadamard(1)
        qp.ctrl(RX(theta, wires=2), control=[0, 1])
        return qp.state()

    @qp.qnode(dev)
    def circ_decomp():
        qp.Hadamard(0)
        qp.Hadamard(1)
        for g in decomp:
            qp.apply(g)
        return qp.state()
    np.testing.assert_allclose(circ_full(), circ_decomp(), rtol=1e-07, atol=1e-08)

def test_qsc_r2_rz_compute_matrix_complex_phase_and_conj_s6_4():
    """L554/L557: RZ matrix must have nontrivial complex phases and conjugate symmetry."""
    theta = 0.73
    mat = np.asarray(RZ.compute_matrix(theta))
    assert mat.dtype == np.complex128
    np.testing.assert_allclose(mat[1, 1], np.conj(mat[0, 0]), rtol=1e-12)
    assert abs(np.imag(mat[0, 0])) > 0.1
    np.testing.assert_allclose(mat, _rz_ref_s6(theta), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mat[0, 1], 0, atol=1e-15)
    np.testing.assert_allclose(mat[1, 0], 0, atol=1e-15)

def test_qsc_r2_rz_compute_eigvals_complex_phase_s6_5():
    """L604: RZ eigenvalues must be complex conjugates with nonzero imaginary part."""
    theta = 0.73
    ev = np.asarray(RZ.compute_eigvals(theta))
    assert ev.dtype == np.complex128
    np.testing.assert_allclose(ev[0], np.exp(-0.5j * theta), rtol=1e-12)
    np.testing.assert_allclose(ev[1], np.exp(0.5j * theta), rtol=1e-12)
    np.testing.assert_allclose(ev[1], np.conj(ev[0]), rtol=1e-12)
    assert abs(np.imag(ev[0])) > 0.1
    np.testing.assert_allclose(ev[0] * ev[1], 1.0, rtol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_complex_phase_s6_6():
    """L827: PhaseShift matrix must have exp(1j*phi) with nonzero imaginary part."""
    phi = 0.73
    mat = np.asarray(PhaseShift.compute_matrix(phi))
    assert mat.dtype == np.complex128
    np.testing.assert_allclose(mat, _ps_ref_s6(phi), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mat[0, 0], 1.0, rtol=1e-12)
    np.testing.assert_allclose(mat[1, 1], np.exp(1j * phi), rtol=1e-12)
    assert abs(np.imag(mat[1, 1])) > 0.1
    np.testing.assert_allclose(mat[0, 1], 0, atol=1e-15)
    np.testing.assert_allclose(mat[1, 0], 0, atol=1e-15)

def test_qsc_r2_phaseshift_compute_eigvals_complex_phase_s6_7():
    """L872: PhaseShift eigenvalues must be [1, exp(1j*phi)] with nonzero imag."""
    phi = 0.73
    ev = np.asarray(PhaseShift.compute_eigvals(phi))
    assert ev.dtype == np.complex128
    np.testing.assert_allclose(ev[0], 1.0, rtol=1e-12)
    np.testing.assert_allclose(ev[1], np.exp(1j * phi), rtol=1e-12)
    assert abs(np.imag(ev[1])) > 0.1

def test_qsc_r2_phaseshift_matrix_batch_ndim_s6_8():
    """PhaseShift.compute_matrix with vector input exercises the ndim>0 branch."""
    phis = np.array([0.37, 0.73, 1.19])
    mats = np.asarray(PhaseShift.compute_matrix(phis))
    assert mats.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mats[i], _ps_ref_s6(p), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_matrix_batch_ndim_s6_9():
    """RZ.compute_matrix with vector input exercises the ndim>0 branch."""
    thetas = np.array([0.37, 0.73, 1.19])
    mats = np.asarray(RZ.compute_matrix(thetas))
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mats[i], _rz_ref_s6(t), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_eigvals_batch_ndim_s6_10():
    """RZ.compute_eigvals with vector input exercises the ndim>0 branch."""
    thetas = np.array([0.37, 0.73, 1.19])
    evs = np.asarray(RZ.compute_eigvals(thetas))
    assert evs.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(evs[i], [np.exp(-0.5j * t), np.exp(0.5j * t)], rtol=1e-12)

def test_qsc_r2_phaseshift_eigvals_batch_ndim_s6_11():
    """PhaseShift.compute_eigvals with vector input exercises the ndim>0 branch."""
    phis = np.array([0.37, 0.73, 1.19])
    evs = np.asarray(PhaseShift.compute_eigvals(phis))
    assert evs.shape == (3, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(evs[i], [1.0, np.exp(1j * p)], rtol=1e-12)

def test_qsc_r2_u2_equals_u3_at_pi_half_s6_12():
    """U2(phi, delta) == U3(pi/2, phi, delta)."""
    phi, delta = (0.37, 1.19)
    u2_mat = np.asarray(U2.compute_matrix(phi, delta))
    u3_mat = np.asarray(U3.compute_matrix(np.pi / 2, phi, delta))
    np.testing.assert_allclose(u2_mat, u3_mat, rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_equals_phaseshift_times_global_phase_s6_13():
    """RZ(phi) == PhaseShift(phi) * exp(-1j*phi/2) (up to global phase)."""
    phi = 0.73
    rz_mat = np.asarray(RZ.compute_matrix(phi))
    ps_mat = np.asarray(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(rz_mat, np.exp(-0.5j * phi) * ps_mat, rtol=1e-12, atol=1e-12)

def test_qsc_r2_pow_multiplicative_s6_14():
    """pow(z) must multiply the rotation angle by z."""
    theta = 0.73
    for cls, ref_fn in [(RX, _rx_ref_s6), (RY, _ry_ref_s6), (RZ, _rz_ref_s6)]:
        op = cls(theta, wires=0)
        powed = op.pow(3)[0]
        np.testing.assert_allclose(qp.matrix(powed), ref_fn(3 * theta), rtol=1e-12, atol=1e-12)

def test_qsc_r2_simplify_identity_and_rotations_s6_15():
    """simplify() must reduce trivial angles to Identity and preserve matrices."""
    assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    r = Rot(np.pi / 2, 0.73, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(r, RX)
    np.testing.assert_allclose(qp.matrix(r), _rx_ref_s6(0.73), rtol=1e-10, atol=1e-10)
    r = Rot(0.0, 0.73, 0.0, wires=0).simplify()
    assert isinstance(r, RY)
    np.testing.assert_allclose(qp.matrix(r), _ry_ref_s6(0.73), rtol=1e-10, atol=1e-10)
    r = Rot(0.37, 0.0, 0.73, wires=0).simplify()
    assert isinstance(r, RZ)
    np.testing.assert_allclose(qp.matrix(r), _rz_ref_s6(0.37 + 0.73), rtol=1e-10, atol=1e-10)
    r = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
    assert isinstance(r, qp.Hadamard)
    np.testing.assert_allclose(qp.matrix(r), np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2), rtol=1e-10, atol=1e-10)

def test_qsc_r2_u2_simplify_branches_s6_16():
    """U2.simplify must reduce to RY/RX for special angles."""
    r = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(r, RY)
    np.testing.assert_allclose(qp.matrix(r), _ry_ref_s6(np.pi / 2), rtol=1e-10, atol=1e-10)
    r = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(r, RX)
    np.testing.assert_allclose(qp.matrix(r), _rx_ref_s6(np.pi / 2), rtol=1e-10, atol=1e-10)
    r = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(r, RX)
    np.testing.assert_allclose(qp.matrix(r), _rx_ref_s6(3 * np.pi / 2), rtol=1e-10, atol=1e-10)

def test_qsc_r2_u3_simplify_branches_s6_17():
    """U3.simplify must reduce to PhaseShift/RX/RY for special angles."""
    r = U3(0.0, 0.73, 0.0, wires=0).simplify()
    assert isinstance(r, PhaseShift)
    np.testing.assert_allclose(qp.matrix(r), _ps_ref_s6(0.73), rtol=1e-10, atol=1e-10)
    r = U3(0.73, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(r, RX)
    np.testing.assert_allclose(qp.matrix(r), _rx_ref_s6(0.73), rtol=1e-10, atol=1e-10)
    r = U3(0.73, 0.0, 0.0, wires=0).simplify()
    assert isinstance(r, RY)
    np.testing.assert_allclose(qp.matrix(r), _ry_ref_s6(0.73), rtol=1e-10, atol=1e-10)

def test_qsc_r2_can_replace_contract_s6_18():
    """_can_replace must return True for close values and False for distant ones."""
    assert _can_replace(0, 1e-12) is True
    assert _can_replace(0.0, 0.0) is True
    assert _can_replace(0.0, 1.0) is False
    assert _can_replace(np.pi, np.pi + 1e-13) is True
    assert _can_replace(np.pi, 0.0) is False

def test_qsc_r2_decomposition_undefined_raises_s6_19():
    """RX/RY/RZ compute_decomposition must raise DecompositionUndefinedError."""
    for cls in (RX, RY, RZ):
        with pytest.raises(DecompositionUndefinedError):
            cls.compute_decomposition(0.73, wires=qp.wires.Wires([0]))

def test_qsc_r2_generator_hermitian_and_commutator_s6_20():
    """Generators must be Hermitian and satisfy the rotation derivative identity."""
    theta = 0.73
    for cls, pauli in [(RX, qp.PauliX), (RY, qp.PauliY), (RZ, qp.PauliZ)]:
        op = cls(theta, wires=0)
        gen = op.generator()
        gen_mat = qp.matrix(gen)
        np.testing.assert_allclose(gen_mat, gen_mat.conj().T, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(gen_mat, -0.5 * qp.matrix(pauli(0)), rtol=1e-12, atol=1e-12)

def test_qsc_r2_controlled_gate_matches_block_diagonal_s6_21():
    """_controlled must produce the block-diagonal controlled unitary."""
    theta = 0.73
    for cls, ref_fn in [(RX, _rx_ref_s6), (RY, _ry_ref_s6), (RZ, _rz_ref_s6)]:
        op = cls(theta, wires=1)
        ctrl = op._controlled(qp.wires.Wires([0]))
        mat = qp.matrix(ctrl)
        expected = np.block([[np.eye(2, dtype=complex), np.zeros((2, 2), dtype=complex)], [np.zeros((2, 2), dtype=complex), ref_fn(theta)]])
        np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r2_phaseshift_controlled_matches_block_diagonal_s6_22():
    """PhaseShift._controlled must produce the controlled phase shift."""
    phi = 0.73
    op = PhaseShift(phi, wires=1)
    ctrl = op._controlled(qp.wires.Wires([0]))
    mat = qp.matrix(ctrl)
    expected = np.block([[np.eye(2, dtype=complex), np.zeros((2, 2), dtype=complex)], [np.zeros((2, 2), dtype=complex), _ps_ref_s6(phi)]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r2_sparse_matrix_matches_dense_s6_23():
    """compute_sparse_matrix must match compute_matrix for all rotation gates."""
    theta = 0.73
    for cls, ref_fn in [(RX, _rx_ref_s6), (RY, _ry_ref_s6), (RZ, _rz_ref_s6)]:
        dense = np.asarray(cls.compute_matrix(theta))
        sparse = cls.compute_sparse_matrix(theta).toarray()
        np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sparse, ref_fn(theta), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u1_equals_phaseshift_s6_24():
    """U1(phi) must equal PhaseShift(phi) exactly."""
    phi = 0.73
    np.testing.assert_allclose(qp.matrix(U1(phi, wires=0)), qp.matrix(PhaseShift(phi, wires=0)), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rot_decomposition_matches_matrix_s6_25():
    """Rot decomposition [RZ, RY, RZ] must reproduce the matrix."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    op = Rot(phi, theta, omega, wires=0)
    decomp = op.decomposition()
    assert len(decomp) == 3
    mat = qp.matrix(decomp[0]) @ qp.matrix(decomp[1]) @ qp.matrix(decomp[2])
    np.testing.assert_allclose(mat, _rot_ref_s6(phi, theta, omega), rtol=1e-10, atol=1e-10)

def test_qsc_r2_rx_ry_rz_parameter_frequencies_and_grad_method_s6_26():
    """Parameter frequencies and grad_method must match documented contracts."""
    for cls in (RX, RY, RZ, PhaseShift, U1):
        assert cls.grad_method == 'A'
        assert cls.parameter_frequencies == [(1,)]
    assert Rot.grad_method == 'A'
    assert Rot.parameter_frequencies == [(1,), (1,), (1,)]
    assert U2.parameter_frequencies == [(1,), (1,)]
    assert U3.parameter_frequencies == [(1,), (1,), (1,)]

def test_qsc_r2_rz_ry_rx_basis_attributes_s6_27():
    """basis attributes must be set correctly."""
    assert RX.basis == 'X'
    assert RY.basis == 'Y'
    assert RZ.basis == 'Z'
    assert PhaseShift.basis == 'Z'

def test_qsc_r2_u1_decomposition_matches_s6_28():
    """U1 decomposition must reproduce the U1 matrix."""
    phi = 0.73
    op = U1(phi, wires=0)
    decomp = op.decomposition()
    mat = np.eye(2, dtype=complex)
    for g in decomp:
        mat = qp.matrix(g) @ mat
    np.testing.assert_allclose(mat, _ps_ref_s6(phi), rtol=1e-10, atol=1e-10)

def test_qsc_r2_adjoint_decomposition_u2_s6_29():
    """Adjoint(U2) decomposition must produce U2 with swapped/modded angles."""
    phi, delta = (0.37, 1.19)
    op = U2(phi, delta, wires=0)
    adj = qp.adjoint(op)
    decomp = adj.decomposition()
    assert len(decomp) == 1
    assert isinstance(decomp[0], U2)
    np.testing.assert_allclose(qp.matrix(decomp[0]), _u2_ref_s6(phi, delta).conj().T, rtol=1e-10, atol=1e-10)

def test_qsc_r2_adjoint_decomposition_u3_s6_30():
    """Adjoint(U3) decomposition must produce U3 with swapped/modded angles."""
    theta, phi, delta = (0.73, 0.37, 1.19)
    op = U3(theta, phi, delta, wires=0)
    adj = qp.adjoint(op)
    decomp = adj.decomposition()
    assert len(decomp) == 1
    assert isinstance(decomp[0], U3)
    np.testing.assert_allclose(qp.matrix(decomp[0]), _u3_ref_s6(theta, phi, delta).conj().T, rtol=1e-10, atol=1e-10)

def test_qsc_r2_adjoint_decomposition_rotations_s6_31():
    """Adjoint decompositions for RX/RY/RZ/PhaseShift/U1 must invert the matrix."""
    theta = 0.73
    for cls, ref_fn in [(RX, _rx_ref_s6), (RY, _ry_ref_s6), (RZ, _rz_ref_s6), (PhaseShift, _ps_ref_s6), (U1, _ps_ref_s6)]:
        op = cls(theta, wires=0)
        adj = qp.adjoint(op)
        decomp = adj.decomposition()
        mat = np.eye(2, dtype=complex)
        for g in decomp:
            mat = qp.matrix(g) @ mat
        np.testing.assert_allclose(mat, ref_fn(theta).conj().T, rtol=1e-10, atol=1e-10, err_msg=f'Adjoint decomposition failed for {cls.__name__}')

def test_qsc_r2_pow_decomposition_rotations_s6_32():
    """Pow decompositions for RX/RY/RZ/PhaseShift/U1 must scale the angle."""
    theta = 0.73
    z = 3
    for cls, ref_fn in [(RX, _rx_ref_s6), (RY, _ry_ref_s6), (RZ, _rz_ref_s6), (PhaseShift, _ps_ref_s6), (U1, _ps_ref_s6)]:
        op = cls(theta, wires=0)
        powed = qp.pow(op, z)
        decomp = powed.decomposition()
        mat = np.eye(2, dtype=complex)
        for g in decomp:
            mat = qp.matrix(g) @ mat
        np.testing.assert_allclose(mat, ref_fn(z * theta), rtol=1e-10, atol=1e-10, err_msg=f'Pow decomposition failed for {cls.__name__}')

def test_qsc_r2_u3_adjoint_roundtrip_s6_33():
    """U3 followed by its adjoint must return the identity."""
    theta, phi, delta = (0.73, 0.37, 1.19)
    u = np.asarray(U3.compute_matrix(theta, phi, delta))
    u_adj = qp.matrix(U3(theta, phi, delta, wires=0).adjoint())
    np.testing.assert_allclose(u_adj @ u, np.eye(2), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(u @ u_adj, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r2_u2_adjoint_roundtrip_s6_34():
    """U2 followed by its adjoint must return the identity."""
    phi, delta = (0.37, 1.19)
    u = np.asarray(U2.compute_matrix(phi, delta))
    u_adj = qp.matrix(U2(phi, delta, wires=0).adjoint())
    np.testing.assert_allclose(u_adj @ u, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r2_rot_adjoint_roundtrip_s6_35():
    """Rot followed by its adjoint must return the identity."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    u = np.asarray(Rot.compute_matrix(phi, theta, omega))
    u_adj = qp.matrix(Rot(phi, theta, omega, wires=0).adjoint())
    np.testing.assert_allclose(u_adj @ u, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r2_phaseshift_adjoint_roundtrip_s6_36():
    """PhaseShift followed by its adjoint must return the identity."""
    phi = 0.73
    u = np.asarray(PhaseShift.compute_matrix(phi))
    u_adj = qp.matrix(PhaseShift(phi, wires=0).adjoint())
    np.testing.assert_allclose(u_adj @ u, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r2_rx_ry_rz_adjoint_roundtrip_s6_37():
    """RX/RY/RZ followed by their adjoints must return the identity."""
    theta = 0.73
    for cls in (RX, RY, RZ):
        u = np.asarray(cls.compute_matrix(theta))
        u_adj = qp.matrix(cls(theta, wires=0).adjoint())
        np.testing.assert_allclose(u_adj @ u, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r2_u1_adjoint_roundtrip_s6_38():
    """U1 followed by its adjoint must return the identity."""
    phi = 0.73
    u = np.asarray(U1.compute_matrix(phi))
    u_adj = qp.matrix(U1(phi, wires=0).adjoint())
    np.testing.assert_allclose(u_adj @ u, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r2_rx_ry_rz_pow_roundtrip_s6_39():
    """pow(1) must return the original matrix for all rotation gates."""
    theta = 0.73
    for cls, ref_fn in [(RX, _rx_ref_s6), (RY, _ry_ref_s6), (RZ, _rz_ref_s6)]:
        op = cls(theta, wires=0)
        powed = op.pow(1)[0]
        np.testing.assert_allclose(qp.matrix(powed), ref_fn(theta), rtol=1e-12, atol=1e-12)

def test_qsc_r2_phaseshift_pow_roundtrip_s6_40():
    """PhaseShift.pow(1) must return the original matrix."""
    phi = 0.73
    op = PhaseShift(phi, wires=0)
    powed = op.pow(1)[0]
    np.testing.assert_allclose(qp.matrix(powed), _ps_ref_s6(phi), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u1_pow_roundtrip_s6_41():
    """U1.pow(1) must return the original matrix."""
    phi = 0.73
    op = U1(phi, wires=0)
    powed = op.pow(1)[0]
    np.testing.assert_allclose(qp.matrix(powed), _ps_ref_s6(phi), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rx_ry_rz_simplify_modulo_period_s6_42():
    """simplify() must reduce angles modulo the gate period."""
    for cls, ref_fn in [(RX, _rx_ref_s6), (RY, _ry_ref_s6), (RZ, _rz_ref_s6)]:
        theta = 0.73 + 4 * np.pi
        op = cls(theta, wires=0)
        simp = op.simplify()
        np.testing.assert_allclose(qp.matrix(simp), ref_fn(theta), rtol=1e-10, atol=1e-10, err_msg=f'simplify modulo failed for {cls.__name__}')
        np.testing.assert_allclose(simp.data[0], 0.73, rtol=1e-10)

def test_qsc_r2_phaseshift_simplify_modulo_period_s6_43():
    """PhaseShift.simplify() must reduce angle modulo 2*pi."""
    phi = 0.73 + 2 * np.pi
    op = PhaseShift(phi, wires=0)
    simp = op.simplify()
    np.testing.assert_allclose(qp.matrix(simp), _ps_ref_s6(phi), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(simp.data[0], 0.73, rtol=1e-10)

def test_qsc_r2_u1_simplify_modulo_period_s6_44():
    """U1.simplify() must reduce angle modulo 2*pi."""
    phi = 0.73 + 2 * np.pi
    op = U1(phi, wires=0)
    simp = op.simplify()
    np.testing.assert_allclose(qp.matrix(simp), _ps_ref_s6(phi), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(simp.data[0], 0.73, rtol=1e-10)

def test_qsc_r2_u2_simplify_modulo_period_s6_45():
    """U2.simplify() must reduce angles modulo 2*pi."""
    phi, delta = (0.37 + 2 * np.pi, 1.19 + 2 * np.pi)
    op = U2(phi, delta, wires=0)
    simp = op.simplify()
    np.testing.assert_allclose(qp.matrix(simp), _u2_ref_s6(phi, delta), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(simp.data, [0.37, 1.19], rtol=1e-10)

def test_qsc_r2_u3_simplify_modulo_period_s6_46():
    """U3.simplify() must reduce angles modulo 4*pi / 2*pi."""
    theta, phi, delta = (0.73 + 4 * np.pi, 0.37 + 2 * np.pi, 1.19 + 2 * np.pi)
    op = U3(theta, phi, delta, wires=0)
    simp = op.simplify()
    np.testing.assert_allclose(qp.matrix(simp), _u3_ref_s6(theta, phi, delta), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(simp.data, [0.73, 0.37, 1.19], rtol=1e-10)

def test_qsc_r2_rx_ry_rz_ndim_params_s6_47():
    """ndim_params must be (0,) for single-parameter gates."""
    for cls in (RX, RY, RZ, PhaseShift, U1):
        assert cls.ndim_params == (0,)
    assert Rot.ndim_params == (0, 0, 0)
    assert U2.ndim_params == (0, 0)
    assert U3.ndim_params == (0, 0, 0)

def test_qsc_r2_num_params_and_wires_s6_48():
    """num_params and num_wires must match documented contracts."""
    for cls in (RX, RY, RZ, PhaseShift, U1):
        assert cls.num_params == 1
        assert cls.num_wires == 1
    assert Rot.num_params == 3
    assert Rot.num_wires == 1
    assert U2.num_params == 2
    assert U2.num_wires == 1
    assert U3.num_params == 3
    assert U3.num_wires == 1

def test_qsc_r2_rx_ry_rz_has_decomposition_false_s6_49():
    """RX/RY/RZ must have has_decomposition = False."""
    assert RX.has_decomposition is False
    assert RY.has_decomposition is False
    assert RZ.has_decomposition is False

def test_qsc_r2_resource_params_empty_s6_50():
    """resource_params must be an empty dict for all gates."""
    theta = 0.73
    for op in [RX(theta, wires=0), RY(theta, wires=0), RZ(theta, wires=0), PhaseShift(theta, wires=0), U1(theta, wires=0), Rot(theta, theta, theta, wires=0), U2(theta, theta, wires=0), U3(theta, theta, theta, wires=0)]:
        assert op.resource_params == {}

def test_qsc_r2_rx_ry_rz_adjoint_wire_preservation_s6_51():
    """adjoint() must preserve the wire."""
    theta = 0.73
    for cls in (RX, RY, RZ, PhaseShift, U1):
        op = cls(theta, wires=2)
        adj = op.adjoint()
        assert adj.wires == qp.wires.Wires([2])

def test_qsc_r2_rot_adjoint_wire_preservation_s6_52():
    """Rot.adjoint() must preserve the wire."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    op = Rot(phi, theta, omega, wires=2)
    adj = op.adjoint()
    assert adj.wires == qp.wires.Wires([2])

def test_qsc_r2_u2_u3_adjoint_wire_preservation_s6_53():
    """U2/U3 adjoint() must preserve the wire."""
    phi, theta, delta = (0.37, 0.73, 1.19)
    for op in [U2(phi, delta, wires=2), U3(theta, phi, delta, wires=2)]:
        adj = op.adjoint()
        assert adj.wires == qp.wires.Wires([2])

def test_qsc_r2_rx_ry_rz_pow_wire_preservation_s6_54():
    """pow() must preserve the wire."""
    theta = 0.73
    for cls in (RX, RY, RZ, PhaseShift, U1):
        op = cls(theta, wires=2)
        powed = op.pow(3)[0]
        assert powed.wires == qp.wires.Wires([2])

def test_qsc_r2_rx_ry_rz_simplify_wire_preservation_s6_55():
    """simplify() must preserve the wire."""
    theta = 0.73
    for cls in (RX, RY, RZ, PhaseShift, U1):
        op = cls(theta, wires=2)
        simp = op.simplify()
        assert simp.wires == qp.wires.Wires([2])

def test_qsc_r2_rot_simplify_wire_preservation_s6_56():
    """Rot.simplify() must preserve the wire."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    op = Rot(phi, theta, omega, wires=2)
    simp = op.simplify()
    assert simp.wires == qp.wires.Wires([2])

def test_qsc_r2_u2_u3_simplify_wire_preservation_s6_57():
    """U2/U3 simplify() must preserve the wire."""
    phi, theta, delta = (0.37, 0.73, 1.19)
    for op in [U2(phi, delta, wires=2), U3(theta, phi, delta, wires=2)]:
        simp = op.simplify()
        assert simp.wires == qp.wires.Wires([2])

def test_qsc_r2_rx_ry_rz_parameter_frequencies_are_tuples_s6_58():
    """parameter_frequencies must be a list of tuples."""
    for cls in (RX, RY, RZ, PhaseShift, U1):
        assert isinstance(cls.parameter_frequencies, list)
        assert all((isinstance(f, tuple) for f in cls.parameter_frequencies))

def test_qsc_r2_rx_ry_rz_generator_wire_preservation_s6_59():
    """generator() must preserve the wire."""
    theta = 0.73
    for cls in (RX, RY, RZ):
        op = cls(theta, wires=2)
        gen = op.generator()
        assert gen.wires == qp.wires.Wires([2])

def test_qsc_r2_phaseshift_generator_wire_preservation_s6_60():
    """PhaseShift.generator() must preserve the wire."""
    phi = 0.73
    op = PhaseShift(phi, wires=2)
    gen = op.generator()
    assert gen.wires == qp.wires.Wires([2])

def test_qsc_r2_u1_generator_wire_preservation_s6_61():
    """U1.generator() must preserve the wire."""
    phi = 0.73
    op = U1(phi, wires=2)
    gen = op.generator()
    assert gen.wires == qp.wires.Wires([2])

def test_qsc_r2_rx_ry_rz_generator_is_hamiltonian_s6_62():
    """generator() must return a Hamiltonian for RX/RY/RZ."""
    theta = 0.73
    for cls in (RX, RY, RZ):
        op = cls(theta, wires=0)
        gen = op.generator()
        assert isinstance(gen, qp.Hamiltonian)

def test_qsc_r2_phaseshift_generator_is_projector_s6_63():
    """PhaseShift.generator() must return a Projector."""
    phi = 0.73
    op = PhaseShift(phi, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_qsc_r2_u1_generator_is_projector_s6_64():
    """U1.generator() must return a Projector."""
    phi = 0.73

# === Segment 7 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def _rx_ref_s7(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

def _ry_ref_s7(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s], [s, c]], dtype=complex)

def _rz_ref_s7(theta):
    return np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=complex)

def _ps_ref_s7(phi):
    return np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)

def _rot_ref_s7(phi, theta, omega):
    return _rz_ref_s7(omega) @ _ry_ref_s7(theta) @ _rz_ref_s7(phi)

def _u3_ref_s7(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def _u2_ref_s7(phi, delta):
    return np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def test_qsc_r2_rot_compute_matrix_complex_entries_s7_1():
    """Rot.compute_matrix must produce exact complex entries for generic angles."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    mat = np.asarray(Rot.compute_matrix(phi, theta, omega))
    assert mat.dtype == np.complex128
    np.testing.assert_allclose(mat, _rot_ref_s7(phi, theta, omega), rtol=1e-12, atol=1e-12)
    assert np.all(np.abs(np.imag(mat)) > 0.001)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u3_compute_matrix_complex_entries_s7_2():
    """U3.compute_matrix must produce exact complex entries for generic angles."""
    theta, phi, delta = (0.73, 0.37, 1.19)
    mat = np.asarray(U3.compute_matrix(theta, phi, delta))
    assert mat.dtype == np.complex128
    np.testing.assert_allclose(mat, _u3_ref_s7(theta, phi, delta), rtol=1e-12, atol=1e-12)
    assert np.abs(np.imag(mat[0, 1])) > 0.001
    assert np.abs(np.imag(mat[1, 0])) > 0.001
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rx_ry_rz_rot_equivalence_s7_3():
    """Rot(phi, theta, omega) must equal RZ(omega) @ RY(theta) @ RZ(phi)."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    rot_mat = np.asarray(Rot.compute_matrix(phi, theta, omega))
    prod = np.asarray(RZ.compute_matrix(omega)) @ np.asarray(RY.compute_matrix(theta)) @ np.asarray(RZ.compute_matrix(phi))
    np.testing.assert_allclose(rot_mat, prod, rtol=1e-12, atol=1e-12)

def test_qsc_r2_adjoint_involution_all_gates_s7_4():
    """Adjoint of each gate must invert its matrix."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    cases = [(RX(theta, wires=0), _rx_ref_s7(theta)), (RY(theta, wires=0), _ry_ref_s7(theta)), (RZ(theta, wires=0), _rz_ref_s7(theta)), (PhaseShift(phi, wires=0), _ps_ref_s7(phi)), (Rot(phi, theta, omega, wires=0), _rot_ref_s7(phi, theta, omega)), (U1(phi, wires=0), _ps_ref_s7(phi)), (U2(phi, omega, wires=0), _u2_ref_s7(phi, omega)), (U3(theta, phi, omega, wires=0), _u3_ref_s7(theta, phi, omega))]
    for op, ref in cases:
        adj = op.adjoint()
        adj_mat = qp.matrix(adj)
        np.testing.assert_allclose(adj_mat @ ref, np.eye(2), rtol=1e-10, atol=1e-10, err_msg=f'Adjoint failed for {type(op).__name__}')
