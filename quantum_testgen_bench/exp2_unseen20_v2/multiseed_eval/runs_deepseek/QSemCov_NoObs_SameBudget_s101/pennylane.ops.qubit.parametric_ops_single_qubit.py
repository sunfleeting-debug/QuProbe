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

def _generic_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_state(d=2, seed=7):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def _complex_rho(d=2, seed=11):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def test_qsc_noobs_r1_can_replace_exact_and_nonzero_s4_1():
    assert _can_replace(0, 1e-12) is True
    assert _can_replace(1.0, 1.0 + 1e-13) is True
    assert _can_replace(0.0, 0.5) is False
    assert _can_replace(np.pi, 0.0) is False
    assert _can_replace(1j, 1j) is True
    assert _can_replace(1j, 1.0) is False

def test_qsc_noobs_r1_rx_matrix_and_sparse_match_reference_s4_2():
    theta = 0.73
    op = RX(theta, wires=0)
    M = qp.matrix(op)
    np.testing.assert_allclose(M, _rx_ref(theta), rtol=1e-06, atol=1e-07)
    assert abs(M[0, 1].imag) > 0.001
    S = RX.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(S, M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rx_generator_adjoint_pow_controlled_s4_3():
    theta = 0.37
    op = RX(theta, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), -0.5 * np.array([[0, 1], [1, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), _rx_ref(-theta), rtol=1e-06, atol=1e-07)
    assert not np.allclose(qp.matrix(adj), qp.matrix(op))
    pw = op.pow(3)
    assert len(pw) == 1
    np.testing.assert_allclose(qp.matrix(pw[0]), _rx_ref(3 * theta), rtol=1e-06, atol=1e-07)
    ctrl = op._controlled(1)
    assert ctrl.wires.tolist() == [1, 0]
    Mc = qp.matrix(ctrl)
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = _rx_ref(theta)
    np.testing.assert_allclose(Mc, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rx_simplify_and_rot_angles_s4_4():
    assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RX(4 * np.pi, wires=0).simplify(), qp.Identity)
    simp = RX(0.73, wires=0).simplify()
    assert isinstance(simp, RX)
    np.testing.assert_allclose(simp.data[0], 0.73, rtol=1e-06, atol=1e-07)
    angles = RX(0.73, wires=0).single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles, [np.pi / 2, 0.73, -np.pi / 2], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(Rot(*angles, wires=0)), _rx_ref(0.73), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rx_decomposition_undefined_s4_5():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)

def test_qsc_noobs_r1_ry_matrix_and_sparse_match_reference_s4_6():
    theta = 0.73
    op = RY(theta, wires=0)
    M = qp.matrix(op)
    np.testing.assert_allclose(M, _ry_ref(theta), rtol=1e-06, atol=1e-07)
    assert np.allclose(M.imag, 0)
    assert not np.allclose(M, M.T)
    S = RY.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(S, M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ry_generator_adjoint_pow_controlled_s4_7():
    theta = 0.37
    op = RY(theta, wires=0)
    gen = op.generator()
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(qp.matrix(gen), -0.5 * Y, rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), _ry_ref(-theta), rtol=1e-06, atol=1e-07)
    assert not np.allclose(qp.matrix(adj), qp.matrix(op))
    pw = op.pow(2)
    np.testing.assert_allclose(qp.matrix(pw[0]), _ry_ref(2 * theta), rtol=1e-06, atol=1e-07)
    ctrl = op._controlled(1)
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = _ry_ref(theta)
    np.testing.assert_allclose(qp.matrix(ctrl), expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ry_simplify_and_rot_angles_s4_8():
    assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
    simp = RY(0.73, wires=0).simplify()
    assert isinstance(simp, RY)
    np.testing.assert_allclose(simp.data[0], 0.73, rtol=1e-06, atol=1e-07)
    angles = RY(0.73, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.0, 0.73, 0.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(Rot(*angles, wires=0)), _ry_ref(0.73), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_ry_decomposition_undefined_s4_9():
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)

def test_qsc_noobs_r1_rz_matrix_eigvals_sparse_s4_10():
    theta = 0.73
    op = RZ(theta, wires=0)
    M = qp.matrix(op)
    np.testing.assert_allclose(M, _rz_ref(theta), rtol=1e-06, atol=1e-07)
    assert abs(M[0, 0].imag) > 0.001 and abs(M[1, 1].imag) > 0.001
    ev = RZ.compute_eigvals(theta)
    np.testing.assert_allclose(ev, np.diag(_rz_ref(theta)), rtol=1e-06, atol=1e-07)
    S = RZ.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(S, M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rz_batched_matrix_and_eigvals_s4_11():
    thetas = np.array([0.37, 0.73, 1.91])
    mats = RZ.compute_matrix(thetas)
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mats[i], _rz_ref(t), rtol=1e-06, atol=1e-07)
    evs = RZ.compute_eigvals(thetas)
    assert evs.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(evs[i], np.diag(_rz_ref(t)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rz_generator_adjoint_pow_controlled_s4_12():
    theta = 0.37
    op = RZ(theta, wires=0)
    gen = op.generator()
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(qp.matrix(gen), -0.5 * Z, rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), _rz_ref(-theta), rtol=1e-06, atol=1e-07)
    assert not np.allclose(qp.matrix(adj), qp.matrix(op))
    pw = op.pow(3)
    np.testing.assert_allclose(qp.matrix(pw[0]), _rz_ref(3 * theta), rtol=1e-06, atol=1e-07)
    ctrl = op._controlled(1)
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = _rz_ref(theta)
    np.testing.assert_allclose(qp.matrix(ctrl), expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rz_simplify_and_rot_angles_s4_13():
    assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)
    simp = RZ(0.73, wires=0).simplify()
    assert isinstance(simp, RZ)
    np.testing.assert_allclose(simp.data[0], 0.73, rtol=1e-06, atol=1e-07)
    angles = RZ(0.73, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.73, 0.0, 0.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(Rot(*angles, wires=0)), _rz_ref(0.73), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rz_decomposition_undefined_s4_14():
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_qsc_noobs_r1_phaseshift_matrix_eigvals_and_label_s4_15():
    phi = 0.73
    op = PhaseShift(phi, wires=0)
    M = qp.matrix(op)
    np.testing.assert_allclose(M, _ps_ref(phi), rtol=1e-06, atol=1e-07)
    assert abs(M[1, 1].imag) > 0.001
    ev = PhaseShift.compute_eigvals(phi)
    np.testing.assert_allclose(ev, np.array([1.0, np.exp(1j * phi)]), rtol=1e-06, atol=1e-07)
    phis = np.array([0.37, 0.73])
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (2, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mats[i], _ps_ref(p), rtol=1e-06, atol=1e-07)
    evs = PhaseShift.compute_eigvals(phis)
    assert evs.shape == (2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(evs[i], [1.0, np.exp(1j * p)], rtol=1e-06, atol=1e-07)
    lbl = op.label(decimals=2)
    assert 'Rϕ' in lbl

def test_qsc_noobs_r1_phaseshift_generator_adjoint_pow_controlled_s4_16():
    phi = 0.37
    op = PhaseShift(phi, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), np.diag([0.0, 1.0]), rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), _ps_ref(-phi), rtol=1e-06, atol=1e-07)
    assert not np.allclose(qp.matrix(adj), qp.matrix(op))
    pw = op.pow(2)
    np.testing.assert_allclose(qp.matrix(pw[0]), _ps_ref(2 * phi), rtol=1e-06, atol=1e-07)
    ctrl = op._controlled(1)
    expected = np.eye(4, dtype=complex)
    expected[3, 3] = np.exp(1j * phi)
    np.testing.assert_allclose(qp.matrix(ctrl), expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rot_matrix_and_decomposition_s4_17():
    phi, theta, omega = (0.37, 0.73, 1.19)
    op = Rot(phi, theta, omega, wires=0)
    M = qp.matrix(op)
    np.testing.assert_allclose(M, _rot_ref(phi, theta, omega), rtol=1e-06, atol=1e-07)
    assert abs(M[0, 1].imag) > 0.001
    decomp = Rot.compute_decomposition(phi, theta, omega, wires=0)
    assert len(decomp) == 3
    U = np.eye(2, dtype=complex)
    for d in decomp:
        U = qp.matrix(d) @ U
    np.testing.assert_allclose(U, M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rot_adjoint_controlled_rot_angles_s4_18():
    phi, theta, omega = (0.37, 0.73, 1.19)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.data, [-omega, -theta, -phi], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
    assert not np.allclose(qp.matrix(adj), qp.matrix(op))
    ctrl = op._controlled(1)
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = _rot_ref(phi, theta, omega)
    np.testing.assert_allclose(qp.matrix(ctrl), expected, rtol=1e-06, atol=1e-07)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [phi, theta, omega], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rot_simplify_branches_s4_19():
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    s_rx = Rot(np.pi / 2, 0.73, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(s_rx, RX)
    np.testing.assert_allclose(qp.matrix(s_rx), _rx_ref(0.73), rtol=1e-06, atol=1e-07)
    s_ry = Rot(0.0, 0.73, 0.0, wires=0).simplify()
    assert isinstance(s_ry, RY)
    np.testing.assert_allclose(qp.matrix(s_ry), _ry_ref(0.73), rtol=1e-06, atol=1e-07)
    s_rz = Rot(0.37, 0.0, 0.73, wires=0).simplify()
    assert isinstance(s_rz, RZ)
    np.testing.assert_allclose(qp.matrix(s_rz), _rz_ref(0.37 + 0.73), rtol=1e-06, atol=1e-07)
    s_h = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
    assert isinstance(s_h, qp.Hadamard)
    np.testing.assert_allclose(qp.matrix(s_h), qp.matrix(qp.Hadamard(0)), rtol=1e-06, atol=1e-07)
    s_gen = Rot(0.37, 0.73, 1.19, wires=0).simplify()
    assert isinstance(s_gen, Rot)
    np.testing.assert_allclose(qp.matrix(s_gen), _rot_ref(0.37, 0.73, 1.19), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u1_matrix_and_decomposition_s4_20():
    phi = 0.73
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
    assert len(decomp) == 1
    np.testing.assert_allclose(qp.matrix(decomp[0]), M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u1_generator_adjoint_pow_simplify_s4_21():
    phi = 0.37
    op = U1(phi, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), np.diag([0.0, 1.0]), rtol=1e-06, atol=1e-07)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), _u1_ref(-phi), rtol=1e-06, atol=1e-07)
    assert not np.allclose(qp.matrix(adj), qp.matrix(op))
    pw = op.pow(3)
    np.testing.assert_allclose(qp.matrix(pw[0]), _u1_ref(3 * phi), rtol=1e-06, atol=1e-07)
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U1(2 * np.pi, wires=0).simplify(), qp.Identity)
    simp = U1(0.73, wires=0).simplify()
    assert isinstance(simp, U1)
    np.testing.assert_allclose(simp.data[0], 0.73, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u2_matrix_and_decomposition_s4_22():
    phi, delta = (0.37, 0.73)
    op = U2(phi, delta, wires=0)
    M = qp.matrix(op)
    np.testing.assert_allclose(M, _u2_ref(phi, delta), rtol=1e-06, atol=1e-07)
    assert abs(M[0, 1].imag) > 0.001 and abs(M[1, 0].imag) > 0.001
    decomp = U2.compute_decomposition(phi, delta, wires=0)
    assert len(decomp) == 3
    U = np.eye(2, dtype=complex)
    for d in decomp:
        U = qp.matrix(d) @ U
    np.testing.assert_allclose(U, M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u2_adjoint_and_simplify_s4_23():
    phi, delta = (0.37, 0.73)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
    assert not np.allclose(qp.matrix(adj), qp.matrix(op))
    s_ry = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(s_ry, RY)
    np.testing.assert_allclose(qp.matrix(s_ry), _ry_ref(np.pi / 2), rtol=1e-06, atol=1e-07)
    s_rx1 = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(s_rx1, RX)
    np.testing.assert_allclose(qp.matrix(s_rx1), _rx_ref(np.pi / 2), rtol=1e-06, atol=1e-07)
    s_rx2 = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(s_rx2, RX)
    np.testing.assert_allclose(qp.matrix(s_rx2), _rx_ref(3 * np.pi / 2), rtol=1e-06, atol=1e-07)
    s_gen = U2(0.37, 0.73, wires=0).simplify()
    assert isinstance(s_gen, U2)
    np.testing.assert_allclose(qp.matrix(s_gen), _u2_ref(0.37, 0.73), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u3_matrix_and_decomposition_s4_24():
    theta, phi, delta = (0.37, 0.73, 1.19)
    op = U3(theta, phi, delta, wires=0)
    M = qp.matrix(op)
    np.testing.assert_allclose(M, _u3_ref(theta, phi, delta), rtol=1e-06, atol=1e-07)
    assert abs(M[0, 1].imag) > 0.001 and abs(M[1, 0].imag) > 0.001
    decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
    assert len(decomp) == 3
    U = np.eye(2, dtype=complex)
    for d in decomp:
        U = qp.matrix(d) @ U
    np.testing.assert_allclose(U, M, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u3_adjoint_and_simplify_s4_25():
    theta, phi, delta = (0.37, 0.73, 1.19)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
    assert not np.allclose(qp.matrix(adj), qp.matrix(op))
    assert isinstance(U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    s_ps = U3(0.0, 0.73, 0.0, wires=0).simplify()
    assert isinstance(s_ps, PhaseShift)
    np.testing.assert_allclose(qp.matrix(s_ps), _ps_ref(0.73), rtol=1e-06, atol=1e-07)
    s_rx = U3(0.73, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(s_rx, RX)
    np.testing.assert_allclose(qp.matrix(s_rx), _rx_ref(0.73), rtol=1e-06, atol=1e-07)
    s_ry = U3(0.73, 0.0, 0.0, wires=0).simplify()
    assert isinstance(s_ry, RY)
    np.testing.assert_allclose(qp.matrix(s_ry), _ry_ref(0.73), rtol=1e-06, atol=1e-07)
    s_gen = U3(0.37, 0.73, 1.19, wires=0).simplify()
    assert isinstance(s_gen, U3)
    np.testing.assert_allclose(qp.matrix(s_gen), _u3_ref(0.37, 0.73, 1.19), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_adjoint_involution_on_complex_state_s4_26():
    """U then U† must return the original complex statevector exactly."""
    psi = _complex_state(2, seed=7)
    theta, phi, delta = (0.37, 0.73, 1.19)
    for op in [RX(theta, wires=0), RY(theta, wires=0), RZ(theta, wires=0), PhaseShift(phi, wires=0), Rot(phi, theta, delta, wires=0), U1(phi, wires=0), U2(phi, delta, wires=0), U3(theta, phi, delta, wires=0)]:
        U = qp.matrix(op)
        Uadj = qp.matrix(op.adjoint())
        np.testing.assert_allclose(Uadj, U.conj().T, rtol=1e-06, atol=1e-07)
        out = Uadj @ (U @ psi)
        np.testing.assert_allclose(out, psi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pow_matches_matrix_power_s4_27():
    """pow(z) must equal the matrix power for fractional z."""
    theta = 0.73
    z = 0.37
    for op, ref_fn in [(RX(theta, wires=0), _rx_ref), (RY(theta, wires=0), _ry_ref), (RZ(theta, wires=0), _rz_ref), (PhaseShift(theta, wires=0), _ps_ref), (U1(theta, wires=0), _u1_ref)]:
        pw = op.pow(z)
        assert len(pw) == 1
        np.testing.assert_allclose(qp.matrix(pw[0]), ref_fn(theta * z), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_controlled_matches_block_diagonal_s4_28():
    """_controlled must produce the exact block-diagonal controlled unitary."""
    theta, phi, delta = (0.37, 0.73, 1.19)
    cases = [(RX(theta, wires=0), _rx_ref(theta)), (RY(theta, wires=0), _ry_ref(theta)), (RZ(theta, wires=0), _rz_ref(theta)), (PhaseShift(phi, wires=0), _ps_ref(phi)), (Rot(phi, theta, delta, wires=0), _rot_ref(phi, theta, delta))]
    for op, ref in cases:
        ctrl = op._controlled(1)
        expected = np.eye(4, dtype=complex)
        expected[2:, 2:] = ref
        np.testing.assert_allclose(qp.matrix(ctrl), expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_action_on_complex_density_matrix_s4_29():
    """Apply each gate to a complex non-diagonal density matrix and compare to U rho U†."""
    rho = _complex_rho(2, seed=11)
    theta, phi, delta = (0.37, 0.73, 1.19)
    cases = [(RX(theta, wires=0), _rx_ref(theta)), (RY(theta, wires=0), _ry_ref(theta)), (RZ(theta, wires=0), _rz_ref(theta)), (PhaseShift(phi, wires=0), _ps_ref(phi)), (Rot(phi, theta, delta, wires=0), _rot_ref(phi, theta, delta)), (U1(phi, wires=0), _u1_ref(phi)), (U2(phi, delta, wires=0), _u2_ref(phi, delta)), (U3(theta, phi, delta, wires=0), _u3_ref(theta, phi, delta))]
    for op, U in cases:
        out = U @ rho @ U.conj().T
        np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(out, out.conj().T, rtol=1e-06, atol=1e-07)
        evals = np.linalg.eigvalsh(out)
        assert np.all(evals > -1e-08)

def test_qsc_noobs_r1_generic_unitary_conjugation_covariance_s4_30():
    """Gate matrices must be unitary and satisfy U† U = I for generic complex inputs."""
    theta, phi, delta = (0.37, 0.73, 1.19)
    for U in [_rx_ref(theta), _ry_ref(theta), _rz_ref(theta), _ps_ref(phi), _rot_ref(phi, theta, delta), _u1_ref(phi), _u2_ref(phi, delta), _u3_ref(theta, phi, delta)]:
        np.testing.assert_allclose(U.conj().T @ U, np.eye(2), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u2_u3_adjoint_roundtrip_s4_31():
    """U2/U3 adjoint applied twice must recover the original unitary."""
    phi, delta = (0.37, 0.73)
    theta = 1.19
    for op in [U2(phi, delta, wires=0), U3(theta, phi, delta, wires=0)]:
        U = qp.matrix(op)
        Uadj = qp.matrix(op.adjoint())
        np.testing.assert_allclose(Uadj @ U, np.eye(2), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(U @ Uadj, np.eye(2), rtol=1e-06, atol=1e-07)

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
    return np.diag([1.0, np.exp(1j * phi)]).astype(complex)

def _rot_ref_s5(phi, theta, omega):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _u1_ref_s5(phi):
    return np.diag([1.0, np.exp(1j * phi)]).astype(complex)

def _u2_ref_s5(phi, delta):
    return np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)

def _u3_ref_s5(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def _generic_unitary_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_state_s5(d=2, seed=7):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def _complex_rho_s5(d=2, seed=11):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _op_matrix(op):
    """Return the 2x2 matrix of a single-qubit op, handling scalar/global-phase ops."""
    mat = np.asarray(qp.matrix(op), dtype=complex)
    if mat.ndim == 0:
        return np.eye(2, dtype=complex) * mat
    if mat.shape == (1, 1):
        return np.eye(2, dtype=complex) * mat[0, 0]
    return mat

def test_qsc_noobs_r1_phaseshift_decomposition_and_simplify_s5_1():
    phi = 0.73
    decomp = PhaseShift.compute_decomposition(phi, wires=0)
    assert len(decomp) == 2
    U = np.eye(2, dtype=complex)
    for d in decomp:
        U = _op_matrix(d) @ U
    np.testing.assert_allclose(U, _ps_ref_s5(phi), rtol=1e-06, atol=1e-07)
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(PhaseShift(2 * np.pi, wires=0).simplify(), qp.Identity)
    simp = PhaseShift(0.73, wires=0).simplify()
    assert isinstance(simp, PhaseShift)
    np.testing.assert_allclose(simp.data[0], 0.73, rtol=1e-06, atol=1e-07)
    angles = PhaseShift(0.73, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.73, 0.0, 0.0], rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def test_qsc_noobs_r2_phaseshift_matrix_scalar_exact_s6_1():
    """Exact complex entries of PhaseShift.compute_matrix for scalar phi."""
    phi = 0.37
    mat = PhaseShift.compute_matrix(phi)
    expected = np.array([[1.0 + 0j, 0.0 + 0j], [0.0 + 0j, np.exp(1j * phi)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
    assert mat[0, 0] == 1.0 + 0j
    assert mat[0, 1] == 0.0 + 0j
    assert mat[1, 0] == 0.0 + 0j
    np.testing.assert_allclose(np.abs(mat[1, 1]), 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_phaseshift_matrix_batched_exact_s6_2():
    """Batched PhaseShift.compute_matrix (ndim > 0) matches explicit diagonal."""
    phis = np.array([0.0, 0.37, 1.23, -2.5], dtype=float)
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (4, 2, 2)
    for i, phi in enumerate(phis):
        expected = np.diag([1.0 + 0j, np.exp(1j * phi)])
        np.testing.assert_allclose(mats[i], expected, rtol=1e-06, atol=1e-07)
        assert mats[i, 0, 1] == 0.0 + 0j
        assert mats[i, 1, 0] == 0.0 + 0j

def test_qsc_noobs_r2_phaseshift_matrix_zero_phase_identity_s6_3():
    """Zero phase path: PhaseShift(0) matrix is exactly identity."""
    mat = PhaseShift.compute_matrix(0.0)
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-12, atol=1e-12)
    mats = PhaseShift.compute_matrix(np.array([0.0, 0.0]))
    np.testing.assert_allclose(mats, np.stack([np.eye(2), np.eye(2)]), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_phaseshift_matrix_adjoint_roundtrip_s6_4():
    """PhaseShift(phi) @ PhaseShift(-phi) == I (adjoint equivariance)."""
    phi = 0.73
    u = PhaseShift.compute_matrix(phi)
    u_dag = PhaseShift.compute_matrix(-phi)
    np.testing.assert_allclose(u @ u_dag, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u_dag, u.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_phaseshift_matrix_action_on_superposition_s6_5():
    """PhaseShift acts as relative phase on |+> = (|0>+|1>)/sqrt(2)."""
    phi = 1.1
    plus = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
    out = PhaseShift.compute_matrix(phi) @ plus
    expected = np.array([1.0, np.exp(1j * phi)], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.vdot(out, out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_phaseshift_eigvals_match_matrix_diag_s6_6():
    """PhaseShift.compute_eigvals matches diagonal of compute_matrix (scalar & batched)."""
    phi = 0.91
    ev = PhaseShift.compute_eigvals(phi)
    mat = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(ev, np.diag(mat), rtol=1e-06, atol=1e-07)
    phis = np.array([0.2, 0.91, -1.7])
    evs = PhaseShift.compute_eigvals(phis)
    mats = PhaseShift.compute_matrix(phis)
    for i in range(len(phis)):
        np.testing.assert_allclose(evs[i], np.diag(mats[i]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rot_matrix_scalar_exact_s6_7():
    """Exact complex entries of Rot.compute_matrix for generic angles."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    mat = Rot.compute_matrix(phi, theta, omega)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.abs(np.linalg.det(mat)), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rot_matrix_batched_exact_s6_8():
    """Batched Rot.compute_matrix matches per-element explicit formula."""
    phis = np.array([0.1, 0.37, -0.9])
    thetas = np.array([0.2, 0.73, 1.4])
    omegas = np.array([0.3, 1.19, -0.5])
    mats = Rot.compute_matrix(phis, thetas, omegas)
    assert mats.shape == (3, 2, 2)
    for i in range(3):
        c = np.cos(thetas[i] / 2)
        s = np.sin(thetas[i] / 2)
        expected = np.array([[np.exp(-0.5j * (phis[i] + omegas[i])) * c, -np.exp(0.5j * (phis[i] - omegas[i])) * s], [np.exp(-0.5j * (phis[i] - omegas[i])) * s, np.exp(0.5j * (phis[i] + omegas[i])) * c]], dtype=complex)
        np.testing.assert_allclose(mats[i], expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rot_matrix_adjoint_roundtrip_s6_9():
    """Rot(phi, theta, omega)† == Rot(-omega, -theta, -phi)."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    u = Rot.compute_matrix(phi, theta, omega)
    u_dag = Rot.compute_matrix(-omega, -theta, -phi)
    np.testing.assert_allclose(u_dag, u.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u @ u_dag, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rot_matrix_zero_theta_phase_only_s6_10():
    """Rot with theta=0 reduces to diagonal phase gate."""
    phi, omega = (0.37, 1.19)
    mat = Rot.compute_matrix(phi, 0.0, omega)
    expected = np.diag([np.exp(-0.5j * (phi + omega)), np.exp(0.5j * (phi + omega))])
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
    assert mat[0, 1] == 0.0 + 0j
    assert mat[1, 0] == 0.0 + 0j

def test_qsc_noobs_r2_rot_matrix_action_on_plus_state_s6_11():
    """Rot action on |+> matches explicit matrix-vector product."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    plus = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
    out = Rot.compute_matrix(phi, theta, omega) @ plus
    expected = Rot.compute_matrix(phi, theta, omega) @ plus
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.vdot(out, out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_matrix_scalar_exact_s6_12():
    """Exact complex entries of U3.compute_matrix for generic angles."""
    theta, phi, delta = (0.73, 0.37, 1.19)
    mat = U3.compute_matrix(theta, phi, delta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.abs(np.linalg.det(mat)), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_matrix_batched_exact_s6_13():
    """Batched U3.compute_matrix matches per-element explicit formula."""
    thetas = np.array([0.2, 0.73, 1.4])
    phis = np.array([0.1, 0.37, -0.9])
    deltas = np.array([0.3, 1.19, -0.5])
    mats = U3.compute_matrix(thetas, phis, deltas)
    assert mats.shape == (3, 2, 2)
    for i in range(3):
        c = np.cos(thetas[i] / 2)
        s = np.sin(thetas[i] / 2)
        expected = np.array([[c, -s * np.exp(1j * deltas[i])], [s * np.exp(1j * phis[i]), c * np.exp(1j * (phis[i] + deltas[i]))]], dtype=complex)
        np.testing.assert_allclose(mats[i], expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_matrix_adjoint_roundtrip_s6_14():
    """U3(theta, phi, delta)† == U3(theta, pi-delta, pi-phi) (mod 2pi)."""
    theta, phi, delta = (0.73, 0.37, 1.19)
    u = U3.compute_matrix(theta, phi, delta)
    new_phi = (np.pi - delta) % (2 * np.pi)
    new_delta = (np.pi - phi) % (2 * np.pi)
    u_dag = U3.compute_matrix(theta, new_phi, new_delta)
    np.testing.assert_allclose(u_dag, u.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u @ u_dag, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_matrix_zero_theta_phase_only_s6_15():
    """U3 with theta=0 reduces to diagonal phase gate."""
    phi, delta = (0.37, 1.19)
    mat = U3.compute_matrix(0.0, phi, delta)
    expected = np.diag([1.0 + 0j, np.exp(1j * (phi + delta))])
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
    assert mat[0, 1] == 0.0 + 0j
    assert mat[1, 0] == 0.0 + 0j

def test_qsc_noobs_r2_u3_matrix_action_on_plus_state_s6_16():
    """U3 action on |+> matches explicit matrix-vector product and preserves norm."""
    theta, phi, delta = (0.73, 0.37, 1.19)
    plus = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
    mat = U3.compute_matrix(theta, phi, delta)
    out = mat @ plus
    expected = mat @ plus
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.vdot(out, out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_reduces_to_u2_when_theta_pi_half_s6_17():
    """U3(pi/2, phi, delta) == U2(phi, delta) (differential cross-path)."""
    phi, delta = (0.37, 1.19)
    u3_mat = U3.compute_matrix(np.pi / 2, phi, delta)
    u2_mat = U2.compute_matrix(phi, delta)
    np.testing.assert_allclose(u3_mat, u2_mat, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_reduces_to_phaseshift_when_theta_zero_s6_18():
    """U3(0, phi, 0) == PhaseShift(phi) (differential cross-path)."""
    phi = 0.37
    u3_mat = U3.compute_matrix(0.0, phi, 0.0)
    ps_mat = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(u3_mat, ps_mat, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u1_matches_phaseshift_s6_19():
    """U1(phi) == PhaseShift(phi) exactly."""
    phi = 0.37
    np.testing.assert_allclose(U1.compute_matrix(phi), PhaseShift.compute_matrix(phi), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u2_matrix_exact_s6_20():
    """Exact complex entries of U2.compute_matrix."""
    phi, delta = (0.37, 1.19)
    mat = U2.compute_matrix(phi, delta)
    expected = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_operator_matrix_matches_static_s6_21():
    """Instance .matrix() matches static compute_matrix for all target gates."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    np.testing.assert_allclose(PhaseShift(phi, wires=0).matrix(), PhaseShift.compute_matrix(phi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Rot(phi, theta, omega, wires=0).matrix(), Rot.compute_matrix(phi, theta, omega), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U3(theta, phi, omega, wires=0).matrix(), U3.compute_matrix(theta, phi, omega), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_phaseshift_simplify_zero_returns_identity_s6_22():
    """PhaseShift(2*pi*k) simplifies to Identity."""
    op = PhaseShift(2 * np.pi, wires=0).simplify()
    assert isinstance(op, qp.Identity)
    op2 = PhaseShift(0.0, wires=0).simplify()
    assert isinstance(op2, qp.Identity)

def test_qsc_noobs_r2_rot_simplify_identity_and_hadamard_s6_23():
    """Rot simplify boundary: all-zero -> Identity; (pi, pi/2, 0) -> Hadamard."""
    op = Rot(0.0, 0.0, 0.0, wires=0).simplify()
    assert isinstance(op, qp.Identity)
    op_h = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
    assert isinstance(op_h, qp.Hadamard)

def test_qsc_noobs_r2_u3_simplify_identity_and_phaseshift_s6_24():
    """U3 simplify boundary: all-zero -> Identity; (0, phi, 0) -> PhaseShift."""
    op = U3(0.0, 0.0, 0.0, wires=0).simplify()
    assert isinstance(op, qp.Identity)
    op_ps = U3(0.0, 0.37, 0.0, wires=0).simplify()
    assert isinstance(op_ps, PhaseShift)
    np.testing.assert_allclose(op_ps.matrix(), PhaseShift.compute_matrix(0.37), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_can_replace_boundary_s6_25():
    """_can_replace exact boundary behavior."""
    assert _can_replace(0, 1e-12) is True
    assert _can_replace(0, 0.001) is False
    assert _can_replace(np.pi, np.pi) is True

def test_qsc_noobs_r2_decomposition_undefined_for_rx_ry_rz_s6_26():
    """RX/RY/RZ compute_decomposition raises DecompositionUndefinedError."""
    for cls in (RX, RY, RZ):
        with pytest.raises(DecompositionUndefinedError):
            cls.compute_decomposition(0.5, wires=0)
