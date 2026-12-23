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

def _complex_rho(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def test_qsc_noobs_r1_can_replace_exact_and_nonzero_s4_1():
    assert _can_replace(0.0, 1e-12) is True
    assert _can_replace(1e-13, 0.0) is True
    assert _can_replace(0.5, 0.0) is False
    assert _can_replace(np.pi, np.pi) is True
    assert _can_replace(0.37, 0.73) is False

def test_qsc_noobs_r1_rx_matrix_complex_phase_s4_2():
    theta = 0.73
    mat = RX.compute_matrix(theta)
    np.testing.assert_allclose(mat, _rx_ref(theta), rtol=1e-07, atol=1e-08)
    assert abs(mat[0, 1].imag) > 0.001
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_rx_sparse_matches_dense_s4_3():
    theta = 0.37
    dense = RX.compute_matrix(theta)
    sparse = RX.compute_sparse_matrix(theta, format='csr').toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_rx_generator_and_adjoint_pow_s4_4():
    theta = 0.73
    op = RX(theta, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), -0.5 * np.array([[0, 1], [1, 0]], dtype=complex), rtol=1e-07, atol=1e-08)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), _rx_ref(-theta), rtol=1e-07, atol=1e-08)
    assert not np.allclose(qp.matrix(adj), qp.matrix(op))
    pw = op.pow(3)
    assert len(pw) == 1
    np.testing.assert_allclose(qp.matrix(pw[0]), _rx_ref(3 * theta), rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_rx_controlled_and_simplify_s4_5():
    theta = 0.73
    op = RX(theta, wires=1)
    ctrl = op._controlled(0)
    assert ctrl.wires.tolist() == [0, 1]
    expected = np.block([[np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), _rx_ref(theta)]])
    np.testing.assert_allclose(qp.matrix(ctrl), expected, rtol=1e-07, atol=1e-08)
    simp0 = RX(0.0, wires=0).simplify()
    assert isinstance(simp0, qp.Identity)
    simp4 = RX(4 * np.pi, wires=0).simplify()
    assert isinstance(simp4, qp.Identity)
    simp = RX(0.73 + 4 * np.pi, wires=0).simplify()
    assert isinstance(simp, RX)
    np.testing.assert_allclose(simp.data[0], 0.73, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_rx_rot_angles_and_decomp_undefined_s4_6():
    theta = 0.73
    op = RX(theta, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[0], np.pi / 2, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(angles[2], -np.pi / 2, rtol=1e-07, atol=1e-08)
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(theta, wires=0)

def test_qsc_noobs_r1_ry_matrix_and_sparse_s4_7():
    theta = 0.73
    mat = RY.compute_matrix(theta)
    np.testing.assert_allclose(mat, _ry_ref(theta), rtol=1e-07, atol=1e-08)
    assert abs(mat[0, 1]) > 0.001
    sparse = RY.compute_sparse_matrix(theta, format='csr').toarray()
    np.testing.assert_allclose(sparse, mat, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_ry_generator_adjoint_pow_controlled_s4_8():
    theta = 0.73
    op = RY(theta, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), -0.5 * np.array([[0, -1j], [1j, 0]], dtype=complex), rtol=1e-07, atol=1e-08)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), _ry_ref(-theta), rtol=1e-07, atol=1e-08)
    assert not np.allclose(qp.matrix(adj), qp.matrix(op))
    pw = op.pow(2)
    np.testing.assert_allclose(qp.matrix(pw[0]), _ry_ref(2 * theta), rtol=1e-07, atol=1e-08)
    ctrl = RY(theta, wires=1)._controlled(0)
    expected = np.block([[np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), _ry_ref(theta)]])
    np.testing.assert_allclose(qp.matrix(ctrl), expected, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_ry_simplify_and_rot_angles_s4_9():
    assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RY(4 * np.pi, wires=0).simplify(), qp.Identity)
    simp = RY(0.73 + 4 * np.pi, wires=0).simplify()
    assert isinstance(simp, RY)
    np.testing.assert_allclose(simp.data[0], 0.73, rtol=1e-07, atol=1e-08)
    angles = RY(0.73, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.0, 0.73, 0.0], rtol=1e-07, atol=1e-08)
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.73, wires=0)

def test_qsc_noobs_r1_rz_matrix_eigvals_sparse_s4_10():
    theta = 0.73
    mat = RZ.compute_matrix(theta)
    np.testing.assert_allclose(mat, _rz_ref(theta), rtol=1e-07, atol=1e-08)
    assert abs(mat[0, 0].imag) > 0.001
    assert abs(mat[1, 1].imag) > 0.001
    eig = RZ.compute_eigvals(theta)
    np.testing.assert_allclose(eig, [np.exp(-0.5j * theta), np.exp(0.5j * theta)], rtol=1e-07, atol=1e-08)
    sparse = RZ.compute_sparse_matrix(theta, format='csr').toarray()
    np.testing.assert_allclose(sparse, mat, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_rz_batched_matrix_and_eigvals_s4_11():
    thetas = np.array([0.37, 0.73, 1.11])
    mats = RZ.compute_matrix(thetas)
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mats[i], _rz_ref(t), rtol=1e-07, atol=1e-08)
    eigs = RZ.compute_eigvals(thetas)
    assert eigs.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(eigs[i], [np.exp(-0.5j * t), np.exp(0.5j * t)], rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_rz_generator_adjoint_pow_controlled_simplify_s4_12():
    theta = 0.73
    op = RZ(theta, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), -0.5 * np.array([[1, 0], [0, -1]], dtype=complex), rtol=1e-07, atol=1e-08)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), _rz_ref(-theta), rtol=1e-07, atol=1e-08)
    assert not np.allclose(qp.matrix(adj), qp.matrix(op))
    pw = op.pow(2)
    np.testing.assert_allclose(qp.matrix(pw[0]), _rz_ref(2 * theta), rtol=1e-07, atol=1e-08)
    ctrl = RZ(theta, wires=1)._controlled(0)
    expected = np.block([[np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), _rz_ref(theta)]])
    np.testing.assert_allclose(qp.matrix(ctrl), expected, rtol=1e-07, atol=1e-08)
    assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RZ(4 * np.pi, wires=0).simplify(), qp.Identity)
    simp = RZ(0.73 + 4 * np.pi, wires=0).simplify()
    assert isinstance(simp, RZ)
    np.testing.assert_allclose(simp.data[0], 0.73, rtol=1e-07, atol=1e-08)
    angles = RZ(0.73, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.73, 0.0, 0.0], rtol=1e-07, atol=1e-08)
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.73, wires=0)

def test_qsc_noobs_r1_phaseshift_batched_s4_13():
    phis = np.array([0.37, 0.73, 1.11])
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mats[i], _ps_ref(p), rtol=1e-07, atol=1e-08)
    eigs = PhaseShift.compute_eigvals(phis)
    assert eigs.shape == (3, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(eigs[i], [1.0, np.exp(1j * p)], rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_phaseshift_generator_adjoint_pow_controlled_simplify_s4_14():
    phi = 0.73
    op = PhaseShift(phi, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-07, atol=1e-08)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), _ps_ref(-phi), rtol=1e-07, atol=1e-08)
    assert not np.allclose(qp.matrix(adj), qp.matrix(op))
    pw = op.pow(2)
    np.testing.assert_allclose(qp.matrix(pw[0]), _ps_ref(2 * phi), rtol=1e-07, atol=1e-08)
    ctrl = PhaseShift(phi, wires=1)._controlled(0)
    expected = np.diag([1, 1, 1, np.exp(1j * phi)]).astype(complex)
    np.testing.assert_allclose(qp.matrix(ctrl), expected, rtol=1e-07, atol=1e-08)
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(PhaseShift(2 * np.pi, wires=0).simplify(), qp.Identity)
    simp = PhaseShift(0.73 + 2 * np.pi, wires=0).simplify()
    assert isinstance(simp, PhaseShift)
    np.testing.assert_allclose(simp.data[0], 0.73, rtol=1e-07, atol=1e-08)
    angles = PhaseShift(0.73, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.73, 0.0, 0.0], rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_rot_matrix_and_decomposition_s4_15():
    phi, theta, omega = (0.37, 0.73, 1.11)
    mat = Rot.compute_matrix(phi, theta, omega)
    np.testing.assert_allclose(mat, _rot_ref(phi, theta, omega), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)
    decomp = Rot.compute_decomposition(phi, theta, omega, wires=0)
    assert len(decomp) == 3
    U = np.eye(2, dtype=complex)
    for op in decomp:
        U = qp.matrix(op) @ U
    np.testing.assert_allclose(U, mat, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_rot_adjoint_controlled_angles_s4_16():
    phi, theta, omega = (0.37, 0.73, 1.11)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), _rot_ref(-omega, -theta, -phi), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-07, atol=1e-08)
    assert not np.allclose(qp.matrix(adj), qp.matrix(op))
    ctrl = Rot(phi, theta, omega, wires=1)._controlled(0)
    expected = np.block([[np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), _rot_ref(phi, theta, omega)]])
    np.testing.assert_allclose(qp.matrix(ctrl), expected, rtol=1e-07, atol=1e-08)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [phi, theta, omega], rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_rot_simplify_branches_s4_17():
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    rx_simp = Rot(np.pi / 2, 0.73, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(rx_simp, RX)
    np.testing.assert_allclose(rx_simp.data[0], 0.73, rtol=1e-07, atol=1e-08)
    ry_simp = Rot(0.0, 0.73, 0.0, wires=0).simplify()
    assert isinstance(ry_simp, RY)
    np.testing.assert_allclose(ry_simp.data[0], 0.73, rtol=1e-07, atol=1e-08)
    rz_simp = Rot(0.37, 0.0, 0.73, wires=0).simplify()
    assert isinstance(rz_simp, RZ)
    np.testing.assert_allclose(rz_simp.data[0], 1.1, rtol=1e-07, atol=1e-08)
    h_simp = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
    assert isinstance(h_simp, qp.Hadamard)
    gen_simp = Rot(0.37, 0.73, 1.11, wires=0).simplify()
    assert isinstance(gen_simp, Rot)
    np.testing.assert_allclose(gen_simp.data, [0.37, 0.73, 1.11], rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_u1_matrix_batched_and_decomp_s4_18():
    phi = 0.73
    mat = U1.compute_matrix(phi)
    np.testing.assert_allclose(mat, _u1_ref(phi), rtol=1e-07, atol=1e-08)
    assert abs(mat[1, 1].imag) > 0.001
    phis = np.array([0.37, 0.73, 1.11])
    mats = U1.compute_matrix(phis)
    assert mats.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mats[i], _u1_ref(p), rtol=1e-07, atol=1e-08)
    decomp = U1.compute_decomposition(phi, wires=0)
    assert len(decomp) == 1
    np.testing.assert_allclose(qp.matrix(decomp[0]), _u1_ref(phi), rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_u1_generator_adjoint_pow_simplify_s4_19():
    phi = 0.73
    op = U1(phi, wires=0)
    gen = op.generator()
    np.testing.assert_allclose(qp.matrix(gen), np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-07, atol=1e-08)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), _u1_ref(-phi), rtol=1e-07, atol=1e-08)
    assert not np.allclose(qp.matrix(adj), qp.matrix(op))
    pw = op.pow(2)
    np.testing.assert_allclose(qp.matrix(pw[0]), _u1_ref(2 * phi), rtol=1e-07, atol=1e-08)
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U1(2 * np.pi, wires=0).simplify(), qp.Identity)
    simp = U1(0.73 + 2 * np.pi, wires=0).simplify()
    assert isinstance(simp, U1)
    np.testing.assert_allclose(simp.data[0], 0.73, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_u2_matrix_and_decomp_s4_20():
    phi, delta = (0.37, 0.73)
    mat = U2.compute_matrix(phi, delta)
    np.testing.assert_allclose(mat, _u2_ref(phi, delta), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)
    decomp = U2.compute_decomposition(phi, delta, wires=0)
    assert len(decomp) == 3
    U = np.eye(2, dtype=complex)
    for op in decomp:
        U = qp.matrix(op) @ U
    np.testing.assert_allclose(U, mat, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_u2_adjoint_and_simplify_s4_21():
    phi, delta = (0.37, 0.73)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-07, atol=1e-08)
    assert not np.allclose(qp.matrix(adj), qp.matrix(op))
    ry_simp = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(ry_simp, RY)
    np.testing.assert_allclose(ry_simp.data[0], np.pi / 2, rtol=1e-07, atol=1e-08)
    rx_simp = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(rx_simp, RX)
    np.testing.assert_allclose(rx_simp.data[0], np.pi / 2, rtol=1e-07, atol=1e-08)
    rx2_simp = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(rx2_simp, RX)
    np.testing.assert_allclose(rx2_simp.data[0], 3 * np.pi / 2, rtol=1e-07, atol=1e-08)
    gen_simp = U2(0.37, 0.73, wires=0).simplify()
    assert isinstance(gen_simp, U2)
    np.testing.assert_allclose(gen_simp.data, [0.37, 0.73], rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_u3_matrix_and_decomp_s4_22():
    theta, phi, delta = (0.37, 0.73, 1.11)
    mat = U3.compute_matrix(theta, phi, delta)
    np.testing.assert_allclose(mat, _u3_ref(theta, phi, delta), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-07, atol=1e-08)
    decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
    assert len(decomp) == 3
    U = np.eye(2, dtype=complex)
    for op in decomp:
        U = qp.matrix(op) @ U
    np.testing.assert_allclose(U, mat, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_u3_adjoint_and_simplify_s4_23():
    theta, phi, delta = (0.37, 0.73, 1.11)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-07, atol=1e-08)
    assert not np.allclose(qp.matrix(adj), qp.matrix(op))
    assert isinstance(U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    ps_simp = U3(0.0, 0.73, 0.0, wires=0).simplify()
    assert isinstance(ps_simp, PhaseShift)
    np.testing.assert_allclose(ps_simp.data[0], 0.73, rtol=1e-07, atol=1e-08)
    rx_simp = U3(0.37, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(rx_simp, RX)
    np.testing.assert_allclose(rx_simp.data[0], 0.37, rtol=1e-07, atol=1e-08)
    ry_simp = U3(0.37, 0.0, 0.0, wires=0).simplify()
    assert isinstance(ry_simp, RY)
    np.testing.assert_allclose(ry_simp.data[0], 0.37, rtol=1e-07, atol=1e-08)
    gen_simp = U3(0.37, 0.73, 1.11, wires=0).simplify()
    assert isinstance(gen_simp, U3)
    np.testing.assert_allclose(gen_simp.data, [0.37, 0.73, 1.11], rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_rot_equals_rz_ry_rz_product_s4_24():
    phi, theta, omega = (0.37, 0.73, 1.11)
    U_rot = Rot.compute_matrix(phi, theta, omega)
    U_prod = _rz_ref(omega) @ _ry_ref(theta) @ _rz_ref(phi)
    np.testing.assert_allclose(U_rot, U_prod, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_u3_equals_rot_phaseshift_product_s4_25():
    theta, phi, delta = (0.37, 0.73, 1.11)
    U_u3 = U3.compute_matrix(theta, phi, delta)
    U_prod = _ps_ref(phi) @ _ps_ref(delta) @ _rot_ref(delta, theta, -delta)
    np.testing.assert_allclose(U_u3, U_prod, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_state_evolution_roundtrip_s4_26():
    psi = _complex_state()
    theta = 0.73
    U = RX.compute_matrix(theta)
    U_adj = RX.compute_matrix(-theta)
    psi_out = U_adj @ (U @ psi)
    np.testing.assert_allclose(psi_out, psi, rtol=1e-07, atol=1e-08)
    phi, th, om = (0.37, 0.73, 1.11)
    U_rot = Rot.compute_matrix(phi, th, om)
    U_rot_adj = Rot.compute_matrix(-om, -th, -phi)
    np.testing.assert_allclose(U_rot_adj @ U_rot, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_density_matrix_covariance_s4_27():
    rho = _complex_rho(d=2, seed=42)
    theta = 0.73
    U = RX.compute_matrix(theta)
    rho_out = U @ rho @ U.conj().T
    np.testing.assert_allclose(np.trace(rho_out), 1.0, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(rho_out)), np.sort(np.linalg.eigvalsh(rho)), rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_u2_u3_adjoint_roundtrip_s4_28():
    phi, delta = (0.37, 0.73)
    U = U2.compute_matrix(phi, delta)
    U_adj = qp.matrix(U2(phi, delta, wires=0).adjoint())
    np.testing.assert_allclose(U_adj @ U, np.eye(2), rtol=1e-07, atol=1e-08)
    theta, phi3, delta3 = (0.37, 0.73, 1.11)
    U3m = U3.compute_matrix(theta, phi3, delta3)
    U3_adj = qp.matrix(U3(theta, phi3, delta3, wires=0).adjoint())
    np.testing.assert_allclose(U3_adj @ U3m, np.eye(2), rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_phaseshift_u1_equivalence_s4_29():
    phi = 0.73
    np.testing.assert_allclose(PhaseShift.compute_matrix(phi), U1.compute_matrix(phi), rtol=1e-07, atol=1e-08)

# === Segment 5 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def _ps_ref_s5(phi):
    return np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)

def test_qsc_noobs_r1_phaseshift_decomposition_matches_matrix_s5_1():
    phi = 0.73
    decomp = PhaseShift.compute_decomposition(phi, wires=0)
    assert len(decomp) == 2
    U = np.eye(2, dtype=complex)
    for op in decomp:
        m = qp.matrix(op)
        if m.shape == (1, 1):
            m = m[0, 0] * np.eye(2, dtype=complex)
        U = m @ U
    np.testing.assert_allclose(U, _ps_ref_s5(phi), rtol=1e-07, atol=1e-08)

# === Segment 6 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def test_qsc_noobs_r2_phaseshift_matrix_scalar_exact_s6_1():
    """Exact complex entries of PhaseShift.compute_matrix for scalar phi."""
    for phi in (0.0, 0.37, 1.23, np.pi / 3, -0.73, 2 * np.pi, 5.1):
        mat = PhaseShift.compute_matrix(phi)
        expected = np.array([[1.0, 0.0], [0.0, np.exp(1j * phi)]], dtype=complex)
        np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
        assert mat[0, 1] == 0
        assert mat[1, 0] == 0
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_phaseshift_matrix_batched_exact_s6_2():
    """Batched (vector) phi path of PhaseShift.compute_matrix (lines 833-840)."""
    phis = np.array([0.0, 0.37, 1.23, np.pi / 3, -0.73], dtype=float)
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (len(phis), 2, 2)
    for i, phi in enumerate(phis):
        expected = np.array([[1.0, 0.0], [0.0, np.exp(1j * phi)]], dtype=complex)
        np.testing.assert_allclose(mats[i], expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(mats[i] @ mats[i].conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_phaseshift_eigvals_and_matrix_consistency_s6_3():
    """Eigenvalues of PhaseShift match diagonal of its matrix (scalar + batched)."""
    for phi in (0.37, 1.23, -0.73):
        eig = PhaseShift.compute_eigvals(phi)
        mat = PhaseShift.compute_matrix(phi)
        np.testing.assert_allclose(eig, np.diag(mat), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(eig, np.array([1.0, np.exp(1j * phi)]), rtol=1e-06, atol=1e-07)
    phis = np.array([0.37, 1.23, -0.73])
    eig_b = PhaseShift.compute_eigvals(phis)
    mat_b = PhaseShift.compute_matrix(phis)
    assert eig_b.shape == (3, 2)
    for i in range(3):
        np.testing.assert_allclose(eig_b[i], np.diag(mat_b[i]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_phaseshift_adjoint_pow_simplify_identities_s6_4():
    """Adjoint/pow/simplify algebraic identities for PhaseShift."""
    phi = 0.73
    op = PhaseShift(phi, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj) @ qp.matrix(op), np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
    for z in (2, 3, 0.5, -1.5):
        powed = op.pow(z)[0]
        np.testing.assert_allclose(qp.matrix(powed), qp.matrix(PhaseShift(phi * z, wires=0)), rtol=1e-06, atol=1e-07)
    assert isinstance(PhaseShift(2 * np.pi, wires=0).simplify(), qp.Identity)
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    simp = PhaseShift(2 * np.pi + 0.5, wires=0).simplify()
    assert isinstance(simp, PhaseShift)
    np.testing.assert_allclose(qp.matrix(simp), qp.matrix(PhaseShift(0.5, wires=0)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rot_matrix_scalar_exact_s6_5():
    """Exact complex entries of Rot.compute_matrix for scalar angles."""
    cases = [(0.37, 0.73, 1.11), (np.pi / 2, np.pi / 3, -np.pi / 4), (0.0, 0.0, 0.0), (1.23, -0.45, 2.34)]
    for phi, theta, omega in cases:
        mat = Rot.compute_matrix(phi, theta, omega)
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)
        np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rot_matrix_batched_exact_s6_6():
    """Batched (vector) angles path of Rot.compute_matrix."""
    phis = np.array([0.37, 1.11, -0.45])
    thetas = np.array([0.73, np.pi / 3, 1.23])
    omegas = np.array([1.11, -np.pi / 4, 2.34])
    mats = Rot.compute_matrix(phis, thetas, omegas)
    assert mats.shape == (3, 2, 2)
    for i in range(3):
        c = np.cos(thetas[i] / 2)
        s = np.sin(thetas[i] / 2)
        expected = np.array([[np.exp(-0.5j * (phis[i] + omegas[i])) * c, -np.exp(0.5j * (phis[i] - omegas[i])) * s], [np.exp(-0.5j * (phis[i] - omegas[i])) * s, np.exp(0.5j * (phis[i] + omegas[i])) * c]], dtype=complex)
        np.testing.assert_allclose(mats[i], expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(mats[i] @ mats[i].conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rot_decomposition_and_adjoint_identities_s6_7():
    """Rot decomposition RZ-RY-RZ matches matrix; adjoint reverses angles."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    decomp = Rot.compute_decomposition(phi, theta, omega, wires=0)
    prod = np.eye(2, dtype=complex)
    for op in decomp:
        prod = qp.matrix(op) @ prod
    np.testing.assert_allclose(prod, Rot.compute_matrix(phi, theta, omega), rtol=1e-06, atol=1e-07)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(adj) @ qp.matrix(op), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_matrix_scalar_exact_s6_8():
    """Exact complex entries of U3.compute_matrix for scalar angles."""
    cases = [(0.37, 0.73, 1.11), (np.pi / 2, np.pi / 3, -np.pi / 4), (0.0, 0.0, 0.0), (1.23, -0.45, 2.34)]
    for theta, phi, delta in cases:
        mat = U3.compute_matrix(theta, phi, delta)
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)
        np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_matrix_batched_exact_s6_9():
    """Batched (vector) angles path of U3.compute_matrix."""
    thetas = np.array([0.37, np.pi / 3, 1.23])
    phis = np.array([0.73, -np.pi / 4, -0.45])
    deltas = np.array([1.11, 2.34, 0.55])
    mats = U3.compute_matrix(thetas, phis, deltas)
    assert mats.shape == (3, 2, 2)
    for i in range(3):
        c = np.cos(thetas[i] / 2)
        s = np.sin(thetas[i] / 2)
        expected = np.array([[c, -s * np.exp(1j * deltas[i])], [s * np.exp(1j * phis[i]), c * np.exp(1j * (phis[i] + deltas[i]))]], dtype=complex)
        np.testing.assert_allclose(mats[i], expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(mats[i] @ mats[i].conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_decomposition_and_adjoint_identities_s6_10():
    """U3 decomposition Rot+PhaseShift+PhaseShift matches matrix; adjoint is inverse."""
    theta, phi, delta = (0.37, 0.73, 1.11)
    decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
    prod = np.eye(2, dtype=complex)
    for op in decomp:
        prod = qp.matrix(op) @ prod
    np.testing.assert_allclose(prod, U3.compute_matrix(theta, phi, delta), rtol=1e-06, atol=1e-07)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(adj) @ qp.matrix(op), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_simplify_branches_s6_11():
    """U3.simplify covers Identity, PhaseShift, RX, RY, and generic U3."""
    assert isinstance(U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    ps = U3(0.0, 0.73, 0.0, wires=0).simplify()
    assert isinstance(ps, PhaseShift)
    np.testing.assert_allclose(qp.matrix(ps), U3.compute_matrix(0.0, 0.73, 0.0), rtol=1e-06, atol=1e-07)
    rx = U3(0.73, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(rx, RX)
    np.testing.assert_allclose(qp.matrix(rx), U3.compute_matrix(0.73, 3 * np.pi / 2, np.pi / 2), rtol=1e-06, atol=1e-07)
    ry = U3(0.73, 0.0, 0.0, wires=0).simplify()
    assert isinstance(ry, RY)
    np.testing.assert_allclose(qp.matrix(ry), U3.compute_matrix(0.73, 0.0, 0.0), rtol=1e-06, atol=1e-07)
    gen = U3(0.37, 0.73, 1.11, wires=0).simplify()
    assert isinstance(gen, U3)
    np.testing.assert_allclose(qp.matrix(gen), U3.compute_matrix(0.37, 0.73, 1.11), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_equals_rot_phaseshift_product_s6_12():
    """U3(theta, phi, delta) == PhaseShift(phi) @ PhaseShift(delta) @ Rot(delta, theta, -delta)."""
    theta, phi, delta = (0.37, 0.73, 1.11)
    u3_mat = U3.compute_matrix(theta, phi, delta)
    rot_mat = Rot.compute_matrix(delta, theta, -delta)
    ps_delta = PhaseShift.compute_matrix(delta)
    ps_phi = PhaseShift.compute_matrix(phi)
    prod = ps_phi @ ps_delta @ rot_mat
    np.testing.assert_allclose(u3_mat, prod, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u2_equals_u3_with_theta_pi_half_s6_13():
    """U2(phi, delta) == U3(pi/2, phi, delta)."""
    phi, delta = (0.73, 1.11)
    u2_mat = U2.compute_matrix(phi, delta)
    u3_mat = U3.compute_matrix(np.pi / 2, phi, delta)
    np.testing.assert_allclose(u2_mat, u3_mat, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u1_equals_phaseshift_s6_14():
    """U1(phi) == PhaseShift(phi) exactly."""
    for phi in (0.37, 1.23, -0.73, np.pi / 3):
        np.testing.assert_allclose(U1.compute_matrix(phi), PhaseShift.compute_matrix(phi), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_action_on_superposition_states_s6_15():
    """Apply PhaseShift/Rot/U3 to |+> and |+i> and verify exact statevector."""
    plus = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
    plus_i = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    phi = 0.73
    ps = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(ps @ plus, np.array([1.0, np.exp(1j * phi)], dtype=complex) / np.sqrt(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ps @ plus_i, np.array([1.0, 1j * np.exp(1j * phi)], dtype=complex) / np.sqrt(2), rtol=1e-06, atol=1e-07)
    theta, phi_r, omega = (0.37, 0.73, 1.11)
    rot = Rot.compute_matrix(phi_r, theta, omega)
    out = rot @ plus
    np.testing.assert_allclose(np.vdot(out, out), 1.0, rtol=1e-06, atol=1e-07)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([np.exp(-0.5j * (phi_r + omega)) * c - np.exp(0.5j * (phi_r - omega)) * s, np.exp(-0.5j * (phi_r - omega)) * s + np.exp(0.5j * (phi_r + omega)) * c], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    u3 = U3.compute_matrix(theta, phi_r, omega)
    out3 = u3 @ plus_i
    np.testing.assert_allclose(np.vdot(out3, out3), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rot_adjoint_roundtrip_state_s6_16():
    """Rot followed by its adjoint returns the original complex state."""
    rng = np.random.default_rng(42)
    psi = rng.normal(size=2) + 1j * rng.normal(size=2)
    psi = psi / np.linalg.norm(psi)
    op = Rot(0.37, 0.73, 1.11, wires=0)
    u = qp.matrix(op)
    u_adj = qp.matrix(op.adjoint())
    np.testing.assert_allclose(u_adj @ (u @ psi), psi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u3_adjoint_roundtrip_state_s6_17():
    """U3 followed by its adjoint returns the original complex state."""
    rng = np.random.default_rng(42)
    psi = rng.normal(size=2) + 1j * rng.normal(size=2)
    psi = psi / np.linalg.norm(psi)
    op = U3(0.37, 0.73, 1.11, wires=0)
    u = qp.matrix(op)
    u_adj = qp.matrix(op.adjoint())
    np.testing.assert_allclose(u_adj @ (u @ psi), psi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_phaseshift_adjoint_roundtrip_state_s6_18():
    """PhaseShift followed by its adjoint returns the original complex state."""
    rng = np.random.default_rng(42)
    psi = rng.normal(size=2) + 1j * rng.normal(size=2)
    psi = psi / np.linalg.norm(psi)
    op = PhaseShift(0.73, wires=0)
    u = qp.matrix(op)
    u_adj = qp.matrix(op.adjoint())
    np.testing.assert_allclose(u_adj @ (u @ psi), psi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_can_replace_boundaries_s6_19():
    """_can_replace returns True for close values, False for distant ones."""
    assert _can_replace(0, 1e-12) is True
    assert _can_replace(0.0, 0.0) is True
    assert _can_replace(0.0, 1.0) is False
    assert _can_replace(np.pi, np.pi + 1e-13) is True
    assert _can_replace(np.pi, 0.0) is False

def test_qsc_noobs_r2_rx_ry_rz_decomposition_undefined_s6_20():
    """RX/RY/RZ raise DecompositionUndefinedError from compute_decomposition."""
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_qsc_noobs_r2_u2_adjoint_identity_s6_21():
    """U2 adjoint matrix equals conjugate transpose of U2 matrix."""
    phi, delta = (0.73, 1.11)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(adj) @ qp.matrix(op), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u1_simplify_and_pow_s6_22():
    """U1 simplify/pow identities."""
    assert isinstance(U1(2 * np.pi, wires=0).simplify(), qp.Identity)
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    simp = U1(2 * np.pi + 0.5, wires=0).simplify()
    assert isinstance(simp, U1)
    np.testing.assert_allclose(qp.matrix(simp), U1.compute_matrix(0.5), rtol=1e-06, atol=1e-07)
    op = U1(0.73, wires=0)
    for z in (2, 3, 0.5):
        np.testing.assert_allclose(qp.matrix(op.pow(z)[0]), U1.compute_matrix(0.73 * z), rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def test_qsc_noobs_r2_phaseshift_decomposition_matches_matrix_s7_1():
    """PhaseShift decomposition RZ + GlobalPhase reproduces the matrix."""
    phi = 0.73
    decomp = PhaseShift.compute_decomposition(phi, wires=0)
    prod = np.eye(2, dtype=complex)
    for op in decomp:
        mat = qp.matrix(op)
        if mat.shape == (1, 1):
            mat = mat[0, 0] * np.eye(2, dtype=complex)
        prod = mat @ prod
    np.testing.assert_allclose(prod, PhaseShift.compute_matrix(phi), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_rot_simplify_branches_s7_2():
    """Rot.simplify covers Identity, RX, RY, RZ, Hadamard, and generic Rot."""
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    rx = Rot(np.pi / 2, 0.73, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(rx, RX)
    np.testing.assert_allclose(qp.matrix(rx), Rot.compute_matrix(np.pi / 2, 0.73, 7 * np.pi / 2), rtol=1e-06, atol=1e-07)
    ry = Rot(0.0, 0.73, 0.0, wires=0).simplify()
    assert isinstance(ry, RY)
    np.testing.assert_allclose(qp.matrix(ry), Rot.compute_matrix(0.0, 0.73, 0.0), rtol=1e-06, atol=1e-07)
    rz = Rot(0.37, 0.0, 1.11, wires=0).simplify()
    assert isinstance(rz, RZ)
    np.testing.assert_allclose(qp.matrix(rz), Rot.compute_matrix(0.37, 0.0, 1.11), rtol=1e-06, atol=1e-07)
    h = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
    assert isinstance(h, qp.Hadamard)
    u_h = qp.matrix(h)
    u_ref = Rot.compute_matrix(np.pi, np.pi / 2, 0.0)
    overlap = abs(np.trace(u_ref.conj().T @ u_h)) / u_h.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    gen = Rot(0.37, 0.73, 1.11, wires=0).simplify()
    assert isinstance(gen, Rot)
    np.testing.assert_allclose(qp.matrix(gen), Rot.compute_matrix(0.37, 0.73, 1.11), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_u2_simplify_branches_s7_3():
    """U2.simplify covers RY, RX (two branches), and generic U2."""
    ry = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(ry, RY)
    np.testing.assert_allclose(qp.matrix(ry), U2.compute_matrix(0.0, 0.0), rtol=1e-06, atol=1e-07)
    rx1 = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(rx1, RX)
    u_rx1 = qp.matrix(rx1)
    u_ref1 = U2.compute_matrix(3 * np.pi / 2, np.pi / 2)
    overlap1 = abs(np.trace(u_ref1.conj().T @ u_rx1)) / u_rx1.shape[0]
    np.testing.assert_allclose(overlap1, 1.0, rtol=1e-06, atol=1e-07)
    rx2 = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(rx2, RX)
    u_rx2 = qp.matrix(rx2)
    u_ref2 = U2.compute_matrix(np.pi / 2, 3 * np.pi / 2)
    overlap2 = abs(np.trace(u_ref2.conj().T @ u_rx2)) / u_rx2.shape[0]
    np.testing.assert_allclose(overlap2, 1.0, rtol=1e-06, atol=1e-07)
    gen = U2(0.37, 0.73, wires=0).simplify()
    assert isinstance(gen, U2)
    np.testing.assert_allclose(qp.matrix(gen), U2.compute_matrix(0.37, 0.73), rtol=1e-06, atol=1e-07)
