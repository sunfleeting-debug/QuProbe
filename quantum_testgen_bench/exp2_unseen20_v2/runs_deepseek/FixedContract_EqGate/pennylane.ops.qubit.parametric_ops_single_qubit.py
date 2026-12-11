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

def _rng(seed=42):
    return np.random.default_rng(seed)

def _complex_unitary(d, seed=42):
    rng = _rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_rho(d, seed=42):
    rng = _rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def test_fceg_r1_rx_ry_rz_matrix_first_principles_s4_1():
    theta = 0.37
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    RX_ref = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    RY_ref = np.array([[c, -s], [s, c]], dtype=complex)
    RZ_ref = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(qp.matrix(RX(theta, wires=0)), RX_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(RY(theta, wires=0)), RY_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(RZ(theta, wires=0)), RZ_ref, rtol=1e-06, atol=1e-07)

def test_fceg_r1_phaseshift_u1_u2_u3_matrices_s4_2():
    phi, delta, theta = (0.73, 0.41, 0.29)
    PS_ref = np.diag([1.0, np.exp(1j * phi)])
    U1_ref = np.diag([1.0, np.exp(1j * phi)])
    U2_ref = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    U3_ref = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    np.testing.assert_allclose(qp.matrix(PhaseShift(phi, wires=0)), PS_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(U1(phi, wires=0)), U1_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(U2(phi, delta, wires=0)), U2_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(U3(theta, phi, delta, wires=0)), U3_ref, rtol=1e-06, atol=1e-07)

def test_fceg_r1_adjoint_equivariance_s4_3():
    phi, theta, omega = (0.37, 0.73, 0.19)
    for op in [RX(phi, wires=0), RY(phi, wires=0), RZ(phi, wires=0), PhaseShift(phi, wires=0), Rot(phi, theta, omega, wires=0), U1(phi, wires=0), U2(phi, theta, wires=0), U3(theta, phi, omega, wires=0)]:
        U = qp.matrix(op)
        U_adj = qp.matrix(op.adjoint())
        np.testing.assert_allclose(U_adj, U.conj().T, rtol=1e-06, atol=1e-07)

def test_fceg_r1_pow_roundtrip_s4_4():
    phi = 0.37
    for op in [RX(phi, wires=0), RY(phi, wires=0), RZ(phi, wires=0), PhaseShift(phi, wires=0), U1(phi, wires=0)]:
        U = qp.matrix(op)
        z = 3
        powed = op.pow(z)[0]
        np.testing.assert_allclose(qp.matrix(powed), np.linalg.matrix_power(U, z), rtol=1e-06, atol=1e-07)
        back = powed.pow(1 / z)[0]
        np.testing.assert_allclose(qp.matrix(back), U, rtol=1e-06, atol=1e-07)

def test_fceg_r1_simplify_contracts_s4_5():
    assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    s = Rot(0.0, 0.73, 0.0, wires=0).simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], 0.73, rtol=1e-06, atol=1e-07)
    s = Rot(0.37, 0.0, 0.19, wires=0).simplify()
    assert isinstance(s, RZ)
    np.testing.assert_allclose(s.data[0], (0.37 + 0.19) % (4 * np.pi), rtol=1e-06, atol=1e-07)
    s = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
    assert isinstance(s, qp.Hadamard)
    s = U3(0.0, 0.73, 0.0, wires=0).simplify()
    assert isinstance(s, PhaseShift)
    np.testing.assert_allclose(s.data[0], 0.73, rtol=1e-06, atol=1e-07)
    s = U3(0.73, 0.0, 0.0, wires=0).simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], 0.73, rtol=1e-06, atol=1e-07)

def test_fceg_r1_generators_s4_6():
    for op, P in [(RX(0.37, wires=0), qp.PauliX(0)), (RY(0.37, wires=0), qp.PauliY(0)), (RZ(0.37, wires=0), qp.PauliZ(0))]:
        gen = op.generator()
        gen_mat = qp.matrix(gen)
        np.testing.assert_allclose(gen_mat, -0.5 * qp.matrix(P), rtol=1e-06, atol=1e-07)
    for op in [PhaseShift(0.37, wires=0), U1(0.37, wires=0)]:
        gen = op.generator()
        gen_mat = qp.matrix(gen)
        np.testing.assert_allclose(gen_mat, np.diag([0.0, 1.0]), rtol=1e-06, atol=1e-07)

def test_fceg_r1_can_replace_and_decomposition_undefined_s4_7():
    assert _can_replace(0, 1e-12) is True
    assert _can_replace(0.5, 0.0) is False
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.37, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.37, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.37, wires=0)

# === Segment 5 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def _rng_s5(seed=42):
    return np.random.default_rng(seed)

def _complex_unitary_s5(d, seed=42):
    rng = _rng_s5(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_rho_s5(d, seed=42):
    rng = _rng_s5(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _assert_unitary_up_to_global_phase(U, V, rtol=1e-06, atol=1e-07):
    """Assert U == e^{i alpha} V for some global phase alpha."""
    idx = np.unravel_index(np.argmax(np.abs(V)), V.shape)
    v = V[idx]
    u = U[idx]
    if abs(v) < 1e-12:
        overlap = np.trace(U.conj().T @ V) / U.shape[0]
        assert abs(abs(overlap) - 1.0) < 1e-06
        return
    phase = u / v
    np.testing.assert_allclose(U, phase * V, rtol=rtol, atol=atol)

def test_fceg_r1_single_qubit_rot_angles_reconstruction_s5_1():
    phi, theta, omega = (0.37, 0.73, 0.19)
    for op in [RX(phi, wires=0), RY(phi, wires=0), RZ(phi, wires=0), PhaseShift(phi, wires=0)]:
        a, b, c = op.single_qubit_rot_angles()
        U = qp.matrix(Rot(a, b, c, wires=0))
        _assert_unitary_up_to_global_phase(U, qp.matrix(op))
    rot = Rot(phi, theta, omega, wires=0)
    angles = rot.single_qubit_rot_angles()
    np.testing.assert_allclose(np.array(angles), np.array([phi, theta, omega]), rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def test_fceg_r2_can_replace_boundary_s6_1():
    assert _can_replace(0.0, 0.0) is True
    assert _can_replace(1.0, 1.0) is True
    assert _can_replace(0.0, 1e-12) is True
    assert _can_replace(1.0, 1.0 + 1e-12) is True
    assert _can_replace(0.0, 0.001) is False
    assert _can_replace(1.0, 1.1) is False
    assert _can_replace(-1e-12, 1e-12) is True
    assert _can_replace(-0.001, 0.001) is False

def test_fceg_r2_rx_matrix_vs_sparse_differential_s6_2():
    theta = 0.37
    dense = RX.compute_matrix(theta)
    sparse = RX.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(dense, sparse, rtol=1e-06, atol=1e-07)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(dense, ref, rtol=1e-06, atol=1e-07)

def test_fceg_r2_ry_matrix_vs_sparse_differential_s6_3():
    theta = 0.73
    dense = RY.compute_matrix(theta)
    sparse = RY.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(dense, sparse, rtol=1e-06, atol=1e-07)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([[c, -s], [s, c]], dtype=complex)
    np.testing.assert_allclose(dense, ref, rtol=1e-06, atol=1e-07)

def test_fceg_r2_rz_matrix_vs_sparse_and_eigvals_s6_4():
    theta = 0.37
    dense = RZ.compute_matrix(theta)
    sparse = RZ.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(dense, sparse, rtol=1e-06, atol=1e-07)
    ref = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(dense, ref, rtol=1e-06, atol=1e-07)
    eig = RZ.compute_eigvals(theta)
    np.testing.assert_allclose(np.diag(dense), eig, rtol=1e-06, atol=1e-07)

def test_fceg_r2_rot_matrix_vs_decomposition_s6_5():
    phi, theta, omega = (0.37, 0.73, 1.11)
    mat = Rot.compute_matrix(phi, theta, omega)
    decomp = Rot.compute_decomposition(phi, theta, omega, wires=[0])
    U = np.eye(2, dtype=complex)
    for op in decomp:
        U = op.matrix() @ U
    np.testing.assert_allclose(U, mat, rtol=1e-06, atol=1e-07)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_fceg_r2_u1_u2_u3_matrix_vs_decomposition_s6_6():
    phi = 0.37
    mat1 = U1.compute_matrix(phi)
    ref1 = np.diag([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(mat1, ref1, rtol=1e-06, atol=1e-07)
    decomp1 = U1.compute_decomposition(phi, wires=[0])
    U = np.eye(2, dtype=complex)
    for op in decomp1:
        U = op.matrix() @ U
    np.testing.assert_allclose(U, mat1, rtol=1e-06, atol=1e-07)
    phi2, delta2 = (0.37, 0.73)
    mat2 = U2.compute_matrix(phi2, delta2)
    decomp2 = U2.compute_decomposition(phi2, delta2, wires=[0])
    U = np.eye(2, dtype=complex)
    for op in decomp2:
        U = op.matrix() @ U
    np.testing.assert_allclose(U, mat2, rtol=1e-06, atol=1e-07)
    ref2 = np.array([[1.0, -np.exp(1j * delta2)], [np.exp(1j * phi2), np.exp(1j * (phi2 + delta2))]], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(mat2, ref2, rtol=1e-06, atol=1e-07)
    theta3, phi3, delta3 = (0.37, 0.73, 1.11)
    mat3 = U3.compute_matrix(theta3, phi3, delta3)
    decomp3 = U3.compute_decomposition(theta3, phi3, delta3, wires=[0])
    U = np.eye(2, dtype=complex)
    for op in decomp3:
        U = op.matrix() @ U
    np.testing.assert_allclose(U, mat3, rtol=1e-06, atol=1e-07)
    c = np.cos(theta3 / 2)
    s = np.sin(theta3 / 2)
    ref3 = np.array([[c, -s * np.exp(1j * delta3)], [s * np.exp(1j * phi3), c * np.exp(1j * (phi3 + delta3))]], dtype=complex)
    np.testing.assert_allclose(mat3, ref3, rtol=1e-06, atol=1e-07)

def test_fceg_r2_adjoint_roundtrip_and_pow_s6_7():
    phi = 0.37
    rx = RX(phi, wires=[0])
    rx_adj = rx.adjoint()
    np.testing.assert_allclose(rx_adj.matrix() @ rx.matrix(), np.eye(2), rtol=1e-06, atol=1e-07)
    ry = RY(phi, wires=[0])
    np.testing.assert_allclose(ry.adjoint().matrix() @ ry.matrix(), np.eye(2), rtol=1e-06, atol=1e-07)
    rz = RZ(phi, wires=[0])
    np.testing.assert_allclose(rz.adjoint().matrix() @ rz.matrix(), np.eye(2), rtol=1e-06, atol=1e-07)
    ps = PhaseShift(phi, wires=[0])
    np.testing.assert_allclose(ps.adjoint().matrix() @ ps.matrix(), np.eye(2), rtol=1e-06, atol=1e-07)
    rot = Rot(0.37, 0.73, 1.11, wires=[0])
    np.testing.assert_allclose(rot.adjoint().matrix() @ rot.matrix(), np.eye(2), rtol=1e-06, atol=1e-07)
    u1 = U1(phi, wires=[0])
    np.testing.assert_allclose(u1.adjoint().matrix() @ u1.matrix(), np.eye(2), rtol=1e-06, atol=1e-07)
    u2 = U2(0.37, 0.73, wires=[0])
    np.testing.assert_allclose(u2.adjoint().matrix() @ u2.matrix(), np.eye(2), rtol=1e-06, atol=1e-07)
    u3 = U3(0.37, 0.73, 1.11, wires=[0])
    np.testing.assert_allclose(u3.adjoint().matrix() @ u3.matrix(), np.eye(2), rtol=1e-06, atol=1e-07)
    rx2 = RX(phi, wires=[0]).pow(2)[0]
    np.testing.assert_allclose(rx2.matrix(), RX(2 * phi, wires=[0]).matrix(), rtol=1e-06, atol=1e-07)
    ry2 = RY(phi, wires=[0]).pow(2)[0]
    np.testing.assert_allclose(ry2.matrix(), RY(2 * phi, wires=[0]).matrix(), rtol=1e-06, atol=1e-07)
    rz2 = RZ(phi, wires=[0]).pow(2)[0]
    np.testing.assert_allclose(rz2.matrix(), RZ(2 * phi, wires=[0]).matrix(), rtol=1e-06, atol=1e-07)
    ps2 = PhaseShift(phi, wires=[0]).pow(2)[0]
    np.testing.assert_allclose(ps2.matrix(), PhaseShift(2 * phi, wires=[0]).matrix(), rtol=1e-06, atol=1e-07)

def test_fceg_r2_simplify_boundaries_and_identity_s6_8():
    assert isinstance(RX(0.0, wires=[0]).simplify(), qp.Identity)
    assert isinstance(RX(4 * np.pi, wires=[0]).simplify(), qp.Identity)
    s = RX(np.pi, wires=[0]).simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], np.pi, rtol=1e-06, atol=1e-07)
    assert isinstance(RY(0.0, wires=[0]).simplify(), qp.Identity)
    assert isinstance(RZ(0.0, wires=[0]).simplify(), qp.Identity)
    assert isinstance(PhaseShift(0.0, wires=[0]).simplify(), qp.Identity)
    assert isinstance(PhaseShift(2 * np.pi, wires=[0]).simplify(), qp.Identity)
    assert isinstance(U1(0.0, wires=[0]).simplify(), qp.Identity)
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=[0]).simplify(), qp.Identity)
    s = Rot(0.0, 0.73, 0.0, wires=[0]).simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], 0.73, rtol=1e-06, atol=1e-07)
    s = Rot(0.37, 0.0, 0.73, wires=[0]).simplify()
    assert isinstance(s, RZ)
    np.testing.assert_allclose(s.data[0], (0.37 + 0.73) % (4 * np.pi), rtol=1e-06, atol=1e-07)
    s = U2(0.0, 0.0, wires=[0]).simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], np.pi / 2, rtol=1e-06, atol=1e-07)
    assert isinstance(U3(0.0, 0.0, 0.0, wires=[0]).simplify(), qp.Identity)
    s = U3(0.0, 0.73, 0.0, wires=[0]).simplify()
    assert isinstance(s, PhaseShift)
    np.testing.assert_allclose(s.data[0], 0.73, rtol=1e-06, atol=1e-07)
    s = U3(0.37, 0.0, 0.0, wires=[0]).simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], 0.37, rtol=1e-06, atol=1e-07)

def test_fceg_r2_decomposition_undefined_and_controlled_s6_9():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.37, wires=[0])
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.37, wires=[0])
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.37, wires=[0])
    rx = RX(0.37, wires=[1])
    crx = rx._controlled(0)
    assert isinstance(crx, qp.CRX)
    assert crx.wires.tolist() == [0, 1]
    ry = RY(0.37, wires=[1])
    cry = ry._controlled(0)
    assert isinstance(cry, qp.CRY)
    assert cry.wires.tolist() == [0, 1]
    rz = RZ(0.37, wires=[1])
    crz = rz._controlled(0)
    assert isinstance(crz, qp.CRZ)
    assert crz.wires.tolist() == [0, 1]
    ps = PhaseShift(0.37, wires=[1])
    cps = ps._controlled(0)
    assert isinstance(cps, qp.ControlledPhaseShift)
    assert cps.wires.tolist() == [0, 1]
    rot = Rot(0.37, 0.73, 1.11, wires=[1])
    crot = rot._controlled(0)
    assert isinstance(crot, qp.CRot)
    assert crot.wires.tolist() == [0, 1]

def test_fceg_r2_single_qubit_rot_angles_and_generators_s6_10():
    phi = 0.37
    angles = RX(phi, wires=[0]).single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[0], np.pi / 2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(angles[1], phi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(angles[2], -np.pi / 2, rtol=1e-06, atol=1e-07)
    angles = RY(phi, wires=[0]).single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.0, phi, 0.0], rtol=1e-06, atol=1e-07)
    angles = RZ(phi, wires=[0]).single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [phi, 0.0, 0.0], rtol=1e-06, atol=1e-07)
    angles = PhaseShift(phi, wires=[0]).single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [phi, 0.0, 0.0], rtol=1e-06, atol=1e-07)
    angles = Rot(0.37, 0.73, 1.11, wires=[0]).single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.37, 0.73, 1.11], rtol=1e-06, atol=1e-07)
    g = RX(phi, wires=[0]).generator()
    np.testing.assert_allclose(g.matrix(), -0.5 * qp.PauliX(0).matrix(), rtol=1e-06, atol=1e-07)
    g = RY(phi, wires=[0]).generator()
    np.testing.assert_allclose(g.matrix(), -0.5 * qp.PauliY(0).matrix(), rtol=1e-06, atol=1e-07)
    g = RZ(phi, wires=[0]).generator()
    np.testing.assert_allclose(g.matrix(), -0.5 * qp.PauliZ(0).matrix(), rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def test_fceg_r2_phaseshift_matrix_vs_eigvals_and_decomp_s7_1():
    phi = 0.73
    mat = PhaseShift.compute_matrix(phi)
    ref = np.diag([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    eig = PhaseShift.compute_eigvals(phi)
    np.testing.assert_allclose(np.diag(mat), eig, rtol=1e-06, atol=1e-07)
    decomp = PhaseShift.compute_decomposition(phi, wires=[0])
    U = np.eye(2, dtype=complex)
    for op in decomp:
        m = op.matrix()
        if m.shape == ():
            m = np.eye(2, dtype=complex) * m
        elif m.shape == (1, 1):
            m = np.eye(2, dtype=complex) * m[0, 0]
        U = m @ U
    np.testing.assert_allclose(U, mat, rtol=1e-06, atol=1e-07)
