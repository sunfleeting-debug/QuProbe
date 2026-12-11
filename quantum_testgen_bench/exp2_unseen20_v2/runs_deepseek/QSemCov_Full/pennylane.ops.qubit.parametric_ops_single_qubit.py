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

def test_qsc_r1_rx_compute_matrix_complex_phase_nonzero_imag_s4_1():
    """L144: c = (1+0j)*c must produce nonzero imaginary part for fractional theta."""
    theta = 0.7
    M = RX.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(M[0, 1])) > 0.001
    assert abs(np.imag(M[0, 0])) < 1e-12
    assert abs(np.imag(M[1, 1])) < 1e-12
    assert M[0, 0] == complex(c, 0.0)

def test_qsc_r1_ry_compute_matrix_complex_phase_nonzero_imag_s4_2():
    """L348/L349: c and s cast to complex must preserve real values with zero imag."""
    theta = 1.3
    M = RY.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert np.allclose(np.imag(M), 0.0, atol=1e-12)
    assert abs(M[0, 1]) > 0.001
    assert M[0, 0] == complex(c, 0.0)
    assert M[0, 1] == complex(-s, 0.0)

def test_qsc_r1_rz_compute_matrix_complex_phase_s4_3():
    """L554: exp(-0.5j*theta) path with nontrivial phase."""
    theta = 0.9
    M = RZ.compute_matrix(theta)
    p = np.exp(-0.5j * theta)
    expected = np.diag([p, np.conj(p)])
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(M[0, 0])) > 0.001
    assert abs(np.imag(M[1, 1])) > 0.001
    assert M[0, 1] == 0
    assert M[1, 0] == 0
    np.testing.assert_allclose(M @ M.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rz_compute_eigvals_complex_phase_s4_4():
    """L604: exp(-0.5j*theta) eigenvalue path."""
    theta = 1.7
    ev = RZ.compute_eigvals(theta)
    phase = np.exp(-0.5j * theta)
    np.testing.assert_allclose(ev, np.array([phase, np.conj(phase)]), rtol=1e-12, atol=1e-12)
    assert abs(np.imag(ev[0])) > 0.001
    assert abs(np.imag(ev[1])) > 0.001
    np.testing.assert_allclose(ev[0] * ev[1], 1.0 + 0j, rtol=1e-12, atol=1e-12)

def test_qsc_r1_phaseshift_compute_matrix_complex_phase_s4_5():
    """L827: exp(1j*phi) path with nontrivial phase."""
    phi = 1.1
    M = PhaseShift.compute_matrix(phi)
    p = np.exp(1j * phi)
    expected = np.diag([1.0 + 0j, p])
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(M[1, 1])) > 0.001
    assert M[0, 0] == 1.0 + 0j
    assert M[0, 1] == 0
    assert M[1, 0] == 0

def test_qsc_r1_phaseshift_compute_eigvals_complex_phase_s4_6():
    """L872: exp(1j*phi) eigenvalue path."""
    phi = 2.3
    ev = PhaseShift.compute_eigvals(phi)
    phase = np.exp(1j * phi)
    np.testing.assert_allclose(ev, np.array([1.0 + 0j, phase]), rtol=1e-12, atol=1e-12)
    assert abs(np.imag(ev[1])) > 0.001
    assert ev[0] == 1.0 + 0j

def test_qsc_r1_controlled_rx_decomp_multi_control_reaches_H_s4_7():
    """L254/L259: multi-control RX decomposition must include H gates."""
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    captured = []
    orig_H = qp.H
    orig_RZ = qp.RZ
    orig_MCX = qp.MultiControlledX

    def fake_H(*a, **k):
        captured.append(('H', a, k))
        return orig_H(*a, **k)

    def fake_RZ(*a, **k):
        captured.append(('RZ', a, k))
        return orig_RZ(*a, **k)

    def fake_MCX(*a, **k):
        captured.append(('MCX', a, k))
        return orig_MCX(*a, **k)
    mod.qp.H = fake_H
    mod.qp.RZ = fake_RZ
    mod.qp.MultiControlledX = fake_MCX
    try:
        mod._controlled_rx_decomp(0.5, wires=[0, 1, 2], control_wires=[0, 1], work_wires=None, work_wire_type='borrowed')
    finally:
        mod.qp.H = orig_H
        mod.qp.RZ = orig_RZ
        mod.qp.MultiControlledX = orig_MCX
    kinds = [c[0] for c in captured]
    assert kinds.count('H') == 2
    assert kinds.count('RZ') == 2
    assert kinds.count('MCX') == 2
    rz_params = [c[1][0] for c in captured if c[0] == 'RZ']
    assert rz_params[0] == 0.25
    assert rz_params[1] == -0.25

def test_qsc_r1_ry_to_rx_cliff_reaches_adjoint_S_s4_8():
    """L409: _ry_to_rx_cliff must call change_op_basis with adjoint(S)."""
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    captured = []
    orig = qp.change_op_basis

    def fake_cob(*a, **k):
        captured.append((a, k))
        return orig(*a, **k)
    mod.qp.change_op_basis = fake_cob
    try:
        mod._ry_to_rx_cliff(0.6, wires=[0])
    finally:
        mod.qp.change_op_basis = orig
    assert len(captured) == 1
    args, _ = captured[0]
    assert isinstance(args[0], qp.ops.op_math.Adjoint)
    assert isinstance(args[0].base, qp.S)
    assert isinstance(args[1], qp.RX)
    assert args[1].data[0] == 0.6
    assert isinstance(args[2], qp.S)

def test_qsc_r1_ry_to_rz_cliff_reaches_adjoint_S_s4_9():
    """L431: _ry_to_rz_cliff must call change_op_basis with H @ adjoint(S)."""
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    captured = []
    orig = qp.change_op_basis

    def fake_cob(*a, **k):
        captured.append((a, k))
        return orig(*a, **k)
    mod.qp.change_op_basis = fake_cob
    try:
        mod._ry_to_rz_cliff(0.8, wires=[0])
    finally:
        mod.qp.change_op_basis = orig
    assert len(captured) == 1
    args, _ = captured[0]
    first = args[0]
    assert isinstance(first, qp.ops.op_math.Prod)
    factors = list(first.operands)
    assert any((isinstance(f, qp.Hadamard) for f in factors))
    assert any((isinstance(f, qp.ops.op_math.Adjoint) and isinstance(f.base, qp.S) for f in factors))
    assert isinstance(args[1], qp.RZ)
    assert args[1].data[0] == 0.8

def test_qsc_r1_can_replace_semantics_s4_10():
    assert _can_replace(0, 1e-12) is True
    assert _can_replace(0.5, 0.5) is True
    assert _can_replace(0.5, 0.6) is False
    x = qp.numpy.array(0.0, requires_grad=True)
    assert _can_replace(x, 0.0) is False

def test_qsc_r1_rx_matrix_adjoint_pow_roundtrip_s4_11():
    theta = 0.37
    M = RX.compute_matrix(theta)
    M_adj = RX.compute_matrix(-theta)
    np.testing.assert_allclose(M @ M_adj, np.eye(2), rtol=1e-12, atol=1e-12)
    op = RX(theta, wires=0)
    p = op.pow(2)
    assert len(p) == 1
    np.testing.assert_allclose(RX.compute_matrix(p[0].data[0]), RX.compute_matrix(2 * theta), rtol=1e-12, atol=1e-12)
    adj = op.adjoint()
    np.testing.assert_allclose(RX.compute_matrix(adj.data[0]), M.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_ry_matrix_adjoint_pow_roundtrip_s4_12():
    theta = 0.73
    M = RY.compute_matrix(theta)
    M_adj = RY.compute_matrix(-theta)
    np.testing.assert_allclose(M @ M_adj, np.eye(2), rtol=1e-12, atol=1e-12)
    op = RY(theta, wires=0)
    p = op.pow(3)
    np.testing.assert_allclose(RY.compute_matrix(p[0].data[0]), RY.compute_matrix(3 * theta), rtol=1e-12, atol=1e-12)
    adj = op.adjoint()
    np.testing.assert_allclose(RY.compute_matrix(adj.data[0]), M.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rz_matrix_adjoint_pow_roundtrip_s4_13():
    theta = 1.1
    M = RZ.compute_matrix(theta)
    M_adj = RZ.compute_matrix(-theta)
    np.testing.assert_allclose(M @ M_adj, np.eye(2), rtol=1e-12, atol=1e-12)
    op = RZ(theta, wires=0)
    p = op.pow(2)
    np.testing.assert_allclose(RZ.compute_matrix(p[0].data[0]), RZ.compute_matrix(2 * theta), rtol=1e-12, atol=1e-12)
    adj = op.adjoint()
    np.testing.assert_allclose(RZ.compute_matrix(adj.data[0]), M.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_phaseshift_matrix_adjoint_pow_roundtrip_s4_14():
    phi = 0.9
    M = PhaseShift.compute_matrix(phi)
    M_adj = PhaseShift.compute_matrix(-phi)
    np.testing.assert_allclose(M @ M_adj, np.eye(2), rtol=1e-12, atol=1e-12)
    op = PhaseShift(phi, wires=0)
    p = op.pow(2)
    np.testing.assert_allclose(PhaseShift.compute_matrix(p[0].data[0]), PhaseShift.compute_matrix(2 * phi), rtol=1e-12, atol=1e-12)
    adj = op.adjoint()
    np.testing.assert_allclose(PhaseShift.compute_matrix(adj.data[0]), M.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_u1_matrix_matches_phaseshift_s4_15():
    phi = 0.6
    M = U1.compute_matrix(phi)
    np.testing.assert_allclose(M, PhaseShift.compute_matrix(phi), rtol=1e-12, atol=1e-12)
    adj = U1(phi, wires=0).adjoint()
    np.testing.assert_allclose(U1.compute_matrix(adj.data[0]), M.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_u2_matrix_exact_s4_16():
    phi, delta = (0.4, 0.9)
    M = U2.compute_matrix(phi, delta)
    expected = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(M @ M.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)
    adj = U2(phi, delta, wires=0).adjoint()
    np.testing.assert_allclose(U2.compute_matrix(*adj.parameters), M.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_u3_matrix_exact_s4_17():
    theta, phi, delta = (0.5, 0.8, 1.2)
    M = U3.compute_matrix(theta, phi, delta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(M @ M.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)
    adj = U3(theta, phi, delta, wires=0).adjoint()
    np.testing.assert_allclose(U3.compute_matrix(*adj.parameters), M.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_simplify_identities_s4_18():
    assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)

def test_qsc_r1_simplify_rot_special_cases_s4_19():
    r = Rot(np.pi / 2, 0.5, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(r, RX)
    np.testing.assert_allclose(r.data[0], 0.5, rtol=1e-12)
    r = Rot(0.0, 0.5, 0.0, wires=0).simplify()
    assert isinstance(r, RY)
    r = Rot(0.3, 0.0, 0.4, wires=0).simplify()
    assert isinstance(r, RZ)
    np.testing.assert_allclose(r.data[0], 0.7, rtol=1e-12)
    r = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
    assert isinstance(r, qp.Hadamard)

def test_qsc_r1_simplify_u2_special_cases_s4_20():
    r = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(r, RY)
    np.testing.assert_allclose(r.data[0], np.pi / 2, rtol=1e-12)
    r = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(r, RX)
    np.testing.assert_allclose(r.data[0], np.pi / 2, rtol=1e-12)
    r = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(r, RX)
    np.testing.assert_allclose(r.data[0], 3 * np.pi / 2, rtol=1e-12)

def test_qsc_r1_simplify_u3_special_cases_s4_21():
    r = U3(0.0, 0.5, 0.0, wires=0).simplify()
    assert isinstance(r, PhaseShift)
    np.testing.assert_allclose(r.data[0], 0.5, rtol=1e-12)
    r = U3(0.5, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(r, RX)
    np.testing.assert_allclose(r.data[0], 0.5, rtol=1e-12)
    r = U3(0.5, 0.0, 0.0, wires=0).simplify()
    assert isinstance(r, RY)
    np.testing.assert_allclose(r.data[0], 0.5, rtol=1e-12)

def test_qsc_r1_single_qubit_rot_angles_s4_22():
    np.testing.assert_allclose(RX(0.5, wires=0).single_qubit_rot_angles(), [np.pi / 2, 0.5, -np.pi / 2])
    np.testing.assert_allclose(RY(0.5, wires=0).single_qubit_rot_angles(), [0.0, 0.5, 0.0])
    np.testing.assert_allclose(RZ(0.5, wires=0).single_qubit_rot_angles(), [0.5, 0.0, 0.0])
    np.testing.assert_allclose(PhaseShift(0.5, wires=0).single_qubit_rot_angles(), [0.5, 0.0, 0.0])
    np.testing.assert_allclose(Rot(0.1, 0.2, 0.3, wires=0).single_qubit_rot_angles(), [0.1, 0.2, 0.3])

def test_qsc_r1_generators_s4_23():
    g = RX(0.5, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(g), -0.5 * qp.matrix(qp.PauliX(0)), rtol=1e-12, atol=1e-12)
    g = RY(0.5, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(g), -0.5 * qp.matrix(qp.PauliY(0)), rtol=1e-12, atol=1e-12)
    g = RZ(0.5, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(g), -0.5 * qp.matrix(qp.PauliZ(0)), rtol=1e-12, atol=1e-12)
    g = PhaseShift(0.5, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(g), np.diag([0.0, 1.0]), rtol=1e-12, atol=1e-12)
    g = U1(0.5, wires=0).generator()
    np.testing.assert_allclose(qp.matrix(g), np.diag([0.0, 1.0]), rtol=1e-12, atol=1e-12)

def test_qsc_r1_controlled_ops_s4_24():
    c = RX(0.5, wires=1)._controlled(0)
    assert isinstance(c, qp.CRX)
    np.testing.assert_allclose(c.data[0], 0.5, rtol=1e-12)
    c = RY(0.5, wires=1)._controlled(0)
    assert isinstance(c, qp.CRY)
    c = RZ(0.5, wires=1)._controlled(0)
    assert isinstance(c, qp.CRZ)
    c = PhaseShift(0.5, wires=1)._controlled(0)
    assert isinstance(c, qp.ControlledPhaseShift)
    c = Rot(0.1, 0.2, 0.3, wires=1)._controlled(0)
    assert isinstance(c, qp.CRot)

def test_qsc_r1_decomposition_undefined_s4_25():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_qsc_r1_sparse_matrices_match_dense_s4_26():
    for theta in [0.3, 1.1, 2.7]:
        np.testing.assert_allclose(RX.compute_sparse_matrix(theta).toarray(), RX.compute_matrix(theta), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(RY.compute_sparse_matrix(theta).toarray(), RY.compute_matrix(theta), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(RZ.compute_sparse_matrix(theta).toarray(), RZ.compute_matrix(theta), rtol=1e-12, atol=1e-12)

def test_qsc_r1_batched_matrices_s4_27():
    thetas = np.array([0.1, 0.5, 1.2])
    M = RX.compute_matrix(thetas)
    assert M.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(M[i], RX.compute_matrix(t), rtol=1e-12, atol=1e-12)
    M = RY.compute_matrix(thetas)
    assert M.shape == (3, 2, 2)
    M = RZ.compute_matrix(thetas)
    assert M.shape == (3, 2, 2)
    ev = RZ.compute_eigvals(thetas)
    assert ev.shape == (3, 2)
    M = PhaseShift.compute_matrix(thetas)
    assert M.shape == (3, 2, 2)
    ev = PhaseShift.compute_eigvals(thetas)
    assert ev.shape == (3, 2)

def test_qsc_r1_phaseshift_label_s4_28():
    op = PhaseShift(0.5, wires=0)
    lbl = op.label()
    assert 'R' in lbl

def test_qsc_r1_controlled_ry_decomp_multi_control_s4_29():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    cap = []
    orig_RY = qp.RY
    orig_MCX = qp.MultiControlledX

    def fake_RY(*a, **k):
        op = orig_RY(*a, **k)
        cap.append(('RY', op))
        return op

    def fake_MCX(*a, **k):
        op = orig_MCX(*a, **k)
        cap.append(('MCX', op))
        return op
    mod.qp.RY = fake_RY
    mod.qp.MultiControlledX = fake_MCX
    try:
        mod._controlled_ry_decomp(0.5, wires=[0, 1, 2], control_wires=[0, 1], work_wires=None, work_wire_type='borrowed')
    finally:
        mod.qp.RY = orig_RY
        mod.qp.MultiControlledX = orig_MCX
    kinds = [c[0] for c in cap]
    assert kinds.count('RY') == 2
    assert kinds.count('MCX') == 2
    ry_params = [c[1].data[0] for c in cap if c[0] == 'RY']
    assert ry_params[0] == 0.25
    assert ry_params[1] == -0.25

def test_qsc_r1_controlled_rz_decomp_multi_control_s4_30():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    cap = []
    orig_RZ = qp.RZ
    orig_MCX = qp.MultiControlledX

    def fake_RZ(*a, **k):
        op = orig_RZ(*a, **k)
        cap.append(('RZ', op))
        return op

    def fake_MCX(*a, **k):
        op = orig_MCX(*a, **k)
        cap.append(('MCX', op))
        return op
    mod.qp.RZ = fake_RZ
    mod.qp.MultiControlledX = fake_MCX
    try:
        mod._controlled_rz_decomp(0.5, wires=[0, 1, 2], control_wires=[0, 1], work_wires=None, work_wire_type='borrowed')
    finally:
        mod.qp.RZ = orig_RZ
        mod.qp.MultiControlledX = orig_MCX
    kinds = [c[0] for c in cap]
    assert kinds.count('RZ') == 2
    assert kinds.count('MCX') == 2
    rz_params = [c[1].data[0] for c in cap if c[0] == 'RZ']
    assert rz_params[0] == 0.25
    assert rz_params[1] == -0.25

def test_qsc_r1_controlled_rot_decomp_multi_control_s4_31():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    cap = []
    orig_RZ = qp.RZ
    orig_RY = qp.RY
    orig_MCX = qp.MultiControlledX

    def fake_RZ(*a, **k):
        op = orig_RZ(*a, **k)
        cap.append(('RZ', op))
        return op

    def fake_RY(*a, **k):
        op = orig_RY(*a, **k)
        cap.append(('RY', op))
        return op

    def fake_MCX(*a, **k):
        op = orig_MCX(*a, **k)
        cap.append(('MCX', op))
        return op
    mod.qp.RZ = fake_RZ
    mod.qp.RY = fake_RY
    mod.qp.MultiControlledX = fake_MCX
    try:
        mod._controlled_rot_decomp(0.1, 0.2, 0.3, wires=[0, 1, 2], control_wires=[0, 1], work_wires=None, work_wire_type='borrowed')
    finally:
        mod.qp.RZ = orig_RZ
        mod.qp.RY = orig_RY
        mod.qp.MultiControlledX = orig_MCX
    kinds = [c[0] for c in cap]
    assert kinds.count('RZ') == 3
    assert kinds.count('RY') == 2
    assert kinds.count('MCX') == 2

def test_qsc_r1_controlled_rx_decomp_single_control_s4_32():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    cap = []
    orig_CRX = qp.CRX

    def fake_CRX(*a, **k):
        op = orig_CRX(*a, **k)
        cap.append(op)
        return op
    mod.qp.CRX = fake_CRX
    try:
        mod._controlled_rx_decomp(0.5, wires=[0, 1], control_wires=[0], work_wires=None, work_wire_type='borrowed')
    finally:
        mod.qp.CRX = orig_CRX
    assert len(cap) == 1
    assert isinstance(cap[0], qp.CRX)

def test_qsc_r1_controlled_ry_decomp_single_control_s4_33():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    cap = []
    orig_CRY = qp.CRY

    def fake_CRY(*a, **k):
        op = orig_CRY(*a, **k)
        cap.append(op)
        return op
    mod.qp.CRY = fake_CRY
    try:
        mod._controlled_ry_decomp(0.5, wires=[0, 1], control_wires=[0], work_wires=None, work_wire_type='borrowed')
    finally:
        mod.qp.CRY = orig_CRY
    assert len(cap) == 1
    assert isinstance(cap[0], qp.CRY)

def test_qsc_r1_controlled_rz_decomp_single_control_s4_34():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    cap = []
    orig_CRZ = qp.CRZ

    def fake_CRZ(*a, **k):
        op = orig_CRZ(*a, **k)
        cap.append(op)
        return op
    mod.qp.CRZ = fake_CRZ
    try:
        mod._controlled_rz_decomp(0.5, wires=[0, 1], control_wires=[0], work_wires=None, work_wire_type='borrowed')
    finally:
        mod.qp.CRZ = orig_CRZ
    assert len(cap) == 1
    assert isinstance(cap[0], qp.CRZ)

def test_qsc_r1_controlled_rot_decomp_single_control_s4_35():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    cap = []
    orig_CRot = qp.CRot

    def fake_CRot(*a, **k):
        op = orig_CRot(*a, **k)
        cap.append(op)
        return op
    mod.qp.CRot = fake_CRot
    try:
        mod._controlled_rot_decomp(0.1, 0.2, 0.3, wires=[0, 1], control_wires=[0], work_wires=None, work_wire_type='borrowed')
    finally:
        mod.qp.CRot = orig_CRot
    assert len(cap) == 1
    assert isinstance(cap[0], qp.CRot)

def test_qsc_r1_rx_to_rot_decomp_matrix_s4_36():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    phi = 0.6
    cap = []
    orig_Rot = qp.Rot

    def fake_Rot(*a, **k):
        op = orig_Rot(*a, **k)
        cap.append(op)
        return op
    mod.qp.Rot = fake_Rot
    try:
        mod._rx_to_rot(phi, wires=[0])
    finally:
        mod.qp.Rot = orig_Rot
    M = np.eye(2, dtype=complex)
    for op in cap:
        M = M @ qp.matrix(op)
    np.testing.assert_allclose(M, RX.compute_matrix(phi), rtol=1e-12, atol=1e-12)

def test_qsc_r1_ry_to_rot_decomp_matrix_s4_37():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    phi = 0.6
    cap = []
    orig_Rot = qp.Rot

    def fake_Rot(*a, **k):
        op = orig_Rot(*a, **k)
        cap.append(op)
        return op
    mod.qp.Rot = fake_Rot
    try:
        mod._ry_to_rot(phi, wires=[0])
    finally:
        mod.qp.Rot = orig_Rot
    M = np.eye(2, dtype=complex)
    for op in cap:
        M = M @ qp.matrix(op)
    np.testing.assert_allclose(M, RY.compute_matrix(phi), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rz_to_rot_decomp_matrix_s4_38():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    phi = 0.6
    cap = []
    orig_Rot = qp.Rot

    def fake_Rot(*a, **k):
        op = orig_Rot(*a, **k)
        cap.append(op)
        return op
    mod.qp.Rot = fake_Rot
    try:
        mod._rz_to_rot(phi, wires=[0])
    finally:
        mod.qp.Rot = orig_Rot
    M = np.eye(2, dtype=complex)
    for op in cap:
        M = M @ qp.matrix(op)
    np.testing.assert_allclose(M, RZ.compute_matrix(phi), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rx_to_ry_cliff_decomp_matrix_s4_39():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    phi = 0.6
    cap = []
    orig_cob = qp.change_op_basis

    def fake_cob(*a, **k):
        op = orig_cob(*a, **k)
        cap.append(op)
        return op
    mod.qp.change_op_basis = fake_cob
    try:
        mod._rx_to_ry_cliff(phi, wires=[0])
    finally:
        mod.qp.change_op_basis = orig_cob
    M = np.eye(2, dtype=complex)
    for op in cap:
        M = M @ qp.matrix(op)
    np.testing.assert_allclose(M, RX.compute_matrix(phi), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rx_to_rz_cliff_decomp_matrix_s4_40():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    phi = 0.6
    cap = []
    orig_cob = qp.change_op_basis

    def fake_cob(*a, **k):
        op = orig_cob(*a, **k)
        cap.append(op)
        return op
    mod.qp.change_op_basis = fake_cob
    try:
        mod._rx_to_rz_cliff(phi, wires=[0])
    finally:
        mod.qp.change_op_basis = orig_cob
    M = np.eye(2, dtype=complex)
    for op in cap:
        M = M @ qp.matrix(op)
    np.testing.assert_allclose(M, RX.compute_matrix(phi), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rz_to_rx_cliff_decomp_matrix_s4_41():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    phi = 0.6
    cap = []
    orig_cob = qp.change_op_basis

    def fake_cob(*a, **k):
        op = orig_cob(*a, **k)
        cap.append(op)
        return op
    mod.qp.change_op_basis = fake_cob
    try:
        mod._rz_to_rx_cliff(phi, wires=[0])
    finally:
        mod.qp.change_op_basis = orig_cob
    M = np.eye(2, dtype=complex)
    for op in cap:
        M = M @ qp.matrix(op)
    np.testing.assert_allclose(M, RZ.compute_matrix(phi), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rz_to_ry_cliff_decomp_matrix_s4_42():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    phi = 0.6
    cap = []
    orig_cob = qp.change_op_basis

    def fake_cob(*a, **k):
        op = orig_cob(*a, **k)
        cap.append(op)
        return op
    mod.qp.change_op_basis = fake_cob
    try:
        mod._rz_to_ry_cliff(phi, wires=[0])
    finally:
        mod.qp.change_op_basis = orig_cob
    M = np.eye(2, dtype=complex)
    for op in cap:
        M = M @ qp.matrix(op)
    np.testing.assert_allclose(M, RZ.compute_matrix(phi), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rx_to_ppr_decomp_matrix_s4_43():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    phi = 0.6
    cap = []
    orig_PR = qp.PauliRot

    def fake_PR(*a, **k):
        op = orig_PR(*a, **k)
        cap.append(op)
        return op
    mod.qp.PauliRot = fake_PR
    try:
        mod._rx_to_ppr(phi, wires=[0])
    finally:
        mod.qp.PauliRot = orig_PR
    M = np.eye(2, dtype=complex)
    for op in cap:
        M = M @ qp.matrix(op)
    np.testing.assert_allclose(M, RX.compute_matrix(phi), rtol=1e-12, atol=1e-12)

def test_qsc_r1_ry_to_ppr_decomp_matrix_s4_44():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    phi = 0.6
    cap = []
    orig_PR = qp.PauliRot

    def fake_PR(*a, **k):
        op = orig_PR(*a, **k)
        cap.append(op)
        return op
    mod.qp.PauliRot = fake_PR
    try:
        mod._ry_to_ppr(phi, wires=[0])
    finally:
        mod.qp.PauliRot = orig_PR
    M = np.eye(2, dtype=complex)
    for op in cap:
        M = M @ qp.matrix(op)
    np.testing.assert_allclose(M, RY.compute_matrix(phi), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rz_to_ppr_decomp_matrix_s4_45():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    phi = 0.6
    cap = []
    orig_PR = qp.PauliRot

    def fake_PR(*a, **k):
        op = orig_PR(*a, **k)
        cap.append(op)
        return op
    mod.qp.PauliRot = fake_PR
    try:
        mod._rz_to_ppr(phi, wires=[0])
    finally:
        mod.qp.PauliRot = orig_PR
    M = np.eye(2, dtype=complex)
    for op in cap:
        M = M @ qp.matrix(op)
    np.testing.assert_allclose(M, RZ.compute_matrix(phi), rtol=1e-12, atol=1e-12)

def test_qsc_r1_cphase_to_ppr_decomp_matrix_s4_46():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    theta = 0.7
    wires = [0, 1]
    cap = []
    orig_PR = qp.PauliRot
    orig_GP = qp.GlobalPhase

    def fake_PR(*a, **k):
        op = orig_PR(*a, **k)
        cap.append(op)
        return op

    def fake_GP(*a, **k):
        op = orig_GP(*a, **k)
        cap.append(op)
        return op
    mod.qp.PauliRot = fake_PR
    mod.qp.GlobalPhase = fake_GP
    try:
        mod._cphase_to_ppr(theta, wires=wires)
    finally:
        mod.qp.PauliRot = orig_PR
        mod.qp.GlobalPhase = orig_GP
    M = np.eye(4, dtype=complex)
    for op in cap:
        M = M @ qp.matrix(op, wire_order=wires)
    ref = qp.matrix(qp.ControlledPhaseShift(theta, wires=wires), wire_order=wires)
    np.testing.assert_allclose(M, ref, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rz_compute_matrix_batched_complex_phase_s4_47():
    thetas = np.array([0.3, 1.1, 2.7])
    M = RZ.compute_matrix(thetas)
    for i, t in enumerate(thetas):
        p = np.exp(-0.5j * t)
        np.testing.assert_allclose(M[i], np.diag([p, np.conj(p)]), rtol=1e-12, atol=1e-12)
        assert abs(np.imag(M[i, 0, 0])) > 0.001

def test_qsc_r1_phaseshift_compute_matrix_batched_complex_phase_s4_48():
    phis = np.array([0.3, 1.1, 2.7])
    M = PhaseShift.compute_matrix(phis)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(M[i], np.diag([1.0 + 0j, np.exp(1j * p)]), rtol=1e-12, atol=1e-12)
        assert abs(np.imag(M[i, 1, 1])) > 0.001

def test_qsc_r1_rz_compute_eigvals_batched_complex_phase_s4_49():
    thetas = np.array([0.3, 1.1, 2.7])
    ev = RZ.compute_eigvals(thetas)
    for i, t in enumerate(thetas):
        p = np.exp(-0.5j * t)
        np.testing.assert_allclose(ev[i], [p, np.conj(p)], rtol=1e-12, atol=1e-12)

def test_qsc_r1_phaseshift_compute_eigvals_batched_complex_phase_s4_50():
    phis = np.array([0.3, 1.1, 2.7])
    ev = PhaseShift.compute_eigvals(phis)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(ev[i], [1.0 + 0j, np.exp(1j * p)], rtol=1e-12, atol=1e-12)

def test_qsc_r1_u1_compute_matrix_batched_s4_51():
    phis = np.array([0.3, 1.1, 2.7])
    M = U1.compute_matrix(phis)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(M[i], np.diag([1.0 + 0j, np.exp(1j * p)]), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rot_compute_matrix_batched_s4_52():
    phis = np.array([0.1, 0.2])
    thetas = np.array([0.3, 0.4])
    omegas = np.array([0.5, 0.6])
    M = Rot.compute_matrix(phis, thetas, omegas)
    assert M.shape == (2, 2, 2)
    for i in range(2):
        np.testing.assert_allclose(M[i], Rot.compute_matrix(phis[i], thetas[i], omegas[i]), rtol=1e-12, atol=1e-12)

def test_qsc_r1_u2_compute_matrix_batched_s4_53():
    phis = np.array([0.1, 0.2])
    deltas = np.array([0.3, 0.4])
    M = U2.compute_matrix(phis, deltas)
    assert M.shape == (2, 2, 2)
    for i in range(2):
        np.testing.assert_allclose(M[i], U2.compute_matrix(phis[i], deltas[i]), rtol=1e-12, atol=1e-12)

def test_qsc_r1_u3_compute_matrix_batched_s4_54():
    thetas = np.array([0.1, 0.2])
    phis = np.array([0.3, 0.4])
    deltas = np.array([0.5, 0.6])
    M = U3.compute_matrix(thetas, phis, deltas)
    assert M.shape == (2, 2, 2)
    for i in range(2):
        np.testing.assert_allclose(M[i], U3.compute_matrix(thetas[i], phis[i], deltas[i]), rtol=1e-12, atol=1e-12)

def test_qsc_r1_parameter_frequencies_s4_55():
    assert RX.parameter_frequencies == [(1,)]
    assert RY.parameter_frequencies == [(1,)]
    assert RZ.parameter_frequencies == [(1,)]
    assert PhaseShift.parameter_frequencies == [(1,)]
    assert U1.parameter_frequencies == [(1,)]
    assert U2.parameter_frequencies == [(1,), (1,)]
    assert U3.parameter_frequencies == [(1,), (1,), (1,)]
    assert Rot.parameter_frequencies == [(1,), (1,), (1,)]

def test_qsc_r1_basis_attributes_s4_56():
    assert RX.basis == 'X'
    assert RY.basis == 'Y'
    assert RZ.basis == 'Z'
    assert PhaseShift.basis == 'Z'

def test_qsc_r1_num_params_s4_57():
    assert RX.num_params == 1
    assert RY.num_params == 1
    assert RZ.num_params == 1
    assert PhaseShift.num_params == 1
    assert U1.num_params == 1
    assert U2.num_params == 2
    assert U3.num_params == 3
    assert Rot.num_params == 3

def test_qsc_r1_ndim_params_s4_58():
    assert RX.ndim_params == (0,)
    assert RY.ndim_params == (0,)
    assert RZ.ndim_params == (0,)
    assert PhaseShift.ndim_params == (0,)
    assert U1.ndim_params == (0,)
    assert U2.ndim_params == (0, 0)
    assert U3.ndim_params == (0, 0, 0)
    assert Rot.ndim_params == (0, 0, 0)

def test_qsc_r1_grad_method_s4_59():
    for cls in [RX, RY, RZ, PhaseShift, U1, U2, U3, Rot]:
        assert cls.grad_method == 'A'

def test_qsc_r1_resource_params_empty_s4_60():
    for op in [RX(0.5, wires=0), RY(0.5, wires=0), RZ(0.5, wires=0), PhaseShift(0.5, wires=0), U1(0.5, wires=0), U2(0.5, 0.5, wires=0), U3(0.5, 0.5, 0.5, wires=0), Rot(0.5, 0.5, 0.5, wires=0)]:
        assert op.resource_params == {}

def test_qsc_r1_has_decomposition_false_s4_61():
    assert RX.has_decomposition is False
    assert RY.has_decomposition is False
    assert RZ.has_decomposition is False

def test_qsc_r1_rz_to_ps_decomp_global_phase_s4_62():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    phi = 0.6
    cap = []
    orig_PS = qp.PhaseShift
    orig_GP = qp.GlobalPhase

    def fake_PS(*a, **k):
        op = orig_PS(*a, **k)
        cap.append(('PS', op))
        return op

    def fake_GP(*a, **k):
        op = orig_GP(*a, **k)
        cap.append(('GP', op))
        return op
    mod.qp.PhaseShift = fake_PS
    mod.qp.GlobalPhase = fake_GP
    try:
        mod._rz_to_ps(phi, wires=[0])
    finally:
        mod.qp.PhaseShift = orig_PS
        mod.qp.GlobalPhase = orig_GP
    gp_ops = [c[1] for c in cap if c[0] == 'GP']
    assert len(gp_ops) == 1
    np.testing.assert_allclose(gp_ops[0].data[0], phi / 2, rtol=1e-12)

def test_qsc_r1_phaseshift_to_rz_gp_global_phase_s4_63():
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    phi = 0.6
    cap = []
    orig_RZ = qp.RZ
    orig_GP = qp.GlobalPhase

    def fake_RZ(*a, **k):
        op = orig_RZ(*a, **k)
        cap.append(('RZ', op))
        return op

    def fake_GP(*a, **k):
        op = orig_GP(*a, **k)
        cap.append(('GP', op))
        return op
    mod.qp.RZ = fake_RZ
    mod.qp.GlobalPhase = fake_GP
    try:
        mod._phaseshift_to_rz_gp(phi, wires=[0])
    finally:
        mod.qp.RZ = orig_RZ
        mod.qp.GlobalPhase = orig_GP
    gp_ops = [c[1] for c in cap if c[0] == 'GP']
    assert len(gp_ops) == 1
    np.testing.assert_allclose(gp_ops[0].data[0], -phi / 2, rtol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def test_qsc_r2_rx_compute_matrix_complex_phase_nonzero_imag_s5_1():
    """L144 `c = (1 + 0j) * c` must produce a complex dtype with nonzero imaginary
    part when theta is a non-trivial real angle (the imaginary part comes from
    the -1j*s off-diagonal, but c itself must be complex-typed)."""
    theta = 0.37
    M = RX.compute_matrix(theta)
    assert M.shape == (2, 2)
    assert np.iscomplexobj(M)
    c_expected = np.cos(theta / 2)
    assert M[0, 0] == pytest.approx(c_expected, abs=1e-12)
    assert M[1, 1] == pytest.approx(c_expected, abs=1e-12)
    assert M[0, 0].imag == pytest.approx(0.0, abs=1e-12)
    s_expected = np.sin(theta / 2)
    assert M[0, 1] == pytest.approx(-1j * s_expected, abs=1e-12)
    assert M[1, 0] == pytest.approx(-1j * s_expected, abs=1e-12)
    assert abs(M[0, 1].imag) > 0.001
    np.testing.assert_allclose(M @ M.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rx_compute_matrix_batched_complex_phase_s5_2():
    """Batched theta: L144 must be exercised with a vector of non-trivial angles."""
    thetas = np.array([0.37, 0.73, 1.11, 2.5])
    M = RX.compute_matrix(thetas)
    assert M.shape == (4, 2, 2)
    assert np.iscomplexobj(M)
    for i, t in enumerate(thetas):
        c = np.cos(t / 2)
        s = np.sin(t / 2)
        ref = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
        np.testing.assert_allclose(M[i], ref, rtol=1e-09, atol=1e-12)
    assert np.max(np.abs(M[:, 0, 1].imag)) > 0.001

def test_qsc_r2_ry_compute_matrix_complex_phase_nonzero_imag_s5_3():
    """L348/L349 `c = (1+0j)*c`, `s = (1+0j)*s` must produce complex-typed
    real-valued entries with nonzero imaginary part in the off-diagonal."""
    theta = 0.73
    M = RY.compute_matrix(theta)
    assert M.shape == (2, 2)
    assert np.iscomplexobj(M)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([[c, -s], [s, c]], dtype=complex)
    np.testing.assert_allclose(M, ref, rtol=1e-09, atol=1e-12)
    assert M[0, 0].imag == pytest.approx(0.0, abs=1e-12)
    assert M[0, 1].imag == pytest.approx(0.0, abs=1e-12)
    assert abs(M[0, 1].real) > 0.001
    np.testing.assert_allclose(M @ M.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_ry_compute_matrix_batched_complex_phase_s5_4():
    thetas = np.array([0.37, 0.73, 1.11, 2.5])
    M = RY.compute_matrix(thetas)
    assert M.shape == (4, 2, 2)
    assert np.iscomplexobj(M)
    for i, t in enumerate(thetas):
        c = np.cos(t / 2)
        s = np.sin(t / 2)
        ref = np.array([[c, -s], [s, c]], dtype=complex)
        np.testing.assert_allclose(M[i], ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_complex_phase_s5_5():
    """L554/L557: RZ.compute_matrix must produce a diagonal with complex phases
    exp(-i theta/2), exp(+i theta/2) with nonzero imaginary parts."""
    theta = 0.37
    M = RZ.compute_matrix(theta)
    assert M.shape == (2, 2)
    assert np.iscomplexobj(M)
    p = np.exp(-0.5j * theta)
    q = np.exp(0.5j * theta)
    assert M[0, 0] == pytest.approx(p, abs=1e-12)
    assert M[1, 1] == pytest.approx(q, abs=1e-12)
    assert M[0, 1] == pytest.approx(0.0, abs=1e-12)
    assert M[1, 0] == pytest.approx(0.0, abs=1e-12)
    assert abs(M[0, 0].imag) > 0.001
    assert abs(M[1, 1].imag) > 0.001
    assert M[1, 1] == pytest.approx(np.conj(M[0, 0]), abs=1e-12)

def test_qsc_r2_rz_compute_matrix_batched_complex_phase_s5_6():
    thetas = np.array([0.37, 0.73, 1.11, 2.5])
    M = RZ.compute_matrix(thetas)
    assert M.shape == (4, 2, 2)
    assert np.iscomplexobj(M)
    for i, t in enumerate(thetas):
        p = np.exp(-0.5j * t)
        q = np.exp(0.5j * t)
        ref = np.diag([p, q])
        np.testing.assert_allclose(M[i], ref, rtol=1e-09, atol=1e-12)
    assert np.max(np.abs(M[:, 0, 0].imag)) > 0.001

def test_qsc_r2_rz_compute_eigvals_complex_phase_s5_7():
    """L604/L605: RZ.compute_eigvals must return [exp(-i theta/2), exp(+i theta/2)]
    with nonzero imaginary parts."""
    theta = 0.37
    ev = RZ.compute_eigvals(theta)
    assert ev.shape == (2,)
    assert np.iscomplexobj(ev)
    p = np.exp(-0.5j * theta)
    assert ev[0] == pytest.approx(p, abs=1e-12)
    assert ev[1] == pytest.approx(np.conj(p), abs=1e-12)
    assert abs(ev[0].imag) > 0.001
    assert abs(ev[1].imag) > 0.001

def test_qsc_r2_rz_compute_eigvals_batched_complex_phase_s5_8():
    thetas = np.array([0.37, 0.73, 1.11, 2.5])
    ev = RZ.compute_eigvals(thetas)
    assert ev.shape == (4, 2)
    assert np.iscomplexobj(ev)
    for i, t in enumerate(thetas):
        p = np.exp(-0.5j * t)
        np.testing.assert_allclose(ev[i], [p, np.conj(p)], rtol=1e-09, atol=1e-12)
    assert np.max(np.abs(ev[:, 0].imag)) > 0.001

def test_qsc_r2_phaseshift_compute_matrix_complex_phase_s5_9():
    """L827: PhaseShift.compute_matrix must produce diag(1, exp(i phi)) with
    nonzero imaginary part in the second diagonal entry."""
    phi = 0.73
    M = PhaseShift.compute_matrix(phi)
    assert M.shape == (2, 2)
    assert np.iscomplexobj(M)
    p = np.exp(1j * phi)
    assert M[0, 0] == pytest.approx(1.0 + 0j, abs=1e-12)
    assert M[1, 1] == pytest.approx(p, abs=1e-12)
    assert M[0, 1] == pytest.approx(0.0, abs=1e-12)
    assert M[1, 0] == pytest.approx(0.0, abs=1e-12)
    assert abs(M[1, 1].imag) > 0.001

def test_qsc_r2_phaseshift_compute_matrix_batched_complex_phase_s5_10():
    phis = np.array([0.37, 0.73, 1.11, 2.5])
    M = PhaseShift.compute_matrix(phis)
    assert M.shape == (4, 2, 2)
    assert np.iscomplexobj(M)
    for i, p in enumerate(phis):
        ref = np.diag([1.0 + 0j, np.exp(1j * p)])
        np.testing.assert_allclose(M[i], ref, rtol=1e-09, atol=1e-12)
    assert np.max(np.abs(M[:, 1, 1].imag)) > 0.001

def test_qsc_r2_phaseshift_compute_eigvals_complex_phase_s5_11():
    """L872: PhaseShift.compute_eigvals must return [1, exp(i phi)] with nonzero
    imaginary part in the second entry."""
    phi = 0.73
    ev = PhaseShift.compute_eigvals(phi)
    assert ev.shape == (2,)
    assert np.iscomplexobj(ev)
    assert ev[0] == pytest.approx(1.0 + 0j, abs=1e-12)
    assert ev[1] == pytest.approx(np.exp(1j * phi), abs=1e-12)
    assert abs(ev[1].imag) > 0.001

def test_qsc_r2_phaseshift_compute_eigvals_batched_complex_phase_s5_12():
    phis = np.array([0.37, 0.73, 1.11, 2.5])
    ev = PhaseShift.compute_eigvals(phis)
    assert ev.shape == (4, 2)
    assert np.iscomplexobj(ev)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(ev[i], [1.0 + 0j, np.exp(1j * p)], rtol=1e-09, atol=1e-12)
    assert np.max(np.abs(ev[:, 1].imag)) > 0.001

def test_qsc_r2_rot_compute_matrix_exact_complex_entries_s5_13():
    """Rot.compute_matrix must produce the exact textbook complex matrix with
    nonzero imaginary parts in all four entries for generic angles."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    M = Rot.compute_matrix(phi, theta, omega)
    assert M.shape == (2, 2)
    assert np.iscomplexobj(M)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    np.testing.assert_allclose(M, ref, rtol=1e-09, atol=1e-12)
    assert np.min(np.abs(M.imag)) > 0.001
    np.testing.assert_allclose(M @ M.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rot_compute_matrix_batched_s5_14():
    phis = np.array([0.37, 0.73])
    thetas = np.array([1.11, 2.5])
    omegas = np.array([0.5, 1.7])
    M = Rot.compute_matrix(phis, thetas, omegas)
    assert M.shape == (2, 2, 2)
    for i in range(2):
        c = np.cos(thetas[i] / 2)
        s = np.sin(thetas[i] / 2)
        ref = np.array([[np.exp(-0.5j * (phis[i] + omegas[i])) * c, -np.exp(0.5j * (phis[i] - omegas[i])) * s], [np.exp(-0.5j * (phis[i] - omegas[i])) * s, np.exp(0.5j * (phis[i] + omegas[i])) * c]])
        np.testing.assert_allclose(M[i], ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_u3_compute_matrix_exact_complex_entries_s5_15():
    """U3.compute_matrix must produce the exact textbook complex matrix with
    nonzero imaginary parts for generic angles."""
    theta, phi, delta = (0.37, 0.73, 1.11)
    M = U3.compute_matrix(theta, phi, delta)
    assert M.shape == (2, 2)
    assert np.iscomplexobj(M)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    np.testing.assert_allclose(M, ref, rtol=1e-09, atol=1e-12)
    assert abs(M[0, 1].imag) > 0.001
    assert abs(M[1, 0].imag) > 0.001
    np.testing.assert_allclose(M @ M.conj().T, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_u3_compute_matrix_batched_s5_16():
    thetas = np.array([0.37, 0.73])
    phis = np.array([1.11, 2.5])
    deltas = np.array([0.5, 1.7])
    M = U3.compute_matrix(thetas, phis, deltas)
    assert M.shape == (2, 2, 2)
    for i in range(2):
        c = np.cos(thetas[i] / 2)
        s = np.sin(thetas[i] / 2)
        ref = np.array([[c, -s * np.exp(1j * deltas[i])], [s * np.exp(1j * phis[i]), c * np.exp(1j * (phis[i] + deltas[i]))]])
        np.testing.assert_allclose(M[i], ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_u3_matches_u2_when_theta_pi_half_s5_17():
    """U3(pi/2, phi, delta) should equal U2(phi, delta) up to global phase."""
    phi, delta = (0.73, 1.11)
    M_u3 = U3.compute_matrix(np.pi / 2, phi, delta)
    M_u2 = U2.compute_matrix(phi, delta)
    np.testing.assert_allclose(M_u3, M_u2, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rx_ry_rz_adjoint_involution_s5_18():
    """Adjoint of each rotation must invert the matrix exactly."""
    for Op, theta in [(RX, 0.37), (RY, 0.73), (RZ, 1.11)]:
        M = Op.compute_matrix(theta)
        M_adj = Op.compute_matrix(-theta)
        np.testing.assert_allclose(M @ M_adj, np.eye(2), rtol=1e-09, atol=1e-12)
        np.testing.assert_allclose(M_adj, M.conj().T, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_adjoint_involution_s5_19():
    phi = 0.73
    M = PhaseShift.compute_matrix(phi)
    M_adj = PhaseShift.compute_matrix(-phi)
    np.testing.assert_allclose(M @ M_adj, np.eye(2), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(M_adj, M.conj().T, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rot_adjoint_involution_s5_20():
    phi, theta, omega = (0.37, 0.73, 1.11)
    M = Rot.compute_matrix(phi, theta, omega)
    M_adj = Rot.compute_matrix(-omega, -theta, -phi)
    np.testing.assert_allclose(M @ M_adj, np.eye(2), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(M_adj, M.conj().T, rtol=1e-09, atol=1e-12)

def test_qsc_r2_u3_adjoint_involution_s5_21():
    theta, phi, delta = (0.37, 0.73, 1.11)
    M = U3.compute_matrix(theta, phi, delta)
    new_delta = (np.pi - phi) % (2 * np.pi)
    new_phi = (np.pi - delta) % (2 * np.pi)
    M_adj = U3.compute_matrix(theta, new_phi, new_delta)
    np.testing.assert_allclose(M @ M_adj, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rx_action_on_plus_state_s5_22():
    """RX(theta) |+> must produce the exact expected superposition."""
    theta = 0.37
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    M = RX.compute_matrix(theta)
    out = M @ plus
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([(c - 1j * s) / np.sqrt(2), (c - 1j * s) / np.sqrt(2)])
    np.testing.assert_allclose(out, ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_ry_action_on_plus_i_state_s5_23():
    """RY(theta) |+i> must produce the exact expected superposition."""
    theta = 0.73
    plus_i = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    M = RY.compute_matrix(theta)
    out = M @ plus_i
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([(c - 1j * s) / np.sqrt(2), (s + 1j * c) / np.sqrt(2)])
    np.testing.assert_allclose(out, ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_action_on_plus_state_s5_24():
    """RZ(theta) |+> must produce the exact expected superposition with complex phases."""
    theta = 0.37
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    M = RZ.compute_matrix(theta)
    out = M @ plus
    ref = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)]) / np.sqrt(2)
    np.testing.assert_allclose(out, ref, rtol=1e-09, atol=1e-12)
    assert abs(out[0].imag) > 0.001
    assert abs(out[1].imag) > 0.001

def test_qsc_r2_phaseshift_action_on_plus_state_s5_25():
    phi = 0.73
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    M = PhaseShift.compute_matrix(phi)
    out = M @ plus
    ref = np.array([1.0 + 0j, np.exp(1j * phi)]) / np.sqrt(2)
    np.testing.assert_allclose(out, ref, rtol=1e-09, atol=1e-12)
    assert abs(out[1].imag) > 0.001

def test_qsc_r2_rot_action_on_plus_state_s5_26():
    phi, theta, omega = (0.37, 0.73, 1.11)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    M = Rot.compute_matrix(phi, theta, omega)
    out = M @ plus
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([(np.exp(-0.5j * (phi + omega)) * c - np.exp(0.5j * (phi - omega)) * s) / np.sqrt(2), (np.exp(-0.5j * (phi - omega)) * s + np.exp(0.5j * (phi + omega)) * c) / np.sqrt(2)])
    np.testing.assert_allclose(out, ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_u3_action_on_plus_state_s5_27():
    theta, phi, delta = (0.37, 0.73, 1.11)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    M = U3.compute_matrix(theta, phi, delta)
    out = M @ plus
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    ref = np.array([(c - s * np.exp(1j * delta)) / np.sqrt(2), (s * np.exp(1j * phi) + c * np.exp(1j * (phi + delta))) / np.sqrt(2)])
    np.testing.assert_allclose(out, ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_eigvals_match_matrix_diagonal_s5_28():
    """Differential cross-path: RZ.compute_eigvals must equal diag of RZ.compute_matrix."""
    for theta in [0.37, 0.73, 1.11, 2.5]:
        ev = RZ.compute_eigvals(theta)
        M = RZ.compute_matrix(theta)
        np.testing.assert_allclose(ev, np.diag(M), rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_eigvals_match_matrix_diagonal_s5_29():
    for phi in [0.37, 0.73, 1.11, 2.5]:
        ev = PhaseShift.compute_eigvals(phi)
        M = PhaseShift.compute_matrix(phi)
        np.testing.assert_allclose(ev, np.diag(M), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_eigvals_batched_match_matrix_diagonal_s5_30():
    thetas = np.array([0.37, 0.73, 1.11, 2.5])
    ev = RZ.compute_eigvals(thetas)
    M = RZ.compute_matrix(thetas)
    for i in range(len(thetas)):
        np.testing.assert_allclose(ev[i], np.diag(M[i]), rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_eigvals_batched_match_matrix_diagonal_s5_31():
    phis = np.array([0.37, 0.73, 1.11, 2.5])
    ev = PhaseShift.compute_eigvals(phis)
    M = PhaseShift.compute_matrix(phis)
    for i in range(len(phis)):
        np.testing.assert_allclose(ev[i], np.diag(M[i]), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rx_ry_rz_decomposition_undefined_s5_32():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_qsc_r2_can_replace_boundary_s5_33():
    assert _can_replace(0, 1e-12) is True
    assert _can_replace(0, 0.001) is False
    assert _can_replace(1.0, 1.0 + 1e-12) is True
    assert _can_replace(1.0, 1.0 + 0.001) is False

def test_qsc_r2_rx_simplify_identity_and_nonzero_s5_34():
    op = RX(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    op2 = RX(0.37, wires=0)
    simplified2 = op2.simplify()
    assert isinstance(simplified2, RX)
    assert simplified2.data[0] == pytest.approx(0.37, abs=1e-12)

def test_qsc_r2_ry_simplify_identity_and_nonzero_s5_35():
    op = RY(0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)
    op2 = RY(0.73, wires=0)
    s = op2.simplify()
    assert isinstance(s, RY)
    assert s.data[0] == pytest.approx(0.73, abs=1e-12)

def test_qsc_r2_rz_simplify_identity_and_nonzero_s5_36():
    op = RZ(0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)
    op2 = RZ(1.11, wires=0)
    s = op2.simplify()
    assert isinstance(s, RZ)
    assert s.data[0] == pytest.approx(1.11, abs=1e-12)

def test_qsc_r2_phaseshift_simplify_identity_and_nonzero_s5_37():
    op = PhaseShift(0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)
    op2 = PhaseShift(0.73, wires=0)
    s = op2.simplify()
    assert isinstance(s, PhaseShift)
    assert s.data[0] == pytest.approx(0.73, abs=1e-12)

def test_qsc_r2_rot_simplify_identity_s5_38():
    op = Rot(0.0, 0.0, 0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_qsc_r2_rot_simplify_to_ry_s5_39():
    op = Rot(0.0, 0.73, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, RY)
    assert s.data[0] == pytest.approx(0.73, abs=1e-12)

def test_qsc_r2_rot_simplify_to_rz_s5_40():
    op = Rot(0.37, 0.0, 0.73, wires=0)
    s = op.simplify()
    assert isinstance(s, RZ)
    assert s.data[0] == pytest.approx((0.37 + 0.73) % (4 * np.pi), abs=1e-12)

def test_qsc_r2_rot_simplify_to_rx_s5_41():
    op = Rot(np.pi / 2, 0.73, 7 * np.pi / 2, wires=0)
    s = op.simplify()
    assert isinstance(s, RX)
    assert s.data[0] == pytest.approx(0.73, abs=1e-12)

def test_qsc_r2_rot_simplify_to_hadamard_s5_42():
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Hadamard)

def test_qsc_r2_u1_simplify_identity_and_nonzero_s5_43():
    op = U1(0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)
    op2 = U1(0.73, wires=0)
    s = op2.simplify()
    assert isinstance(s, U1)
    assert s.data[0] == pytest.approx(0.73, abs=1e-12)

def test_qsc_r2_u2_simplify_identity_and_nonzero_s5_44():
    op = U2(0.0, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, RY)
    assert s.data[0] == pytest.approx(np.pi / 2, abs=1e-12)
    op2 = U2(0.73, 1.11, wires=0)
    s2 = op2.simplify()
    assert isinstance(s2, U2)

def test_qsc_r2_u3_simplify_identity_and_nonzero_s5_45():
    op = U3(0.0, 0.0, 0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)
    op2 = U3(0.37, 0.73, 1.11, wires=0)
    s2 = op2.simplify()
    assert isinstance(s2, U3)

def test_qsc_r2_u3_simplify_to_phaseshift_s5_46():
    op = U3(0.0, 0.73, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, PhaseShift)
    assert s.data[0] == pytest.approx(0.73, abs=1e-12)

def test_qsc_r2_u3_simplify_to_rx_s5_47():
    op = U3(0.37, 3 * np.pi / 2, np.pi / 2, wires=0)
    s = op.simplify()
    assert isinstance(s, RX)
    assert s.data[0] == pytest.approx(0.37, abs=1e-12)

def test_qsc_r2_u3_simplify_to_ry_s5_48():
    op = U3(0.37, 0.0, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, RY)
    assert s.data[0] == pytest.approx(0.37, abs=1e-12)

def test_qsc_r2_u1_compute_matrix_exact_s5_49():
    phi = 0.73
    M = U1.compute_matrix(phi)
    assert M.shape == (2, 2)
    assert np.iscomplexobj(M)
    ref = np.diag([1.0 + 0j, np.exp(1j * phi)])
    np.testing.assert_allclose(M, ref, rtol=1e-09, atol=1e-12)
    assert abs(M[1, 1].imag) > 0.001

def test_qsc_r2_u1_compute_matrix_batched_s5_50():
    phis = np.array([0.37, 0.73, 1.11])
    M = U1.compute_matrix(phis)
    assert M.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(M[i], np.diag([1.0 + 0j, np.exp(1j * p)]), rtol=1e-09, atol=1e-12)

def test_qsc_r2_u2_compute_matrix_exact_s5_51():
    phi, delta = (0.73, 1.11)
    M = U2.compute_matrix(phi, delta)
    assert M.shape == (2, 2)
    assert np.iscomplexobj(M)
    ref = np.array([[1.0 + 0j, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    np.testing.assert_allclose(M, ref, rtol=1e-09, atol=1e-12)
    assert abs(M[0, 1].imag) > 0.001
    assert abs(M[1, 0].imag) > 0.001

def test_qsc_r2_u2_compute_matrix_batched_s5_52():
    phis = np.array([0.37, 0.73])
    deltas = np.array([1.11, 2.5])
    M = U2.compute_matrix(phis, deltas)
    assert M.shape == (2, 2, 2)
    for i in range(2):
        ref = np.array([[1.0 + 0j, -np.exp(1j * deltas[i])], [np.exp(1j * phis[i]), np.exp(1j * (phis[i] + deltas[i]))]]) / np.sqrt(2)
        np.testing.assert_allclose(M[i], ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_u1_matches_phaseshift_s5_53():
    """U1(phi) == PhaseShift(phi) exactly."""
    phi = 0.73
    np.testing.assert_allclose(U1.compute_matrix(phi), PhaseShift.compute_matrix(phi), rtol=1e-09, atol=1e-12)

def test_qsc_r2_u2_adjoint_involution_s5_54():
    phi, delta = (0.73, 1.11)
    M = U2.compute_matrix(phi, delta)
    new_delta = (np.pi - phi) % (2 * np.pi)
    new_phi = (np.pi - delta) % (2 * np.pi)
    M_adj = U2.compute_matrix(new_phi, new_delta)
    np.testing.assert_allclose(M @ M_adj, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_u1_adjoint_involution_s5_55():
    phi = 0.73
    M = U1.compute_matrix(phi)
    M_adj = U1.compute_matrix(-phi)
    np.testing.assert_allclose(M @ M_adj, np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rx_sparse_matches_dense_s5_56():
    theta = 0.37
    M_dense = RX.compute_matrix(theta)
    M_sparse = RX.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(M_sparse, M_dense, rtol=1e-09, atol=1e-12)

def test_qsc_r2_ry_sparse_matches_dense_s5_57():
    theta = 0.73
    M_dense = RY.compute_matrix(theta)
    M_sparse = RY.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(M_sparse, M_dense, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_sparse_matches_dense_s5_58():
    theta = 1.11
    M_dense = RZ.compute_matrix(theta)
    M_sparse = RZ.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(M_sparse, M_dense, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rx_single_qubit_rot_angles_s5_59():
    op = RX(0.37, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    assert angles[0] == pytest.approx(np.pi / 2, abs=1e-12)
    assert angles[1] == pytest.approx(0.37, abs=1e-12)
    assert angles[2] == pytest.approx(-np.pi / 2, abs=1e-12)

def test_qsc_r2_ry_single_qubit_rot_angles_s5_60():
    op = RY(0.73, wires=0)
    angles = op.single_qubit_rot_angles()
    assert angles[0] == pytest.approx(0.0, abs=1e-12)
    assert angles[1] == pytest.approx(0.73, abs=1e-12)
    assert angles[2] == pytest.approx(0.0, abs=1e-12)

def test_qsc_r2_rz_single_qubit_rot_angles_s5_61():
    op = RZ(1.11, wires=0)
    angles = op.single_qubit_rot_angles()
    assert angles[0] == pytest.approx(1.11, abs=1e-12)
    assert angles[1] == pytest.approx(0.0, abs=1e-12)
    assert angles[2] == pytest.approx(0.0, abs=1e-12)

def test_qsc_r2_phaseshift_single_qubit_rot_angles_s5_62():
    op = PhaseShift(0.73, wires=0)
    angles = op.single_qubit_rot_angles()
    assert angles[0] == pytest.approx(0.73, abs=1e-12)
    assert angles[1] == pytest.approx(0.0, abs=1e-12)
    assert angles[2] == pytest.approx(0.0, abs=1e-12)

def test_qsc_r2_rot_single_qubit_rot_angles_s5_63():
    op = Rot(0.37, 0.73, 1.11, wires=0)
    angles = op.single_qubit_rot_angles()
    assert angles[0] == pytest.approx(0.37, abs=1e-12)
    assert angles[1] == pytest.approx(0.73, abs=1e-12)
    assert angles[2] == pytest.approx(1.11, abs=1e-12)

def test_qsc_r2_rx_generator_s5_64():
    op = RX(0.37, wires=0)
    gen = op.generator()
    M = qp.matrix(gen)
    np.testing.assert_allclose(M, -0.5 * np.array([[0, 1], [1, 0]], dtype=complex), rtol=1e-09, atol=1e-12)

def test_qsc_r2_ry_generator_s5_65():
    op = RY(0.73, wires=0)
    gen = op.generator()
    M = qp.matrix(gen)
    np.testing.assert_allclose(M, -0.5 * np.array([[0, -1j], [1j, 0]], dtype=complex), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_generator_s5_66():
    op = RZ(1.11, wires=0)
    gen = op.generator()
    M = qp.matrix(gen)
    np.testing.assert_allclose(M, -0.5 * np.array([[1, 0], [0, -1]], dtype=complex), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rx_pow_matches_matrix_power_s5_67():
    theta = 0.37
    z = 3
    op = RX(theta, wires=0)
    powed = op.pow(z)
    assert len(powed) == 1
    M_pow = qp.matrix(powed[0])
    M = RX.compute_matrix(theta)
    np.testing.assert_allclose(M_pow, np.linalg.matrix_power(M, z), rtol=1e-09, atol=1e-12)

def test_qsc_r2_ry_pow_matches_matrix_power_s5_68():
    theta = 0.73
    z = 2
    op = RY(theta, wires=0)
    powed = op.pow(z)
    M_pow = qp.matrix(powed[0])
    M = RY.compute_matrix(theta)
    np.testing.assert_allclose(M_pow, np.linalg.matrix_power(M, z), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_pow_matches_matrix_power_s5_69():
    theta = 1.11
    z = 3
    op = RZ(theta, wires=0)
    powed = op.pow(z)
    M_pow = qp.matrix(powed[0])
    M = RZ.compute_matrix(theta)
    np.testing.assert_allclose(M_pow, np.linalg.matrix_power(M, z), rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_pow_matches_matrix_power_s5_70():
    phi = 0.73
    z = 2
    op = PhaseShift(phi, wires=0)
    powed = op.pow(z)
    M_pow = qp.matrix(powed[0])
    M = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(M_pow, np.linalg.matrix_power(M, z), rtol=1e-09, atol=1e-12)

def test_qsc_r2_rx_adjoint_matches_conjugate_transpose_s5_71():
    theta = 0.37
    op = RX(theta, wires=0)
    adj = op.adjoint()
    M_adj = qp.matrix(adj)
    M = RX.compute_matrix(theta)
    np.testing.assert_allclose(M_adj, M.conj().T, rtol=1e-09, atol=1e-12)

def test_qsc_r2_ry_adjoint_matches_conjugate_transpose_s5_72():
    theta = 0.73
    op = RY(theta, wires=0)
    adj = op.adjoint()
    M_adj = qp.matrix(adj)
    M = RY.compute_matrix(theta)
    np.testing.assert_allclose(M_adj, M.conj().T, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_adjoint_matches_conjugate_transpose_s5_73():
    theta = 1.11
    op = RZ(theta, wires=0)
    adj = op.adjoint()
    M_adj = qp.matrix(adj)
    M = RZ.compute_matrix(theta)
    np.testing.assert_allclose(M_adj, M.conj().T, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_adjoint_matches_conjugate_transpose_s5_74():
    phi = 0.73
    op = PhaseShift(phi, wires=0)
    adj = op.adjoint()
    M_adj = qp.matrix(adj)
    M = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(M_adj, M.conj().T, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rot_adjoint_matches_conjugate_transpose_s5_75():
    phi, theta, omega = (0.37, 0.73, 1.11)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    M_adj = qp.matrix(adj)
    M = Rot.compute_matrix(phi, theta, omega)
    np.testing.assert_allclose(M_adj, M.conj().T, rtol=1e-09, atol=1e-12)

def test_qsc_r2_u3_adjoint_matches_conjugate_transpose_s5_76():
    theta, phi, delta = (0.37, 0.73, 1.11)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    M_adj = qp.matrix(adj)
    M = U3.compute_matrix(theta, phi, delta)
    np.testing.assert_allclose(M_adj, M.conj().T, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rx_controlled_matches_crx_s5_77():
    theta = 0.37
    op = RX(theta, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.CRX)
    M = qp.matrix(ctrl)
    M_ref = np.eye(4, dtype=complex)
    M_ref[2:, 2:] = RX.compute_matrix(theta)
    np.testing.assert_allclose(M, M_ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_ry_controlled_matches_cry_s5_78():
    theta = 0.73
    op = RY(theta, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.CRY)
    M = qp.matrix(ctrl)
    M_ref = np.eye(4, dtype=complex)
    M_ref[2:, 2:] = RY.compute_matrix(theta)
    np.testing.assert_allclose(M, M_ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rz_controlled_matches_crz_s5_79():
    theta = 1.11
    op = RZ(theta, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.CRZ)
    M = qp.matrix(ctrl)
    M_ref = np.eye(4, dtype=complex)
    M_ref[2:, 2:] = RZ.compute_matrix(theta)
    np.testing.assert_allclose(M, M_ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_controlled_matches_cphaseshift_s5_80():
    phi = 0.73
    op = PhaseShift(phi, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.ControlledPhaseShift)
    M = qp.matrix(ctrl)
    M_ref = np.eye(4, dtype=complex)
    M_ref[3, 3] = np.exp(1j * phi)
    np.testing.assert_allclose(M, M_ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rx_ry_noncommuting_s5_81():
    """RX and RY do not commute for generic angles."""
    theta_x = 0.37
    theta_y = 0.73
    Mx = RX.compute_matrix(theta_x)
    My = RY.compute_matrix(theta_y)
    comm = Mx @ My - My @ Mx
    assert np.linalg.norm(comm) > 0.001

def test_qsc_r2_rz_phaseshift_commute_up_to_global_phase_s5_82():
    """RZ and PhaseShift commute (both diagonal)."""
    phi1 = 0.37
    phi2 = 0.73
    M1 = RZ.compute_matrix(phi1)
    M2 = PhaseShift.compute_matrix(phi2)
    comm = M1 @ M2 - M2 @ M1
    np.testing.assert_allclose(comm, np.zeros((2, 2), dtype=complex), rtol=1e-09, atol=1e-12)

def test_qsc_r2_phaseshift_label_s5_83():
    op = PhaseShift(0.73, wires=0)
    label = op.label()
    assert 'Rϕ' in label

def test_qsc_r2_u1_decomposition_matches_matrix_s5_84():
    phi = 0.73
    decomp = U1.compute_decomposition(phi, wires=0)
    M = np.eye(2, dtype=complex)
    for op in decomp:
        M = M @ qp.matrix(op)
    M_ref = U1.compute_matrix(phi)
    np.testing.assert_allclose(M, M_ref, rtol=1e-09, atol=1e-12)

# === Segment 6 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def _apply_decomp(decomp):
    """Compose a decomposition list into a single matrix.

    PennyLane's ``compute_decomposition`` returns ops in *application order*
    (first element applied first to the state), so the total unitary is the
    product in reverse list order.
    """
    M = np.eye(2, dtype=complex)
    for op in decomp:
        M = qp.matrix(op) @ M
    return M

def test_qsc_r2_rz_phaseshift_relation_s6_1():
    """RZ(phi) == PhaseShift(phi) * GlobalPhase(-phi/2) up to global phase.

    Equivalently, RZ(phi) and PhaseShift(phi) differ by a global phase
    exp(-i phi/2).  We avoid dividing by zero entries of PhaseShift by
    comparing M_rz against expected * M_ps directly.
    """
    phi = 0.73
    M_rz = RZ.compute_matrix(phi)
    M_ps = PhaseShift.compute_matrix(phi)
    expected = np.exp(-0.5j * phi)
    np.testing.assert_allclose(M_rz, expected * M_ps, rtol=1e-09, atol=1e-12)

def test_qsc_r2_u2_decomposition_matches_matrix_s6_2():
    phi, delta = (0.73, 1.11)
    decomp = U2.compute_decomposition(phi, delta, wires=0)
    M = _apply_decomp(decomp)
    M_ref = U2.compute_matrix(phi, delta)
    np.testing.assert_allclose(M, M_ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_u3_decomposition_matches_matrix_s6_3():
    theta, phi, delta = (0.37, 0.73, 1.11)
    decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
    M = _apply_decomp(decomp)
    M_ref = U3.compute_matrix(theta, phi, delta)
    np.testing.assert_allclose(M, M_ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rot_decomposition_matches_matrix_s6_4():
    phi, theta, omega = (0.37, 0.73, 1.11)
    decomp = Rot.compute_decomposition(phi, theta, omega, wires=0)
    M = _apply_decomp(decomp)
    M_ref = Rot.compute_matrix(phi, theta, omega)
    np.testing.assert_allclose(M, M_ref, rtol=1e-09, atol=1e-12)

def test_qsc_rx_compute_matrix_nontrivial_phase_s6_5():
    """RX.compute_matrix must produce a genuinely complex off-diagonal
    (nonzero imaginary part) for a non-trivial angle."""
    theta = 0.7
    M = RX.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert abs(M[0, 1].imag) > 0.001
    assert abs(M[1, 0].imag) > 0.001
    assert abs(M[0, 0].imag) < 1e-12
    assert abs(M[1, 1].imag) < 1e-12

def test_qsc_rz_compute_matrix_nontrivial_phase_s6_6():
    """RZ.compute_matrix must produce a genuinely complex diagonal
    (nonzero imaginary part) for a non-trivial angle."""
    theta = 0.7
    M = RZ.compute_matrix(theta)
    p = np.exp(-0.5j * theta)
    expected = np.array([[p, 0], [0, np.conj(p)]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert abs(M[0, 0].imag) > 0.001
    assert abs(M[1, 1].imag) > 0.001
    np.testing.assert_allclose(M[1, 1], np.conj(M[0, 0]), rtol=1e-12, atol=1e-12)

def test_qsc_rz_compute_eigvals_nontrivial_phase_s6_7():
    """RZ.compute_eigvals must produce genuinely complex eigenvalues."""
    theta = 0.7
    ev = RZ.compute_eigvals(theta)
    p = np.exp(-0.5j * theta)
    expected = np.array([p, np.conj(p)], dtype=complex)
    np.testing.assert_allclose(ev, expected, rtol=1e-12, atol=1e-12)
    assert abs(ev[0].imag) > 0.001
    assert abs(ev[1].imag) > 0.001
    np.testing.assert_allclose(ev[1], np.conj(ev[0]), rtol=1e-12, atol=1e-12)

def test_qsc_phaseshift_compute_matrix_nontrivial_phase_s6_8():
    """PhaseShift.compute_matrix must produce a genuinely complex phase."""
    phi = 0.7
    M = PhaseShift.compute_matrix(phi)
    p = np.exp(1j * phi)
    expected = np.array([[1, 0], [0, p]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert abs(M[1, 1].imag) > 0.001
    assert abs(M[0, 0].imag) < 1e-12

def test_qsc_phaseshift_compute_eigvals_nontrivial_phase_s6_9():
    """PhaseShift.compute_eigvals must produce a genuinely complex phase."""
    phi = 0.7
    ev = PhaseShift.compute_eigvals(phi)
    p = np.exp(1j * phi)
    expected = np.array([1, p], dtype=complex)
    np.testing.assert_allclose(ev, expected, rtol=1e-12, atol=1e-12)
    assert abs(ev[1].imag) > 0.001
    assert abs(ev[0].imag) < 1e-12
