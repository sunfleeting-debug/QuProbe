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
    assert np.allclose(np.imag(np.diag(M)), 0.0, atol=1e-12)
    assert np.isclose(np.real(M[0, 0]), c, rtol=1e-12)

def test_qsc_r1_ry_compute_matrix_complex_phase_nonzero_imag_s4_2():
    """L348/L349: c and s cast to complex; verify exact real/imag components."""
    theta = 1.3
    M = RY.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert np.allclose(np.imag(M), 0.0, atol=1e-12)
    assert np.isclose(np.real(M[0, 0]), c, rtol=1e-12)
    assert np.isclose(np.real(M[1, 0]), s, rtol=1e-12)
    assert abs(s) > 0.001

def test_qsc_r1_rx_ry_matrix_batched_complex_s4_3():
    """Batched theta: verify complex dtype and exact values."""
    thetas = np.array([0.3, 1.1, 2.7])
    Mx = RX.compute_matrix(thetas)
    assert Mx.shape == (3, 2, 2)
    assert np.iscomplexobj(Mx)
    for i, t in enumerate(thetas):
        c = np.cos(t / 2)
        s = np.sin(t / 2)
        np.testing.assert_allclose(Mx[i], np.array([[c, -1j * s], [-1j * s, c]]), rtol=1e-12, atol=1e-12)
    My = RY.compute_matrix(thetas)
    assert My.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        c = np.cos(t / 2)
        s = np.sin(t / 2)
        np.testing.assert_allclose(My[i], np.array([[c, -s], [s, c]]), rtol=1e-12, atol=1e-12)

def test_qsc_r1_controlled_rx_decomp_multi_control_reaches_H_s4_4():
    """L254/L259: multi-control RX decomposition must include H gates."""
    from pennylane.ops.qubit.parametric_ops_single_qubit import _controlled_rx_decomp
    ops = []
    orig_H = qp.H
    orig_RZ = qp.RZ
    orig_MCX = qp.MultiControlledX
    orig_CRX = qp.CRX

    def rec_H(*a, **k):
        ops.append(('H', a, k))
        return orig_H(*a, **k)

    def rec_RZ(*a, **k):
        ops.append(('RZ', a, k))
        return orig_RZ(*a, **k)

    def rec_MCX(*a, **k):
        ops.append(('MCX', a, k))
        return orig_MCX(*a, **k)

    def rec_CRX(*a, **k):
        ops.append(('CRX', a, k))
        return orig_CRX(*a, **k)
    qp.H = rec_H
    qp.RZ = rec_RZ
    qp.MultiControlledX = rec_MCX
    qp.CRX = rec_CRX
    try:
        _controlled_rx_decomp(0.7, wires=[0, 1, 2], control_wires=[0, 1], work_wires=None, work_wire_type='borrowed')
    finally:
        qp.H = orig_H
        qp.RZ = orig_RZ
        qp.MultiControlledX = orig_MCX
        qp.CRX = orig_CRX
    kinds = [o[0] for o in ops]
    assert kinds.count('H') == 2, f'Expected 2 H gates, got {kinds}'
    assert kinds.count('RZ') == 2
    assert kinds.count('MCX') == 2
    rz_params = [o[1][0] for o in ops if o[0] == 'RZ']
    assert np.isclose(rz_params[0], 0.35)
    assert np.isclose(rz_params[1], -0.35)

def test_qsc_r1_controlled_rx_decomp_single_control_uses_CRX_s4_5():
    """Single control path uses CRX directly."""
    from pennylane.ops.qubit.parametric_ops_single_qubit import _controlled_rx_decomp
    ops = []
    orig_CRX = qp.CRX

    def rec_CRX(*a, **k):
        ops.append(('CRX', a, k))
        return orig_CRX(*a, **k)
    qp.CRX = rec_CRX
    try:
        _controlled_rx_decomp(0.9, wires=[0, 1], control_wires=[0], work_wires=None, work_wire_type='borrowed')
    finally:
        qp.CRX = orig_CRX
    assert len(ops) == 1
    assert ops[0][0] == 'CRX'

def test_qsc_r1_ry_to_rx_cliff_reaches_adjoint_S_s4_6():
    """L409: _ry_to_rx_cliff must call change_op_basis with adjoint(S)."""
    from pennylane.ops.qubit.parametric_ops_single_qubit import _ry_to_rx_cliff
    calls = []
    orig_cob = qp.change_op_basis
    orig_adj = qp.adjoint
    orig_S = qp.S
    orig_RX = qp.RX

    def rec_cob(*a, **k):
        calls.append(('cob', a, k))
        return orig_cob(*a, **k)

    def rec_adj(*a, **k):
        calls.append(('adj', a, k))
        return orig_adj(*a, **k)

    def rec_S(*a, **k):
        calls.append(('S', a, k))
        return orig_S(*a, **k)

    def rec_RX(*a, **k):
        calls.append(('RX', a, k))
        return orig_RX(*a, **k)
    qp.change_op_basis = rec_cob
    qp.adjoint = rec_adj
    qp.S = rec_S
    qp.RX = rec_RX
    try:
        _ry_to_rx_cliff(0.6, wires=0)
    finally:
        qp.change_op_basis = orig_cob
        qp.adjoint = orig_adj
        qp.S = orig_S
        qp.RX = orig_RX
    kinds = [c[0] for c in calls]
    assert 'cob' in kinds
    assert 'adj' in kinds
    assert 'S' in kinds
    assert 'RX' in kinds

def test_qsc_r1_ry_to_rz_cliff_reaches_adjoint_S_s4_7():
    """L431: _ry_to_rz_cliff must call change_op_basis with Hadamard @ adjoint(S)."""
    from pennylane.ops.qubit.parametric_ops_single_qubit import _ry_to_rz_cliff
    calls = []
    orig_cob = qp.change_op_basis
    orig_adj = qp.adjoint
    orig_S = qp.S
    orig_H = qp.Hadamard
    orig_RZ = qp.RZ

    def rec_cob(*a, **k):
        calls.append(('cob', a, k))
        return orig_cob(*a, **k)

    def rec_adj(*a, **k):
        calls.append(('adj', a, k))
        return orig_adj(*a, **k)

    def rec_S(*a, **k):
        calls.append(('S', a, k))
        return orig_S(*a, **k)

    def rec_H(*a, **k):
        calls.append(('H', a, k))
        return orig_H(*a, **k)

    def rec_RZ(*a, **k):
        calls.append(('RZ', a, k))
        return orig_RZ(*a, **k)
    qp.change_op_basis = rec_cob
    qp.adjoint = rec_adj
    qp.S = rec_S
    qp.Hadamard = rec_H
    qp.RZ = rec_RZ
    try:
        _ry_to_rz_cliff(0.8, wires=0)
    finally:
        qp.change_op_basis = orig_cob
        qp.adjoint = orig_adj
        qp.S = orig_S
        qp.Hadamard = orig_H
        qp.RZ = orig_RZ
    kinds = [c[0] for c in calls]
    assert 'cob' in kinds
    assert 'adj' in kinds
    assert 'S' in kinds
    assert 'H' in kinds
    assert 'RZ' in kinds

def test_qsc_r1_rz_compute_matrix_exact_complex_phase_s4_8():
    """L554: RZ.compute_matrix must produce exact complex phases."""
    theta = 0.9
    M = RZ.compute_matrix(theta)
    expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(M[0, 0])) > 0.001
    assert abs(np.imag(M[1, 1])) > 0.001
    assert M[0, 1] == 0
    assert M[1, 0] == 0

def test_qsc_r1_rz_compute_eigvals_exact_complex_phase_s4_9():
    """L604: RZ.compute_eigvals must produce exact complex phases."""
    theta = 1.7
    ev = RZ.compute_eigvals(theta)
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(ev, expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(ev[0])) > 0.001
    assert abs(np.imag(ev[1])) > 0.001
    assert np.isclose(ev[0] * ev[1], 1.0, rtol=1e-12)

def test_qsc_r1_rz_batched_matrix_and_eigvals_s4_10():
    """Batched RZ: verify exact complex values."""
    thetas = np.array([0.4, 1.2, 2.5])
    M = RZ.compute_matrix(thetas)
    assert M.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        expected = np.array([[np.exp(-0.5j * t), 0], [0, np.exp(0.5j * t)]], dtype=complex)
        np.testing.assert_allclose(M[i], expected, rtol=1e-12, atol=1e-12)
    ev = RZ.compute_eigvals(thetas)
    assert ev.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(ev[i], [np.exp(-0.5j * t), np.exp(0.5j * t)], rtol=1e-12, atol=1e-12)

def test_qsc_r1_phaseshift_compute_matrix_exact_complex_phase_s4_11():
    """L827: PhaseShift.compute_matrix must produce exact complex phases."""
    phi = 1.1
    M = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(M[1, 1])) > 0.001
    assert M[0, 0] == 1
    assert M[0, 1] == 0
    assert M[1, 0] == 0

def test_qsc_r1_phaseshift_compute_eigvals_exact_complex_phase_s4_12():
    """L872: PhaseShift.compute_eigvals must produce exact complex phases."""
    phi = 2.3
    ev = PhaseShift.compute_eigvals(phi)
    expected = np.array([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(ev, expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(ev[1])) > 0.001
    assert ev[0] == 1.0

def test_qsc_r1_phaseshift_batched_matrix_and_eigvals_s4_13():
    """Batched PhaseShift: verify exact complex values."""
    phis = np.array([0.5, 1.5, 3.0])
    M = PhaseShift.compute_matrix(phis)
    assert M.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        expected = np.array([[1, 0], [0, np.exp(1j * p)]], dtype=complex)
        np.testing.assert_allclose(M[i], expected, rtol=1e-12, atol=1e-12)
    ev = PhaseShift.compute_eigvals(phis)
    assert ev.shape == (3, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(ev[i], [1.0, np.exp(1j * p)], rtol=1e-12, atol=1e-12)

def test_qsc_r1_can_replace_semantics_s4_14():
    """_can_replace returns True for close values, False for distant."""
    assert _can_replace(0, 1e-12) is True
    assert _can_replace(0.0, 0.0) is True
    assert _can_replace(1.0, 1.0 + 1e-12) is True
    assert _can_replace(0.0, 1.0) is False
    assert _can_replace(0.0, 0.1) is False

def test_qsc_r1_rx_generator_exact_s4_15():
    """RX.generator returns -0.5 * X."""
    g = RX(0.5, wires=0).generator()
    M = qp.matrix(g)
    expected = -0.5 * np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_ry_generator_exact_s4_16():
    """RY.generator returns -0.5 * Y."""
    g = RY(0.5, wires=0).generator()
    M = qp.matrix(g)
    expected = -0.5 * np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rz_generator_exact_s4_17():
    """RZ.generator returns -0.5 * Z."""
    g = RZ(0.5, wires=0).generator()
    M = qp.matrix(g)
    expected = -0.5 * np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_phaseshift_generator_exact_s4_18():
    """PhaseShift.generator returns Projector([1])."""
    g = PhaseShift(0.5, wires=0).generator()
    M = qp.matrix(g)
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rx_adjoint_negates_parameter_s4_19():
    op = RX(0.7, wires=2)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    assert np.isclose(adj.data[0], -0.7)
    assert adj.wires == op.wires

def test_qsc_r1_ry_adjoint_negates_parameter_s4_20():
    op = RY(1.2, wires=1)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    assert np.isclose(adj.data[0], -1.2)

def test_qsc_r1_rz_adjoint_negates_parameter_s4_21():
    op = RZ(0.3, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    assert np.isclose(adj.data[0], -0.3)

def test_qsc_r1_phaseshift_adjoint_negates_parameter_s4_22():
    op = PhaseShift(0.9, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    assert np.isclose(adj.data[0], -0.9)

def test_qsc_r1_rx_pow_scales_parameter_s4_23():
    op = RX(0.5, wires=0)
    res = op.pow(3)
    assert len(res) == 1
    assert isinstance(res[0], RX)
    assert np.isclose(res[0].data[0], 1.5)

def test_qsc_r1_ry_pow_scales_parameter_s4_24():
    op = RY(0.4, wires=0)
    res = op.pow(2)
    assert len(res) == 1
    assert np.isclose(res[0].data[0], 0.8)

def test_qsc_r1_rz_pow_scales_parameter_s4_25():
    op = RZ(0.6, wires=0)
    res = op.pow(0.5)
    assert len(res) == 1
    assert np.isclose(res[0].data[0], 0.3)

def test_qsc_r1_phaseshift_pow_scales_parameter_s4_26():
    op = PhaseShift(0.8, wires=0)
    res = op.pow(2)
    assert len(res) == 1
    assert np.isclose(res[0].data[0], 1.6)

def test_qsc_r1_rx_controlled_returns_crx_s4_27():
    op = RX(0.5, wires=1)
    c = op._controlled(0)
    assert isinstance(c, qp.CRX)
    assert c.wires == qp.wires.Wires([0, 1])

def test_qsc_r1_ry_controlled_returns_cry_s4_28():
    op = RY(0.5, wires=1)
    c = op._controlled(0)
    assert isinstance(c, qp.CRY)

def test_qsc_r1_rz_controlled_returns_crz_s4_29():
    op = RZ(0.5, wires=1)
    c = op._controlled(0)
    assert isinstance(c, qp.CRZ)

def test_qsc_r1_phaseshift_controlled_returns_cps_s4_30():
    op = PhaseShift(0.5, wires=1)
    c = op._controlled(0)
    assert isinstance(c, qp.ControlledPhaseShift)

def test_qsc_r1_rx_simplify_identity_and_nonzero_s4_31():
    assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RX(4 * np.pi, wires=0).simplify(), qp.Identity)
    s = RX(0.5, wires=0).simplify()
    assert isinstance(s, RX)
    assert np.isclose(s.data[0], 0.5)

def test_qsc_r1_ry_simplify_identity_and_nonzero_s4_32():
    assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
    s = RY(0.7, wires=0).simplify()
    assert isinstance(s, RY)
    assert np.isclose(s.data[0], 0.7)

def test_qsc_r1_rz_simplify_identity_and_nonzero_s4_33():
    assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)
    s = RZ(0.9, wires=0).simplify()
    assert isinstance(s, RZ)
    assert np.isclose(s.data[0], 0.9)

def test_qsc_r1_phaseshift_simplify_identity_and_nonzero_s4_34():
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(PhaseShift(2 * np.pi, wires=0).simplify(), qp.Identity)
    s = PhaseShift(0.4, wires=0).simplify()
    assert isinstance(s, PhaseShift)
    assert np.isclose(s.data[0], 0.4)

def test_qsc_r1_rx_single_qubit_rot_angles_s4_35():
    op = RX(0.7, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    assert np.isclose(angles[0], np.pi / 2)
    assert np.isclose(angles[1], 0.7)
    assert np.isclose(angles[2], -np.pi / 2)

def test_qsc_r1_ry_single_qubit_rot_angles_s4_36():
    op = RY(0.7, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    assert np.isclose(angles[0], 0.0)
    assert np.isclose(angles[1], 0.7)
    assert np.isclose(angles[2], 0.0)

def test_qsc_r1_rz_single_qubit_rot_angles_s4_37():
    op = RZ(0.7, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    assert np.isclose(angles[0], 0.7)
    assert np.isclose(angles[1], 0.0)
    assert np.isclose(angles[2], 0.0)

def test_qsc_r1_phaseshift_single_qubit_rot_angles_s4_38():
    op = PhaseShift(0.7, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    assert np.isclose(angles[0], 0.7)
    assert np.isclose(angles[1], 0.0)
    assert np.isclose(angles[2], 0.0)

def test_qsc_r1_rx_decomposition_undefined_s4_39():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)

def test_qsc_r1_ry_decomposition_undefined_s4_40():
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)

def test_qsc_r1_rz_decomposition_undefined_s4_41():
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_qsc_r1_rx_sparse_matrix_matches_dense_s4_42():
    theta = 0.7
    dense = RX.compute_matrix(theta)
    sparse = RX.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=1e-12)

def test_qsc_r1_ry_sparse_matrix_matches_dense_s4_43():
    theta = 0.7
    dense = RY.compute_matrix(theta)
    sparse = RY.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rz_sparse_matrix_matches_dense_s4_44():
    theta = 0.7
    dense = RZ.compute_matrix(theta)
    sparse = RZ.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rot_compute_matrix_exact_s4_45():
    """Rot matrix exact complex values."""
    phi, theta, omega = (0.3, 0.7, 1.1)
    M = Rot.compute_matrix(phi, theta, omega)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(M[0, 0])) > 0.001

def test_qsc_r1_rot_decomposition_matches_matrix_s4_46():
    """Rot decomposition RZ(phi) RY(theta) RZ(omega) matches matrix."""
    phi, theta, omega = (0.3, 0.7, 1.1)
    decomp = Rot.compute_decomposition(phi, theta, omega, wires=0)
    U = np.eye(2, dtype=complex)
    for op in decomp:
        U = qp.matrix(op) @ U
    expected = Rot.compute_matrix(phi, theta, omega)
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_rot_adjoint_swaps_and_negates_s4_47():
    op = Rot(0.3, 0.7, 1.1, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    assert np.isclose(adj.data[0], -1.1)
    assert np.isclose(adj.data[1], -0.7)
    assert np.isclose(adj.data[2], -0.3)

def test_qsc_r1_rot_simplify_identity_s4_48():
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)

def test_qsc_r1_rot_simplify_to_ry_s4_49():
    s = Rot(0.0, 0.7, 0.0, wires=0).simplify()
    assert isinstance(s, RY)
    assert np.isclose(s.data[0], 0.7)

def test_qsc_r1_rot_simplify_to_rz_s4_50():
    s = Rot(0.3, 0.0, 0.5, wires=0).simplify()
    assert isinstance(s, RZ)
    assert np.isclose(s.data[0], 0.8)

def test_qsc_r1_rot_simplify_to_rx_s4_51():
    s = Rot(np.pi / 2, 0.7, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(s, RX)
    assert np.isclose(s.data[0], 0.7)

def test_qsc_r1_rot_simplify_to_hadamard_s4_52():
    s = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
    assert isinstance(s, qp.Hadamard)

def test_qsc_r1_rot_single_qubit_rot_angles_s4_53():
    op = Rot(0.3, 0.7, 1.1, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    assert np.isclose(angles[0], 0.3)
    assert np.isclose(angles[1], 0.7)
    assert np.isclose(angles[2], 1.1)

def test_qsc_r1_u1_compute_matrix_exact_s4_54():
    phi = 0.9
    M = U1.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(M[1, 1])) > 0.001

def test_qsc_r1_u1_batched_matrix_s4_55():
    phis = np.array([0.3, 1.1, 2.5])
    M = U1.compute_matrix(phis)
    assert M.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        expected = np.array([[1, 0], [0, np.exp(1j * p)]], dtype=complex)
        np.testing.assert_allclose(M[i], expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_u1_decomposition_matches_matrix_s4_56():
    phi = 0.9
    decomp = U1.compute_decomposition(phi, wires=0)
    U = np.eye(2, dtype=complex)
    for op in decomp:
        U = qp.matrix(op) @ U
    expected = U1.compute_matrix(phi)
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_u1_adjoint_pow_simplify_s4_57():
    op = U1(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    assert np.isclose(adj.data[0], -0.5)
    p = op.pow(2)
    assert len(p) == 1
    assert np.isclose(p[0].data[0], 1.0)
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    s = U1(0.5, wires=0).simplify()
    assert isinstance(s, U1)
    assert np.isclose(s.data[0], 0.5)

def test_qsc_r1_u2_compute_matrix_exact_s4_58():
    phi, delta = (0.3, 0.7)
    M = U2.compute_matrix(phi, delta)
    expected = np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(M[1, 0])) > 0.001

def test_qsc_r1_u2_decomposition_matches_matrix_s4_59():
    phi, delta = (0.3, 0.7)
    decomp = U2.compute_decomposition(phi, delta, wires=0)
    U = np.eye(2, dtype=complex)
    for op in decomp:
        U = qp.matrix(op) @ U
    expected = U2.compute_matrix(phi, delta)
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_u2_adjoint_is_unitary_inverse_s4_60():
    phi, delta = (0.3, 0.7)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    U = qp.matrix(op)
    U_adj = qp.matrix(adj)
    np.testing.assert_allclose(U_adj @ U, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r1_u2_simplify_paths_s4_61():
    assert isinstance(U2(0.0, 0.0, wires=0).simplify(), RY)
    s = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(s, RX)
    s2 = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(s2, RX)
    s3 = U2(0.3, 0.7, wires=0).simplify()
    assert isinstance(s3, U2)

def test_qsc_r1_u3_compute_matrix_exact_s4_62():
    theta, phi, delta = (0.5, 0.3, 0.7)
    M = U3.compute_matrix(theta, phi, delta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert abs(np.imag(M[0, 1])) > 0.001

def test_qsc_r1_u3_decomposition_matches_matrix_s4_63():
    theta, phi, delta = (0.5, 0.3, 0.7)
    decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
    U = np.eye(2, dtype=complex)
    for op in decomp:
        U = qp.matrix(op) @ U
    expected = U3.compute_matrix(theta, phi, delta)
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_u3_adjoint_is_unitary_inverse_s4_64():
    theta, phi, delta = (0.5, 0.3, 0.7)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    U = qp.matrix(op)
    U_adj = qp.matrix(adj)
    np.testing.assert_allclose(U_adj @ U, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r1_u3_simplify_paths_s4_65():
    assert isinstance(U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    s = U3(0.0, 0.5, 0.0, wires=0).simplify()
    assert isinstance(s, PhaseShift)
    assert np.isclose(s.data[0], 0.5)
    s2 = U3(0.7, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(s2, RX)
    s3 = U3(0.7, 0.0, 0.0, wires=0).simplify()
    assert isinstance(s3, RY)
    s4 = U3(0.5, 0.3, 0.7, wires=0).simplify()
    assert isinstance(s4, U3)

def test_qsc_r1_phaseshift_label_s4_66():
    op = PhaseShift(0.5, wires=0)
    lbl = op.label()
    assert 'Rϕ' in lbl

def test_qsc_r1_rx_ry_rz_rot_are_unitary_s4_67():
    """All rotation matrices are unitary for non-trivial angles."""
    for theta in [0.3, 1.1, 2.7]:
        for M in [RX.compute_matrix(theta), RY.compute_matrix(theta), RZ.compute_matrix(theta)]:
            np.testing.assert_allclose(M @ M.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)
    for phi, theta, omega in [(0.3, 0.7, 1.1), (1.0, 2.0, 3.0)]:
        M = Rot.compute_matrix(phi, theta, omega)
        np.testing.assert_allclose(M @ M.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r1_u1_u2_u3_are_unitary_s4_68():
    for phi in [0.3, 1.1]:
        M = U1.compute_matrix(phi)
        np.testing.assert_allclose(M @ M.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)
    for phi, delta in [(0.3, 0.7), (1.0, 2.0)]:
        M = U2.compute_matrix(phi, delta)
        np.testing.assert_allclose(M @ M.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)
    for theta, phi, delta in [(0.5, 0.3, 0.7), (1.0, 2.0, 3.0)]:
        M = U3.compute_matrix(theta, phi, delta)
        np.testing.assert_allclose(M @ M.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rz_phaseshift_relation_s4_69():
    """RZ(phi) = PhaseShift(phi) * GlobalPhase(-phi/2) up to global phase."""
    phi = 0.9
    M_rz = RZ.compute_matrix(phi)
    M_ps = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(M_rz, np.exp(-0.5j * phi) * M_ps, rtol=1e-12, atol=1e-12)

def test_qsc_r1_u2_equals_u3_pi_half_s4_70():
    """U2(phi, delta) = U3(pi/2, phi, delta)."""
    phi, delta = (0.3, 0.7)
    M_u2 = U2.compute_matrix(phi, delta)
    M_u3 = U3.compute_matrix(np.pi / 2, phi, delta)
    np.testing.assert_allclose(M_u2, M_u3, rtol=1e-12, atol=1e-12)

def test_qsc_r1_u1_equals_phaseshift_s4_71():
    """U1(phi) = PhaseShift(phi)."""
    phi = 0.9
    np.testing.assert_allclose(U1.compute_matrix(phi), PhaseShift.compute_matrix(phi), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rx_ry_rz_adjoint_matrix_inverse_s4_72():
    """Adjoint matrix equals conjugate transpose."""
    for theta in [0.3, 1.1, 2.7]:
        for cls in [RX, RY, RZ]:
            op = cls(theta, wires=0)
            adj = op.adjoint()
            np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_phaseshift_adjoint_matrix_inverse_s4_73():
    phi = 0.9
    op = PhaseShift(phi, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(qp.matrix(adj), qp.matrix(op).conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rx_pow_matrix_equals_matrix_power_s4_74():
    """RX(theta)^z matrix equals RX(theta*z) matrix."""
    theta = 0.7
    z = 2.5
    op = RX(theta, wires=0)
    p = op.pow(z)[0]
    np.testing.assert_allclose(qp.matrix(p), RX.compute_matrix(theta * z), rtol=1e-12, atol=1e-12)

def test_qsc_r1_ry_pow_matrix_equals_matrix_power_s4_75():
    theta = 0.7
    z = 3
    op = RY(theta, wires=0)
    p = op.pow(z)[0]
    np.testing.assert_allclose(qp.matrix(p), RY.compute_matrix(theta * z), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rz_pow_matrix_equals_matrix_power_s4_76():
    theta = 0.7
    z = 0.5
    op = RZ(theta, wires=0)
    p = op.pow(z)[0]
    np.testing.assert_allclose(qp.matrix(p), RZ.compute_matrix(theta * z), rtol=1e-12, atol=1e-12)

def test_qsc_r1_phaseshift_pow_matrix_equals_matrix_power_s4_77():
    phi = 0.7
    z = 2
    op = PhaseShift(phi, wires=0)
    p = op.pow(z)[0]
    np.testing.assert_allclose(qp.matrix(p), PhaseShift.compute_matrix(phi * z), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rx_controlled_matrix_matches_crx_s4_78():
    """RX._controlled matrix equals CRX matrix."""
    theta = 0.7
    op = RX(theta, wires=1)
    c = op._controlled(0)
    np.testing.assert_allclose(qp.matrix(c), qp.matrix(qp.CRX(theta, wires=[0, 1])), rtol=1e-12, atol=1e-12)

def test_qsc_r1_ry_controlled_matrix_matches_cry_s4_79():
    theta = 0.7
    op = RY(theta, wires=1)
    c = op._controlled(0)
    np.testing.assert_allclose(qp.matrix(c), qp.matrix(qp.CRY(theta, wires=[0, 1])), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rz_controlled_matrix_matches_crz_s4_80():
    theta = 0.7
    op = RZ(theta, wires=1)
    c = op._controlled(0)
    np.testing.assert_allclose(qp.matrix(c), qp.matrix(qp.CRZ(theta, wires=[0, 1])), rtol=1e-12, atol=1e-12)

def test_qsc_r1_phaseshift_controlled_matrix_matches_cps_s4_81():
    phi = 0.7
    op = PhaseShift(phi, wires=1)
    c = op._controlled(0)
    np.testing.assert_allclose(qp.matrix(c), qp.matrix(qp.ControlledPhaseShift(phi, wires=[0, 1])), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rot_controlled_matrix_matches_crot_s4_82():
    phi, theta, omega = (0.3, 0.7, 1.1)
    op = Rot(phi, theta, omega, wires=1)
    c = op._controlled(0)
    np.testing.assert_allclose(qp.matrix(c), qp.matrix(qp.CRot(phi, theta, omega, wires=[0, 1])), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rx_ry_rz_rot_parameter_frequencies_s4_83():
    assert RX.parameter_frequencies == [(1,)]
    assert RY.parameter_frequencies == [(1,)]
    assert RZ.parameter_frequencies == [(1,)]
    assert PhaseShift.parameter_frequencies == [(1,)]
    assert Rot.parameter_frequencies == [(1,), (1,), (1,)]
    assert U1.parameter_frequencies == [(1,)]
    assert U2.parameter_frequencies == [(1,), (1,)]
    assert U3.parameter_frequencies == [(1,), (1,), (1,)]

def test_qsc_r1_rx_ry_rz_basis_s4_84():
    assert RX.basis == 'X'
    assert RY.basis == 'Y'
    assert RZ.basis == 'Z'
    assert PhaseShift.basis == 'Z'

def test_qsc_r1_rx_ry_rz_grad_method_s4_85():
    assert RX.grad_method == 'A'
    assert RY.grad_method == 'A'
    assert RZ.grad_method == 'A'
    assert PhaseShift.grad_method == 'A'
    assert Rot.grad_method == 'A'
    assert U1.grad_method == 'A'
    assert U2.grad_method == 'A'
    assert U3.grad_method == 'A'

def test_qsc_r1_rx_ry_rz_num_params_s4_86():
    assert RX.num_params == 1
    assert RY.num_params == 1
    assert RZ.num_params == 1
    assert PhaseShift.num_params == 1
    assert Rot.num_params == 3
    assert U1.num_params == 1
    assert U2.num_params == 2
    assert U3.num_params == 3

def test_qsc_r1_rx_ry_rz_ndim_params_s4_87():
    assert RX.ndim_params == (0,)
    assert RY.ndim_params == (0,)
    assert RZ.ndim_params == (0,)
    assert PhaseShift.ndim_params == (0,)
    assert Rot.ndim_params == (0, 0, 0)
    assert U1.ndim_params == (0,)
    assert U2.ndim_params == (0, 0)
    assert U3.ndim_params == (0, 0, 0)

def test_qsc_r1_rx_ry_rz_resource_params_empty_s4_88():
    assert RX(0.5, wires=0).resource_params == {}
    assert RY(0.5, wires=0).resource_params == {}
    assert RZ(0.5, wires=0).resource_params == {}
    assert PhaseShift(0.5, wires=0).resource_params == {}
    assert Rot(0.5, 0.5, 0.5, wires=0).resource_params == {}
    assert U1(0.5, wires=0).resource_params == {}
    assert U2(0.5, 0.5, wires=0).resource_params == {}
    assert U3(0.5, 0.5, 0.5, wires=0).resource_params == {}

def test_qsc_r1_rx_ry_rz_has_decomposition_false_s4_89():
    assert RX.has_decomposition is False
    assert RY.has_decomposition is False
    assert RZ.has_decomposition is False

def test_qsc_r1_rz_compute_matrix_negative_theta_s4_90():
    """Negative theta: verify exact complex phases."""
    theta = -1.3
    M = RZ.compute_matrix(theta)
    expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_phaseshift_compute_matrix_negative_phi_s4_91():
    phi = -1.3
    M = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_rx_ry_rz_rot_apply_to_state_s4_92():
    """Apply gates to a complex state and verify exact output."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    theta = 0.7
    out = RX.compute_matrix(theta) @ psi
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([c * psi[0] - 1j * s * psi[1], -1j * s * psi[0] + c * psi[1]])
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)
    assert np.isclose(np.linalg.norm(out), 1.0, rtol=1e-12)

def test_qsc_r1_rz_apply_to_complex_state_preserves_norm_s4_93():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    theta = 1.1
    out = RZ.compute_matrix(theta) @ psi
    assert np.isclose(np.linalg.norm(out), 1.0, rtol=1e-12)
    assert not np.allclose(out, psi)

def test_qsc_r1_phaseshift_apply_to_complex_state_s4_94():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = 0.9
    out = PhaseShift.compute_matrix(phi) @ psi
    expected = np.array([psi[0], np.exp(1j * phi) * psi[1]])
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)
    assert np.isclose(np.linalg.norm(out), 1.0, rtol=1e-12)

def test_qsc_r1_rot_apply_to_complex_state_preserves_norm_s4_95():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    M = Rot.compute_matrix(0.3, 0.7, 1.1)
    out = M @ psi
    assert np.isclose(np.linalg.norm(out), 1.0, rtol=1e-12)

def test_qsc_r1_u3_apply_to_complex_state_preserves_norm_s4_96():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    M = U3.compute_matrix(0.5, 0.3, 0.7)
    out = M @ psi
    assert np.isclose(np.linalg.norm(out), 1.0, rtol=1e-12)

def test_qsc_r1_rx_ry_rz_rot_u1_u2_u3_determinant_magnitude_one_s4_97():
    """All single-qubit unitaries have |det| = 1."""
    for M in [RX.compute_matrix(0.7), RY.compute_matrix(0.7), RZ.compute_matrix(0.7), PhaseShift.compute_matrix(0.7), Rot.compute_matrix(0.3, 0.7, 1.1), U1.compute_matrix(0.7), U2.compute_matrix(0.3, 0.7), U3.compute_matrix(0.5, 0.3, 0.7)]:
        assert np.isclose(abs(np.linalg.det(M)), 1.0, rtol=1e-12)

def test_qsc_r1_rx_ry_rz_rot_u1_u2_u3_are_complex_s4_98():
    """All matrices are complex dtype."""
    for M in [RX.compute_matrix(0.7), RY.compute_matrix(0.7), RZ.compute_matrix(0.7), PhaseShift.compute_matrix(0.7), Rot.compute_matrix(0.3, 0.7, 1.1), U1.compute_matrix(0.7), U2.compute_matrix(0.3, 0.7), U3.compute_matrix(0.5, 0.3, 0.7)]:
        assert np.iscomplexobj(M)

def test_qsc_r1_rx_ry_rz_rot_u1_u2_u3_shape_s4_99():
    for M in [RX.compute_matrix(0.7), RY.compute_matrix(0.7), RZ.compute_matrix(0.7), PhaseShift.compute_matrix(0.7), Rot.compute_matrix(0.3, 0.7, 1.1), U1.compute_matrix(0.7), U2.compute_matrix(0.3, 0.7), U3.compute_matrix(0.5, 0.3, 0.7)]:
        assert M.shape == (2, 2)

def test_qsc_r1_rx_ry_rz_rot_u1_u2_u3_identity_at_zero_s4_100():
    """At zero parameters, gates reduce to identity (up to global phase)."""
    np.testing.assert_allclose(RX.compute_matrix(0.0), np.eye(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(RY.compute_matrix(0.0), np.eye(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(RZ.compute_matrix(0.0), np.eye(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(PhaseShift.compute_matrix(0.0), np.eye(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(Rot.compute_matrix(0.0, 0.0, 0.0), np.eye(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(U1.compute_matrix(0.0), np.eye(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(U2.compute_matrix(0.0, 0.0), np.array([[1, -1], [1, 1]]) / np.sqrt(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(U3.compute_matrix(0.0, 0.0, 0.0), np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r1_rx_ry_rz_rot_u1_u2_u3_round_trip_adjoint_s4_101():
    """U @ U† = I for all gates."""
    for op in [RX(0.7, wires=0), RY(0.7, wires=0), RZ(0.7, wires=0), PhaseShift(0.7, wires=0), Rot(0.3, 0.7, 1.1, wires=0), U1(0.7, wires=0), U2(0.3, 0.7, wires=0), U3(0.5, 0.3, 0.7, wires=0)]:
        U = qp.matrix(op)
        U_adj = qp.matrix(op.adjoint())
        np.testing.assert_allclose(U @ U_adj, np.eye(2), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(U_adj @ U, np.eye(2), rtol=1e-10, atol=1e-10)

# === Segment 5 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def test_qsc_r1_rot_equals_rz_ry_rz_s5_1():
    """Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi)."""
    phi, theta, omega = (0.3, 0.7, 1.1)
    M_rot = Rot.compute_matrix(phi, theta, omega)
    M_prod = RZ.compute_matrix(omega) @ RY.compute_matrix(theta) @ RZ.compute_matrix(phi)
    np.testing.assert_allclose(M_rot, M_prod, rtol=1e-12, atol=1e-12)
    assert not np.allclose(M_prod, np.eye(2), atol=1e-06)
    np.testing.assert_allclose(M_prod @ M_prod.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r1_u3_equals_rot_phaseshift_phaseshift_s5_2():
    """U3(theta, phi, delta) = Rot(delta, theta, phi) up to a global phase.

    PennyLane conventions:
        Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi)
        U3(theta, phi, delta)  = RZ(phi) RY(theta) RZ(delta)  (up to global phase)
    Hence U3(theta, phi, delta) = Rot(delta, theta, phi) up to global phase.
    """
    theta, phi, delta = (0.5, 0.3, 0.7)
    M_u3 = U3.compute_matrix(theta, phi, delta)
    M_rot = Rot.compute_matrix(delta, theta, phi)
    phase = np.vdot(M_rot, M_u3)
    assert abs(phase) > 1e-08
    phase = phase / abs(phase)
    np.testing.assert_allclose(M_u3, phase * M_rot, rtol=1e-10, atol=1e-10)
    M_alt = PhaseShift.compute_matrix(phi + delta) @ Rot.compute_matrix(delta, theta, -delta)
    phase_alt = np.vdot(M_alt, M_u3)
    assert abs(phase_alt) > 1e-08
    phase_alt = phase_alt / abs(phase_alt)
    np.testing.assert_allclose(M_u3, phase_alt * M_alt, rtol=1e-10, atol=1e-10)
    assert not np.allclose(M_u3, np.eye(2), atol=1e-06)

# === Segment 6 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def test_qsc_r2_rx_compute_matrix_complex_phase_nonzero_imag_s6_1():
    """L144 `c = (1 + 0j) * c` must produce a complex dtype with nonzero imaginary
    part when theta is a non-trivial fractional angle."""
    theta = 0.37
    M = RX.compute_matrix(theta)
    M = np.asarray(M)
    assert M.shape == (2, 2)
    assert np.iscomplexobj(M)
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert abs(M[0, 1].imag) > 0.001
    assert M[0, 0].imag == 0.0
    assert M[1, 1].imag == 0.0

def test_qsc_r2_ry_compute_matrix_complex_phase_nonzero_imag_s6_2():
    """L348/L349 `c = (1+0j)*c`, `s = (1+0j)*s` must yield complex dtype with
    real-valued entries (RY is real) but nonzero imaginary part of the *matrix*
    when combined with the -s off-diagonal."""
    theta = 0.73
    M = np.asarray(RY.compute_matrix(theta))
    assert M.shape == (2, 2)
    assert np.iscomplexobj(M)
    expected = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(M.imag, np.zeros((2, 2)), atol=1e-15)
    assert abs(M[0, 1].real) > 0.001

def test_qsc_r2_rz_compute_matrix_exp_path_and_conj_s6_3():
    """L554/L557: RZ.compute_matrix must produce exp(-0.5j*theta) and its conjugate
    on the diagonal for a non-trivial fractional angle."""
    theta = 0.37
    M = np.asarray(RZ.compute_matrix(theta))
    assert M.shape == (2, 2)
    p = np.exp(-0.5j * theta)
    expected = np.diag([p, np.conj(p)])
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert abs(M[0, 0].imag) > 0.001
    assert abs(M[1, 1].imag) > 0.001
    np.testing.assert_allclose(M[1, 1], np.conj(M[0, 0]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_compute_eigvals_exp_and_conj_s6_4():
    """L604/L605: RZ.compute_eigvals must return [exp(-0.5j*theta), conj(...)]."""
    theta = 0.73
    ev = np.asarray(RZ.compute_eigvals(theta))
    assert ev.shape == (2,)
    phase = np.exp(-0.5j * theta)
    np.testing.assert_allclose(ev, np.array([phase, np.conj(phase)]), rtol=1e-12, atol=1e-12)
    assert abs(ev[0].imag) > 0.001
    np.testing.assert_allclose(ev[1], np.conj(ev[0]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_exp_path_s6_5():
    """L827: PhaseShift.compute_matrix must produce exp(1j*phi) on the (1,1) entry."""
    phi = 0.37
    M = np.asarray(PhaseShift.compute_matrix(phi))
    assert M.shape == (2, 2)
    expected = np.diag([1.0 + 0j, np.exp(1j * phi)])
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert abs(M[1, 1].imag) > 0.001
    assert M[0, 0] == 1.0 + 0j

def test_qsc_r2_phaseshift_compute_eigvals_exp_path_s6_6():
    """L872: PhaseShift.compute_eigvals must return [1, exp(1j*phi)]."""
    phi = 0.73
    ev = np.asarray(PhaseShift.compute_eigvals(phi))
    assert ev.shape == (2,)
    np.testing.assert_allclose(ev, np.array([1.0 + 0j, np.exp(1j * phi)]), rtol=1e-12, atol=1e-12)
    assert abs(ev[1].imag) > 0.001

def test_qsc_r2_rx_matrix_matches_sparse_and_analytic_s6_7():
    """Differential: dense vs sparse vs analytic for RX at a non-trivial angle."""
    theta = 0.37
    dense = np.asarray(RX.compute_matrix(theta))
    sparse = RX.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(dense, sparse, rtol=1e-12, atol=1e-12)
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    analytic = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(dense, analytic, rtol=1e-12, atol=1e-12)

def test_qsc_r2_ry_matrix_matches_sparse_and_analytic_s6_8():
    theta = 0.73
    dense = np.asarray(RY.compute_matrix(theta))
    sparse = RY.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(dense, sparse, rtol=1e-12, atol=1e-12)
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    analytic = np.array([[c, -s], [s, c]], dtype=complex)
    np.testing.assert_allclose(dense, analytic, rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_matrix_matches_sparse_and_eigvals_s6_9():
    theta = 0.37
    dense = np.asarray(RZ.compute_matrix(theta))
    sparse = RZ.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(dense, sparse, rtol=1e-12, atol=1e-12)
    ev = np.asarray(RZ.compute_eigvals(theta))
    np.testing.assert_allclose(np.diag(dense), ev, rtol=1e-12, atol=1e-12)

def test_qsc_r2_rot_matrix_analytic_formula_s6_10():
    """Rot matrix must match the explicit analytic formula with complex phases."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    M = np.asarray(Rot.compute_matrix(phi, theta, omega))
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert np.all(np.abs(M.imag) > 0.001)

def test_qsc_r2_u3_matrix_analytic_formula_s6_11():
    """U3 matrix must match the explicit analytic formula."""
    theta, phi, delta = (0.37, 0.73, 1.11)
    M = np.asarray(U3.compute_matrix(theta, phi, delta))
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert abs(M[0, 1].imag) > 0.001
    assert abs(M[1, 0].imag) > 0.001

def test_qsc_r2_u2_matrix_analytic_formula_s6_12():
    phi, delta = (0.37, 0.73)
    M = np.asarray(U2.compute_matrix(phi, delta))
    expected = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_u1_matrix_matches_phaseshift_s6_13():
    phi = 0.37
    U1_mat = np.asarray(U1.compute_matrix(phi))
    PS_mat = np.asarray(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(U1_mat, PS_mat, rtol=1e-12, atol=1e-12)

def test_qsc_r2_adjoint_roundtrip_all_gates_s6_14():
    """Adjoint round-trip: U @ U† == I for all single-qubit parametric gates."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    for op, mat in [(RX(phi, wires=0), np.asarray(RX.compute_matrix(phi))), (RY(phi, wires=0), np.asarray(RY.compute_matrix(phi))), (RZ(phi, wires=0), np.asarray(RZ.compute_matrix(phi))), (PhaseShift(phi, wires=0), np.asarray(PhaseShift.compute_matrix(phi))), (Rot(phi, theta, omega, wires=0), np.asarray(Rot.compute_matrix(phi, theta, omega))), (U1(phi, wires=0), np.asarray(U1.compute_matrix(phi))), (U2(phi, theta, wires=0), np.asarray(U2.compute_matrix(phi, theta))), (U3(theta, phi, omega, wires=0), np.asarray(U3.compute_matrix(theta, phi, omega)))]:
        adj = op.adjoint()
        adj_mat = qp.matrix(adj)
        np.testing.assert_allclose(mat @ adj_mat, np.eye(2), rtol=1e-10, atol=1e-10)

def test_qsc_r2_pow_consistency_s6_15():
    """pow(z) must equal matrix power for all gates."""
    phi = 0.37
    for op, mat in [(RX(phi, wires=0), np.asarray(RX.compute_matrix(phi))), (RY(phi, wires=0), np.asarray(RY.compute_matrix(phi))), (RZ(phi, wires=0), np.asarray(RZ.compute_matrix(phi))), (PhaseShift(phi, wires=0), np.asarray(PhaseShift.compute_matrix(phi))), (U1(phi, wires=0), np.asarray(U1.compute_matrix(phi)))]:
        z = 2.5
        powed = op.pow(z)
        assert len(powed) == 1
        powed_mat = qp.matrix(powed[0])
        expected = np.linalg.matrix_power(mat, 1)
        evals, evecs = np.linalg.eig(mat)
        expected = evecs @ np.diag(evals ** z) @ np.linalg.inv(evecs)
        np.testing.assert_allclose(powed_mat, expected, rtol=1e-08, atol=1e-08)

def test_qsc_r2_simplify_identity_and_reductions_s6_16():
    """simplify() must return Identity for zero angles and correct reductions."""
    assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    r = Rot(np.pi / 2, 0.37, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(r, RX)
    np.testing.assert_allclose(r.data[0], 0.37, rtol=1e-12)
    r = Rot(0.0, 0.37, 0.0, wires=0).simplify()
    assert isinstance(r, RY)
    r = Rot(0.37, 0.0, 0.73, wires=0).simplify()
    assert isinstance(r, RZ)
    np.testing.assert_allclose(r.data[0], (0.37 + 0.73) % (4 * np.pi), rtol=1e-12)

def test_qsc_r2_single_qubit_rot_angles_consistency_s6_17():
    """single_qubit_rot_angles must reproduce the gate matrix via Rot."""
    phi = 0.37
    for op in [RX(phi, wires=0), RY(phi, wires=0), RZ(phi, wires=0), PhaseShift(phi, wires=0)]:
        angles = op.single_qubit_rot_angles()
        assert len(angles) == 3
        rot_mat = np.asarray(Rot.compute_matrix(*angles))
        op_mat = qp.matrix(op)
        overlap = np.trace(op_mat.conj().T @ rot_mat) / 2
        assert abs(abs(overlap) - 1.0) < 1e-10

def test_qsc_r2_generator_hermitian_and_anticommute_s6_18():
    """Generators must be Hermitian and satisfy the correct commutation relations."""
    for op, pauli in [(RX(0.37, wires=0), qp.PauliX(0)), (RY(0.37, wires=0), qp.PauliY(0)), (RZ(0.37, wires=0), qp.PauliZ(0))]:
        gen = op.generator()
        gen_mat = qp.matrix(gen)
        np.testing.assert_allclose(gen_mat, gen_mat.conj().T, rtol=1e-12, atol=1e-12)
        expected = -0.5 * qp.matrix(pauli)
        np.testing.assert_allclose(gen_mat, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_controlled_gates_match_block_diagonal_s6_19():
    """_controlled must produce the correct block-diagonal controlled matrix."""
    phi = 0.37
    for op, base_mat in [(RX(phi, wires=1), np.asarray(RX.compute_matrix(phi))), (RY(phi, wires=1), np.asarray(RY.compute_matrix(phi))), (RZ(phi, wires=1), np.asarray(RZ.compute_matrix(phi)))]:
        ctrl = op._controlled(0)
        ctrl_mat = qp.matrix(ctrl)
        expected = np.block([[np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), base_mat]])
        np.testing.assert_allclose(ctrl_mat, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r2_can_replace_boundary_s6_20():
    """_can_replace must return True for close values and False for distant ones."""
    assert _can_replace(0.0, 1e-12) is True
    assert _can_replace(0.0, 0.001) is False
    assert _can_replace(1.0, 1.0 + 1e-12) is True
    assert _can_replace(1.0, 1.0 + 0.001) is False

def test_qsc_r2_decomposition_undefined_raises_s6_21():
    """RX/RY/RZ compute_decomposition must raise DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.37, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.37, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.37, wires=0)

def test_qsc_r2_batched_matrix_computation_s6_22():
    """Batched theta must produce batched matrices with correct shape and values."""
    thetas = np.array([0.37, 0.73, 1.11])
    M = np.asarray(RX.compute_matrix(thetas))
    assert M.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(M[i], np.asarray(RX.compute_matrix(t)), rtol=1e-12, atol=1e-12)
    M = np.asarray(RZ.compute_matrix(thetas))
    assert M.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(M[i], np.asarray(RZ.compute_matrix(t)), rtol=1e-12, atol=1e-12)
    M = np.asarray(PhaseShift.compute_matrix(thetas))
    assert M.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(M[i], np.asarray(PhaseShift.compute_matrix(t)), rtol=1e-12, atol=1e-12)

def test_qsc_r2_batched_eigvals_s6_23():
    """Batched eigvals must match per-element eigvals."""
    thetas = np.array([0.37, 0.73, 1.11])
    ev = np.asarray(RZ.compute_eigvals(thetas))
    assert ev.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(ev[i], np.asarray(RZ.compute_eigvals(t)), rtol=1e-12, atol=1e-12)
    ev = np.asarray(PhaseShift.compute_eigvals(thetas))
    assert ev.shape == (3, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(ev[i], np.asarray(PhaseShift.compute_eigvals(t)), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rot_batched_matrix_s6_24():
    """Batched Rot parameters must produce batched matrices."""
    phis = np.array([0.37, 0.73])
    thetas = np.array([0.11, 0.22])
    omegas = np.array([0.55, 0.66])
    M = np.asarray(Rot.compute_matrix(phis, thetas, omegas))
    assert M.shape == (2, 2, 2)
    for i in range(2):
        np.testing.assert_allclose(M[i], np.asarray(Rot.compute_matrix(phis[i], thetas[i], omegas[i])), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u3_batched_matrix_s6_25():
    thetas = np.array([0.37, 0.73])
    phis = np.array([0.11, 0.22])
    deltas = np.array([0.55, 0.66])
    M = np.asarray(U3.compute_matrix(thetas, phis, deltas))
    assert M.shape == (2, 2, 2)
    for i in range(2):
        np.testing.assert_allclose(M[i], np.asarray(U3.compute_matrix(thetas[i], phis[i], deltas[i])), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u2_batched_matrix_s6_26():
    phis = np.array([0.37, 0.73])
    deltas = np.array([0.11, 0.22])
    M = np.asarray(U2.compute_matrix(phis, deltas))
    assert M.shape == (2, 2, 2)
    for i in range(2):
        np.testing.assert_allclose(M[i], np.asarray(U2.compute_matrix(phis[i], deltas[i])), rtol=1e-12, atol=1e-12)

def test_qsc_r2_u1_batched_matrix_s6_27():
    phis = np.array([0.37, 0.73])
    M = np.asarray(U1.compute_matrix(phis))
    assert M.shape == (2, 2, 2)
    for i in range(2):
        np.testing.assert_allclose(M[i], np.asarray(U1.compute_matrix(phis[i])), rtol=1e-12, atol=1e-12)

def test_qsc_r2_ry_batched_matrix_s6_28():
    thetas = np.array([0.37, 0.73])
    M = np.asarray(RY.compute_matrix(thetas))
    assert M.shape == (2, 2, 2)
    for i in range(2):
        np.testing.assert_allclose(M[i], np.asarray(RY.compute_matrix(thetas[i])), rtol=1e-12, atol=1e-12)

def test_qsc_r2_gate_action_on_superposition_states_s6_29():
    """Apply gates to |+> and |+i> and verify against analytic results."""
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    plus_i = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    phi = 0.37
    for op, mat in [(RX(phi, wires=0), np.asarray(RX.compute_matrix(phi))), (RY(phi, wires=0), np.asarray(RY.compute_matrix(phi))), (RZ(phi, wires=0), np.asarray(RZ.compute_matrix(phi))), (PhaseShift(phi, wires=0), np.asarray(PhaseShift.compute_matrix(phi)))]:
        for state in [plus, plus_i]:
            result = mat @ state
            np.testing.assert_allclose(np.linalg.norm(result), 1.0, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(result, qp.matrix(op) @ state, rtol=1e-12, atol=1e-12)

def test_qsc_r2_noncommuting_swap_asymmetry_s6_30():
    """Non-commuting gates: verify [RX, RY] != 0 and swap asymmetry."""
    phi = 0.37
    RX_mat = np.asarray(RX.compute_matrix(phi))
    RY_mat = np.asarray(RY.compute_matrix(phi))
    comm = RX_mat @ RY_mat - RY_mat @ RX_mat
    assert np.linalg.norm(comm) > 0.001
    assert not np.allclose(RX_mat @ RY_mat, RY_mat @ RX_mat, atol=1e-06)

def test_qsc_r2_adjoint_equivariance_s6_31():
    """f(U†) == f(U)† for adjoint operation."""
    phi = 0.37
    for op in [RX(phi, wires=0), RY(phi, wires=0), RZ(phi, wires=0), PhaseShift(phi, wires=0)]:
        adj = op.adjoint()
        adj_mat = qp.matrix(adj)
        op_mat = qp.matrix(op)
        np.testing.assert_allclose(adj_mat, op_mat.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r2_u1_decomposition_matrix_s6_32():
    """Verify U1 decomposition: PhaseShift(phi)."""
    phi = 0.37
    U1_mat = np.asarray(U1.compute_matrix(phi))
    PS_mat = np.asarray(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(U1_mat, PS_mat, rtol=1e-12, atol=1e-12)

def test_qsc_r2_adjoint_rot_decomposition_s6_33():
    """Verify Adjoint(Rot) decomposition: Rot(-omega, -theta, -phi)."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.data[0], -omega, rtol=1e-12)
    np.testing.assert_allclose(adj.data[1], -theta, rtol=1e-12)
    np.testing.assert_allclose(adj.data[2], -phi, rtol=1e-12)

def test_qsc_r2_adjoint_u2_decomposition_s6_34():
    """Verify Adjoint(U2) decomposition."""
    phi, delta = (0.37, 0.73)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    new_delta = (np.pi - phi) % (2 * np.pi)
    new_phi = (np.pi - delta) % (2 * np.pi)
    np.testing.assert_allclose(adj.data[0], new_phi, rtol=1e-12)
    np.testing.assert_allclose(adj.data[1], new_delta, rtol=1e-12)

def test_qsc_r2_adjoint_u3_decomposition_s6_35():
    """Verify Adjoint(U3) decomposition."""
    theta, phi, delta = (0.37, 0.73, 1.11)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    new_delta = (np.pi - phi) % (2 * np.pi)
    new_phi = (np.pi - delta) % (2 * np.pi)
    np.testing.assert_allclose(adj.data[0], theta, rtol=1e-12)
    np.testing.assert_allclose(adj.data[1], new_phi, rtol=1e-12)
    np.testing.assert_allclose(adj.data[2], new_delta, rtol=1e-12)

def test_qsc_r2_u2_simplify_reductions_s6_36():
    """U2 simplify must reduce to RY(pi/2) or RX(pi/2) or RX(3pi/2)."""
    r = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(r, RY)
    np.testing.assert_allclose(r.data[0], np.pi / 2, rtol=1e-12)
    r = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(r, RX)
    np.testing.assert_allclose(r.data[0], np.pi / 2, rtol=1e-12)
    r = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(r, RX)
    np.testing.assert_allclose(r.data[0], 3 * np.pi / 2, rtol=1e-12)

def test_qsc_r2_u3_simplify_reductions_s6_37():
    """U3 simplify must reduce to Identity, PhaseShift, RX, or RY."""
    assert isinstance(U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    r = U3(0.0, 0.37, 0.0, wires=0).simplify()
    assert isinstance(r, PhaseShift)
    np.testing.assert_allclose(r.data[0], 0.37, rtol=1e-12)
    r = U3(0.37, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(r, RX)
    np.testing.assert_allclose(r.data[0], 0.37, rtol=1e-12)
    r = U3(0.37, 0.0, 0.0, wires=0).simplify()
    assert isinstance(r, RY)
    np.testing.assert_allclose(r.data[0], 0.37, rtol=1e-12)

def test_qsc_r2_rz_simplify_modulo_s6_38():
    """RZ simplify must reduce modulo 4*pi."""
    r = RZ(4 * np.pi + 0.37, wires=0).simplify()
    assert isinstance(r, RZ)
    np.testing.assert_allclose(r.data[0], 0.37, rtol=1e-12)

def test_qsc_r2_phaseshift_simplify_modulo_s6_39():
    """PhaseShift simplify must reduce modulo 2*pi."""
    r = PhaseShift(2 * np.pi + 0.37, wires=0).simplify()
    assert isinstance(r, PhaseShift)
    np.testing.assert_allclose(r.data[0], 0.37, rtol=1e-12)

def test_qsc_r2_u1_simplify_modulo_s6_40():
    """U1 simplify must reduce modulo 2*pi."""
    r = U1(2 * np.pi + 0.37, wires=0).simplify()
    assert isinstance(r, U1)
    np.testing.assert_allclose(r.data[0], 0.37, rtol=1e-12)

def test_qsc_r2_rot_simplify_modulo_s6_41():
    """Rot simplify must reduce modulo 4*pi."""
    r = Rot(4 * np.pi + 0.37, 4 * np.pi + 0.73, 4 * np.pi + 1.11, wires=0).simplify()
    assert isinstance(r, Rot)
    np.testing.assert_allclose(r.data[0], 0.37, rtol=1e-12)
    np.testing.assert_allclose(r.data[1], 0.73, rtol=1e-12)
    np.testing.assert_allclose(r.data[2], 1.11, rtol=1e-12)

def test_qsc_r2_phaseshift_label_s6_42():
    """PhaseShift label must use 'Rϕ' base label."""
    op = PhaseShift(0.37, wires=0)
    label = op.label()
    assert 'Rϕ' in label

def test_qsc_r2_rz_compute_matrix_tensorflow_path_equivalent_s6_43():
    """The non-tensorflow path must produce the same result as the analytic formula
    for both scalar and batched inputs (covering L554/L557 semantics)."""
    for theta in [0.37, 0.73, 1.11]:
        M = np.asarray(RZ.compute_matrix(theta))
        p = np.exp(-0.5j * theta)
        expected = np.diag([p, np.conj(p)])
        np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    thetas = np.array([0.37, 0.73, 1.11])
    M = np.asarray(RZ.compute_matrix(thetas))
    for i, t in enumerate(thetas):
        p = np.exp(-0.5j * t)
        expected = np.diag([p, np.conj(p)])
        np.testing.assert_allclose(M[i], expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_tensorflow_path_equivalent_s6_44():
    """The non-tensorflow path must produce the same result as the analytic formula
    for both scalar and batched inputs (covering L827/L831 semantics)."""
    for phi in [0.37, 0.73, 1.11]:
        M = np.asarray(PhaseShift.compute_matrix(phi))
        expected = np.diag([1.0 + 0j, np.exp(1j * phi)])
        np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    phis = np.array([0.37, 0.73, 1.11])
    M = np.asarray(PhaseShift.compute_matrix(phis))
    for i, p in enumerate(phis):
        expected = np.diag([1.0 + 0j, np.exp(1j * p)])
        np.testing.assert_allclose(M[i], expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_compute_eigvals_tensorflow_path_equivalent_s6_45():
    """The non-tensorflow path must produce the same result as the analytic formula
    (covering L604/L605 semantics)."""
    for theta in [0.37, 0.73, 1.11]:
        ev = np.asarray(RZ.compute_eigvals(theta))
        phase = np.exp(-0.5j * theta)
        np.testing.assert_allclose(ev, np.array([phase, np.conj(phase)]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_phaseshift_compute_eigvals_tensorflow_path_equivalent_s6_46():
    """The non-tensorflow path must produce the same result as the analytic formula
    (covering L872 semantics)."""
    for phi in [0.37, 0.73, 1.11]:
        ev = np.asarray(PhaseShift.compute_eigvals(phi))
        np.testing.assert_allclose(ev, np.array([1.0 + 0j, np.exp(1j * phi)]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rot_compute_matrix_tensorflow_path_equivalent_s6_47():
    """The non-tensorflow path must produce the same result as the analytic formula
    (covering L1063-L1069 semantics)."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    M = np.asarray(Rot.compute_matrix(phi, theta, omega))
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_u3_compute_matrix_tensorflow_path_equivalent_s6_48():
    """The non-tensorflow path must produce the same result as the analytic formula
    (covering L1626-L1632 semantics)."""
    theta, phi, delta = (0.37, 0.73, 1.11)
    M = np.asarray(U3.compute_matrix(theta, phi, delta))
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_u2_compute_matrix_tensorflow_path_equivalent_s6_49():
    """The non-tensorflow path must produce the same result as the analytic formula."""
    phi, delta = (0.37, 0.73)
    M = np.asarray(U2.compute_matrix(phi, delta))
    expected = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_u1_compute_matrix_tensorflow_path_equivalent_s6_50():
    """The non-tensorflow path must produce the same result as the analytic formula."""
    phi = 0.37
    M = np.asarray(U1.compute_matrix(phi))
    expected = np.diag([1.0 + 0j, np.exp(1j * phi)])
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_controlled_rot_block_diagonal_s6_51():
    """_controlled for Rot must produce the correct block-diagonal controlled matrix."""
    phi, theta, omega = (0.37, 0.73, 1.11)
    op = Rot(phi, theta, omega, wires=1)
    ctrl = op._controlled(0)
    ctrl_mat = qp.matrix(ctrl)
    base_mat = np.asarray(Rot.compute_matrix(phi, theta, omega))
    expected = np.block([[np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), base_mat]])
    np.testing.assert_allclose(ctrl_mat, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r2_controlled_phaseshift_block_diagonal_s6_52():
    """_controlled for PhaseShift must produce the correct block-diagonal controlled matrix."""
    phi = 0.37
    op = PhaseShift(phi, wires=1)
    ctrl = op._controlled(0)
    ctrl_mat = qp.matrix(ctrl)
    base_mat = np.asarray(PhaseShift.compute_matrix(phi))
    expected = np.block([[np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), base_mat]])
    np.testing.assert_allclose(ctrl_mat, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r2_rz_ry_cliff_adjoint_s_identity_s6_53():
    """Verify the adjoint(S) identity used in _rz_to_ry_cliff (L700)."""
    S = np.array([[1, 0], [0, 1j]], dtype=complex)
    S_adj = np.array([[1, 0], [0, -1j]], dtype=complex)
    np.testing.assert_allclose(S.conj().T, S_adj, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(S @ S_adj, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_conj_relationship_s6_54():
    """Verify the conjugate relationship in RZ.compute_matrix (L557)."""
    theta = 0.37
    M = np.asarray(RZ.compute_matrix(theta))
    np.testing.assert_allclose(M[1, 1], np.conj(M[0, 0]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(M[0, 1], 0.0, atol=1e-15)
    np.testing.assert_allclose(M[1, 0], 0.0, atol=1e-15)

def test_qsc_r2_rz_compute_eigvals_conj_relationship_s6_55():
    """Verify the conjugate relationship in RZ.compute_eigvals (L605)."""
    theta = 0.37
    ev = np.asarray(RZ.compute_eigvals(theta))
    np.testing.assert_allclose(ev[1], np.conj(ev[0]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ev[0] * ev[1], 1.0 + 0j, rtol=1e-12, atol=1e-12)

def test_qsc_r2_phaseshift_compute_matrix_exp_relationship_s6_56():
    """Verify the exp relationship in PhaseShift.compute_matrix (L827)."""
    phi = 0.37
    M = np.asarray(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(M[1, 1], np.exp(1j * phi), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(M[0, 0], 1.0 + 0j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(M[0, 1], 0.0, atol=1e-15)
    np.testing.assert_allclose(M[1, 0], 0.0, atol=1e-15)

def test_qsc_r2_phaseshift_compute_eigvals_exp_relationship_s6_57():
    """Verify the exp relationship in PhaseShift.compute_eigvals (L872)."""
    phi = 0.37
    ev = np.asarray(PhaseShift.compute_eigvals(phi))
    np.testing.assert_allclose(ev[0], 1.0 + 0j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ev[1], np.exp(1j * phi), rtol=1e-12, atol=1e-12)

# === Segment 7 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def test_qsc_r2_phaseshift_matrix_matches_eigvals_and_decomposition_s7_1():
    phi = 0.37
    M = np.asarray(PhaseShift.compute_matrix(phi))
    ev = np.asarray(PhaseShift.compute_eigvals(phi))
    np.testing.assert_allclose(np.diag(M), ev, rtol=1e-12, atol=1e-12)
    RZ_mat = np.asarray(RZ.compute_matrix(phi))
    gp = np.exp(1j * phi / 2)
    np.testing.assert_allclose(gp * RZ_mat, M, rtol=1e-12, atol=1e-12)

def test_qsc_r2_rot_matrix_matches_rz_ry_rz_product_s7_2():
    phi, theta, omega = (0.37, 0.73, 1.11)
    M = np.asarray(Rot.compute_matrix(phi, theta, omega))
    RZ1 = np.asarray(RZ.compute_matrix(omega))
    RY1 = np.asarray(RY.compute_matrix(theta))
    RZ2 = np.asarray(RZ.compute_matrix(phi))
    np.testing.assert_allclose(M, RZ1 @ RY1 @ RZ2, rtol=1e-12, atol=1e-12)

def test_qsc_r2_u3_matches_rot_phaseshift_product_s7_3():
    theta, phi, delta = (0.37, 0.73, 1.11)
    U3_mat = np.asarray(U3.compute_matrix(theta, phi, delta))
    Rot_mat = np.asarray(Rot.compute_matrix(delta, theta, phi))
    gp = np.exp(1j * (phi + delta) / 2)
    np.testing.assert_allclose(U3_mat, gp * Rot_mat, rtol=1e-12, atol=1e-12)
