# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace

def test_rx_init_s0_1():
    op = RX(0.5, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 1
    assert op.data == (0.5,)
    assert op.wires == qp.wires.Wires([0])

def test_rx_matrix_s0_2():
    theta = np.pi / 3
    mat = RX.compute_matrix(theta)
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_rx_matrix_unitary_s0_3():
    theta = 1.23
    mat = RX.compute_matrix(theta)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-10)

def test_rx_sparse_matrix_s0_4():
    theta = 0.7
    sp_mat = RX.compute_sparse_matrix(theta)
    dense = sp_mat.toarray()
    np.testing.assert_allclose(dense, RX.compute_matrix(theta), atol=1e-10)

def test_rx_generator_s0_5():
    op = RX(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)

def test_rx_adjoint_s0_6():
    op = RX(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    np.testing.assert_allclose(adj.data[0], -0.5)

def test_rx_pow_s0_7():
    op = RX(0.5, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert isinstance(result[0], RX)
    np.testing.assert_allclose(result[0].data[0], 1.0)

def test_rx_controlled_s0_8():
    op = RX(0.5, wires=0)
    ctrl = op._controlled(qp.wires.Wires([1]))
    assert isinstance(ctrl, qp.CRX)

def test_rx_simplify_identity_s0_9():
    op = RX(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_rx_simplify_nonzero_s0_10():
    op = RX(1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(simplified.data[0], 1.0)

def test_rx_single_qubit_rot_angles_s0_11():
    op = RX(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[1], 0.5)

def test_rx_basis_s0_12():
    assert RX.basis == 'X'

def test_rx_grad_method_s0_13():
    assert RX.grad_method == 'A'

def test_rx_parameter_frequencies_s0_14():
    assert RX.parameter_frequencies == [(1,)]

def test_rx_has_decomposition_false_s0_15():
    assert RX.has_decomposition is False

def test_rx_compute_decomposition_raises_s0_16():
    from pennylane.exceptions import DecompositionUndefinedError
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, qp.wires.Wires([0]))

def test_ry_init_s0_17():
    op = RY(0.5, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 1
    assert op.data == (0.5,)

def test_ry_matrix_s0_18():
    theta = np.pi / 4
    mat = RY.compute_matrix(theta)
    expected = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_ry_matrix_unitary_s0_19():
    theta = 2.0
    mat = RY.compute_matrix(theta)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-10)

def test_ry_sparse_matrix_s0_20():
    theta = 1.1
    sp_mat = RY.compute_sparse_matrix(theta)
    dense = sp_mat.toarray()
    np.testing.assert_allclose(dense, RY.compute_matrix(theta), atol=1e-10)

def test_ry_generator_s0_21():
    op = RY(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)

def test_ry_adjoint_s0_22():
    op = RY(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    np.testing.assert_allclose(adj.data[0], -0.5)

def test_ry_pow_s0_23():
    op = RY(0.5, wires=0)
    result = op.pow(3)
    assert len(result) == 1
    assert isinstance(result[0], RY)
    np.testing.assert_allclose(result[0].data[0], 1.5)

def test_ry_controlled_s0_24():
    op = RY(0.5, wires=0)
    ctrl = op._controlled(qp.wires.Wires([1]))
    assert isinstance(ctrl, qp.CRY)

def test_ry_simplify_identity_s0_25():
    op = RY(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_ry_simplify_nonzero_s0_26():
    op = RY(1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)

def test_ry_single_qubit_rot_angles_s0_27():
    op = RY(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[1], 0.5)
    np.testing.assert_allclose(angles[0], 0.0)
    np.testing.assert_allclose(angles[2], 0.0)

def test_ry_basis_s0_28():
    assert RY.basis == 'Y'

def test_ry_has_decomposition_false_s0_29():
    assert RY.has_decomposition is False

def test_ry_compute_decomposition_raises_s0_30():
    from pennylane.exceptions import DecompositionUndefinedError
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, qp.wires.Wires([0]))

def test_rz_init_s0_31():
    op = RZ(0.5, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 1
    assert op.data == (0.5,)

def test_rz_matrix_s0_32():
    theta = np.pi / 3
    mat = RZ.compute_matrix(theta)
    expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_rz_matrix_unitary_s0_33():
    theta = 1.5
    mat = RZ.compute_matrix(theta)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-10)

def test_rz_sparse_matrix_s0_34():
    theta = 0.8
    sp_mat = RZ.compute_sparse_matrix(theta)
    dense = sp_mat.toarray()
    np.testing.assert_allclose(dense, RZ.compute_matrix(theta), atol=1e-10)

def test_rz_eigvals_s0_35():
    theta = 1.0
    eigvals = RZ.compute_eigvals(theta)
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(eigvals, expected, atol=1e-10)

def test_rz_generator_s0_36():
    op = RZ(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)

def test_rz_adjoint_s0_37():
    op = RZ(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(adj.data[0], -0.5)

def test_rz_pow_s0_38():
    op = RZ(0.5, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert isinstance(result[0], RZ)
    np.testing.assert_allclose(result[0].data[0], 1.0)

def test_rz_controlled_s0_39():
    op = RZ(0.5, wires=0)
    ctrl = op._controlled(qp.wires.Wires([1]))
    assert isinstance(ctrl, qp.CRZ)

def test_rz_simplify_identity_s0_40():
    op = RZ(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_rz_simplify_nonzero_s0_41():
    op = RZ(1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)

def test_rz_single_qubit_rot_angles_s0_42():
    op = RZ(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[0], 0.5)
    np.testing.assert_allclose(angles[1], 0.0)
    np.testing.assert_allclose(angles[2], 0.0)

def test_rz_basis_s0_43():
    assert RZ.basis == 'Z'

def test_rz_has_decomposition_false_s0_44():
    assert RZ.has_decomposition is False

def test_rz_compute_decomposition_raises_s0_45():
    from pennylane.exceptions import DecompositionUndefinedError
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, qp.wires.Wires([0]))

def test_phaseshift_init_s0_46():
    op = PhaseShift(0.5, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 1
    assert op.data == (0.5,)

def test_phaseshift_matrix_s0_47():
    phi = np.pi / 4
    mat = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_phaseshift_matrix_unitary_s0_48():
    phi = 1.2
    mat = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-10)

def test_phaseshift_eigvals_s0_49():
    phi = 0.7
    eigvals = PhaseShift.compute_eigvals(phi)
    expected = np.array([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(eigvals, expected, atol=1e-10)

def test_phaseshift_decomposition_s0_50():
    phi = 0.5
    wires = qp.wires.Wires([0])
    ops = PhaseShift.compute_decomposition(phi, wires)
    assert len(ops) == 2
    assert isinstance(ops[0], RZ)
    assert isinstance(ops[1], qp.GlobalPhase)

def test_phaseshift_generator_s0_51():
    op = PhaseShift(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_phaseshift_adjoint_s0_52():
    op = PhaseShift(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    np.testing.assert_allclose(adj.data[0], -0.5)

def test_phaseshift_pow_s0_53():
    op = PhaseShift(0.5, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert isinstance(result[0], PhaseShift)
    np.testing.assert_allclose(result[0].data[0], 1.0)

def test_phaseshift_controlled_s0_54():
    op = PhaseShift(0.5, wires=0)
    ctrl = op._controlled(qp.wires.Wires([1]))
    assert isinstance(ctrl, qp.ControlledPhaseShift)

def test_phaseshift_simplify_identity_s0_55():
    op = PhaseShift(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_phaseshift_simplify_nonzero_s0_56():
    op = PhaseShift(1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)

def test_phaseshift_single_qubit_rot_angles_s0_57():
    op = PhaseShift(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[0], 0.5)

def test_phaseshift_basis_s0_58():
    assert PhaseShift.basis == 'Z'

def test_phaseshift_label_s0_59():
    op = PhaseShift(0.5, wires=0)
    label = op.label()
    assert 'Rϕ' in label

def test_rot_init_s0_60():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 3
    assert len(op.data) == 3

def test_rot_matrix_s0_61():
    phi, theta, omega = (0.1, 0.5, 0.3)
    mat = Rot.compute_matrix(phi, theta, omega)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_rot_matrix_unitary_s0_62():
    phi, theta, omega = (0.5, 1.0, 0.3)
    mat = Rot.compute_matrix(phi, theta, omega)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-10)

def test_rot_decomposition_s0_63():
    phi, theta, omega = (0.1, 0.5, 0.3)
    wires = qp.wires.Wires([0])
    ops = Rot.compute_decomposition(phi, theta, omega, wires)
    assert len(ops) == 3
    assert isinstance(ops[0], RZ)
    assert isinstance(ops[1], RY)
    assert isinstance(ops[2], RZ)

def test_rot_adjoint_s0_64():
    op = Rot(0.1, 0.5, 0.3, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.data[0], -0.3)
    np.testing.assert_allclose(adj.data[1], -0.5)
    np.testing.assert_allclose(adj.data[2], -0.1)

def test_rot_controlled_s0_65():
    op = Rot(0.1, 0.5, 0.3, wires=0)
    ctrl = op._controlled(qp.wires.Wires([1]))
    assert isinstance(ctrl, qp.CRot)

def test_rot_single_qubit_rot_angles_s0_66():
    op = Rot(0.1, 0.5, 0.3, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.1, 0.5, 0.3])

def test_rot_simplify_identity_s0_67():
    op = Rot(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_rot_simplify_to_rx_s0_68():
    op = Rot(np.pi / 2, 1.0, 7 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)

def test_rot_simplify_to_ry_s0_69():
    op = Rot(0.0, 1.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)

def test_rot_simplify_to_rz_s0_70():
    op = Rot(0.5, 0.0, 0.3, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)

def test_rot_simplify_to_hadamard_s0_71():
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Hadamard)

def test_rot_simplify_generic_s0_72():
    op = Rot(0.1, 0.5, 0.3, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Rot)

def test_rot_grad_method_s0_73():
    assert Rot.grad_method == 'A'

def test_rot_parameter_frequencies_s0_74():
    assert Rot.parameter_frequencies == [(1,), (1,), (1,)]

def test_u1_init_s0_75():
    op = U1(0.5, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 1
    assert op.data == (0.5,)

def test_u1_matrix_s0_76():
    phi = np.pi / 4
    mat = U1.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_u1_matrix_unitary_s0_77():
    phi = 1.0
    mat = U1.compute_matrix(phi)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-10)

def test_u1_decomposition_s0_78():
    phi = 0.5
    wires = qp.wires.Wires([0])
    ops = U1.compute_decomposition(phi, wires)
    assert len(ops) == 1
    assert isinstance(ops[0], PhaseShift)

def test_u1_generator_s0_79():
    op = U1(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_u1_adjoint_s0_80():
    op = U1(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    np.testing.assert_allclose(adj.data[0], -0.5)

def test_u1_pow_s0_81():
    op = U1(0.5, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert isinstance(result[0], U1)
    np.testing.assert_allclose(result[0].data[0], 1.0)

def test_u1_simplify_identity_s0_82():
    op = U1(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_u1_simplify_nonzero_s0_83():
    op = U1(1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U1)

def test_u1_grad_method_s0_84():
    assert U1.grad_method == 'A'

def test_u2_init_s0_85():
    op = U2(0.1, 0.5, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 2
    assert len(op.data) == 2

def test_u2_matrix_s0_86():
    phi, delta = (0.3, 0.7)
    mat = U2.compute_matrix(phi, delta)
    expected = np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_u2_matrix_unitary_s0_87():
    phi, delta = (0.5, 1.0)
    mat = U2.compute_matrix(phi, delta)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-10)

def test_u2_decomposition_s0_88():
    phi, delta = (0.3, 0.7)
    wires = qp.wires.Wires([0])
    ops = U2.compute_decomposition(phi, delta, wires)
    assert len(ops) == 3
    assert isinstance(ops[0], Rot)
    assert isinstance(ops[1], PhaseShift)
    assert isinstance(ops[2], PhaseShift)

def test_u2_adjoint_s0_89():
    op = U2(0.3, 0.7, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    expected_new_delta = np.mod(np.pi - 0.3, 2 * np.pi)
    expected_new_phi = np.mod(np.pi - 0.7, 2 * np.pi)
    np.testing.assert_allclose(adj.data[0], expected_new_phi)
    np.testing.assert_allclose(adj.data[1], expected_new_delta)

def test_u2_simplify_identity_s0_90():
    op = U2(0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)

def test_u2_simplify_to_rx_s0_91():
    op = U2(3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)

def test_u2_simplify_generic_s0_92():
    op = U2(0.3, 0.7, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U2)

def test_u2_grad_method_s0_93():
    assert U2.grad_method == 'A'

def test_u3_init_s0_94():
    op = U3(0.1, 0.2, 0.3, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 3
    assert len(op.data) == 3

def test_u3_matrix_s0_95():
    theta, phi, delta = (0.5, 0.3, 0.7)
    mat = U3.compute_matrix(theta, phi, delta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_u3_matrix_unitary_s0_96():
    theta, phi, delta = (1.0, 0.5, 0.3)
    mat = U3.compute_matrix(theta, phi, delta)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-10)

def test_u3_decomposition_s0_97():
    theta, phi, delta = (0.5, 0.3, 0.7)
    wires = qp.wires.Wires([0])
    ops = U3.compute_decomposition(theta, phi, delta, wires)
    assert len(ops) == 3
    assert isinstance(ops[0], Rot)
    assert isinstance(ops[1], PhaseShift)
    assert isinstance(ops[2], PhaseShift)

def test_u3_adjoint_s0_98():
    op = U3(0.5, 0.3, 0.7, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    expected_new_delta = np.mod(np.pi - 0.3, 2 * np.pi)
    expected_new_phi = np.mod(np.pi - 0.7, 2 * np.pi)
    np.testing.assert_allclose(adj.data[0], 0.5)
    np.testing.assert_allclose(adj.data[1], expected_new_phi)
    np.testing.assert_allclose(adj.data[2], expected_new_delta)

def test_u3_simplify_identity_s0_99():
    op = U3(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_u3_simplify_to_phaseshift_s0_100():
    op = U3(0.0, 1.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)

def test_u3_simplify_to_rx_s0_101():
    op = U3(1.0, 3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)

def test_u3_simplify_to_ry_s0_102():
    op = U3(1.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)

def test_u3_simplify_generic_s0_103():
    op = U3(0.5, 0.3, 0.7, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U3)

def test_u3_grad_method_s0_104():
    assert U3.grad_method == 'A'

def test_can_replace_equal_s0_105():
    assert _can_replace(1.0, 1.0) is True

def test_can_replace_close_s0_106():
    assert _can_replace(1.0, 1.0 + 1e-12) is True

def test_can_replace_not_equal_s0_107():
    assert _can_replace(1.0, 2.0) is False

def test_rx_matrix_matches_qml_s0_108():
    theta = 0.7
    op = RX(theta, wires=0)
    np.testing.assert_allclose(op.matrix(), RX.compute_matrix(theta), atol=1e-10)

def test_ry_matrix_matches_qml_s0_109():
    theta = 0.7
    op = RY(theta, wires=0)
    np.testing.assert_allclose(op.matrix(), RY.compute_matrix(theta), atol=1e-10)

def test_rz_matrix_matches_qml_s0_110():
    theta = 0.7
    op = RZ(theta, wires=0)
    np.testing.assert_allclose(op.matrix(), RZ.compute_matrix(theta), atol=1e-10)

def test_phaseshift_matrix_matches_qml_s0_111():
    phi = 0.7
    op = PhaseShift(phi, wires=0)
    np.testing.assert_allclose(op.matrix(), PhaseShift.compute_matrix(phi), atol=1e-10)

def test_rot_matrix_matches_qml_s0_112():
    phi, theta, omega = (0.1, 0.5, 0.3)
    op = Rot(phi, theta, omega, wires=0)
    np.testing.assert_allclose(op.matrix(), Rot.compute_matrix(phi, theta, omega), atol=1e-10)

def test_u1_matrix_matches_qml_s0_113():
    phi = 0.7
    op = U1(phi, wires=0)
    np.testing.assert_allclose(op.matrix(), U1.compute_matrix(phi), atol=1e-10)

def test_u2_matrix_matches_qml_s0_114():
    phi, delta = (0.3, 0.7)
    op = U2(phi, delta, wires=0)
    np.testing.assert_allclose(op.matrix(), U2.compute_matrix(phi, delta), atol=1e-10)

def test_u3_matrix_matches_qml_s0_115():
    theta, phi, delta = (0.5, 0.3, 0.7)
    op = U3(theta, phi, delta, wires=0)
    np.testing.assert_allclose(op.matrix(), U3.compute_matrix(theta, phi, delta), atol=1e-10)

def test_rx_batched_matrix_s0_116():
    thetas = np.array([0.0, np.pi / 2, np.pi])
    mat = RX.compute_matrix(thetas)
    assert mat.shape == (3, 2, 2)
    np.testing.assert_allclose(mat[0], np.eye(2), atol=1e-10)
    c = np.cos(np.pi / 4)
    s = np.sin(np.pi / 4)
    np.testing.assert_allclose(mat[1], [[c, -1j * s], [-1j * s, c]], atol=1e-10)
    np.testing.assert_allclose(mat[2], [[0, -1j], [-1j, 0]], atol=1e-10)

def test_ry_batched_matrix_s0_117():
    thetas = np.array([0.0, np.pi])
    mat = RY.compute_matrix(thetas)
    assert mat.shape == (2, 2, 2)
    np.testing.assert_allclose(mat[0], np.eye(2), atol=1e-10)
    np.testing.assert_allclose(mat[1], [[0, -1], [1, 0]], atol=1e-10)

def test_rz_batched_matrix_s0_118():
    thetas = np.array([0.0, np.pi])
    mat = RZ.compute_matrix(thetas)
    assert mat.shape == (2, 2, 2)
    np.testing.assert_allclose(mat[0], np.eye(2), atol=1e-10)

def test_rz_batched_eigvals_s0_119():
    thetas = np.array([0.0, np.pi])
    eigvals = RZ.compute_eigvals(thetas)
    assert eigvals.shape == (2, 2)
    np.testing.assert_allclose(eigvals[0], [1.0, 1.0], atol=1e-10)

def test_phaseshift_batched_matrix_s0_120():
    phis = np.array([0.0, np.pi / 2])
    mat = PhaseShift.compute_matrix(phis)
    assert mat.shape == (2, 2, 2)
    np.testing.assert_allclose(mat[0], np.eye(2), atol=1e-10)

def test_phaseshift_batched_eigvals_s0_121():
    phis = np.array([0.0, np.pi])
    eigvals = PhaseShift.compute_eigvals(phis)
    assert eigvals.shape == (2, 2)
    np.testing.assert_allclose(eigvals[0], [1.0, 1.0], atol=1e-10)

@pytest.mark.parametrize('op_cls', [RX, RY, RZ, PhaseShift, U1])
def test_adjoint_roundtrip_single_param_s0_122(op_cls):
    op = op_cls(0.5, wires=0)
    adj = op.adjoint()
    adj_adj = adj.adjoint()
    np.testing.assert_allclose(adj_adj.data[0], op.data[0], atol=1e-10)

def test_rot_adjoint_roundtrip_s0_123():
    op = Rot(0.1, 0.5, 0.3, wires=0)
    adj = op.adjoint()
    adj_adj = adj.adjoint()
    np.testing.assert_allclose(adj_adj.data, op.data, atol=1e-10)

def test_phaseshift_decomposition_matrix_s0_124():
    """PhaseShift = RZ(phi) * GlobalPhase(-phi/2).
    GlobalPhase is a scalar (1x1 matrix), so we multiply the scalar
    into the RZ matrix rather than doing a matmul."""
    phi = 0.7
    wires = qp.wires.Wires([0])
    ops = PhaseShift.compute_decomposition(phi, wires)
    rz_mat = ops[0].matrix()
    gp_mat = ops[1].matrix()
    combined = rz_mat * gp_mat[0, 0]
    np.testing.assert_allclose(combined, PhaseShift.compute_matrix(phi), atol=1e-10)

def test_rot_decomposition_matrix_s0_125():
    """Rot(phi, theta, omega) decomposes to [RZ(phi), RY(theta), RZ(omega)].
    In matrix form the product is RZ(omega) @ RY(theta) @ RZ(phi)
    (rightmost applied first)."""
    phi, theta, omega = (0.1, 0.5, 0.3)
    wires = qp.wires.Wires([0])
    ops = Rot.compute_decomposition(phi, theta, omega, wires)
    combined = ops[2].matrix() @ ops[1].matrix() @ ops[0].matrix()
    np.testing.assert_allclose(combined, Rot.compute_matrix(phi, theta, omega), atol=1e-10)

def test_u1_decomposition_matrix_s0_126():
    phi = 0.7
    wires = qp.wires.Wires([0])
    ops = U1.compute_decomposition(phi, wires)
    combined = ops[0].matrix()
    np.testing.assert_allclose(combined, U1.compute_matrix(phi), atol=1e-10)

def test_u2_decomposition_matrix_s0_127():
    """U2(phi, delta) decomposes to [Rot(delta, pi/2, -delta), PhaseShift(delta), PhaseShift(phi)].
    Matrix product: last applied first → rightmost in product."""
    phi, delta = (0.3, 0.7)
    wires = qp.wires.Wires([0])
    ops = U2.compute_decomposition(phi, delta, wires)
    combined = ops[2].matrix() @ ops[1].matrix() @ ops[0].matrix()
    np.testing.assert_allclose(combined, U2.compute_matrix(phi, delta), atol=1e-10)

def test_u3_decomposition_matrix_s0_128():
    """U3(theta, phi, delta) decomposes to [Rot(delta, theta, -delta), PhaseShift(delta), PhaseShift(phi)].
    Matrix product: last applied first → rightmost in product."""
    theta, phi, delta = (0.5, 0.3, 0.7)
    wires = qp.wires.Wires([0])
    ops = U3.compute_decomposition(theta, phi, delta, wires)
    combined = ops[2].matrix() @ ops[1].matrix() @ ops[0].matrix()
    np.testing.assert_allclose(combined, U3.compute_matrix(theta, phi, delta), atol=1e-10)

def test_rx_resource_params_s0_129():
    op = RX(0.5, wires=0)
    assert op.resource_params == {}

def test_ry_resource_params_s0_130():
    op = RY(0.5, wires=0)
    assert op.resource_params == {}

def test_rz_resource_params_s0_131():
    op = RZ(0.5, wires=0)
    assert op.resource_params == {}

def test_phaseshift_resource_params_s0_132():
    op = PhaseShift(0.5, wires=0)
    assert op.resource_params == {}

def test_rot_resource_params_s0_133():
    op = Rot(0.1, 0.5, 0.3, wires=0)
    assert op.resource_params == {}

def test_u1_resource_params_s0_134():
    op = U1(0.5, wires=0)
    assert op.resource_params == {}

def test_u2_resource_params_s0_135():
    op = U2(0.3, 0.7, wires=0)
    assert op.resource_params == {}

def test_u3_resource_params_s0_136():
    op = U3(0.5, 0.3, 0.7, wires=0)
    assert op.resource_params == {}

def test_rx_ndim_params_s0_137():
    assert RX.ndim_params == (0,)

def test_ry_ndim_params_s0_138():
    assert RY.ndim_params == (0,)

def test_rz_ndim_params_s0_139():
    assert RZ.ndim_params == (0,)

def test_phaseshift_ndim_params_s0_140():
    assert PhaseShift.ndim_params == (0,)

def test_rot_ndim_params_s0_141():
    assert Rot.ndim_params == (0, 0, 0)

def test_u1_ndim_params_s0_142():
    assert U1.ndim_params == (0,)

def test_u2_ndim_params_s0_143():
    assert U2.ndim_params == (0, 0)

def test_u3_ndim_params_s0_144():
    assert U3.ndim_params == (0, 0, 0)

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def test_can_replace_equal_values_s1_1():
    assert _can_replace(np.float64(1.0), 1.0) is True

def test_can_replace_close_values_s1_2():
    assert _can_replace(1.0 + 1e-12, 1.0) is True

def test_can_replace_different_values_s1_3():
    assert _can_replace(1.0, 2.0) is False

def test_can_replace_with_array_s1_4():
    assert _can_replace(np.array([1.0, 2.0]), np.array([1.0, 2.0])) is True

def test_rx_compute_decomposition_raises_s1_5():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)

def test_rx_matrix_unitarity_s1_6():
    mat = RX.compute_matrix(0.7)
    identity = mat.conj().T @ mat
    np.testing.assert_allclose(identity, np.eye(2), atol=1e-10)

def test_rx_matrix_zero_angle_s1_7():
    mat = RX.compute_matrix(0.0)
    np.testing.assert_allclose(mat, np.eye(2), atol=1e-10)

def test_rx_matrix_pi_s1_8():
    mat = RX.compute_matrix(np.pi)
    expected = np.array([[0, -1j], [-1j, 0]])
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_rx_sparse_matrix_default_format_s1_9():
    sp_mat = RX.compute_sparse_matrix(0.5)
    dense = sp_mat.toarray()
    np.testing.assert_allclose(dense, RX.compute_matrix(0.5), atol=1e-10)

def test_rx_sparse_matrix_coo_format_s1_10():
    sp_mat = RX.compute_sparse_matrix(0.5, format='coo')
    assert sp_mat.format == 'coo'

def test_rx_adjoint_s1_11():
    op = RX(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    np.testing.assert_allclose(adj.data[0], -0.5)

def test_rx_pow_s1_12():
    op = RX(0.5, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].data[0], 1.0)

def test_rx_simplify_to_identity_s1_13():
    op = RX(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_rx_simplify_nonzero_s1_14():
    op = RX(1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(simplified.data[0], 1.0)

def test_rx_single_qubit_rot_angles_s1_15():
    op = RX(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[0], np.pi / 2)
    np.testing.assert_allclose(angles[1], 0.5)
    np.testing.assert_allclose(angles[2], -np.pi / 2)

def test_rx_controlled_s1_16():
    op = RX(0.5, wires=0)
    ctrl = op._controlled(1)
    assert isinstance(ctrl, qp.CRX)

def test_rx_generator_s1_17():
    op = RX(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)

def test_rx_resource_params_s1_18():
    op = RX(0.5, wires=0)
    assert op.resource_params == {}

def test_ry_compute_decomposition_raises_s1_19():
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)

def test_ry_matrix_unitarity_s1_20():
    mat = RY.compute_matrix(1.2)
    identity = mat.conj().T @ mat
    np.testing.assert_allclose(identity, np.eye(2), atol=1e-10)

def test_ry_matrix_zero_s1_21():
    mat = RY.compute_matrix(0.0)
    np.testing.assert_allclose(mat, np.eye(2), atol=1e-10)

def test_ry_matrix_pi_s1_22():
    mat = RY.compute_matrix(np.pi)
    expected = np.array([[0, -1], [1, 0]])
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_ry_sparse_matrix_default_s1_23():
    sp_mat = RY.compute_sparse_matrix(0.5)
    np.testing.assert_allclose(sp_mat.toarray(), RY.compute_matrix(0.5), atol=1e-10)

def test_ry_sparse_matrix_dia_format_s1_24():
    sp_mat = RY.compute_sparse_matrix(0.5, format='dia')
    assert sp_mat.format == 'dia'

def test_ry_adjoint_s1_25():
    op = RY(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    np.testing.assert_allclose(adj.data[0], -0.5)

def test_ry_pow_s1_26():
    op = RY(0.5, wires=0)
    result = op.pow(3)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].data[0], 1.5)

def test_ry_simplify_to_identity_s1_27():
    op = RY(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_ry_simplify_nonzero_s1_28():
    op = RY(1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)

def test_ry_single_qubit_rot_angles_s1_29():
    op = RY(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.0, 0.5, 0.0])

def test_ry_controlled_s1_30():
    op = RY(0.5, wires=0)
    ctrl = op._controlled(1)
    assert isinstance(ctrl, qp.CRY)

def test_ry_generator_s1_31():
    op = RY(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)

def test_rz_compute_decomposition_raises_s1_32():
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_rz_matrix_unitarity_s1_33():
    mat = RZ.compute_matrix(0.8)
    identity = mat.conj().T @ mat
    np.testing.assert_allclose(identity, np.eye(2), atol=1e-10)

def test_rz_matrix_zero_s1_34():
    mat = RZ.compute_matrix(0.0)
    np.testing.assert_allclose(mat, np.eye(2), atol=1e-10)

def test_rz_matrix_pi_s1_35():
    mat = RZ.compute_matrix(np.pi)
    expected = np.diag([np.exp(-0.5j * np.pi), np.exp(0.5j * np.pi)])
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_rz_compute_eigvals_s1_36():
    ev = RZ.compute_eigvals(0.5)
    expected = np.array([np.exp(-0.25j), np.exp(0.25j)])
    np.testing.assert_allclose(ev, expected, atol=1e-10)

def test_rz_sparse_matrix_default_s1_37():
    sp_mat = RZ.compute_sparse_matrix(0.5)
    np.testing.assert_allclose(sp_mat.toarray(), RZ.compute_matrix(0.5), atol=1e-10)

def test_rz_sparse_matrix_lil_format_s1_38():
    sp_mat = RZ.compute_sparse_matrix(0.5, format='lil')
    assert sp_mat.format == 'lil'

def test_rz_adjoint_s1_39():
    op = RZ(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(adj.data[0], -0.5)

def test_rz_pow_s1_40():
    op = RZ(0.5, wires=0)
    result = op.pow(-1)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].data[0], -0.5)

def test_rz_simplify_to_identity_s1_41():
    op = RZ(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_rz_simplify_nonzero_s1_42():
    op = RZ(1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)

def test_rz_single_qubit_rot_angles_s1_43():
    op = RZ(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.5, 0.0, 0.0])

def test_rz_controlled_s1_44():
    op = RZ(0.5, wires=0)
    ctrl = op._controlled(1)
    assert isinstance(ctrl, qp.CRZ)

def test_rz_generator_s1_45():
    op = RZ(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)

def test_phaseshift_matrix_unitarity_s1_46():
    mat = PhaseShift.compute_matrix(0.7)
    identity = mat.conj().T @ mat
    np.testing.assert_allclose(identity, np.eye(2), atol=1e-10)

def test_phaseshift_matrix_zero_s1_47():
    mat = PhaseShift.compute_matrix(0.0)
    np.testing.assert_allclose(mat, np.eye(2), atol=1e-10)

def test_phaseshift_compute_eigvals_s1_48():
    ev = PhaseShift.compute_eigvals(0.5)
    expected = np.array([1.0, np.exp(0.5j)])
    np.testing.assert_allclose(ev, expected, atol=1e-10)

def test_phaseshift_compute_decomposition_s1_49():
    ops = PhaseShift.compute_decomposition(0.5, wires=0)
    assert len(ops) == 2
    assert isinstance(ops[0], RZ)
    assert isinstance(ops[1], qp.GlobalPhase)

def test_phaseshift_adjoint_s1_50():
    op = PhaseShift(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    np.testing.assert_allclose(adj.data[0], -0.5)

def test_phaseshift_pow_s1_51():
    op = PhaseShift(0.5, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].data[0], 1.0)

def test_phaseshift_simplify_to_identity_s1_52():
    op = PhaseShift(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_phaseshift_simplify_nonzero_s1_53():
    op = PhaseShift(1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)

def test_phaseshift_single_qubit_rot_angles_s1_54():
    op = PhaseShift(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.5, 0.0, 0.0])

def test_phaseshift_controlled_s1_55():
    op = PhaseShift(0.5, wires=0)
    ctrl = op._controlled(1)
    assert isinstance(ctrl, qp.ControlledPhaseShift)

def test_phaseshift_label_default_s1_56():
    op = PhaseShift(0.5, wires=0)
    lbl = op.label()
    assert 'Rϕ' in lbl

def test_phaseshift_label_custom_base_s1_57():
    op = PhaseShift(0.5, wires=0)
    lbl = op.label(base_label='PS')
    assert 'PS' in lbl

def test_phaseshift_generator_s1_58():
    op = PhaseShift(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_rot_matrix_unitarity_s1_59():
    mat = Rot.compute_matrix(0.1, 0.2, 0.3)
    identity = mat.conj().T @ mat
    np.testing.assert_allclose(identity, np.eye(2), atol=1e-10)

def test_rot_matrix_zero_angles_s1_60():
    mat = Rot.compute_matrix(0.0, 0.0, 0.0)
    np.testing.assert_allclose(mat, np.eye(2), atol=1e-10)

def test_rot_compute_decomposition_s1_61():
    ops = Rot.compute_decomposition(0.1, 0.2, 0.3, wires=0)
    assert len(ops) == 3
    assert isinstance(ops[0], RZ)
    assert isinstance(ops[1], RY)
    assert isinstance(ops[2], RZ)

def test_rot_adjoint_s1_62():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.data[0], -0.3)
    np.testing.assert_allclose(adj.data[1], -0.2)
    np.testing.assert_allclose(adj.data[2], -0.1)

def test_rot_single_qubit_rot_angles_s1_63():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [0.1, 0.2, 0.3])

def test_rot_controlled_s1_64():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    ctrl = op._controlled(1)
    assert isinstance(ctrl, qp.CRot)

def test_rot_simplify_all_zero_s1_65():
    op = Rot(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_rot_simplify_to_rx_s1_66():
    op = Rot(np.pi / 2, 1.0, 7 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)

def test_rot_simplify_to_ry_s1_67():
    op = Rot(0.0, 1.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)

def test_rot_simplify_to_rz_s1_68():
    op = Rot(0.5, 0.0, 0.3, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)

def test_rot_simplify_to_hadamard_s1_69():
    from pennylane.ops.qubit.non_parametric_ops import Hadamard
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Hadamard)

def test_rot_simplify_generic_s1_70():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Rot)

def test_u1_matrix_unitarity_s1_71():
    mat = U1.compute_matrix(0.5)
    identity = mat.conj().T @ mat
    np.testing.assert_allclose(identity, np.eye(2), atol=1e-10)

def test_u1_matrix_zero_s1_72():
    mat = U1.compute_matrix(0.0)
    np.testing.assert_allclose(mat, np.eye(2), atol=1e-10)

def test_u1_compute_decomposition_s1_73():
    ops = U1.compute_decomposition(0.5, wires=0)
    assert len(ops) == 1
    assert isinstance(ops[0], PhaseShift)

def test_u1_adjoint_s1_74():
    op = U1(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    np.testing.assert_allclose(adj.data[0], -0.5)

def test_u1_pow_s1_75():
    op = U1(0.5, wires=0)
    result = op.pow(3)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].data[0], 1.5)

def test_u1_simplify_to_identity_s1_76():
    op = U1(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_u1_simplify_nonzero_s1_77():
    op = U1(1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U1)

def test_u1_generator_s1_78():
    op = U1(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_u2_matrix_unitarity_s1_79():
    mat = U2.compute_matrix(0.1, 0.2)
    identity = mat.conj().T @ mat
    np.testing.assert_allclose(identity, np.eye(2), atol=1e-10)

def test_u2_compute_decomposition_s1_80():
    ops = U2.compute_decomposition(0.1, 0.2, wires=0)
    assert len(ops) == 3
    assert isinstance(ops[0], Rot)
    assert isinstance(ops[1], PhaseShift)
    assert isinstance(ops[2], PhaseShift)

def test_u2_adjoint_s1_81():
    op = U2(0.1, 0.2, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    expected_delta = np.mod(np.pi - 0.1, 2 * np.pi)
    expected_phi = np.mod(np.pi - 0.2, 2 * np.pi)
    np.testing.assert_allclose(adj.data[0], expected_phi)
    np.testing.assert_allclose(adj.data[1], expected_delta)

def test_u2_simplify_to_ry_s1_82():
    op = U2(0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)

def test_u2_simplify_to_rx_pi_half_s1_83():
    op = U2(3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)

def test_u2_simplify_to_rx_3pi_half_s1_84():
    op = U2(np.pi / 2, 3 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)

def test_u2_simplify_generic_s1_85():
    op = U2(0.1, 0.2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U2)

def test_u3_matrix_unitarity_s1_86():
    mat = U3.compute_matrix(0.1, 0.2, 0.3)
    identity = mat.conj().T @ mat
    np.testing.assert_allclose(identity, np.eye(2), atol=1e-10)

def test_u3_compute_decomposition_s1_87():
    ops = U3.compute_decomposition(0.1, 0.2, 0.3, wires=0)
    assert len(ops) == 3
    assert isinstance(ops[0], Rot)
    assert isinstance(ops[1], PhaseShift)
    assert isinstance(ops[2], PhaseShift)

def test_u3_adjoint_s1_88():
    op = U3(0.1, 0.2, 0.3, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    expected_delta = np.mod(np.pi - 0.2, 2 * np.pi)
    expected_phi = np.mod(np.pi - 0.3, 2 * np.pi)
    np.testing.assert_allclose(adj.data[0], 0.1)
    np.testing.assert_allclose(adj.data[1], expected_phi)
    np.testing.assert_allclose(adj.data[2], expected_delta)

def test_u3_simplify_to_identity_s1_89():
    op = U3(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_u3_simplify_to_phaseshift_s1_90():
    op = U3(0.0, 1.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)

def test_u3_simplify_to_rx_s1_91():
    op = U3(1.0, 3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)

def test_u3_simplify_to_ry_s1_92():
    op = U3(1.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)

def test_u3_simplify_generic_s1_93():
    op = U3(0.1, 0.2, 0.3, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U3)

def test_rx_matrix_batched_s1_94():
    thetas = np.array([0.0, np.pi / 2, np.pi])
    mat = RX.compute_matrix(thetas)
    assert mat.shape == (3, 2, 2)
    for i in range(3):
        identity = mat[i].conj().T @ mat[i]
        np.testing.assert_allclose(identity, np.eye(2), atol=1e-10)

def test_rz_matrix_batched_s1_95():
    thetas = np.array([0.0, np.pi / 2, np.pi])
    mat = RZ.compute_matrix(thetas)
    assert mat.shape == (3, 2, 2)

def test_rz_eigvals_batched_s1_96():
    thetas = np.array([0.0, np.pi])
    ev = RZ.compute_eigvals(thetas)
    assert ev.shape == (2, 2)

def test_phaseshift_matrix_batched_s1_97():
    phis = np.array([0.0, np.pi / 2])
    mat = PhaseShift.compute_matrix(phis)
    assert mat.shape == (2, 2, 2)

def test_phaseshift_eigvals_batched_s1_98():
    phis = np.array([0.0, np.pi])
    ev = PhaseShift.compute_eigvals(phis)
    assert ev.shape == (2, 2)

def test_u1_matrix_batched_s1_99():
    phis = np.array([0.0, np.pi])
    mat = U1.compute_matrix(phis)
    assert mat.shape == (2, 2, 2)

def test_rx_negative_angle_s1_100():
    mat = RX.compute_matrix(-np.pi)
    expected = np.array([[0, 1j], [1j, 0]])
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_rz_large_angle_s1_101():
    mat = RZ.compute_matrix(100 * np.pi)
    identity = mat.conj().T @ mat
    np.testing.assert_allclose(identity, np.eye(2), atol=1e-10)

def test_rot_large_angles_s1_102():
    mat = Rot.compute_matrix(10.0, 20.0, 30.0)
    identity = mat.conj().T @ mat
    np.testing.assert_allclose(identity, np.eye(2), atol=1e-10)

def test_rx_num_params_s1_103():
    assert RX.num_params == 1

def test_ry_num_params_s1_104():
    assert RY.num_params == 1

def test_rz_num_params_s1_105():
    assert RZ.num_params == 1

def test_rot_num_params_s1_106():
    assert Rot.num_params == 3

def test_u2_num_params_s1_107():
    assert U2.num_params == 2

def test_u3_num_params_s1_108():
    assert U3.num_params == 3

def test_rx_grad_method_s1_109():
    assert RX.grad_method == 'A'

def test_rot_grad_method_s1_110():
    assert Rot.grad_method == 'A'

def test_rx_parameter_frequencies_s1_111():
    assert RX.parameter_frequencies == [(1,)]

def test_rot_parameter_frequencies_s1_112():
    assert Rot.parameter_frequencies == [(1,), (1,), (1,)]
