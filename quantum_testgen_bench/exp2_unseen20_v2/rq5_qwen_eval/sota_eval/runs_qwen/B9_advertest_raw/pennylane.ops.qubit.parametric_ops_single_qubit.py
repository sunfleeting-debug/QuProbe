# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, Rot, PhaseShift, U1, U2, U3, _can_replace
from pennylane.exceptions import DecompositionUndefinedError

def test_can_replace_equal_values_s0_1():
    assert _can_replace(0.0, 0.0) is True

def test_can_replace_close_values_s0_2():
    assert _can_replace(1e-10, 0.0) is True

def test_can_replace_different_values_s0_3():
    assert _can_replace(1.0, 2.0) is False

def test_rx_init_s0_4():
    op = RX(0.5, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 1
    assert op.data[0] == 0.5
    assert op.wires == qp.wires.Wires([0])

def test_rx_matrix_s0_5():
    theta = 0.54
    mat = RX.compute_matrix(theta)
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
    assert np.allclose(mat, expected, atol=1e-07)

def test_rx_matrix_zero_s0_6():
    mat = RX.compute_matrix(0.0)
    expected = np.eye(2, dtype=complex)
    assert np.allclose(mat, expected, atol=1e-07)

def test_rx_matrix_pi_s0_7():
    mat = RX.compute_matrix(np.pi)
    expected = np.array([[0, -1j], [-1j, 0]], dtype=complex)
    assert np.allclose(mat, expected, atol=1e-07)

def test_rx_sparse_matrix_s0_8():
    theta = 0.54
    sparse = RX.compute_sparse_matrix(theta)
    dense = sparse.toarray()
    expected = RX.compute_matrix(theta)
    assert np.allclose(dense, expected, atol=1e-07)

def test_rx_generator_s0_9():
    op = RX(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)

def test_rx_adjoint_s0_10():
    op = RX(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    assert np.isclose(adj.data[0], -0.5)

def test_rx_pow_s0_11():
    op = RX(0.5, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert isinstance(result[0], RX)
    assert np.isclose(result[0].data[0], 1.0)

def test_rx_pow_negative_s0_12():
    op = RX(0.5, wires=0)
    result = op.pow(-1)
    assert np.isclose(result[0].data[0], -0.5)

def test_rx_controlled_s0_13():
    op = RX(0.5, wires=1)
    ctrl = op._controlled(qp.wires.Wires([0]))
    assert isinstance(ctrl, qp.CRX)

def test_rx_simplify_zero_s0_14():
    op = RX(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_rx_simplify_nonzero_s0_15():
    op = RX(1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.isclose(simplified.data[0], 1.0)

def test_rx_simplify_mod_s0_16():
    op = RX(4 * np.pi + 1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.isclose(simplified.data[0], 1.0)

def test_rx_single_qubit_rot_angles_s0_17():
    op = RX(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    assert np.isclose(angles[0], np.pi / 2)
    assert np.isclose(angles[1], 0.5)
    assert np.isclose(angles[2], -np.pi / 2)

def test_rx_compute_decomposition_raises_s0_18():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, qp.wires.Wires([0]))

def test_rx_parameter_frequencies_s0_19():
    assert RX.parameter_frequencies == [(1,)]

def test_rx_grad_method_s0_20():
    assert RX.grad_method == 'A'

def test_rx_basis_s0_21():
    assert RX.basis == 'X'

def test_rx_resource_params_s0_22():
    op = RX(0.5, wires=0)
    assert op.resource_params == {}

def test_ry_init_s0_23():
    op = RY(0.5, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 1
    assert op.data[0] == 0.5

def test_ry_matrix_s0_24():
    theta = 0.54
    mat = RY.compute_matrix(theta)
    expected = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
    assert np.allclose(mat, expected, atol=1e-07)

def test_ry_matrix_zero_s0_25():
    mat = RY.compute_matrix(0.0)
    expected = np.eye(2, dtype=complex)
    assert np.allclose(mat, expected, atol=1e-07)

def test_ry_matrix_pi_s0_26():
    mat = RY.compute_matrix(np.pi)
    expected = np.array([[0, -1], [1, 0]], dtype=complex)
    assert np.allclose(mat, expected, atol=1e-07)

def test_ry_sparse_matrix_s0_27():
    theta = 0.54
    sparse = RY.compute_sparse_matrix(theta)
    dense = sparse.toarray()
    expected = RY.compute_matrix(theta)
    assert np.allclose(dense, expected, atol=1e-07)

def test_ry_generator_s0_28():
    op = RY(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)

def test_ry_adjoint_s0_29():
    op = RY(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    assert np.isclose(adj.data[0], -0.5)

def test_ry_pow_s0_30():
    op = RY(0.5, wires=0)
    result = op.pow(3)
    assert len(result) == 1
    assert isinstance(result[0], RY)
    assert np.isclose(result[0].data[0], 1.5)

def test_ry_controlled_s0_31():
    op = RY(0.5, wires=1)
    ctrl = op._controlled(qp.wires.Wires([0]))
    assert isinstance(ctrl, qp.CRY)

def test_ry_simplify_zero_s0_32():
    op = RY(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_ry_simplify_nonzero_s0_33():
    op = RY(1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.isclose(simplified.data[0], 1.0)

def test_ry_single_qubit_rot_angles_s0_34():
    op = RY(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    assert np.isclose(angles[0], 0.0)
    assert np.isclose(angles[1], 0.5)
    assert np.isclose(angles[2], 0.0)

def test_ry_compute_decomposition_raises_s0_35():
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, qp.wires.Wires([0]))

def test_ry_parameter_frequencies_s0_36():
    assert RY.parameter_frequencies == [(1,)]

def test_ry_basis_s0_37():
    assert RY.basis == 'Y'

def test_ry_resource_params_s0_38():
    op = RY(0.5, wires=0)
    assert op.resource_params == {}

def test_rz_init_s0_39():
    op = RZ(0.5, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 1
    assert op.data[0] == 0.5

def test_rz_matrix_s0_40():
    theta = 0.54
    mat = RZ.compute_matrix(theta)
    expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
    assert np.allclose(mat, expected, atol=1e-07)

def test_rz_matrix_zero_s0_41():
    mat = RZ.compute_matrix(0.0)
    expected = np.eye(2, dtype=complex)
    assert np.allclose(mat, expected, atol=1e-07)

def test_rz_matrix_pi_s0_42():
    mat = RZ.compute_matrix(np.pi)
    expected = np.array([[-1j, 0], [0, 1j]], dtype=complex)
    assert np.allclose(mat, expected, atol=1e-07)

def test_rz_sparse_matrix_s0_43():
    theta = 0.54
    sparse = RZ.compute_sparse_matrix(theta)
    dense = sparse.toarray()
    expected = RZ.compute_matrix(theta)
    assert np.allclose(dense, expected, atol=1e-07)

def test_rz_eigvals_s0_44():
    theta = 0.54
    eigvals = RZ.compute_eigvals(theta)
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    assert np.allclose(eigvals, expected, atol=1e-07)

def test_rz_generator_s0_45():
    op = RZ(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)

def test_rz_adjoint_s0_46():
    op = RZ(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    assert np.isclose(adj.data[0], -0.5)

def test_rz_pow_s0_47():
    op = RZ(0.5, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert isinstance(result[0], RZ)
    assert np.isclose(result[0].data[0], 1.0)

def test_rz_controlled_s0_48():
    op = RZ(0.5, wires=1)
    ctrl = op._controlled(qp.wires.Wires([0]))
    assert isinstance(ctrl, qp.CRZ)

def test_rz_simplify_zero_s0_49():
    op = RZ(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_rz_simplify_nonzero_s0_50():
    op = RZ(1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    assert np.isclose(simplified.data[0], 1.0)

def test_rz_single_qubit_rot_angles_s0_51():
    op = RZ(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    assert np.isclose(angles[0], 0.5)
    assert np.isclose(angles[1], 0.0)
    assert np.isclose(angles[2], 0.0)

def test_rz_compute_decomposition_raises_s0_52():
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, qp.wires.Wires([0]))

def test_rz_parameter_frequencies_s0_53():
    assert RZ.parameter_frequencies == [(1,)]

def test_rz_basis_s0_54():
    assert RZ.basis == 'Z'

def test_rz_resource_params_s0_55():
    op = RZ(0.5, wires=0)
    assert op.resource_params == {}

def test_phaseshift_init_s0_56():
    op = PhaseShift(0.5, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 1
    assert op.data[0] == 0.5

def test_phaseshift_matrix_s0_57():
    phi = 0.54
    mat = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    assert np.allclose(mat, expected, atol=1e-07)

def test_phaseshift_matrix_zero_s0_58():
    mat = PhaseShift.compute_matrix(0.0)
    expected = np.eye(2, dtype=complex)
    assert np.allclose(mat, expected, atol=1e-07)

def test_phaseshift_eigvals_s0_59():
    phi = 0.54
    eigvals = PhaseShift.compute_eigvals(phi)
    expected = np.array([1.0, np.exp(1j * phi)])
    assert np.allclose(eigvals, expected, atol=1e-07)

def test_phaseshift_decomposition_s0_60():
    phi = 0.54
    wires = qp.wires.Wires([0])
    decomp = PhaseShift.compute_decomposition(phi, wires)
    assert len(decomp) == 2
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], qp.GlobalPhase)

def test_phaseshift_generator_s0_61():
    op = PhaseShift(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_phaseshift_adjoint_s0_62():
    op = PhaseShift(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    assert np.isclose(adj.data[0], -0.5)

def test_phaseshift_pow_s0_63():
    op = PhaseShift(0.5, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert isinstance(result[0], PhaseShift)
    assert np.isclose(result[0].data[0], 1.0)

def test_phaseshift_controlled_s0_64():
    op = PhaseShift(0.5, wires=1)
    ctrl = op._controlled(qp.wires.Wires([0]))
    assert isinstance(ctrl, qp.ControlledPhaseShift)

def test_phaseshift_simplify_zero_s0_65():
    op = PhaseShift(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_phaseshift_simplify_nonzero_s0_66():
    op = PhaseShift(1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    assert np.isclose(simplified.data[0], 1.0)

def test_phaseshift_simplify_mod_s0_67():
    op = PhaseShift(2 * np.pi + 1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    assert np.isclose(simplified.data[0], 1.0)

def test_phaseshift_single_qubit_rot_angles_s0_68():
    op = PhaseShift(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    assert np.isclose(angles[0], 0.5)
    assert np.isclose(angles[1], 0.0)
    assert np.isclose(angles[2], 0.0)

def test_phaseshift_label_s0_69():
    op = PhaseShift(0.5, wires=0)
    label = op.label()
    assert 'Rϕ' in label

def test_phaseshift_parameter_frequencies_s0_70():
    assert PhaseShift.parameter_frequencies == [(1,)]

def test_phaseshift_basis_s0_71():
    assert PhaseShift.basis == 'Z'

def test_phaseshift_resource_params_s0_72():
    op = PhaseShift(0.5, wires=0)
    assert op.resource_params == {}

def test_rot_init_s0_73():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 3
    assert op.data == [0.1, 0.2, 0.3]

def test_rot_matrix_s0_74():
    phi, theta, omega = (0.1, 0.2, 0.3)
    mat = Rot.compute_matrix(phi, theta, omega)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    assert np.allclose(mat, expected, atol=1e-07)

def test_rot_matrix_zero_s0_75():
    mat = Rot.compute_matrix(0.0, 0.0, 0.0)
    expected = np.eye(2, dtype=complex)
    assert np.allclose(mat, expected, atol=1e-07)

def test_rot_decomposition_s0_76():
    phi, theta, omega = (0.1, 0.2, 0.3)
    wires = qp.wires.Wires([0])
    decomp = Rot.compute_decomposition(phi, theta, omega, wires)
    assert len(decomp) == 3
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], RY)
    assert isinstance(decomp[2], RZ)

def test_rot_adjoint_s0_77():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    assert np.isclose(adj.data[0], -0.3)
    assert np.isclose(adj.data[1], -0.2)
    assert np.isclose(adj.data[2], -0.1)

def test_rot_controlled_s0_78():
    op = Rot(0.1, 0.2, 0.3, wires=1)
    ctrl = op._controlled(qp.wires.Wires([0]))
    assert isinstance(ctrl, qp.CRot)

def test_rot_single_qubit_rot_angles_s0_79():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    assert np.isclose(angles[0], 0.1)
    assert np.isclose(angles[1], 0.2)
    assert np.isclose(angles[2], 0.3)

def test_rot_simplify_identity_s0_80():
    op = Rot(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_rot_simplify_rx_s0_81():
    op = Rot(np.pi / 2, 1.0, 7 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.isclose(simplified.data[0], 1.0)

def test_rot_simplify_ry_s0_82():
    op = Rot(0.0, 1.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.isclose(simplified.data[0], 1.0)

def test_rot_simplify_rz_s0_83():
    op = Rot(0.5, 0.0, 0.3, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    assert np.isclose(simplified.data[0], 0.8)

def test_rot_simplify_hadamard_s0_84():
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Hadamard)

def test_rot_simplify_no_change_s0_85():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Rot)

def test_rot_parameter_frequencies_s0_86():
    assert Rot.parameter_frequencies == [(1,), (1,), (1,)]

def test_rot_grad_method_s0_87():
    assert Rot.grad_method == 'A'

def test_rot_resource_params_s0_88():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    assert op.resource_params == {}

def test_u1_init_s0_89():
    op = U1(0.5, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 1
    assert op.data[0] == 0.5

def test_u1_matrix_s0_90():
    phi = 0.54
    mat = U1.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    assert np.allclose(mat, expected, atol=1e-07)

def test_u1_matrix_zero_s0_91():
    mat = U1.compute_matrix(0.0)
    expected = np.eye(2, dtype=complex)
    assert np.allclose(mat, expected, atol=1e-07)

def test_u1_decomposition_s0_92():
    phi = 0.54
    wires = qp.wires.Wires([0])
    decomp = U1.compute_decomposition(phi, wires)
    assert len(decomp) == 1
    assert isinstance(decomp[0], PhaseShift)
    assert np.isclose(decomp[0].data[0], phi)

def test_u1_generator_s0_93():
    op = U1(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_u1_adjoint_s0_94():
    op = U1(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    assert np.isclose(adj.data[0], -0.5)

def test_u1_pow_s0_95():
    op = U1(0.5, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert isinstance(result[0], U1)
    assert np.isclose(result[0].data[0], 1.0)

def test_u1_simplify_zero_s0_96():
    op = U1(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_u1_simplify_nonzero_s0_97():
    op = U1(1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U1)
    assert np.isclose(simplified.data[0], 1.0)

def test_u1_simplify_mod_s0_98():
    op = U1(2 * np.pi + 1.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U1)
    assert np.isclose(simplified.data[0], 1.0)

def test_u1_parameter_frequencies_s0_99():
    assert U1.parameter_frequencies == [(1,)]

def test_u1_grad_method_s0_100():
    assert U1.grad_method == 'A'

def test_u1_resource_params_s0_101():
    op = U1(0.5, wires=0)
    assert op.resource_params == {}

def test_u2_init_s0_102():
    op = U2(0.1, 0.2, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 2
    assert op.data == [0.1, 0.2]

def test_u2_matrix_s0_103():
    phi, delta = (0.1, 0.2)
    mat = U2.compute_matrix(phi, delta)
    expected = np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    assert np.allclose(mat, expected, atol=1e-07)

def test_u2_matrix_zero_s0_104():
    mat = U2.compute_matrix(0.0, 0.0)
    expected = np.array([[1, -1], [1, 1]], dtype=complex) / np.sqrt(2)
    assert np.allclose(mat, expected, atol=1e-07)

def test_u2_decomposition_s0_105():
    phi, delta = (0.1, 0.2)
    wires = qp.wires.Wires([0])
    decomp = U2.compute_decomposition(phi, delta, wires)
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)

def test_u2_adjoint_s0_106():
    op = U2(0.1, 0.2, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    expected_delta = np.mod(np.pi - 0.1, 2 * np.pi)
    expected_phi = np.mod(np.pi - 0.2, 2 * np.pi)
    assert np.isclose(adj.data[0], expected_phi)
    assert np.isclose(adj.data[1], expected_delta)

def test_u2_simplify_ry_s0_107():
    op = U2(0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.isclose(simplified.data[0], np.pi / 2)

def test_u2_simplify_rx_1_s0_108():
    op = U2(3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.isclose(simplified.data[0], np.pi / 2)

def test_u2_simplify_rx_2_s0_109():
    op = U2(np.pi / 2, 3 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.isclose(simplified.data[0], 3 * np.pi / 2)

def test_u2_simplify_no_change_s0_110():
    op = U2(0.1, 0.2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U2)

def test_u2_parameter_frequencies_s0_111():
    assert U2.parameter_frequencies == [(1,), (1,)]

def test_u2_grad_method_s0_112():
    assert U2.grad_method == 'A'

def test_u2_resource_params_s0_113():
    op = U2(0.1, 0.2, wires=0)
    assert op.resource_params == {}

def test_u3_init_s0_114():
    op = U3(0.1, 0.2, 0.3, wires=0)
    assert op.num_wires == 1
    assert op.num_params == 3
    assert op.data == [0.1, 0.2, 0.3]

def test_u3_matrix_s0_115():
    theta, phi, delta = (0.1, 0.2, 0.3)
    mat = U3.compute_matrix(theta, phi, delta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    assert np.allclose(mat, expected, atol=1e-07)

def test_u3_matrix_zero_s0_116():
    mat = U3.compute_matrix(0.0, 0.0, 0.0)
    expected = np.eye(2, dtype=complex)
    assert np.allclose(mat, expected, atol=1e-07)

def test_u3_decomposition_s0_117():
    theta, phi, delta = (0.1, 0.2, 0.3)
    wires = qp.wires.Wires([0])
    decomp = U3.compute_decomposition(theta, phi, delta, wires)
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)

def test_u3_adjoint_s0_118():
    op = U3(0.1, 0.2, 0.3, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    expected_delta = np.mod(np.pi - 0.2, 2 * np.pi)
    expected_phi = np.mod(np.pi - 0.3, 2 * np.pi)
    assert np.isclose(adj.data[0], 0.1)
    assert np.isclose(adj.data[1], expected_phi)
    assert np.isclose(adj.data[2], expected_delta)

def test_u3_simplify_identity_s0_119():
    op = U3(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_u3_simplify_phaseshift_s0_120():
    op = U3(0.0, 1.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    assert np.isclose(simplified.data[0], 1.0)

def test_u3_simplify_rx_s0_121():
    op = U3(1.0, 3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.isclose(simplified.data[0], 1.0)

def test_u3_simplify_ry_s0_122():
    op = U3(1.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.isclose(simplified.data[0], 1.0)

def test_u3_simplify_no_change_s0_123():
    op = U3(0.1, 0.2, 0.3, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U3)

def test_u3_parameter_frequencies_s0_124():
    assert U3.parameter_frequencies == [(1,), (1,), (1,)]

def test_u3_grad_method_s0_125():
    assert U3.grad_method == 'A'

def test_u3_resource_params_s0_126():
    op = U3(0.1, 0.2, 0.3, wires=0)
    assert op.resource_params == {}

def test_rx_matrix_unitary_s0_127():
    mat = RX.compute_matrix(0.7)
    assert np.allclose(mat @ mat.conj().T, np.eye(2), atol=1e-07)

def test_ry_matrix_unitary_s0_128():
    mat = RY.compute_matrix(0.7)
    assert np.allclose(mat @ mat.conj().T, np.eye(2), atol=1e-07)

def test_rz_matrix_unitary_s0_129():
    mat = RZ.compute_matrix(0.7)
    assert np.allclose(mat @ mat.conj().T, np.eye(2), atol=1e-07)

def test_phaseshift_matrix_unitary_s0_130():
    mat = PhaseShift.compute_matrix(0.7)
    assert np.allclose(mat @ mat.conj().T, np.eye(2), atol=1e-07)

def test_rot_matrix_unitary_s0_131():
    mat = Rot.compute_matrix(0.1, 0.2, 0.3)
    assert np.allclose(mat @ mat.conj().T, np.eye(2), atol=1e-07)

def test_u1_matrix_unitary_s0_132():
    mat = U1.compute_matrix(0.7)
    assert np.allclose(mat @ mat.conj().T, np.eye(2), atol=1e-07)

def test_u2_matrix_unitary_s0_133():
    mat = U2.compute_matrix(0.1, 0.2)
    assert np.allclose(mat @ mat.conj().T, np.eye(2), atol=1e-07)

def test_u3_matrix_unitary_s0_134():
    mat = U3.compute_matrix(0.1, 0.2, 0.3)
    assert np.allclose(mat @ mat.conj().T, np.eye(2), atol=1e-07)

def test_rx_equals_rz_ry_rz_s0_135():
    theta = 0.7
    rx_mat = RX.compute_matrix(theta)
    rz1 = RZ.compute_matrix(np.pi / 2)
    ry = RY.compute_matrix(theta)
    rz2 = RZ.compute_matrix(-np.pi / 2)
    combined = rz1 @ ry @ rz2
    assert np.allclose(rx_mat, combined, atol=1e-07)

def test_ry_equals_rz_rx_rz_s0_136():
    theta = 0.7
    ry_mat = RY.compute_matrix(theta)
    rz1 = RZ.compute_matrix(-np.pi / 2)
    rx = RX.compute_matrix(theta)
    rz2 = RZ.compute_matrix(np.pi / 2)
    combined = rz1 @ rx @ rz2
    assert np.allclose(ry_mat, combined, atol=1e-07)

def test_rz_equals_ry_rx_ry_s0_137():
    theta = 0.7
    rz_mat = RZ.compute_matrix(theta)
    ry1 = RY.compute_matrix(np.pi / 2)
    rx = RX.compute_matrix(theta)
    ry2 = RY.compute_matrix(-np.pi / 2)
    combined = ry
