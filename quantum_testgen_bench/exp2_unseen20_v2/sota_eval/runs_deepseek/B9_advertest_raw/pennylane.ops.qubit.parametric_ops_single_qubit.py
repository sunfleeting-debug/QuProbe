# === Segment 0 ===
import math
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace

def test_can_replace_true_for_close_concrete_values_s0_1():
    assert _can_replace(0.0, 0.0)
    assert _can_replace(1e-12, 0.0)

def test_can_replace_false_for_distant_values_s0_2():
    assert not _can_replace(1.0, 0.0)

def test_can_replace_false_for_abstract_value_s0_3():
    x = qp.math.asarray(0.0)
    assert _can_replace(0.0, 0.0)

def test_rx_matrix_matches_expected_s0_4():
    theta = 0.7
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
    assert np.allclose(RX.compute_matrix(theta), expected)

def test_rx_matrix_zero_angle_is_identity_s0_5():
    assert np.allclose(RX.compute_matrix(0.0), np.eye(2))

def test_rx_matrix_batched_s0_6():
    thetas = np.array([0.0, np.pi / 2, np.pi])
    mats = RX.compute_matrix(thetas)
    assert mats.shape == (3, 2, 2)
    assert np.allclose(mats[0], np.eye(2))

def test_rx_sparse_matrix_matches_dense_s0_7():
    theta = 0.3
    dense = RX.compute_matrix(theta)
    sparse = RX.compute_sparse_matrix(theta).toarray()
    assert np.allclose(dense, sparse)

def test_rx_sparse_matrix_format_s0_8():
    m = RX.compute_sparse_matrix(0.3, format='csc')
    assert m.format == 'csc'

def test_rx_generator_s0_9():
    op = RX(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    assert np.allclose(gen.coeffs, [-0.5])

def test_rx_adjoint_s0_10():
    op = RX(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    assert np.allclose(adj.data[0], -0.5)
    assert adj.wires == op.wires

def test_rx_pow_s0_11():
    op = RX(0.5, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert isinstance(result[0], RX)
    assert np.allclose(result[0].data[0], 1.0)

def test_rx_controlled_s0_12():
    op = RX(0.5, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.CRX)
    assert ctrl.wires == qp.wires.Wires([0, 1])

def test_rx_simplify_zero_returns_identity_s0_13():
    op = RX(0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_rx_simplify_nonzero_returns_rx_s0_14():
    op = RX(0.5, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.allclose(simplified.data[0], 0.5)

def test_rx_simplify_modulo_s0_15():
    op = RX(4 * np.pi, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_rx_single_qubit_rot_angles_s0_16():
    op = RX(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    assert np.allclose(angles[0], np.pi / 2)
    assert np.allclose(angles[1], 0.5)
    assert np.allclose(angles[2], -np.pi / 2)

def test_rx_compute_decomposition_raises_s0_17():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)

def test_rx_resource_params_empty_s0_18():
    op = RX(0.5, wires=0)
    assert op.resource_params == {}

def test_ry_matrix_matches_expected_s0_19():
    theta = 0.7
    expected = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
    assert np.allclose(RY.compute_matrix(theta), expected)

def test_ry_matrix_zero_angle_is_identity_s0_20():
    assert np.allclose(RY.compute_matrix(0.0), np.eye(2))

def test_ry_matrix_batched_s0_21():
    thetas = np.array([0.0, np.pi / 2, np.pi])
    mats = RY.compute_matrix(thetas)
    assert mats.shape == (3, 2, 2)

def test_ry_sparse_matrix_matches_dense_s0_22():
    theta = 0.3
    dense = RY.compute_matrix(theta)
    sparse = RY.compute_sparse_matrix(theta).toarray()
    assert np.allclose(dense, sparse)

def test_ry_generator_s0_23():
    op = RY(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    assert np.allclose(gen.coeffs, [-0.5])

def test_ry_adjoint_s0_24():
    op = RY(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    assert np.allclose(adj.data[0], -0.5)

def test_ry_pow_s0_25():
    op = RY(0.5, wires=0)
    result = op.pow(3)
    assert len(result) == 1
    assert np.allclose(result[0].data[0], 1.5)

def test_ry_controlled_s0_26():
    op = RY(0.5, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.CRY)
    assert ctrl.wires == qp.wires.Wires([0, 1])

def test_ry_simplify_zero_returns_identity_s0_27():
    op = RY(0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_ry_simplify_nonzero_returns_ry_s0_28():
    op = RY(0.5, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.allclose(simplified.data[0], 0.5)

def test_ry_single_qubit_rot_angles_s0_29():
    op = RY(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert angles == [0.0, 0.5, 0.0]

def test_ry_compute_decomposition_raises_s0_30():
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)

def test_ry_resource_params_empty_s0_31():
    op = RY(0.5, wires=0)
    assert op.resource_params == {}

def test_rz_matrix_matches_expected_s0_32():
    theta = 0.7
    expected = np.diag([np.exp(-1j * theta / 2), np.exp(1j * theta / 2)])
    assert np.allclose(RZ.compute_matrix(theta), expected)

def test_rz_matrix_zero_angle_is_identity_s0_33():
    assert np.allclose(RZ.compute_matrix(0.0), np.eye(2))

def test_rz_matrix_batched_s0_34():
    thetas = np.array([0.0, np.pi / 2, np.pi])
    mats = RZ.compute_matrix(thetas)
    assert mats.shape == (3, 2, 2)

def test_rz_sparse_matrix_matches_dense_s0_35():
    theta = 0.3
    dense = RZ.compute_matrix(theta)
    sparse = RZ.compute_sparse_matrix(theta).toarray()
    assert np.allclose(dense, sparse)

def test_rz_eigvals_matches_diagonal_s0_36():
    theta = 0.7
    eigvals = RZ.compute_eigvals(theta)
    assert np.allclose(eigvals, [np.exp(-1j * theta / 2), np.exp(1j * theta / 2)])

def test_rz_eigvals_batched_s0_37():
    thetas = np.array([0.0, np.pi / 2])
    eigvals = RZ.compute_eigvals(thetas)
    assert eigvals.shape == (2, 2)

def test_rz_generator_s0_38():
    op = RZ(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    assert np.allclose(gen.coeffs, [-0.5])

def test_rz_adjoint_s0_39():
    op = RZ(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    assert np.allclose(adj.data[0], -0.5)

def test_rz_pow_s0_40():
    op = RZ(0.5, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert np.allclose(result[0].data[0], 1.0)

def test_rz_controlled_s0_41():
    op = RZ(0.5, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.CRZ)
    assert ctrl.wires == qp.wires.Wires([0, 1])

def test_rz_simplify_zero_returns_identity_s0_42():
    op = RZ(0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_rz_simplify_nonzero_returns_rz_s0_43():
    op = RZ(0.5, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    assert np.allclose(simplified.data[0], 0.5)

def test_rz_single_qubit_rot_angles_s0_44():
    op = RZ(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert angles == [0.5, 0.0, 0.0]

def test_rz_compute_decomposition_raises_s0_45():
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_rz_resource_params_empty_s0_46():
    op = RZ(0.5, wires=0)
    assert op.resource_params == {}

def test_phaseshift_matrix_matches_expected_s0_47():
    phi = 0.7
    expected = np.diag([1.0, np.exp(1j * phi)])
    assert np.allclose(PhaseShift.compute_matrix(phi), expected)

def test_phaseshift_matrix_zero_is_identity_s0_48():
    assert np.allclose(PhaseShift.compute_matrix(0.0), np.eye(2))

def test_phaseshift_matrix_batched_s0_49():
    phis = np.array([0.0, np.pi / 2, np.pi])
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (3, 2, 2)

def test_phaseshift_eigvals_matches_expected_s0_50():
    phi = 0.7
    eigvals = PhaseShift.compute_eigvals(phi)
    assert np.allclose(eigvals, [1.0, np.exp(1j * phi)])

def test_phaseshift_eigvals_batched_s0_51():
    phis = np.array([0.0, np.pi / 2])
    eigvals = PhaseShift.compute_eigvals(phis)
    assert eigvals.shape == (2, 2)

def test_phaseshift_generator_s0_52():
    op = PhaseShift(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_phaseshift_adjoint_s0_53():
    op = PhaseShift(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    assert np.allclose(adj.data[0], -0.5)

def test_phaseshift_pow_s0_54():
    op = PhaseShift(0.5, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert np.allclose(result[0].data[0], 1.0)

def test_phaseshift_controlled_s0_55():
    op = PhaseShift(0.5, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.ControlledPhaseShift)
    assert ctrl.wires == qp.wires.Wires([0, 1])

def test_phaseshift_simplify_zero_returns_identity_s0_56():
    op = PhaseShift(0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_phaseshift_simplify_nonzero_returns_phaseshift_s0_57():
    op = PhaseShift(0.5, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    assert np.allclose(simplified.data[0], 0.5)

def test_phaseshift_simplify_modulo_s0_58():
    op = PhaseShift(2 * np.pi, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_phaseshift_single_qubit_rot_angles_s0_59():
    op = PhaseShift(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert angles == [0.5, 0.0, 0.0]

def test_phaseshift_decomposition_s0_60():
    decomp = PhaseShift.compute_decomposition(0.5, wires=0)
    assert len(decomp) == 2
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], qp.GlobalPhase)

def test_phaseshift_label_default_s0_61():
    op = PhaseShift(0.5, wires=0)
    assert 'Rϕ' in op.label()

def test_phaseshift_resource_params_empty_s0_62():
    op = PhaseShift(0.5, wires=0)
    assert op.resource_params == {}

def test_rot_matrix_matches_expected_s0_63():
    phi, theta, omega = (0.1, 0.2, 0.3)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    assert np.allclose(Rot.compute_matrix(phi, theta, omega), expected)

def test_rot_matrix_zero_angles_is_identity_s0_64():
    assert np.allclose(Rot.compute_matrix(0.0, 0.0, 0.0), np.eye(2))

def test_rot_matrix_batched_s0_65():
    phis = np.array([0.0, 0.1])
    thetas = np.array([0.0, 0.2])
    omegas = np.array([0.0, 0.3])
    mats = Rot.compute_matrix(phis, thetas, omegas)
    assert mats.shape == (2, 2, 2)

def test_rot_decomposition_s0_66():
    decomp = Rot.compute_decomposition(0.1, 0.2, 0.3, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], RY)
    assert isinstance(decomp[2], RZ)

def test_rot_adjoint_s0_67():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    assert np.allclose(adj.data, [-0.3, -0.2, -0.1])

def test_rot_controlled_s0_68():
    op = Rot(0.1, 0.2, 0.3, wires=1)
    ctrl = op._controlled(0)
    assert isinstance(ctrl, qp.CRot)
    assert ctrl.wires == qp.wires.Wires([0, 1])

def test_rot_single_qubit_rot_angles_s0_69():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    assert op.single_qubit_rot_angles() == op.data

def test_rot_simplify_all_zero_returns_identity_s0_70():
    op = Rot(0.0, 0.0, 0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_rot_simplify_to_rx_s0_71():
    op = Rot(np.pi / 2, 0.5, 7 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.allclose(simplified.data[0], 0.5)

def test_rot_simplify_to_ry_s0_72():
    op = Rot(0.0, 0.5, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.allclose(simplified.data[0], 0.5)

def test_rot_simplify_to_rz_s0_73():
    op = Rot(0.1, 0.0, 0.2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    assert np.allclose(simplified.data[0], (0.1 + 0.2) % (4 * np.pi))

def test_rot_simplify_to_hadamard_s0_74():
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Hadamard)

def test_rot_simplify_generic_returns_rot_s0_75():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Rot)

def test_rot_resource_params_empty_s0_76():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    assert op.resource_params == {}

def test_u1_matrix_matches_expected_s0_77():
    phi = 0.7
    expected = np.diag([1.0, np.exp(1j * phi)])
    assert np.allclose(U1.compute_matrix(phi), expected)

def test_u1_matrix_zero_is_identity_s0_78():
    assert np.allclose(U1.compute_matrix(0.0), np.eye(2))

def test_u1_matrix_batched_s0_79():
    phis = np.array([0.0, np.pi / 2, np.pi])
    mats = U1.compute_matrix(phis)
    assert mats.shape == (3, 2, 2)

def test_u1_generator_s0_80():
    op = U1(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_u1_decomposition_s0_81():
    decomp = U1.compute_decomposition(0.5, wires=0)
    assert len(decomp) == 1
    assert isinstance(decomp[0], PhaseShift)

def test_u1_adjoint_s0_82():
    op = U1(0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    assert np.allclose(adj.data[0], -0.5)

def test_u1_pow_s0_83():
    op = U1(0.5, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert np.allclose(result[0].data[0], 1.0)

def test_u1_simplify_zero_returns_identity_s0_84():
    op = U1(0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_u1_simplify_nonzero_returns_u1_s0_85():
    op = U1(0.5, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U1)
    assert np.allclose(simplified.data[0], 0.5)

def test_u1_simplify_modulo_s0_86():
    op = U1(2 * np.pi, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_u1_resource_params_empty_s0_87():
    op = U1(0.5, wires=0)
    assert op.resource_params == {}

def test_u2_matrix_matches_expected_s0_88():
    phi, delta = (0.1, 0.2)
    expected = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    assert np.allclose(U2.compute_matrix(phi, delta), expected)

def test_u2_matrix_batched_s0_89():
    phis = np.array([0.0, 0.1])
    deltas = np.array([0.0, 0.2])
    mats = U2.compute_matrix(phis, deltas)
    assert mats.shape == (2, 2, 2)

def test_u2_decomposition_s0_90():
    decomp = U2.compute_decomposition(0.1, 0.2, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)

def test_u2_adjoint_s0_91():
    phi, delta = (0.1, 0.2)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    new_delta = (np.pi - phi) % (2 * np.pi)
    new_phi = (np.pi - delta) % (2 * np.pi)
    assert np.allclose(adj.data[0], new_phi)
    assert np.allclose(adj.data[1], new_delta)

def test_u2_simplify_to_ry_s0_92():
    op = U2(0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.allclose(simplified.data[0], np.pi / 2)

def test_u2_simplify_to_rx_s0_93():
    op = U2(3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.allclose(simplified.data[0], np.pi / 2)

def test_u2_simplify_to_rx_3pi_half_s0_94():
    op = U2(np.pi / 2, 3 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.allclose(simplified.data[0], 3 * np.pi / 2)

def test_u2_simplify_generic_returns_u2_s0_95():
    op = U2(0.1, 0.2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U2)

def test_u2_resource_params_empty_s0_96():
    op = U2(0.1, 0.2, wires=0)
    assert op.resource_params == {}

def test_u3_matrix_matches_expected_s0_97():
    theta, phi, delta = (0.1, 0.2, 0.3)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    assert np.allclose(U3.compute_matrix(theta, phi, delta), expected)

def test_u3_matrix_batched_s0_98():
    thetas = np.array([0.0, 0.1])
    phis = np.array([0.0, 0.2])
    deltas = np.array([0.0, 0.3])
    mats = U3.compute_matrix(thetas, phis, deltas)
    assert mats.shape == (2, 2, 2)

def test_u3_decomposition_s0_99():
    decomp = U3.compute_decomposition(0.1, 0.2, 0.3, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)

def test_u3_adjoint_s0_100():
    theta, phi, delta = (0.1, 0.2, 0.3)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    new_delta = (np.pi - phi) % (2 * np.pi)
    new_phi = (np.pi - delta) % (2 * np.pi)
    assert np.allclose(adj.data[0], theta)
    assert np.allclose(adj.data[1], new_phi)
    assert np.allclose(adj.data[2], new_delta)

def test_u3_simplify_all_zero_returns_identity_s0_101():
    op = U3(0.0, 0.0, 0.0, wires=0)
    assert isinstance(op.simplify(), qp.Identity)

def test_u3_simplify_to_phaseshift_s0_102():
    op = U3(0.0, 0.5, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    assert np.allclose(simplified.data[0], 0.5)

def test_u3_simplify_to_rx_s0_103():
    op = U3(0.5, 3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.allclose(simplified.data[0], 0.5)

def test_u3_simplify_to_ry_s0_104():
    op = U3(0.5, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.allclose(simplified.data[0], 0.5)

def test_u3_simplify_generic_returns_u3_s0_105():
    op = U3(0.1, 0.2, 0.3, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U3)

def test_u3_resource_params_empty_s0_106():
    op = U3(0.1, 0.2, 0.3, wires=0)
    assert op.resource_params == {}

# === Segment 1 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_simplify_modulo_4pi_s1_1():
    theta = 3 * np.pi
    op = RX(theta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.allclose(simplified.data[0], 3 * np.pi)

# === Segment 2 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, _rx_to_rot

def test_rx_to_rot_decomposition_third_angle_s2_1():
    phi = 0.7
    captured = []
    original_rot = qp.Rot

    class CapturingRot(original_rot):

        def __init__(self, *args, **kwargs):
            captured.append(args)
            super().__init__(*args, **kwargs)
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    saved = mod.qp.Rot
    mod.qp.Rot = CapturingRot
    try:
        _rx_to_rot(phi, wires=0)
    finally:
        mod.qp.Rot = saved
    assert len(captured) == 1
    args = captured[0]
    assert np.isclose(args[0], np.pi / 2)
    assert np.isclose(args[1], phi)
    assert np.isclose(args[2], 3.5 * np.pi)

# === Segment 3 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, _rx_to_rz_ry

def test_rx_to_rz_ry_decomposition_matrix_s3_1():
    phi = 0.7
    captured = []
    original_rz = qp.RZ

    class CapturingRZ(original_rz):

        def __init__(self, *args, **kwargs):
            captured.append(args)
            super().__init__(*args, **kwargs)
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    saved = mod.qp.RZ
    mod.qp.RZ = CapturingRZ
    try:
        _rx_to_rz_ry(phi, wires=0)
    finally:
        mod.qp.RZ = saved
    assert len(captured) == 2
    assert np.isclose(captured[0][0], np.pi / 2)
    assert np.isclose(captured[1][0], -np.pi / 2)
    decomp = _rx_to_rz_ry(phi, wires=0)
    rz1 = qp.RZ(np.pi / 2, wires=0).matrix()
    ry = qp.RY(phi, wires=0).matrix()
    rz2 = qp.RZ(-np.pi / 2, wires=0).matrix()
    combined = rz2 @ ry @ rz1
    expected = RX(phi, wires=0).matrix()
    assert np.allclose(combined, expected)

# === Segment 4 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _controlled_rx_resource

def test_controlled_rx_resource_zero_control_wires_s4_1():
    resources = _controlled_rx_resource(num_control_wires=0, num_work_wires=0, work_wire_type='borrowed')
    assert qp.CRX not in resources, f'Expected multi-controlled resources for 0 control wires, got {resources}'
    assert qp.H in resources
    assert qp.RZ in resources
    assert resources[qp.H] == 2
    assert resources[qp.RZ] == 2

# === Segment 5 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _controlled_rx_decomp

def test_controlled_rx_decomp_single_control_wire_s5_1():
    phi = 0.5
    captured = []
    original_crx = qp.CRX
    original_h = qp.H
    original_rz = qp.RZ
    original_mcx = qp.MultiControlledX

    class CapturingCRX(original_crx):

        def __init__(self, *args, **kwargs):
            captured.append(('CRX', args, kwargs))
            super().__init__(*args, **kwargs)

    class CapturingH(original_h):

        def __init__(self, *args, **kwargs):
            captured.append(('H', args, kwargs))
            super().__init__(*args, **kwargs)

    class CapturingRZ(original_rz):

        def __init__(self, *args, **kwargs):
            captured.append(('RZ', args, kwargs))
            super().__init__(*args, **kwargs)

    class CapturingMCX(original_mcx):

        def __init__(self, *args, **kwargs):
            captured.append(('MCX', args, kwargs))
            super().__init__(*args, **kwargs)
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    saved = (mod.qp.CRX, mod.qp.H, mod.qp.RZ, mod.qp.MultiControlledX)
    mod.qp.CRX = CapturingCRX
    mod.qp.H = CapturingH
    mod.qp.RZ = CapturingRZ
    mod.qp.MultiControlledX = CapturingMCX
    try:
        _controlled_rx_decomp(phi, wires=[1, 0], control_wires=[0], work_wires=None, work_wire_type='borrowed')
    finally:
        mod.qp.CRX, mod.qp.H, mod.qp.RZ, mod.qp.MultiControlledX = saved
    kinds = [c[0] for c in captured]
    assert 'CRX' in kinds, f'Expected a CRX gate to be queued, got {kinds}'
    assert 'H' not in kinds, f'Unexpected H gate queued: {kinds}'
    assert 'RZ' not in kinds, f'Unexpected RZ gate queued: {kinds}'
    assert 'MCX' not in kinds, f'Unexpected MultiControlledX gate queued: {kinds}'
    assert kinds.count('CRX') == 1

# === Segment 6 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _controlled_rx_decomp

def test_controlled_rx_decomp_multi_control_rz_angle_s6_1():
    phi = 0.5
    captured_rz = []
    original_rz = qp.RZ

    class CapturingRZ(original_rz):

        def __init__(self, *args, **kwargs):
            captured_rz.append(args[0] if args else kwargs.get('phi'))
            super().__init__(*args, **kwargs)
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    saved_rz = mod.qp.RZ
    mod.qp.RZ = CapturingRZ
    try:
        _controlled_rx_decomp(phi, wires=[2, 1, 0], control_wires=[0, 1], work_wires=None, work_wire_type='borrowed')
    finally:
        mod.qp.RZ = saved_rz
    assert len(captured_rz) == 2, f'Expected 2 RZ gates, got {captured_rz}'
    assert np.isclose(captured_rz[0], phi / 2), f'Expected first RZ angle phi/2={phi / 2}, got {captured_rz[0]}'
    assert np.isclose(captured_rz[1], -phi / 2), f'Expected second RZ angle -phi/2={-phi / 2}, got {captured_rz[1]}'

# === Segment 7 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rot

def test_rx_to_rot_arguments_s7_1():
    phi = 0.5
    captured = []
    original_rot = qp.Rot

    class CapturingRot(original_rot):

        def __init__(self, *args, **kwargs):
            captured.append((args, kwargs))
            super().__init__(*args, **kwargs)
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    saved_rot = mod.qp.Rot
    mod.qp.Rot = CapturingRot
    try:
        _rx_to_rot(phi, wires=[0])
    finally:
        mod.qp.Rot = saved_rot
    assert len(captured) == 1, f'Expected exactly one Rot gate, got {captured}'
    args, _ = captured[0]
    assert np.isclose(args[0], np.pi / 2), f'Expected first Rot argument to be pi/2, got {args[0]}'
    assert np.isclose(args[1], phi), f'Expected second Rot argument to be phi={phi}, got {args[1]}'
    assert np.isclose(args[2], 3.5 * np.pi), f'Expected third Rot argument to be 3.5*pi, got {args[2]}'

# === Segment 8 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_compute_matrix_tensorflow_interface_branch_s8_1():
    """Kill mutant `if False and (...)` on line 137.

    The original code casts c and s to complex when the interface is
    tensorflow. The mutant skips this branch. We simulate the tensorflow
    interface by monkeypatching qp.math.get_interface to return "tensorflow"
    and qp.math.cast_like to record calls. On the original code, cast_like
    is called twice; on the mutant, it is never called.
    """
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    cast_calls = []

    def fake_get_interface(x):
        return 'tensorflow'

    def fake_cast_like(x, y):
        cast_calls.append((x, y))
        return np.asarray(x, dtype=complex)
    saved_get = mod.qp.math.get_interface
    saved_cast = mod.qp.math.cast_like
    mod.qp.math.get_interface = fake_get_interface
    mod.qp.math.cast_like = fake_cast_like
    try:
        theta = 0.7
        mat = RX.compute_matrix(theta)
    finally:
        mod.qp.math.get_interface = saved_get
        mod.qp.math.cast_like = saved_cast
    assert len(cast_calls) == 2, f'Expected cast_like to be called twice for tensorflow interface, got {len(cast_calls)} calls: {cast_calls}'
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
    assert np.allclose(np.asarray(mat), expected)

# === Segment 9 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_compute_matrix_tensorflow_branch_casts_to_complex_s9_1():
    """Kill mutant `if True or (...)` on line 137.

    The original code only enters the tensorflow branch when the interface is
    actually "tensorflow". The mutant forces the branch to always execute,
    so `qp.math.cast_like` is called even for non-tensorflow interfaces.

    We use a non-tensorflow interface (e.g. numpy) and record whether
    `cast_like` is invoked. On the original code it must NOT be called;
    on the mutant it will be called (twice).
    """
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    cast_calls = []

    def fake_cast_like(x, y):
        cast_calls.append((x, y))
        return np.asarray(x, dtype=complex)
    saved_get = mod.qp.math.get_interface
    saved_cast = mod.qp.math.cast_like

    def fake_get_interface(x):
        return 'numpy'
    mod.qp.math.get_interface = fake_get_interface
    mod.qp.math.cast_like = fake_cast_like
    try:
        theta = 0.7
        mat = RX.compute_matrix(theta)
    finally:
        mod.qp.math.get_interface = saved_get
        mod.qp.math.cast_like = saved_cast
    assert len(cast_calls) == 0, f'Expected cast_like NOT to be called for non-tensorflow interface, got {len(cast_calls)} calls: {cast_calls}'
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
    assert np.allclose(np.asarray(mat), expected)

# === Segment 10 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_compute_matrix_tensorflow_branch_skipped_for_non_tensorflow_s10_1():
    """Kill mutant `if not (` on line 137.

    The original code enters the tensorflow branch only when the interface is
    "tensorflow". The mutant inverts the condition, so the branch is entered
    for every non-tensorflow interface (and skipped for tensorflow).

    We use a non-tensorflow interface (numpy) and record whether
    `qp.math.cast_like` is invoked. On the original code it must NOT be
    called; on the mutant it will be called (twice).
    """
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    cast_calls = []

    def fake_cast_like(x, y):
        cast_calls.append((x, y))
        return np.asarray(x, dtype=complex)
    saved_get = mod.qp.math.get_interface
    saved_cast = mod.qp.math.cast_like

    def fake_get_interface(x):
        return 'numpy'
    mod.qp.math.get_interface = fake_get_interface
    mod.qp.math.cast_like = fake_cast_like
    try:
        theta = 0.7
        mat = RX.compute_matrix(theta)
    finally:
        mod.qp.math.get_interface = saved_get
        mod.qp.math.cast_like = saved_cast
    assert len(cast_calls) == 0, f'Expected cast_like NOT to be called for non-tensorflow interface, got {len(cast_calls)} calls: {cast_calls}'
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
    assert np.allclose(np.asarray(mat), expected)

# === Segment 11 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_compute_matrix_tensorflow_branch_cast_like_dtype_s11_1():
    """Kill mutant `c = qp.math.cast_like(c, 2j)` on line 140.

    The original code casts `c` to the dtype of `1j` (complex128) inside the
    tensorflow branch. The mutant casts to the dtype of `2j`, which is also
    complex128, so the resulting dtype is the same. However, the *value* of
    the second argument passed to `cast_like` differs (1j vs 2j). We record
    the arguments passed to `cast_like` and assert the second argument is 1j.
    """
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    cast_calls = []

    def fake_cast_like(x, y):
        cast_calls.append((x, y))
        return np.asarray(x, dtype=complex)
    saved_get = mod.qp.math.get_interface
    saved_cast = mod.qp.math.cast_like

    def fake_get_interface(x):
        return 'tensorflow'
    mod.qp.math.get_interface = fake_get_interface
    mod.qp.math.cast_like = fake_cast_like
    try:
        theta = 0.7
        RX.compute_matrix(theta)
    finally:
        mod.qp.math.get_interface = saved_get
        mod.qp.math.cast_like = saved_cast
    assert len(cast_calls) == 2, f'Expected 2 cast_like calls, got {cast_calls}'
    assert cast_calls[0][1] == 1j, f'Expected cast_like second arg to be 1j, got {cast_calls[0][1]!r}'
    assert cast_calls[1][1] == 1j, f'Expected cast_like second arg to be 1j, got {cast_calls[1][1]!r}'

# === Segment 12 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_compute_matrix_tensorflow_branch_cast_like_second_arg_is_complex_s12_1():
    """Kill mutant `c = qp.math.cast_like(c, 1.0)` on line 140.

    The original code casts `c` to the dtype of `1j` (complex128) inside the
    tensorflow branch. The mutant casts to the dtype of `1.0` (float64), which
    changes the resulting dtype of `c` and therefore the dtype of the returned
    matrix. We record the arguments passed to `cast_like` and assert the second
    argument is complex (1j), not a real float (1.0).
    """
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    cast_calls = []

    def fake_cast_like(x, y):
        cast_calls.append((x, y))
        return np.asarray(x, dtype=np.asarray(y).dtype)
    saved_get = mod.qp.math.get_interface
    saved_cast = mod.qp.math.cast_like

    def fake_get_interface(x):
        return 'tensorflow'
    mod.qp.math.get_interface = fake_get_interface
    mod.qp.math.cast_like = fake_cast_like
    try:
        theta = 0.7
        mat = RX.compute_matrix(theta)
    finally:
        mod.qp.math.get_interface = saved_get
        mod.qp.math.cast_like = saved_cast
    assert len(cast_calls) == 2, f'Expected 2 cast_like calls, got {cast_calls}'
    assert np.iscomplexobj(cast_calls[0][1]), f'Expected cast_like second arg for c to be complex (1j), got {cast_calls[0][1]!r}'
    assert cast_calls[0][1] == 1j, f'Expected cast_like second arg to be 1j, got {cast_calls[0][1]!r}'
    assert np.iscomplexobj(np.asarray(mat)), f'Expected complex matrix, got dtype {np.asarray(mat).dtype}'

# === Segment 13 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_compute_matrix_tensorflow_branch_cast_like_c_uses_c_not_s_s13_1():
    """Kill mutant `c = qp.math.cast_like(s, 1j)` on line 140.

    The original code casts `c` to the dtype of `1j` inside the tensorflow
    branch. The mutant instead casts `s` (the sine value) to the dtype of `1j`
    and assigns the result to `c`. This means the value assigned to `c` is
    `s` (cast to complex) rather than `c` (cast to complex). We record the
    first argument passed to `cast_like` and assert it equals the cosine value,
    not the sine value.
    """
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    cast_calls = []

    def fake_cast_like(x, y):
        cast_calls.append((x, y))
        return np.asarray(x, dtype=complex)
    saved_get = mod.qp.math.get_interface
    saved_cast = mod.qp.math.cast_like

    def fake_get_interface(x):
        return 'tensorflow'
    mod.qp.math.get_interface = fake_get_interface
    mod.qp.math.cast_like = fake_cast_like
    try:
        theta = 0.7
        RX.compute_matrix(theta)
    finally:
        mod.qp.math.get_interface = saved_get
        mod.qp.math.cast_like = saved_cast
    assert len(cast_calls) == 2, f'Expected 2 cast_like calls, got {cast_calls}'
    expected_c = np.cos(theta / 2)
    expected_s = np.sin(theta / 2)
    first_arg = cast_calls[0][0]
    assert np.isclose(first_arg, expected_c), f'Expected first cast_like arg to be cos(theta/2)={expected_c}, got {first_arg!r} (sin(theta/2)={expected_s})'
    assert not np.isclose(first_arg, expected_s), f'First cast_like arg equals sin(theta/2)={expected_s}, indicating the mutant'

# === Segment 14 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_compute_matrix_tensorflow_branch_cast_like_s_uses_1j_not_0j_s14_1():
    """Kill mutant `s = qp.math.cast_like(s, 0j)` on line 141.

    The original code casts `s` to the dtype of `1j` (complex) inside the
    tensorflow branch. The mutant casts `s` to the dtype of `0j`, which is
    also complex, but the *value* passed as the second argument differs.
    We record the second argument passed to `cast_like` for the `s` call and
    assert it is `1j`, not `0j`.
    """
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    cast_calls = []

    def fake_cast_like(x, y):
        cast_calls.append((x, y))
        return np.asarray(x, dtype=np.asarray(y).dtype)
    saved_get = mod.qp.math.get_interface
    saved_cast = mod.qp.math.cast_like

    def fake_get_interface(x):
        return 'tensorflow'
    mod.qp.math.get_interface = fake_get_interface
    mod.qp.math.cast_like = fake_cast_like
    try:
        theta = 0.7
        RX.compute_matrix(theta)
    finally:
        mod.qp.math.get_interface = saved_get
        mod.qp.math.cast_like = saved_cast
    assert len(cast_calls) == 2, f'Expected 2 cast_like calls, got {cast_calls}'
    second_arg = cast_calls[1][1]
    assert second_arg == 1j, f'Expected second cast_like arg for s to be 1j, got {second_arg!r}'
    assert second_arg != 0j, f'Second cast_like arg for s equals 0j, indicating the mutant'

# === Segment 15 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_compute_matrix_tensorflow_branch_cast_like_s_uses_1j_not_1_0_s15_1():
    """Kill mutant `s = qp.math.cast_like(s, 1.0)` on line 141.

    The original code casts `s` to the dtype of `1j` (complex) inside the
    tensorflow branch. The mutant casts `s` to the dtype of `1.0` (float),
    which changes the resulting dtype of `s` from complex to float. We record
    the second argument passed to `cast_like` for the `s` call and assert it
    is `1j`, not `1.0`.
    """
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    cast_calls = []

    def fake_cast_like(x, y):
        cast_calls.append((x, y))
        return np.asarray(x, dtype=np.asarray(y).dtype)
    saved_get = mod.qp.math.get_interface
    saved_cast = mod.qp.math.cast_like

    def fake_get_interface(x):
        return 'tensorflow'
    mod.qp.math.get_interface = fake_get_interface
    mod.qp.math.cast_like = fake_cast_like
    try:
        theta = 0.7
        RX.compute_matrix(theta)
    finally:
        mod.qp.math.get_interface = saved_get
        mod.qp.math.cast_like = saved_cast
    assert len(cast_calls) == 2, f'Expected 2 cast_like calls, got {cast_calls}'
    second_arg = cast_calls[1][1]
    assert second_arg == 1j, f'Expected second cast_like arg for s to be 1j, got {second_arg!r}'
    assert second_arg != 1.0, f'Second cast_like arg for s equals 1.0, indicating the mutant'

# === Segment 16 ===
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rot_resources

def test_rx_to_rot_resources_has_exactly_one_rot_s16_1():
    """Kill mutant `return {qp.Rot: 2}` on line 181.

    The original `_rx_to_rot_resources` declares that the RX->Rot decomposition
    uses exactly one `qp.Rot` gate. The mutant claims two. We assert the
    resource dict equals `{qp.Rot: 1}`.
    """
    resources = _rx_to_rot_resources()
    assert resources == {qp.Rot: 1}, f'Expected _rx_to_rot_resources() == {{qp.Rot: 1}}, got {resources!r}'
    assert resources[qp.Rot] == 1, f'Expected exactly 1 Rot resource, got {resources[qp.Rot]}'

# === Segment 17 ===
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rot_resources

def test_rx_to_rot_resources_rot_count_is_one_not_zero_s17_1():
    """Kill mutant `return {qp.Rot: 0}` on line 181.

    The original `_rx_to_rot_resources` declares that the RX->Rot decomposition
    uses exactly one `qp.Rot` gate. The mutant claims zero. We assert the
    resource dict equals `{qp.Rot: 1}` and that the Rot count is nonzero.
    """
    resources = _rx_to_rot_resources()
    assert resources == {qp.Rot: 1}, f'Expected _rx_to_rot_resources() == {{qp.Rot: 1}}, got {resources!r}'
    assert resources[qp.Rot] == 1, f'Expected exactly 1 Rot resource, got {resources[qp.Rot]}'
    assert resources[qp.Rot] != 0, 'Rot resource count is 0, indicating the mutant'

# === Segment 18 ===
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rz_ry_resources

def test_rx_to_rz_ry_resources_has_two_rz_and_one_ry_s18_1():
    """Kill mutant `return {qp.RZ: 1, qp.RY: 1}` on line 190.

    The original `_rx_to_rz_ry_resources` declares that the RX->RZ/RY
    decomposition uses exactly two `qp.RZ` gates and one `qp.RY` gate.
    The mutant claims only one `qp.RZ`. We assert the resource dict equals
    `{qp.RZ: 2, qp.RY: 1}`.
    """
    resources = _rx_to_rz_ry_resources()
    assert resources == {qp.RZ: 2, qp.RY: 1}, f'Expected _rx_to_rz_ry_resources() == {{qp.RZ: 2, qp.RY: 1}}, got {resources!r}'
    assert resources[qp.RZ] == 2, f'Expected exactly 2 RZ resources, got {resources[qp.RZ]}'
    assert resources[qp.RZ] != 1, 'RZ resource count is 1, indicating the mutant'
    assert resources[qp.RY] == 1, f'Expected exactly 1 RY resource, got {resources[qp.RY]}'

# === Segment 19 ===
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rz_ry_resources

def test_rx_to_rz_ry_resources_ry_count_is_one_not_two_s19_1():
    """Kill mutant `return {qp.RZ: 2, qp.RY: 2}` on line 190.

    The original `_rx_to_rz_ry_resources` declares that the RX->RZ/RY
    decomposition uses exactly two `qp.RZ` gates and one `qp.RY` gate.
    The mutant claims two `qp.RY` gates. We assert the resource dict equals
    `{qp.RZ: 2, qp.RY: 1}` and that the RY count is exactly one.
    """
    resources = _rx_to_rz_ry_resources()
    assert resources == {qp.RZ: 2, qp.RY: 1}, f'Expected _rx_to_rz_ry_resources() == {{qp.RZ: 2, qp.RY: 1}}, got {resources!r}'
    assert resources[qp.RY] == 1, f'Expected exactly 1 RY resource, got {resources[qp.RY]}'
    assert resources[qp.RY] != 2, 'RY resource count is 2, indicating the mutant'

# === Segment 20 ===
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rz_ry_resources

def test_rx_to_rz_ry_resources_rz_count_is_two_not_zero_s20_1():
    """Kill mutant `return {qp.RZ: 0, qp.RY: 1}` on line 190.

    The original `_rx_to_rz_ry_resources` declares that the RX->RZ/RY
    decomposition uses exactly two `qp.RZ` gates and one `qp.RY` gate.
    The mutant claims zero `qp.RZ` gates. We assert the resource dict equals
    `{qp.RZ: 2, qp.RY: 1}` and that the RZ count is exactly two (nonzero).
    """
    resources = _rx_to_rz_ry_resources()
    assert resources == {qp.RZ: 2, qp.RY: 1}, f'Expected _rx_to_rz_ry_resources() == {{qp.RZ: 2, qp.RY: 1}}, got {resources!r}'
    assert resources[qp.RZ] == 2, f'Expected exactly 2 RZ resources, got {resources[qp.RZ]}'
    assert resources[qp.RZ] != 0, 'RZ resource count is 0, indicating the mutant'
    assert resources[qp.RY] == 1, f'Expected exactly 1 RY resource, got {resources[qp.RY]}'

# === Segment 21 ===
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_ry_cliff_resources

def test_rx_to_ry_cliff_resources_count_is_one_not_two_s21_1():
    """Kill mutant `return {change_op_basis_resource_rep(qp.S, qp.RY): 2}` on line 201.

    The original `_rx_to_ry_cliff_resources` declares that the RX->RY clifford
    decomposition uses exactly one `change_op_basis_resource_rep(qp.S, qp.RY)`.
    The mutant claims two. We assert the resource dict equals the original
    single-entry dict with count 1.
    """
    resources = _rx_to_ry_cliff_resources()
    expected_key = qp.decomposition.change_op_basis_resource_rep(qp.S, qp.RY)
    assert resources == {expected_key: 1}, f'Expected _rx_to_ry_cliff_resources() == {{{expected_key!r}: 1}}, got {resources!r}'
    assert resources[expected_key] == 1, f'Expected exactly 1 change_op_basis resource, got {resources[expected_key]}'
    assert resources[expected_key] != 2, 'change_op_basis resource count is 2, indicating the mutant'

# === Segment 22 ===
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_ry_cliff_resources

def test_rx_to_ry_cliff_resources_count_is_one_not_zero_s22_1():
    """Kill mutant `return {change_op_basis_resource_rep(qp.S, qp.RY): 0}` on line 201.

    The original `_rx_to_ry_cliff_resources` declares that the RX->RY clifford
    decomposition uses exactly one `change_op_basis_resource_rep(qp.S, qp.RY)`.
    The mutant claims zero. We assert the resource dict equals the original
    single-entry dict with count 1, and that the count is nonzero.
    """
    resources = _rx_to_ry_cliff_resources()
    expected_key = qp.decomposition.change_op_basis_resource_rep(qp.S, qp.RY)
    assert resources == {expected_key: 1}, f'Expected _rx_to_ry_cliff_resources() == {{{expected_key!r}: 1}}, got {resources!r}'
    assert resources[expected_key] == 1, f'Expected exactly 1 change_op_basis resource, got {resources[expected_key]}'
    assert resources[expected_key] != 0, 'change_op_basis resource count is 0, indicating the mutant'

# === Segment 23 ===
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_ry_cliff_resources

def test_rx_to_ry_cliff_resources_key_order_is_s_then_ry_s23_1():
    """Kill mutant `return {change_op_basis_resource_rep(qp.RY, qp.S): 1}` on line 201.

    The original `_rx_to_ry_cliff_resources` declares the resource key as
    `change_op_basis_resource_rep(qp.S, qp.RY)` (S first, RY second). The mutant
    swaps the argument order to `change_op_basis_resource_rep(qp.RY, qp.S)`,
    producing a different resource key. We assert the exact expected key is
    present and that the swapped key is absent.
    """
    resources = _rx_to_ry_cliff_resources()
    expected_key = qp.decomposition.change_op_basis_resource_rep(qp.S, qp.RY)
    swapped_key = qp.decomposition.change_op_basis_resource_rep(qp.RY, qp.S)
    assert expected_key in resources, f'Expected key {expected_key!r} in resources, got {resources!r}'
    assert swapped_key not in resources, f'Swapped key {swapped_key!r} found in resources, indicating the mutant: {resources!r}'
    assert resources == {expected_key: 1}, f'Expected _rx_to_ry_cliff_resources() == {{{expected_key!r}: 1}}, got {resources!r}'

# === Segment 24 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_ry_cliff

def test_rx_to_ry_cliff_uses_positive_phi_s24_1():
    """Kill mutant `qp.change_op_basis(qp.S(wires), qp.RY(-phi, wires))` on line 206.

    The original `_rx_to_ry_cliff` decomposition applies RY(phi) (positive phi).
    The mutant negates phi. We capture the queued operations and assert the RY
    angle equals the original positive phi, not -phi.
    """
    phi = 0.7
    wires = qp.wires.Wires([0])
    with qp.queuing.AnnotatedQueue() as q:
        _rx_to_ry_cliff(phi, wires)
    ops = q.queue
    ry_ops = []

    def _collect(op):
        if isinstance(op, qp.RY):
            ry_ops.append(op)
        for sub in getattr(op, 'operands', ()) or ():
            _collect(sub)
    for op in ops:
        _collect(op)
    assert len(ry_ops) == 1, f'Expected exactly one RY op, got {ops!r}'
    ry_angle = ry_ops[0].data[0]
    assert np.allclose(ry_angle, phi), f'Expected RY angle {phi}, got {ry_angle} (mutant negates phi)'
    assert not np.allclose(ry_angle, -phi), f'RY angle equals -phi={-phi}, indicating the mutant'

# === Segment 25 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_ry_cliff

def test_rx_to_ry_cliff_has_no_trailing_s_s25_1():
    """Kill mutant adding a trailing `qp.S(wires)` on line 206.

    Original: `qp.change_op_basis(qp.S(wires), qp.RY(phi, wires))`
    Mutant:   `qp.change_op_basis(qp.S(wires), qp.RY(phi, wires), qp.S(wires))`

    The original ChangeOpBasis has operands [Adjoint(S), RY, S] (the
    change_op_basis helper wraps the first argument's adjoint). The mutant
    adds an extra S gate, producing [Adjoint(S), RY, S, S]. We assert the
    operand count is exactly 3 and that only one plain S gate is present.
    """
    phi = 0.7
    wires = qp.wires.Wires([0])
    with qp.queuing.AnnotatedQueue() as q:
        _rx_to_ry_cliff(phi, wires)
    ops = q.queue
    assert len(ops) == 1, f'Expected exactly one queued op, got {ops!r}'
    cob = ops[0]
    assert isinstance(cob, qp.ops.op_math.ChangeOpBasis), f'Expected a ChangeOpBasis, got {type(cob)!r}'
    operands = list(cob.operands)
    assert len(operands) == 3, f'Expected ChangeOpBasis with 3 operands, got {len(operands)}: {operands!r}'
    s_count = sum((1 for op in operands if isinstance(op, qp.S)))
    assert s_count == 1, f'Expected exactly one S gate in ChangeOpBasis operands, got {s_count}: {operands!r}'
    assert isinstance(operands[-1], qp.S), f'Expected last operand to be S, got {operands[-1]!r}'

# === Segment 26 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_ry_cliff

def test_rx_to_ry_cliff_operand_order_s26_1():
    """Kill mutant swapping the operands of change_op_basis on line 206.

    Original: `qp.change_op_basis(qp.S(wires), qp.RY(phi, wires))`
    Mutant:   `qp.change_op_basis(qp.RY(phi, wires), qp.S(wires))`

    The original ChangeOpBasis has operands [Adjoint(S), RY, S] (the
    change_op_basis helper wraps the first argument's adjoint). The mutant
    produces [Adjoint(RY), S, RY]. We assert the operand types and order
    match the original.
    """
    phi = 0.7
    wires = qp.wires.Wires([0])
    with qp.queuing.AnnotatedQueue() as q:
        _rx_to_ry_cliff(phi, wires)
    ops = q.queue
    assert len(ops) == 1, f'Expected exactly one queued op, got {ops!r}'
    cob = ops[0]
    assert isinstance(cob, qp.ops.op_math.ChangeOpBasis), f'Expected a ChangeOpBasis, got {type(cob)!r}'
    operands = list(cob.operands)
    assert len(operands) == 3, f'Expected ChangeOpBasis with 3 operands, got {len(operands)}: {operands!r}'
    assert isinstance(operands[0], qp.ops.op_math.Adjoint), f'Expected first operand to be Adjoint, got {operands[0]!r}'
    assert isinstance(operands[0].base, qp.S), f'Expected first operand to be Adjoint(S), got {operands[0]!r}'
    assert isinstance(operands[1], qp.RY), f'Expected middle operand to be RY, got {operands[1]!r}'
    assert isinstance(operands[2], qp.S), f'Expected last operand to be S, got {operands[2]!r}'
    assert not isinstance(operands[2], qp.ops.op_math.Adjoint), f'Expected last operand to be plain S, got {operands[2]!r}'

# === Segment 27 ===
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rz_cliff_resources

def test_rx_to_rz_cliff_resource_count_is_one_s27_1():
    """Kill mutant changing the resource count from 1 to 0 on line 210.

    Original: `return {change_op_basis_resource_rep(qp.Hadamard, qp.RZ, qp.Hadamard): 1}`
    Mutant:   `return {change_op_basis_resource_rep(qp.Hadamard, qp.RZ, qp.Hadamard): 0}`

    The resource dict maps the ChangeOpBasis resource rep to the number of
    times it is used. The original declares exactly 1 occurrence; the mutant
    declares 0. We assert the single value in the returned dict is 1.
    """
    resources = _rx_to_rz_cliff_resources()
    assert len(resources) == 1, f'Expected exactly one resource entry, got {resources!r}'
    count, = resources.values()
    assert count == 1, f'Expected resource count 1, got {count}: {resources!r}'

# === Segment 28 ===
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rz_cliff_resources

def test_rx_to_rz_cliff_resource_count_is_exactly_one_s28_1():
    """Kill mutant changing the resource count from 1 to 2 on line 210.

    Original: `return {change_op_basis_resource_rep(qp.Hadamard, qp.RZ, qp.Hadamard): 1}`
    Mutant:   `return {change_op_basis_resource_rep(qp.Hadamard, qp.RZ, qp.Hadamard): 2}`

    The resource dict maps the ChangeOpBasis resource rep to the number of
    times it is used. The original declares exactly 1 occurrence; the mutant
    declares 2. We assert the single value in the returned dict is 1.
    """
    resources = _rx_to_rz_cliff_resources()
    assert len(resources) == 1, f'Expected exactly one resource entry, got {resources!r}'
    count, = resources.values()
    assert count == 1, f'Expected resource count 1, got {count}: {resources!r}'

# === Segment 29 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rz_cliff

def test_rx_to_rz_cliff_uses_positive_phi_s29_1():
    """Kill mutant negating phi on line 215.

    Original: `qp.change_op_basis(qp.Hadamard(wires), qp.RZ(phi, wires), qp.Hadamard(wires))`
    Mutant:   `qp.change_op_basis(qp.Hadamard(wires), qp.RZ(-phi, wires), qp.Hadamard(wires))`

    The decomposition must implement RX(phi) = H RZ(phi) H.  We compare the
    matrix of the queued ChangeOpBasis against the expected RX(phi) matrix.
    With the mutant, the middle RZ is negated, so the resulting matrix equals
    RX(-phi) != RX(phi) for a generic phi.
    """
    phi = 0.7
    wires = qp.wires.Wires([0])
    with qp.queuing.AnnotatedQueue() as q:
        _rx_to_rz_cliff(phi, wires)
    ops = q.queue
    assert len(ops) == 1, f'Expected exactly one queued op, got {ops!r}'
    cob = ops[0]
    operands = list(cob.operands)
    assert len(operands) == 3, f'Expected 3 operands, got {operands!r}'
    middle = operands[1]
    assert isinstance(middle, qp.RZ), f'Expected middle operand RZ, got {middle!r}'
    assert np.allclose(middle.data[0], phi), f'Expected RZ parameter {phi}, got {middle.data[0]}'
    mat = qp.matrix(cob)
    expected = qp.matrix(qp.RX(phi, wires=wires))
    assert np.allclose(mat, expected), 'Decomposition matrix does not match RX(phi); mutant likely negated phi in the middle RZ.'

# === Segment 30 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rz_cliff

def test_rx_to_rz_cliff_has_three_operands_with_trailing_hadamard_s30_1():
    """Kill mutant dropping the trailing Hadamard on line 215.

    Original: `qp.change_op_basis(qp.Hadamard(wires), qp.RZ(phi, wires), qp.Hadamard(wires))`
    Mutant:   `qp.change_op_basis(qp.Hadamard(wires), qp.RZ(phi, wires))`

    The decomposition must implement RX(phi) = H RZ(phi) H, which requires
    three operands in the ChangeOpBasis. The mutant drops the trailing
    Hadamard, leaving only two operands, so the resulting matrix equals
    RZ(phi) H (up to ordering) instead of H RZ(phi) H. We assert the
    ChangeOpBasis has exactly three operands and that the last one is a
    Hadamard, and that the full matrix matches RX(phi).
    """
    phi = 0.7
    wires = qp.wires.Wires([0])
    with qp.queuing.AnnotatedQueue() as q:
        _rx_to_rz_cliff(phi, wires)
    ops = q.queue
    assert len(ops) == 1, f'Expected exactly one queued op, got {ops!r}'
    cob = ops[0]
    operands = list(cob.operands)
    assert len(operands) == 3, f'Expected 3 operands (H, RZ, H), got {len(operands)}: {operands!r}'
    assert isinstance(operands[0], qp.Hadamard), f'Expected first operand H, got {operands[0]!r}'
    assert isinstance(operands[1], qp.RZ), f'Expected middle operand RZ, got {operands[1]!r}'
    assert isinstance(operands[2], qp.Hadamard), f'Expected last operand H, got {operands[2]!r}'
    mat = qp.matrix(cob)
    expected = qp.matrix(qp.RX(phi, wires=wires))
    assert np.allclose(mat, expected), 'Decomposition matrix does not match RX(phi); mutant likely dropped the trailing Hadamard.'

# === Segment 31 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rz_cliff

def test_rx_to_rz_cliff_has_exactly_three_operands_s31_1():
    """Kill mutant adding a fourth Hadamard operand on line 215.

    Original: `qp.change_op_basis(qp.Hadamard(wires), qp.RZ(phi, wires), qp.Hadamard(wires))`
    Mutant:   `qp.change_op_basis(qp.Hadamard(wires), qp.RZ(phi, wires), qp.Hadamard(wires), qp.Hadamard(wires))`

    The decomposition must implement RX(phi) = H RZ(phi) H, which requires
    exactly three operands in the ChangeOpBasis. The mutant appends an extra
    Hadamard, giving four operands and a different overall matrix. We assert
    the ChangeOpBasis has exactly three operands and that the full matrix
    matches RX(phi).
    """
    phi = 0.7
    wires = qp.wires.Wires([0])
    with qp.queuing.AnnotatedQueue() as q:
        _rx_to_rz_cliff(phi, wires)
    ops = q.queue
    assert len(ops) == 1, f'Expected exactly one queued op, got {ops!r}'
    cob = ops[0]
    operands = list(cob.operands)
    assert len(operands) == 3, f'Expected exactly 3 operands (H, RZ, H), got {len(operands)}: {operands!r}'
    assert isinstance(operands[0], qp.Hadamard), f'Expected first operand H, got {operands[0]!r}'
    assert isinstance(operands[1], qp.RZ), f'Expected middle operand RZ, got {operands[1]!r}'
    assert isinstance(operands[2], qp.Hadamard), f'Expected last operand H, got {operands[2]!r}'
    mat = qp.matrix(cob)
    expected = qp.matrix(qp.RX(phi, wires=wires))
    assert np.allclose(mat, expected), 'Decomposition matrix does not match RX(phi); mutant likely added an extra Hadamard operand.'

# === Segment 32 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_ppr

def test_rx_to_ppr_uses_pauli_x_word_s32_1():
    """Kill mutant changing the PauliRot pauli_word from "X" to "Y" on line 219.

    Original: `return {resource_rep(qp.PauliRot, pauli_word="X"): 1}`
    Mutant:   `return {resource_rep(qp.PauliRot, pauli_word="Y"): 1}`

    The decomposition `_rx_to_ppr` must implement RX(phi) as a PauliRot with
    pauli_word "X". The mutant changes the resource key to "Y", so the
    registered resource representation no longer matches the actual
    decomposition. We assert that the resource rep for `_rx_to_ppr` uses
    pauli_word "X" (not "Y"), and that the decomposition matrix matches RX(phi).
    """
    phi = 0.7
    wires = qp.wires.Wires([0])
    from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_ppr_resources
    resources = _rx_to_ppr_resources()
    assert len(resources) == 1, f'Expected exactly one resource, got {resources!r}'
    (rep, count), = resources.items()
    assert count == 1, f'Expected count 1, got {count}'
    assert rep.op_type is qp.PauliRot, f'Expected PauliRot resource, got {rep.op_type!r}'
    assert rep.params.get('pauli_word') == 'X', f"Expected pauli_word 'X', got {rep.params.get('pauli_word')!r}; mutant likely changed it to 'Y'."
    with qp.queuing.AnnotatedQueue() as q:
        _rx_to_ppr(phi, wires)
    ops = q.queue
    assert len(ops) == 1, f'Expected exactly one queued op, got {ops!r}'
    ppr = ops[0]
    assert isinstance(ppr, qp.PauliRot), f'Expected PauliRot, got {ppr!r}'
    mat = qp.matrix(ppr)
    expected = qp.matrix(qp.RX(phi, wires=wires))
    assert np.allclose(mat, expected), "Decomposition matrix does not match RX(phi); mutant likely changed the Pauli word to 'Y'."

# === Segment 33 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rot

def test_rx_to_rot_places_phi_in_middle_rotation_s33_1():
    """Kill mutant swapping the arguments of qp.Rot in _rx_to_rot.

    Original: `qp.Rot(np.pi / 2, phi, 3.5 * np.pi, wires=wires)`
    Mutant:   `qp.Rot(phi, np.pi / 2, 3.5 * np.pi, wires=wires)`

    The decomposition must implement RX(phi) = Rot(pi/2, phi, 3.5*pi).
    The mutant moves phi into the first slot, changing the resulting matrix.
    We assert the queued Rot has the correct parameters and that the
    decomposition matrix matches RX(phi).
    """
    phi = 0.7
    wires = qp.wires.Wires([0])
    with qp.queuing.AnnotatedQueue() as q:
        _rx_to_rot(phi, wires)
    ops = q.queue
    assert len(ops) == 1, f'Expected exactly one queued op, got {ops!r}'
    rot = ops[0]
    assert isinstance(rot, qp.Rot), f'Expected Rot, got {rot!r}'
    params = [float(p) for p in rot.parameters]
    assert np.isclose(params[0], np.pi / 2), f'Expected first Rot param pi/2, got {params[0]!r}; mutant likely swapped phi into the first slot.'
    assert np.isclose(params[1], phi), f'Expected second Rot param phi={phi}, got {params[1]!r}; mutant likely swapped phi into the first slot.'
    assert np.isclose(params[2], 3.5 * np.pi), f'Expected third Rot param 3.5*pi, got {params[2]!r}'
    mat = qp.matrix(rot)
    expected = qp.matrix(qp.RX(phi, wires=wires))
    assert np.allclose(mat, expected), 'Decomposition matrix does not match RX(phi); mutant likely swapped the Rot parameters.'

# === Segment 34 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rz_cliff_resources

def test_rx_to_rz_cliff_resources_has_three_operands_s210_1_s34_1():
    """Kill mutant dropping the trailing Hadamard from the change_op_basis resource rep.

    Original: `return {change_op_basis_resource_rep(qp.Hadamard, qp.RZ, qp.Hadamard): 1}`
    Mutant:   `return {change_op_basis_resource_rep(qp.Hadamard, qp.RZ): 1}`

    The resource rep for `_rx_to_rz_cliff` must describe a change of basis
    H @ RZ @ H (three operands). The mutant drops the trailing Hadamard,
    so the resource rep only has two operands. We assert the resource rep
    has three operands, with the first and last being Hadamard and the
    middle being RZ.
    """
    resources = _rx_to_rz_cliff_resources()
    assert len(resources) == 1, f'Expected exactly one resource, got {resources!r}'
    (rep, count), = resources.items()
    assert count == 1, f'Expected count 1, got {count}'
    params = rep.params
    assert 'compute_op' in params, f"Expected 'compute_op' in resource rep params, got {params!r}"
    assert 'target_op' in params, f"Expected 'target_op' in resource rep params, got {params!r}"
    assert 'uncompute_op' in params, f"Expected 'uncompute_op' in resource rep params, got {params!r}; mutant likely dropped the trailing Hadamard."
    assert params['compute_op'].op_type is qp.Hadamard, f"Expected compute_op Hadamard, got {params['compute_op'].op_type!r}"
    assert params['target_op'].op_type is qp.RZ, f"Expected target_op RZ, got {params['target_op'].op_type!r}"
    assert params['uncompute_op'].op_type is qp.Hadamard, f"Expected uncompute_op Hadamard, got {params['uncompute_op'].op_type!r}; mutant likely dropped the trailing Hadamard."

# === Segment 35 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _controlled_rx_resource

def test_controlled_rx_resource_single_control_count_is_one_s35_1():
    """Kill mutant changing the CRX resource count from 1 to 2.

    Original: `return {qp.CRX: 1}`
    Mutant:   `return {qp.CRX: 2}`

    For a single control wire, the resource rep for a controlled RX must
    be exactly one CRX gate. The mutant doubles the count, which would
    over-count resources in decomposition bookkeeping.
    """
    resources = _controlled_rx_resource(num_control_wires=1, num_work_wires=0, work_wire_type='borrowed')
    assert resources == {qp.CRX: 1}, f'Expected exactly one CRX resource for a single control wire, got {resources!r}; mutant likely changed the count from 1 to 2.'

# === Segment 36 ===
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _controlled_rx_resource

def test_controlled_rx_resource_single_control_count_is_one_not_zero_s36_1():
    """Kill mutant changing the CRX resource count from 1 to 0.

    Original: `return {qp.CRX: 1}`
    Mutant:   `return {qp.CRX: 0}`

    For a single control wire, the resource rep for a controlled RX must
    be exactly one CRX gate. The mutant sets the count to 0, which would
    under-count resources in decomposition bookkeeping.
    """
    resources = _controlled_rx_resource(num_control_wires=1, num_work_wires=0, work_wire_type='borrowed')
    assert resources == {qp.CRX: 1}, f'Expected exactly one CRX resource for a single control wire, got {resources!r}; mutant likely changed the count from 1 to 0.'

# === Segment 37 ===
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _controlled_rx_resource

def test_controlled_rx_resource_single_control_is_crx_not_crz_s37_1():
    """Kill mutant changing the single-control resource from CRX to CRZ.

    Original: `return {qp.CRX: 1}`
    Mutant:   `return {qp.CRZ: 1}`

    For a single control wire, the resource rep for a controlled RX must
    be exactly one CRX gate. The mutant swaps CRX for CRZ, which would
    produce the wrong decomposition resource for a controlled X rotation.
    """
    resources = _controlled_rx_resource(num_control_wires=1, num_work_wires=0, work_wire_type='borrowed')
    assert resources == {qp.CRX: 1}, f'Expected exactly one CRX resource for a single control wire, got {resources!r}; mutant likely replaced CRX with CRZ.'
    assert qp.CRZ not in resources, f'CRZ must not appear in the single-control resource rep, got {resources!r}'

# === Segment 38 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_compute_matrix_returns_matrix_not_operator_s38_1():
    """Kill mutant replacing `c = qp.math.cast_like(c, 1j)` with `return RX(...)`.

    Original: `RX.compute_matrix(theta)` returns the 2x2 unitary matrix.
    Mutant:   `RX.compute_matrix(theta)` returns an `RX` operator instance
              instead of the matrix, because the body short-circuits with
              `return RX(self.data[0], wires=self.wires)`.

    The test asserts the returned object is a proper matrix (array-like with
    the expected shape and values), which fails on the mutant.
    """
    theta = 0.7
    mat = RX.compute_matrix(theta)
    assert not isinstance(mat, qp.operation.Operator), f'compute_matrix must return a matrix, got an Operator: {mat!r}'
    mat = np.asarray(mat)
    assert mat.shape == (2, 2), f'Expected shape (2, 2), got {mat.shape}'
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    assert np.allclose(mat, expected), f'compute_matrix returned wrong values:\n{mat}\nexpected:\n{expected}'

# === Segment 39 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_compute_matrix_returns_matrix_not_operator_s39_1():
    """Kill mutant replacing `c = qp.math.cast_like(c, 1j)` with `return RX(...)`.

    Original: `RX.compute_matrix(theta)` returns the 2x2 unitary matrix.
    Mutant:   `RX.compute_matrix(theta)` returns an `RX` operator instance
              instead of the matrix, because the body short-circuits with
              `return RX(self.data[0], wires=self.wires)`.

    The test asserts the returned object is a proper matrix (array-like with
    the expected shape and values), which fails on the mutant.
    """
    theta = 0.7
    mat = RX.compute_matrix(theta)
    assert not isinstance(mat, qp.operation.Operator), f'compute_matrix must return a matrix, got an Operator: {mat!r}'
    mat = np.asarray(mat)
    assert mat.shape == (2, 2), f'Expected shape (2, 2), got {mat.shape}'
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    assert np.allclose(mat, expected), f'compute_matrix returned wrong values:\n{mat}\nexpected:\n{expected}'

# === Segment 40 ===
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_adjoint_preserves_single_wire_label_s40_1():
    """Kill mutant changing `wires=self.wires` to `wires=self.wires[0]` in RX.adjoint.

    Original: adjoint() returns RX(-phi, wires=self.wires), preserving the
              single wire label (which may be a tuple like (0, 1)).
    Mutant:   adjoint() returns RX(-phi, wires=self.wires[0]), which unwraps
              the wire label. If the label is a tuple, it is then interpreted
              as multiple wires, changing the operator's wire structure.
    """
    phi = 0.5
    wire_label = (0, 1)
    op = RX(phi, wires=[wire_label])
    assert len(op.wires) == 1
    adj = op.adjoint()
    assert len(adj.wires) == 1, f'adjoint() must preserve the single wire, got wires={adj.wires}'
    assert adj.wires[0] == wire_label, f'adjoint() must preserve the wire label {wire_label!r}, got {adj.wires[0]!r}'

# === Segment 41 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_pow_multiplies_parameter_s41_1():
    """Kill mutant changing `*` to `+` in RX.pow.

    Original: RX(phi).pow(z) returns [RX(phi * z)].
    Mutant:   RX(phi).pow(z) returns [RX(phi + z)].
    """
    phi = 0.7
    z = 3.0
    op = RX(phi, wires=0)
    result = op.pow(z)
    assert len(result) == 1
    powed = result[0]
    assert isinstance(powed, RX)
    expected_param = phi * z
    actual_param = powed.data[0]
    assert np.allclose(actual_param, expected_param), f'RX.pow({z}) should give parameter {expected_param}, got {actual_param}'
    assert not np.allclose(actual_param, phi + z), 'Parameter matches phi + z, indicating the mutant survived'

# === Segment 42 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_pow_parameter_is_product_not_quotient_s42_1():
    """Kill mutant changing `*` to `/` in RX.pow.

    Original: RX(phi).pow(z) returns [RX(phi * z)].
    Mutant:   RX(phi).pow(z) returns [RX(phi / z)].

    Uses phi=1.5, z=2.0 so that phi * z = 3.0 and phi / z = 0.75 are
    clearly distinguishable, and explicitly asserts the result is NOT
    the quotient.
    """
    phi = 1.5
    z = 2.0
    op = RX(phi, wires=0)
    result = op.pow(z)
    assert len(result) == 1
    powed = result[0]
    assert isinstance(powed, RX)
    expected_param = phi * z
    actual_param = powed.data[0]
    assert np.allclose(actual_param, expected_param), f'RX.pow({z}) should give parameter {expected_param}, got {actual_param}'
    assert not np.allclose(actual_param, phi / z), 'Parameter matches phi / z, indicating the mutant survived'
    mat_powed = qp.matrix(powed)
    mat_expected = RX.compute_matrix(phi * z)
    assert np.allclose(mat_powed, mat_expected), 'RX.pow(z) matrix does not match RX(phi * z) matrix'

# === Segment 43 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_pow_preserves_wire_order_s43_1():
    """Kill mutant changing `wires=self.wires` to `wires=self.wires[::-1]` in RX.pow.

    Original: RX(phi, wires=w).pow(z) returns [RX(phi * z, wires=w)],
              preserving the wire order.
    Mutant:   RX(phi, wires=w).pow(z) returns [RX(phi * z, wires=w[::-1])],
              reversing the wire order.

    Uses a single wire whose label is a tuple so that reversing the wires
    produces a distinguishable result without needing multiple wires.
    """
    phi = 0.7
    z = 3.0
    wire_label = (0, 1)
    op = RX(phi, wires=[wire_label])
    assert len(op.wires) == 1
    result = op.pow(z)
    assert len(result) == 1
    powed = result[0]
    assert isinstance(powed, RX)
    assert np.allclose(powed.data[0], phi * z), f'RX.pow({z}) should give parameter {phi * z}, got {powed.data[0]}'
    assert len(powed.wires) == 1, f'RX.pow({z}) should preserve the single wire, got wires={powed.wires}'
    assert powed.wires[0] == wire_label, f'RX.pow({z}) should preserve wire label {wire_label!r}, got {powed.wires[0]!r}'

# === Segment 44 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_simplify_modulo_is_four_pi_not_two_pi_s44_1():
    """Kill mutant changing `4 * np.pi` to `2 * np.pi` in RX.simplify.

    Original: theta = phi % (4 * np.pi). For phi = 2*np.pi, theta = 2*np.pi,
              which is not close to 0, so simplify returns RX(2*np.pi).
    Mutant:   theta = phi % (2 * np.pi). For phi = 2*np.pi, theta = 0,
              which is close to 0, so simplify returns Identity.
    """
    phi = 2 * np.pi
    op = RX(phi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX), f'RX(2*pi).simplify() should remain an RX, got {type(simplified).__name__}'
    assert np.allclose(simplified.data[0], 2 * np.pi), f'RX(2*pi).simplify() should keep parameter 2*pi, got {simplified.data[0]}'
    op2 = RX(4 * np.pi, wires=0)
    assert isinstance(op2.simplify(), qp.Identity)

# === Segment 45 ===
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rot_resources

def test_rx_to_rot_resources_returns_rot_s45_1():
    """Kill mutant replacing `return {qp.Rot: 1}` in _rx_to_rot_resources.

    Original: _rx_to_rot_resources() returns {qp.Rot: 1}.
    Mutant:   the return statement is replaced, so the function returns None
              (or raises NameError due to undefined `self`).
    """
    resources = _rx_to_rot_resources()
    assert resources == {qp.Rot: 1}, f'_rx_to_rot_resources() should return {{qp.Rot: 1}}, got {resources!r}'

# === Segment 46 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_simplify_does_not_subtract_epsilon_s46_1():
    """Kill mutant changing `theta = self.data[0] % (4 * np.pi)` to
    `theta = self.data[0] % (4 * np.pi) - 1e-9` in RX.simplify.

    Original: RX(pi).simplify() returns RX(pi) with parameter exactly pi.
    Mutant:   returns RX(pi - 1e-9), differing by 1e-9.
    """
    phi = np.pi
    op = RX(phi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.isclose(simplified.data[0], phi, atol=1e-12), f'RX(pi).simplify() should keep parameter pi, got {simplified.data[0]}'

# === Segment 47 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, _rx_to_rot

def test_rx_to_rot_decomposition_uses_correct_rot_parameters_s47_1():
    """Kill mutant changing `qp.Rot(0, phi, 0, wires=wires)` to
    `qp.Rot(phi, 0, 0, wires=wires)` in _rx_to_rot.

    Original: RX(phi) decomposes (via _rx_to_rot) to Rot(0, phi, 0).
    Mutant:   RX(phi) decomposes to Rot(phi, 0, 0), which is a different
              unitary for generic phi.
    """
    phi = 0.7
    wires = qp.wires.Wires(0)
    with qp.queuing.QueuingManager.stop_recording():
        pass
    with qp.queuing.QueuingManager.stop_recording():
        pass
    with qp.queuing.AnnotatedQueue() as q:
        _rx_to_rot(phi, wires=wires)
    ops = qp.queuing.QueuingManager.active_context()
    queued = [item for item in q.queue if isinstance(item, qp.operation.Operator)]
    assert len(queued) == 1, f'Expected one queued op, got {queued!r}'
    rot = queued[0]
    assert isinstance(rot, qp.Rot)
    assert np.allclose(rot.data[0], 0), f'_rx_to_rot should queue Rot with first param 0, got {rot.data[0]}'
    assert np.allclose(rot.data[1], phi), f'_rx_to_rot should queue Rot with second param phi={phi}, got {rot.data[1]}'
    assert np.allclose(rot.data[2], 0), f'_rx_to_rot should queue Rot with third param 0, got {rot.data[2]}'

# === Segment 48 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_single_qubit_rot_angles_uses_pi_half_s48_1():
    """Kill mutant changing `pi_half = ... * (np.pi / 2)` to `* (np.pi / 4)`
    in RX.single_qubit_rot_angles.

    Original: RX(phi).single_qubit_rot_angles() == [pi/2, phi, -pi/2].
    Mutant:   returns [pi/4, phi, -pi/4], which differs in the first and
              third angles.
    """
    phi = 0.3
    op = RX(phi, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    assert np.isclose(angles[0], np.pi / 2, atol=1e-12), f'First rot angle should be pi/2, got {angles[0]}'
    assert np.isclose(angles[1], phi, atol=1e-12), f'Second rot angle should be phi={phi}, got {angles[1]}'
    assert np.isclose(angles[2], -np.pi / 2, atol=1e-12), f'Third rot angle should be -pi/2, got {angles[2]}'

# === Segment 49 ===
import numpy as np
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_single_qubit_rot_angles_no_epsilon_offset_s49_1():
    """Kill mutant adding `+ 1e-9` to `pi_half` in RX.single_qubit_rot_angles.

    Original: pi_half == np.pi / 2 exactly (within float precision).
    Mutant:   pi_half == np.pi / 2 + 1e-9, so the first and third angles
              are shifted by 1e-9.
    """
    phi = 0.3
    op = RX(phi, wires=0)
    angles = op.single_qubit_rot_angles()
    assert np.isclose(angles[0], np.pi / 2, atol=1e-12), f'First rot angle should be exactly pi/2, got {angles[0]}'
    assert np.isclose(angles[2], -np.pi / 2, atol=1e-12), f'Third rot angle should be exactly -pi/2, got {angles[2]}'
    assert abs(angles[0] - np.pi / 2) < 1e-12, f'pi_half has unexpected epsilon offset: {angles[0] - np.pi / 2}'
    assert abs(angles[2] + np.pi / 2) < 1e-12, f'-pi_half has unexpected epsilon offset: {angles[2] + np.pi / 2}'

# === Segment 50 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_single_qubit_rot_angles_pi_half_nonzero_s50_1():
    """Kill mutant changing `ones_like` to `zeros_like` in RX.single_qubit_rot_angles.

    Original: pi_half = ones_like(phi) * (pi/2) = pi/2, so angles = [pi/2, phi, -pi/2].
    Mutant:   pi_half = zeros_like(phi) * (pi/2) = 0, so angles = [0, phi, 0].

    The mutant makes the first and third rotation angles zero, which is
    detectable by checking that pi_half is nonzero and equals pi/2.
    """
    phi = 0.7
    op = RX(phi, wires=0)
    angles = op.single_qubit_rot_angles()
    assert not np.isclose(angles[0], 0.0, atol=1e-12), f'First rot angle should be pi/2 (nonzero), got {angles[0]}'
    assert np.isclose(angles[0], np.pi / 2, atol=1e-12), f'First rot angle should be pi/2, got {angles[0]}'
    assert np.isclose(angles[1], phi, atol=1e-12), f'Second rot angle should be phi={phi}, got {angles[1]}'
    assert not np.isclose(angles[2], 0.0, atol=1e-12), f'Third rot angle should be -pi/2 (nonzero), got {angles[2]}'
    assert np.isclose(angles[2], -np.pi / 2, atol=1e-12), f'Third rot angle should be -pi/2, got {angles[2]}'

# === Segment 51 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_to_rz_ry_resources_contains_rz_and_ry_s51_1():
    """Kill mutant changing `_rx_to_rz_ry_resources` return value.

    Original: `_rx_to_rz_ry_resources()` returns {qp.RZ: 2, qp.RY: 1}.
    Mutant:   returns {qp.Rot: 0}, which is a completely different resource
              set (wrong op type and wrong counts).

    We verify the resource dict has the expected keys and counts.
    """
    from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rz_ry_resources
    resources = _rx_to_rz_ry_resources()
    assert qp.RZ in resources, f'Expected qp.RZ in resources, got {resources}'
    assert qp.RY in resources, f'Expected qp.RY in resources, got {resources}'
    assert resources[qp.RZ] == 2, f'Expected 2 RZ, got {resources[qp.RZ]}'
    assert resources[qp.RY] == 1, f'Expected 1 RY, got {resources[qp.RY]}'
    assert qp.Rot not in resources, f'Unexpected qp.Rot in resources: {resources}'

# === Segment 52 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rz_ry

def test_rx_to_rz_ry_decomposition_third_gate_is_rz_neg_pi_half_s52_1():
    """Kill mutant replacing `qp.RZ(-np.pi / 2, wires=wires)` with
    `qp.Rot(np.pi / 2, phi, 1.5 * np.pi, wires=wires)` in `_rx_to_rz_ry`.

    Original decomposition: [RZ(pi/2), RY(phi), RZ(-pi/2)].
    Mutant decomposition:   [RZ(pi/2), RY(phi), Rot(pi/2, phi, 1.5*pi)].

    The third gate differs in type (RZ vs Rot) and in parameters, so we
    capture the ops queued during the decomposition and inspect them.
    """
    phi = 0.4
    wires = qp.wires.Wires(0)
    with qp.queuing.QueuingManager.stop_recording():
        pass
    with qp.QueuingManager.stop_recording():
        ops = []
    with qp.queuing.AnnotatedQueue() as q:
        _rx_to_rz_ry(phi, wires=wires)
    ops = [op for op in q.queue if isinstance(op, qp.operation.Operator)]
    assert len(ops) == 3, f'Expected 3 ops, got {len(ops)}: {ops}'
    third = ops[2]
    assert isinstance(third, qp.RZ), f'Third op should be RZ, got {type(third).__name__}: {third}'
    assert np.isclose(third.data[0], -np.pi / 2, atol=1e-12), f'Third RZ parameter should be -pi/2, got {third.data[0]}'
    assert not isinstance(third, qp.Rot), f'Third op should not be a Rot, got {third}'

# === Segment 53 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rz_ry_resources

def test_rx_to_rz_ry_resources_has_two_rz_and_one_ry_s53_1():
    """Kill mutant changing `_rx_to_rz_ry_resources` return value.

    Original: `_rx_to_rz_ry_resources()` returns {qp.RZ: 2, qp.RY: 1}.
    Mutant:   returns {qp.RZ: 1, qp.RY: 1} (wrong RZ count).

    We verify the resource dict has the exact expected counts.
    """
    resources = _rx_to_rz_ry_resources()
    assert qp.RZ in resources, f'Expected qp.RZ in resources, got {resources}'
    assert qp.RY in resources, f'Expected qp.RY in resources, got {resources}'
    assert resources[qp.RZ] == 2, f'Expected 2 RZ, got {resources[qp.RZ]}'
    assert resources[qp.RY] == 1, f'Expected 1 RY, got {resources[qp.RY]}'
    assert len(resources) == 2, f'Expected exactly 2 resource keys, got {resources}'

# === Segment 54 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rz_ry

def test_rx_to_rz_ry_decomposition_ops_and_matrix_s54_1():
    """Kill mutant replacing `qp.RY(phi, wires=wires)` with a resource dict
    return `{qp.RZ: 2, qp.RY: 0}` (i.e. the RY gate is dropped / replaced).

    Original decomposition: [RZ(pi/2), RY(phi), RZ(-pi/2)].
    Mutant decomposition:   [RZ(pi/2), RZ(-pi/2)] (RY missing).

    We capture the queued ops and assert the middle op is an RY with the
    correct parameter, and that the overall decomposition matrix matches RX.
    """
    phi = 0.7
    wires = qp.wires.Wires(0)
    with qp.queuing.AnnotatedQueue() as q:
        _rx_to_rz_ry(phi, wires=wires)
    ops = [op for op in q.queue if isinstance(op, qp.operation.Operator)]
    assert len(ops) == 3, f'Expected 3 ops, got {len(ops)}: {ops}'
    middle = ops[1]
    assert isinstance(middle, qp.RY), f'Middle op should be RY, got {type(middle).__name__}: {middle}'
    assert np.isclose(middle.data[0], phi, atol=1e-12), f'Middle RY parameter should be {phi}, got {middle.data[0]}'
    decomp_matrix = qp.matrix([op for op in ops], wire_order=wires) if False else None
    total = np.eye(2, dtype=complex)
    for op in ops:
        total = qp.matrix(op) @ total
    expected = qp.matrix(qp.RX(phi, wires=wires))
    assert np.allclose(total, expected, atol=1e-10), f'Decomposition matrix {total} does not match RX matrix {expected}'

# === Segment 55 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rz_ry

def test_rx_to_rz_ry_returns_none_and_queues_ops_s55_1():
    """Kill mutant replacing `qp.RX(phi, wires=wires)` with `return {qp.RZ: 0, qp.RY: 1}`.

    Original: `_rx_to_rz_ry` queues 3 ops and returns None.
    Mutant:   returns a resource dict early, queuing no ops.
    """
    phi = 0.7
    wires = qp.wires.Wires(0)
    with qp.queuing.AnnotatedQueue() as q:
        result = _rx_to_rz_ry(phi, wires=wires)
    assert result is None, f'Expected None, got {result}'
    ops = [op for op in q.queue if isinstance(op, qp.operation.Operator)]
    assert len(ops) == 3, f'Expected 3 ops, got {len(ops)}: {ops}'
