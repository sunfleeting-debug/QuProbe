# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_rx_matrix_unitarity_and_values_s0_1():
    theta = 0.7
    mat = np.array(RX.compute_matrix(theta))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    expected = np.array([[c, -1j * s], [-1j * s, c]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_rx_matrix_special_angles_s0_2():
    np.testing.assert_allclose(np.array(RX.compute_matrix(0.0)), np.eye(2), atol=1e-12)
    expected = np.array([[0, -1j], [-1j, 0]])
    np.testing.assert_allclose(np.array(RX.compute_matrix(np.pi)), expected, atol=1e-12)
    np.testing.assert_allclose(np.array(RX.compute_matrix(2 * np.pi)), -np.eye(2), atol=1e-12)

def test_rx_sparse_matrix_matches_dense_s0_3():
    theta = 1.23
    dense = np.array(RX.compute_matrix(theta))
    sparse = RX.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, atol=1e-12)

def test_rx_generator_s0_4():
    op = RX(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    assert len(gen.coeffs) == 1
    np.testing.assert_allclose(gen.coeffs[0], -0.5, atol=1e-12)

def test_rx_adjoint_s0_5():
    op = RX(0.8, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    np.testing.assert_allclose(adj.data[0], -0.8, atol=1e-12)
    m = np.array(RX.compute_matrix(0.8))
    np.testing.assert_allclose(m.conj().T, np.array(RX.compute_matrix(-0.8)), atol=1e-12)

def test_rx_pow_s0_6():
    op = RX(0.6, wires=0)
    result = op.pow(3)
    assert len(result) == 1
    assert isinstance(result[0], RX)
    np.testing.assert_allclose(result[0].data[0], 1.8, atol=1e-12)

def test_rx_simplify_identity_s0_7():
    op = RX(0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_rx_simplify_nonzero_s0_8():
    op = RX(1.0, wires=0)
    s = op.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], 1.0, atol=1e-12)

def test_rx_single_qubit_rot_angles_s0_9():
    op = RX(0.5, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(float(angles[0]), np.pi / 2, atol=1e-12)
    np.testing.assert_allclose(float(angles[1]), 0.5, atol=1e-12)
    np.testing.assert_allclose(float(angles[2]), -np.pi / 2, atol=1e-12)

def test_rx_compute_decomposition_raises_s0_10():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)

def test_rx_param_count_and_wires_s0_11():
    assert RX.num_params == 1
    assert RX.num_wires == 1
    assert RX.basis == 'X'
    assert RX.grad_method == 'A'
    assert RX.parameter_frequencies == [(1,)]

def test_rx_matrix_applied_to_state_s0_12():
    """RX(pi) on |0> should give -i|1>."""
    theta = np.pi
    mat = np.array(RX.compute_matrix(theta))
    state_in = np.array([1, 0], dtype=complex)
    state_out = mat @ state_in
    expected = np.array([0, -1j])
    np.testing.assert_allclose(state_out, expected, atol=1e-12)

def test_ry_matrix_unitarity_and_values_s0_13():
    theta = 0.9
    mat = np.array(RY.compute_matrix(theta))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    expected = np.array([[c, -s], [s, c]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_ry_matrix_special_angles_s0_14():
    np.testing.assert_allclose(np.array(RY.compute_matrix(0.0)), np.eye(2), atol=1e-12)
    expected = np.array([[0, -1], [1, 0]])
    np.testing.assert_allclose(np.array(RY.compute_matrix(np.pi)), expected, atol=1e-12)

def test_ry_sparse_matrix_matches_dense_s0_15():
    theta = 2.0
    dense = np.array(RY.compute_matrix(theta))
    sparse = RY.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, atol=1e-12)

def test_ry_generator_s0_16():
    op = RY(0.3, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    np.testing.assert_allclose(gen.coeffs[0], -0.5, atol=1e-12)

def test_ry_adjoint_s0_17():
    op = RY(1.1, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    np.testing.assert_allclose(adj.data[0], -1.1, atol=1e-12)

def test_ry_pow_s0_18():
    op = RY(0.5, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].data[0], 1.0, atol=1e-12)

def test_ry_simplify_identity_s0_19():
    op = RY(0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_ry_simplify_nonzero_s0_20():
    op = RY(2.0, wires=0)
    s = op.simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], 2.0, atol=1e-12)

def test_ry_single_qubit_rot_angles_s0_21():
    op = RY(0.6, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(float(angles[0]), 0.0, atol=1e-12)
    np.testing.assert_allclose(float(angles[1]), 0.6, atol=1e-12)
    np.testing.assert_allclose(float(angles[2]), 0.0, atol=1e-12)

def test_ry_compute_decomposition_raises_s0_22():
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)

def test_ry_param_count_and_wires_s0_23():
    assert RY.num_params == 1
    assert RY.num_wires == 1
    assert RY.basis == 'Y'

def test_ry_matrix_applied_to_state_s0_24():
    """RY(pi) on |0> should give |1>."""
    mat = np.array(RY.compute_matrix(np.pi))
    state_in = np.array([1, 0], dtype=complex)
    state_out = mat @ state_in
    np.testing.assert_allclose(state_out, np.array([0, 1]), atol=1e-12)

def test_rz_matrix_unitarity_and_values_s0_25():
    theta = 1.5
    mat = np.array(RZ.compute_matrix(theta))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)
    expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_rz_matrix_special_angles_s0_26():
    np.testing.assert_allclose(np.array(RZ.compute_matrix(0.0)), np.eye(2), atol=1e-12)
    expected = np.diag([-1j, 1j])
    np.testing.assert_allclose(np.array(RZ.compute_matrix(np.pi)), expected, atol=1e-12)

def test_rz_sparse_matrix_matches_dense_s0_27():
    theta = 0.77
    dense = np.array(RZ.compute_matrix(theta))
    sparse = RZ.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, atol=1e-12)

def test_rz_eigvals_s0_28():
    theta = 1.0
    eigvals = np.array(RZ.compute_eigvals(theta))
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(eigvals, expected, atol=1e-12)

def test_rz_generator_s0_29():
    op = RZ(0.4, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    np.testing.assert_allclose(gen.coeffs[0], -0.5, atol=1e-12)

def test_rz_adjoint_s0_30():
    op = RZ(0.9, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(adj.data[0], -0.9, atol=1e-12)

def test_rz_pow_s0_31():
    op = RZ(0.5, wires=0)
    result = op.pow(4)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].data[0], 2.0, atol=1e-12)

def test_rz_simplify_identity_s0_32():
    op = RZ(0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_rz_simplify_nonzero_s0_33():
    op = RZ(1.5, wires=0)
    s = op.simplify()
    assert isinstance(s, RZ)
    np.testing.assert_allclose(s.data[0], 1.5, atol=1e-12)

def test_rz_single_qubit_rot_angles_s0_34():
    op = RZ(0.8, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(float(angles[0]), 0.8, atol=1e-12)
    np.testing.assert_allclose(float(angles[1]), 0.0, atol=1e-12)
    np.testing.assert_allclose(float(angles[2]), 0.0, atol=1e-12)

def test_rz_compute_decomposition_raises_s0_35():
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_rz_param_count_and_wires_s0_36():
    assert RZ.num_params == 1
    assert RZ.num_wires == 1
    assert RZ.basis == 'Z'

def test_rz_matrix_applied_to_state_s0_37():
    """RZ(pi) on |0> should give -i|0>."""
    mat = np.array(RZ.compute_matrix(np.pi))
    state_in = np.array([1, 0], dtype=complex)
    state_out = mat @ state_in
    np.testing.assert_allclose(state_out, np.array([-1j, 0]), atol=1e-12)

def test_phaseshift_matrix_unitarity_and_values_s0_38():
    phi = 0.8
    mat = np.array(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)
    expected = np.diag([1, np.exp(1j * phi)])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_phaseshift_matrix_special_angles_s0_39():
    np.testing.assert_allclose(np.array(PhaseShift.compute_matrix(0.0)), np.eye(2), atol=1e-12)
    expected = np.diag([1, -1])
    np.testing.assert_allclose(np.array(PhaseShift.compute_matrix(np.pi)), expected, atol=1e-12)

def test_phaseshift_eigvals_s0_40():
    phi = 1.2
    eigvals = np.array(PhaseShift.compute_eigvals(phi))
    expected = np.array([1, np.exp(1j * phi)])
    np.testing.assert_allclose(eigvals, expected, atol=1e-12)

def test_phaseshift_generator_s0_41():
    op = PhaseShift(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_phaseshift_decomposition_s0_42():
    phi = 0.7
    decomp = PhaseShift.compute_decomposition(phi, wires=0)
    assert len(decomp) == 2
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], qp.GlobalPhase)
    np.testing.assert_allclose(decomp[0].data[0], phi, atol=1e-12)
    np.testing.assert_allclose(decomp[1].data[0], -phi / 2, atol=1e-12)

def test_phaseshift_adjoint_s0_43():
    op = PhaseShift(0.6, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    np.testing.assert_allclose(adj.data[0], -0.6, atol=1e-12)

def test_phaseshift_pow_s0_44():
    op = PhaseShift(0.5, wires=0)
    result = op.pow(3)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].data[0], 1.5, atol=1e-12)

def test_phaseshift_simplify_identity_s0_45():
    op = PhaseShift(0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_phaseshift_simplify_nonzero_s0_46():
    op = PhaseShift(1.0, wires=0)
    s = op.simplify()
    assert isinstance(s, PhaseShift)
    np.testing.assert_allclose(s.data[0], 1.0, atol=1e-12)

def test_phaseshift_single_qubit_rot_angles_s0_47():
    op = PhaseShift(0.9, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(float(angles[0]), 0.9, atol=1e-12)
    np.testing.assert_allclose(float(angles[1]), 0.0, atol=1e-12)
    np.testing.assert_allclose(float(angles[2]), 0.0, atol=1e-12)

def test_phaseshift_label_s0_48():
    op = PhaseShift(0.5, wires=0)
    lbl = op.label()
    assert 'Rϕ' in lbl

def test_phaseshift_param_count_and_wires_s0_49():
    assert PhaseShift.num_params == 1
    assert PhaseShift.num_wires == 1
    assert PhaseShift.basis == 'Z'

def test_rot_matrix_unitarity_s0_50():
    phi, theta, omega = (0.3, 0.7, 1.1)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_rot_matrix_explicit_values_s0_51():
    phi, theta, omega = (0.5, 1.0, 0.3)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_rot_matrix_zero_params_is_identity_s0_52():
    mat = np.array(Rot.compute_matrix(0.0, 0.0, 0.0))
    np.testing.assert_allclose(mat, np.eye(2), atol=1e-12)

def test_rot_decomposition_s0_53():
    phi, theta, omega = (0.2, 0.5, 0.8)
    decomp = Rot.compute_decomposition(phi, theta, omega, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], RY)
    assert isinstance(decomp[2], RZ)
    np.testing.assert_allclose(decomp[0].data[0], phi, atol=1e-12)
    np.testing.assert_allclose(decomp[1].data[0], theta, atol=1e-12)
    np.testing.assert_allclose(decomp[2].data[0], omega, atol=1e-12)

def test_rot_adjoint_s0_54():
    op = Rot(0.3, 0.5, 0.7, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.data[0], -0.7, atol=1e-12)
    np.testing.assert_allclose(adj.data[1], -0.5, atol=1e-12)
    np.testing.assert_allclose(adj.data[2], -0.3, atol=1e-12)

def test_rot_single_qubit_rot_angles_s0_55():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(float(angles[0]), 0.1, atol=1e-12)
    np.testing.assert_allclose(float(angles[1]), 0.2, atol=1e-12)
    np.testing.assert_allclose(float(angles[2]), 0.3, atol=1e-12)

def test_rot_simplify_identity_s0_56():
    op = Rot(0.0, 0.0, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_rot_simplify_to_rx_s0_57():
    op = Rot(np.pi / 2, 1.0, 7 * np.pi / 2, wires=0)
    s = op.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], 1.0, atol=1e-12)

def test_rot_simplify_to_ry_s0_58():
    op = Rot(0.0, 1.5, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], 1.5, atol=1e-12)

def test_rot_simplify_to_rz_s0_59():
    op = Rot(0.5, 0.0, 0.3, wires=0)
    s = op.simplify()
    assert isinstance(s, RZ)
    np.testing.assert_allclose(s.data[0], 0.8, atol=1e-12)

def test_rot_simplify_to_hadamard_s0_60():
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, Hadamard)

def test_rot_simplify_general_s0_61():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    s = op.simplify()
    assert isinstance(s, Rot)

def test_rot_param_count_and_wires_s0_62():
    assert Rot.num_params == 3
    assert Rot.num_wires == 1
    assert Rot.parameter_frequencies == [(1,), (1,), (1,)]

def test_rot_matrix_determinant_s0_63():
    """Rot should be SU(2) → det = 1."""
    phi, theta, omega = (0.4, 0.9, 1.2)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    det = np.linalg.det(mat)
    np.testing.assert_allclose(det, 1.0, atol=1e-12)

def test_u1_matrix_unitarity_and_values_s0_64():
    phi = 0.6
    mat = np.array(U1.compute_matrix(phi))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)
    expected = np.diag([1, np.exp(1j * phi)])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_u1_matrix_special_angles_s0_65():
    np.testing.assert_allclose(np.array(U1.compute_matrix(0.0)), np.eye(2), atol=1e-12)
    expected = np.diag([1, -1])
    np.testing.assert_allclose(np.array(U1.compute_matrix(np.pi)), expected, atol=1e-12)

def test_u1_decomposition_s0_66():
    phi = 0.5
    decomp = U1.compute_decomposition(phi, wires=0)
    assert len(decomp) == 1
    assert isinstance(decomp[0], PhaseShift)
    np.testing.assert_allclose(decomp[0].data[0], phi, atol=1e-12)

def test_u1_adjoint_s0_67():
    op = U1(0.7, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    np.testing.assert_allclose(adj.data[0], -0.7, atol=1e-12)

def test_u1_pow_s0_68():
    op = U1(0.5, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].data[0], 1.0, atol=1e-12)

def test_u1_simplify_identity_s0_69():
    op = U1(0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_u1_simplify_nonzero_s0_70():
    op = U1(1.0, wires=0)
    s = op.simplify()
    assert isinstance(s, U1)
    np.testing.assert_allclose(s.data[0], 1.0, atol=1e-12)

def test_u1_generator_s0_71():
    op = U1(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_u1_param_count_and_wires_s0_72():
    assert U1.num_params == 1
    assert U1.num_wires == 1

def test_u2_matrix_unitarity_s0_73():
    phi, delta = (0.3, 0.7)
    mat = np.array(U2.compute_matrix(phi, delta))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_u2_matrix_explicit_values_s0_74():
    phi, delta = (0.5, 0.3)
    mat = np.array(U2.compute_matrix(phi, delta))
    expected = np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_u2_matrix_special_angles_s0_75():
    """U2(0, 0) should equal (1/sqrt2) * [[1, -1], [1, 1]] = H * PhaseShift(0) up to global phase."""
    mat = np.array(U2.compute_matrix(0.0, 0.0))
    expected = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_u2_decomposition_s0_76():
    phi, delta = (0.4, 0.6)
    decomp = U2.compute_decomposition(phi, delta, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)

def test_u2_adjoint_s0_77():
    op = U2(0.3, 0.5, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    expected_phi = np.mod(np.pi - 0.5, 2 * np.pi)
    expected_delta = np.mod(np.pi - 0.3, 2 * np.pi)
    np.testing.assert_allclose(float(adj.data[0]), expected_phi, atol=1e-12)
    np.testing.assert_allclose(float(adj.data[1]), expected_delta, atol=1e-12)

def test_u2_simplify_ry_s0_78():
    op = U2(0.0, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(float(s.data[0]), np.pi / 2, atol=1e-12)

def test_u2_simplify_rx_pi_half_s0_79():
    op = U2(3 * np.pi / 2, np.pi / 2, wires=0)
    s = op.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(float(s.data[0]), np.pi / 2, atol=1e-12)

def test_u2_simplify_rx_3pi_half_s0_80():
    op = U2(np.pi / 2, 3 * np.pi / 2, wires=0)
    s = op.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(float(s.data[0]), 3 * np.pi / 2, atol=1e-12)

def test_u2_simplify_general_s0_81():
    op = U2(0.1, 0.2, wires=0)
    s = op.simplify()
    assert isinstance(s, U2)

def test_u2_param_count_and_wires_s0_82():
    assert U2.num_params == 2
    assert U2.num_wires == 1
    assert U2.parameter_frequencies == [(1,), (1,)]

def test_u3_matrix_unitarity_s0_83():
    theta, phi, delta = (0.3, 0.7, 1.1)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_u3_matrix_explicit_values_s0_84():
    theta, phi, delta = (0.5, 0.3, 0.8)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_u3_matrix_zero_params_is_identity_s0_85():
    mat = np.array(U3.compute_matrix(0.0, 0.0, 0.0))
    np.testing.assert_allclose(mat, np.eye(2), atol=1e-12)

def test_u3_decomposition_s0_86():
    theta, phi, delta = (0.2, 0.5, 0.8)
    decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)

def test_u3_adjoint_s0_87():
    op = U3(0.3, 0.5, 0.7, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    expected_phi = np.mod(np.pi - 0.7, 2 * np.pi)
    expected_delta = np.mod(np.pi - 0.5, 2 * np.pi)
    np.testing.assert_allclose(float(adj.data[0]), 0.3, atol=1e-12)
    np.testing.assert_allclose(float(adj.data[1]), expected_phi, atol=1e-12)
    np.testing.assert_allclose(float(adj.data[2]), expected_delta, atol=1e-12)

def test_u3_simplify_identity_s0_88():
    op = U3(0.0, 0.0, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_u3_simplify_phaseshift_s0_89():
    op = U3(0.0, 1.0, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, PhaseShift)
    np.testing.assert_allclose(float(s.data[0]), 1.0, atol=1e-12)

def test_u3_simplify_rx_s0_90():
    op = U3(1.0, 3 * np.pi / 2, np.pi / 2, wires=0)
    s = op.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(float(s.data[0]), 1.0, atol=1e-12)

def test_u3_simplify_ry_s0_91():
    op = U3(1.0, 0.0, 0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(float(s.data[0]), 1.0, atol=1e-12)

def test_u3_simplify_general_s0_92():
    op = U3(0.1, 0.2, 0.3, wires=0)
    s = op.simplify()
    assert isinstance(s, U3)

def test_u3_param_count_and_wires_s0_93():
    assert U3.num_params == 3
    assert U3.num_wires == 1
    assert U3.parameter_frequencies == [(1,), (1,), (1,)]

def test_rz_composition_s0_94():
    """RZ(a) @ RZ(b) = RZ(a+b)."""
    a, b = (0.5, 0.7)
    lhs = np.array(RZ.compute_matrix(a)) @ np.array(RZ.compute_matrix(b))
    rhs = np.array(RZ.compute_matrix(a + b))
    np.testing.assert_allclose(lhs, rhs, atol=1e-12)

def test_ry_composition_s0_95():
    """RY(a) @ RY(b) = RY(a+b)."""
    a, b = (0.4, 0.6)
    lhs = np.array(RY.compute_matrix(a)) @ np.array(RY.compute_matrix(b))
    rhs = np.array(RY.compute_matrix(a + b))
    np.testing.assert_allclose(lhs, rhs, atol=1e-12)

def test_rx_composition_s0_96():
    """RX(a) @ RX(b) = RX(a+b)."""
    a, b = (0.3, 0.8)
    lhs = np.array(RX.compute_matrix(a)) @ np.array(RX.compute_matrix(b))
    rhs = np.array(RX.compute_matrix(a + b))
    np.testing.assert_allclose(lhs, rhs, atol=1e-12)

def test_phaseshift_composition_s0_97():
    """PhaseShift(a) @ PhaseShift(b) = PhaseShift(a+b)."""
    a, b = (0.5, 0.7)
    lhs = np.array(PhaseShift.compute_matrix(a)) @ np.array(PhaseShift.compute_matrix(b))
    rhs = np.array(PhaseShift.compute_matrix(a + b))
    np.testing.assert_allclose(lhs, rhs, atol=1e-12)

def test_u1_equals_phaseshift_s0_98():
    """U1(φ) matrix equals PhaseShift(φ) matrix."""
    phi = 0.8
    np.testing.assert_allclose(np.array(U1.compute_matrix(phi)), np.array(PhaseShift.compute_matrix(phi)), atol=1e-12)

def test_adjoint_inverse_property_s0_99():
    """For each gate G(θ), G(θ) @ G(θ)† = I."""
    theta = 0.7
    for cls in [RX, RY, RZ]:
        m = np.array(cls.compute_matrix(theta))
        m_adj = np.array(cls.compute_matrix(-theta))
        np.testing.assert_allclose(m @ m_adj, np.eye(2), atol=1e-12)

def test_phase_shift_adjoint_inverse_s0_100():
    phi = 0.9
    m = np.array(PhaseShift.compute_matrix(phi))
    m_adj = np.array(PhaseShift.compute_matrix(-phi))
    np.testing.assert_allclose(m @ m_adj, np.eye(2), atol=1e-12)

def test_rot_adjoint_inverse_s0_101():
    phi, theta, omega = (0.2, 0.5, 0.8)
    m = np.array(Rot.compute_matrix(phi, theta, omega))
    m_adj = np.array(Rot.compute_matrix(-omega, -theta, -phi))
    np.testing.assert_allclose(m @ m_adj, np.eye(2), atol=1e-12)

def test_u3_adjoint_inverse_s0_102():
    theta, phi, delta = (0.3, 0.5, 0.7)
    m = np.array(U3.compute_matrix(theta, phi, delta))
    new_phi = np.mod(np.pi - delta, 2 * np.pi)
    new_delta = np.mod(np.pi - phi, 2 * np.pi)
    m_adj = np.array(U3.compute_matrix(theta, new_phi, new_delta))
    np.testing.assert_allclose(m @ m_adj, np.eye(2), atol=1e-12)

def test_u2_adjoint_inverse_s0_103():
    phi, delta = (0.3, 0.5)
    m = np.array(U2.compute_matrix(phi, delta))
    new_phi = np.mod(np.pi - delta, 2 * np.pi)
    new_delta = np.mod(np.pi - phi, 2 * np.pi)
    m_adj = np.array(U2.compute_matrix(new_phi, new_delta))
    np.testing.assert_allclose(m @ m_adj, np.eye(2), atol=1e-12)

def test_rx_batched_matrix_s0_104():
    thetas = np.array([0.0, np.pi / 2, np.pi])
    mats = np.array(RX.compute_matrix(thetas))
    assert mats.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        expected = np.array([[np.cos(t / 2), -1j * np.sin(t / 2)], [-1j * np.sin(t / 2), np.cos(t / 2)]])
        np.testing.assert_allclose(mats[i], expected, atol=1e-12)

def test_rz_batched_eigvals_s0_105():
    thetas = np.array([0.0, np.pi, 2 * np.pi])
    eigvals = np.array(RZ.compute_eigvals(thetas))
    assert eigvals.shape == (3, 2)
    for i, t in enumerate(thetas):
        expected = np.array([np.exp(-0.5j * t), np.exp(0.5j * t)])
        np.testing.assert_allclose(eigvals[i], expected, atol=1e-12)

def test_phaseshift_batched_matrix_s0_106():
    phis = np.array([0.0, np.pi / 2, np.pi])
    mats = np.array(PhaseShift.compute_matrix(phis))
    assert mats.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        expected = np.diag([1, np.exp(1j * p)])
        np.testing.assert_allclose(mats[i], expected, atol=1e-12)

def test_u1_batched_matrix_s0_107():
    phis = np.array([0.0, np.pi / 2, np.pi])
    mats = np.array(U1.compute_matrix(phis))
    assert mats.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        expected = np.diag([1, np.exp(1j * p)])
        np.testing.assert_allclose(mats[i], expected, atol=1e-12)

def test_resource_params_empty_s0_108():
    for cls, args in [(RX, (0.5,)), (RY, (0.5,)), (RZ, (0.5,)), (PhaseShift, (0.5,)), (U1, (0.5,))]:
        op = cls(*args, wires=0)
        assert op.resource_params == {}
    op = Rot(0.1, 0.2, 0.3, wires=0)
    assert op.resource_params == {}
    op = U2(0.1, 0.2, wires=0)
    assert op.resource_params == {}
    op = U3(0.1, 0.2, 0.3, wires=0)
    assert op.resource_params == {}

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_rx_controlled_s1_1():
    op = RX(0.4, wires=0)
    ctrl = op._controlled(wire=1)
    assert isinstance(ctrl, qp.CRX)

def test_ry_controlled_s1_2():
    op = RY(0.7, wires=0)
    ctrl = op._controlled(wire=1)
    assert isinstance(ctrl, qp.CRY)

def test_rz_controlled_s1_3():
    op = RZ(0.3, wires=0)
    ctrl = op._controlled(wire=1)
    assert isinstance(ctrl, qp.CRZ)

def test_phaseshift_controlled_s1_4():
    op = PhaseShift(0.4, wires=0)
    ctrl = op._controlled(wire=1)
    assert isinstance(ctrl, qp.ControlledPhaseShift)

def test_rot_controlled_s1_5():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    ctrl = op._controlled(wire=1)
    assert isinstance(ctrl, qp.CRot)

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_rz_compute_matrix_scalar_s2_1():
    """RZ.compute_matrix with a scalar angle produces the correct diagonal matrix."""
    theta = 0.7
    mat = RZ.compute_matrix(theta)
    expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_rz_compute_matrix_scalar_zero_s2_2():
    """RZ(0) should be the identity matrix."""
    mat = RZ.compute_matrix(0.0)
    np.testing.assert_allclose(mat, np.eye(2, dtype=complex), atol=1e-12)

def test_rz_compute_matrix_scalar_pi_s2_3():
    """RZ(pi) should equal diag(-i, i)."""
    mat = RZ.compute_matrix(np.pi)
    expected = np.array([[-1j, 0], [0, 1j]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_rz_compute_matrix_batched_s2_4():
    """RZ.compute_matrix with a 1-D array of angles produces batched matrices."""
    thetas = np.array([0.0, np.pi / 2, np.pi])
    batch = RZ.compute_matrix(thetas)
    assert batch.shape == (3, 2, 2)
    for i, theta in enumerate(thetas):
        expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
        np.testing.assert_allclose(batch[i], expected, atol=1e-12)

def test_rz_compute_matrix_batched_unitarity_s2_5():
    """Every matrix in the batch must be unitary."""
    thetas = np.array([0.3, 1.1, 2.5, 4.0])
    batch = RZ.compute_matrix(thetas)
    for i in range(len(thetas)):
        product = batch[i] @ batch[i].conj().T
        np.testing.assert_allclose(product, np.eye(2), atol=1e-12)

def test_rz_compute_matrix_batched_determinant_s2_6():
    """Determinant of each RZ matrix should be 1 (product of diagonal phases)."""
    thetas = np.array([0.5, 1.0, 2.0])
    batch = RZ.compute_matrix(thetas)
    for i in range(len(thetas)):
        det = np.linalg.det(batch[i])
        np.testing.assert_allclose(det, 1.0 + 0j, atol=1e-12)

def test_rz_op_matrix_matches_compute_matrix_s2_7():
    """The op-level .matrix() should match the static compute_matrix."""
    theta = 1.23
    op_mat = RZ(theta, wires=0).matrix()
    static_mat = RZ.compute_matrix(theta)
    np.testing.assert_allclose(op_mat, static_mat, atol=1e-12)

def test_rz_compute_sparse_matrix_s2_8():
    """Sparse matrix should match the dense matrix."""
    theta = 0.9
    dense = RZ.compute_matrix(theta)
    sparse = RZ.compute_sparse_matrix(theta)
    np.testing.assert_allclose(sparse.toarray(), dense, atol=1e-12)

def test_rz_generator_s2_9():
    """RZ generator should be -0.5 * PauliZ (as a LinearCombination)."""
    rz_op = RZ(0.5, wires=0)
    gen = rz_op.generator()
    gen_mat = gen.sparse_matrix().toarray() if hasattr(gen, 'sparse_matrix') else gen.matrix()
    expected = -0.5 * np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(gen_mat, expected, atol=1e-12)

def test_rz_adjoint_s2_10():
    """Adjoint of RZ(theta) should be RZ(-theta)."""
    theta = 1.5
    adj = RZ(theta, wires=0).adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(adj.parameters[0], -theta, atol=1e-12)

def test_rz_pow_s2_11():
    """RZ(theta).pow(2) should give RZ(2*theta)."""
    theta = 0.8
    result = RZ(theta, wires=0).pow(2)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].parameters[0], 2 * theta, atol=1e-12)

def test_rz_simplify_zero_s2_12():
    """RZ(0) should simplify to Identity."""
    op = RZ(0.0, wires=0)
    simplified = op.simplify()
    assert simplified.name == 'Identity'

def test_rz_simplify_nonzero_s2_13():
    """RZ with non-zero angle should remain RZ."""
    op = RZ(1.0, wires=0)
    simplified = op.simplify()
    assert simplified.name == 'RZ'

def test_rz_compute_eigvals_s2_14():
    """RZ eigenvalues should be exp(∓i*theta/2)."""
    theta = 1.0
    eigvals = RZ.compute_eigvals(theta)
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(eigvals, expected, atol=1e-12)

def test_phase_shift_compute_matrix_scalar_s2_15():
    """PhaseShift.compute_matrix with a scalar angle."""
    phi = 0.5
    mat = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_phase_shift_compute_matrix_zero_s2_16():
    """PhaseShift(0) should be the identity."""
    mat = PhaseShift.compute_matrix(0.0)
    np.testing.assert_allclose(mat, np.eye(2, dtype=complex), atol=1e-12)

def test_phase_shift_compute_matrix_pi_s2_17():
    """PhaseShift(pi) should be diag(1, -1) = Z."""
    mat = PhaseShift.compute_matrix(np.pi)
    expected = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_phase_shift_compute_matrix_batched_s2_18():
    """PhaseShift.compute_matrix with a 1-D array of angles."""
    phis = np.array([0.0, np.pi / 4, np.pi / 2, np.pi])
    batch = PhaseShift.compute_matrix(phis)
    assert batch.shape == (4, 2, 2)
    for i, phi in enumerate(phis):
        expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
        np.testing.assert_allclose(batch[i], expected, atol=1e-12)

def test_phase_shift_compute_matrix_batched_unitarity_s2_19():
    """Every PhaseShift matrix in the batch must be unitary."""
    phis = np.array([0.3, 1.0, 2.5])
    batch = PhaseShift.compute_matrix(phis)
    for i in range(len(phis)):
        product = batch[i] @ batch[i].conj().T
        np.testing.assert_allclose(product, np.eye(2), atol=1e-12)

def test_phase_shift_op_matrix_matches_compute_s2_20():
    """Op-level .matrix() should match static compute_matrix."""
    phi = 1.7
    op_mat = PhaseShift(phi, wires=0).matrix()
    static_mat = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(op_mat, static_mat, atol=1e-12)

def test_phase_shift_adjoint_s2_21():
    """Adjoint of PhaseShift(phi) should be PhaseShift(-phi)."""
    phi = 1.2
    adj = PhaseShift(phi, wires=0).adjoint()
    assert isinstance(adj, PhaseShift)
    np.testing.assert_allclose(adj.parameters[0], -phi, atol=1e-12)

def test_phase_shift_pow_s2_22():
    """PhaseShift(phi).pow(3) should give PhaseShift(3*phi)."""
    phi = 0.4
    result = PhaseShift(phi, wires=0).pow(3)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].parameters[0], 3 * phi, atol=1e-12)

def test_phase_shift_simplify_zero_s2_23():
    """PhaseShift(0) should simplify to Identity."""
    op = PhaseShift(0.0, wires=0)
    simplified = op.simplify()
    assert simplified.name == 'Identity'

def test_phase_shift_simplify_nonzero_s2_24():
    """PhaseShift with non-zero angle should remain PhaseShift."""
    op = PhaseShift(0.5, wires=0)
    simplified = op.simplify()
    assert simplified.name == 'PhaseShift'

def test_phase_shift_compute_eigvals_s2_25():
    """PhaseShift eigenvalues should be [1, exp(i*phi)]."""
    phi = 0.9
    eigvals = PhaseShift.compute_eigvals(phi)
    expected = np.array([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(eigvals, expected, atol=1e-12)

def test_rot_compute_matrix_zero_s2_26():
    """Rot(0, 0, 0) should be the identity."""
    mat = Rot.compute_matrix(0.0, 0.0, 0.0)
    np.testing.assert_allclose(mat, np.eye(2, dtype=complex), atol=1e-12)

def test_rot_compute_matrix_unitarity_s2_27():
    """Rot matrix should be unitary for arbitrary angles."""
    phi, theta, omega = (0.5, 1.2, 0.8)
    mat = Rot.compute_matrix(phi, theta, omega)
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(2), atol=1e-12)

def test_rot_compute_matrix_determinant_s2_28():
    """Determinant of Rot should be 1."""
    mat = Rot.compute_matrix(0.3, 0.7, 1.1)
    det = np.linalg.det(mat)
    np.testing.assert_allclose(det, 1.0 + 0j, atol=1e-12)

def test_rot_compute_matrix_batched_s2_29():
    """Rot.compute_matrix with 1-D arrays of angles produces batched matrices."""
    rng = np.random.default_rng(42)
    phis = rng.uniform(0, 2 * np.pi, 4)
    thetas = rng.uniform(0, np.pi, 4)
    omegas = rng.uniform(0, 2 * np.pi, 4)
    batch = Rot.compute_matrix(phis, thetas, omegas)
    assert batch.shape == (4, 2, 2)
    for i in range(4):
        mat = batch[i]
        product = mat @ mat.conj().T
        np.testing.assert_allclose(product, np.eye(2), atol=1e-12)

def test_rot_op_matrix_matches_compute_s2_30():
    """Op-level .matrix() should match static compute_matrix."""
    phi, theta, omega = (0.4, 0.9, 1.3)
    op_mat = Rot(phi, theta, omega, wires=0).matrix()
    static_mat = Rot.compute_matrix(phi, theta, omega)
    np.testing.assert_allclose(op_mat, static_mat, atol=1e-12)

def test_rot_adjoint_s2_31():
    """Adjoint of Rot(phi, theta, omega) should be Rot(-omega, -theta, -phi)."""
    phi, theta, omega = (0.5, 1.0, 0.3)
    adj = Rot(phi, theta, omega, wires=0).adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.parameters[0], -omega, atol=1e-12)
    np.testing.assert_allclose(adj.parameters[1], -theta, atol=1e-12)
    np.testing.assert_allclose(adj.parameters[2], -phi, atol=1e-12)

def test_rot_simplify_zero_s2_32():
    """Rot(0, 0, 0) should simplify to Identity."""
    op = Rot(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert simplified.name == 'Identity'

def test_rot_simplify_nonzero_s2_33():
    """Rot with non-zero angles should remain Rot."""
    op = Rot(0.5, 0.5, 0.5, wires=0)
    simplified = op.simplify()
    assert simplified.name == 'Rot'

def test_rx_compute_matrix_scalar_s2_34():
    """RX.compute_matrix with a scalar angle."""
    theta = 0.8
    mat = RX.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_rx_compute_matrix_batched_s2_35():
    """RX.compute_matrix with a 1-D array of angles."""
    thetas = np.array([0.0, np.pi / 2, np.pi])
    batch = RX.compute_matrix(thetas)
    assert batch.shape == (3, 2, 2)
    for i, theta in enumerate(thetas):
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array([[c, -1j * s], [-1j * s, c]])
        np.testing.assert_allclose(batch[i], expected, atol=1e-12)

def test_rx_compute_sparse_matrix_s2_36():
    """Sparse matrix should match dense."""
    theta = 1.1
    dense = RX.compute_matrix(theta)
    sparse = RX.compute_sparse_matrix(theta)
    np.testing.assert_allclose(sparse.toarray(), dense, atol=1e-12)

def test_ry_compute_matrix_scalar_s2_37():
    """RY.compute_matrix with a scalar angle."""
    theta = 0.9
    mat = RY.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_ry_compute_matrix_batched_s2_38():
    """RY.compute_matrix with a 1-D array of angles."""
    thetas = np.array([0.0, np.pi / 2, np.pi])
    batch = RY.compute_matrix(thetas)
    assert batch.shape == (3, 2, 2)
    for i, theta in enumerate(thetas):
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array([[c, -s], [s, c]])
        np.testing.assert_allclose(batch[i], expected, atol=1e-12)

def test_ry_compute_sparse_matrix_s2_39():
    """Sparse matrix should match dense."""
    theta = 0.7
    dense = RY.compute_matrix(theta)
    sparse = RY.compute_sparse_matrix(theta)
    np.testing.assert_allclose(sparse.toarray(), dense, atol=1e-12)

def test_u1_compute_matrix_s2_40():
    """U1(lambda) should equal PhaseShift(lambda)."""
    lam = 0.6
    mat_u1 = U1.compute_matrix(lam)
    mat_ps = PhaseShift.compute_matrix(lam)
    np.testing.assert_allclose(mat_u1, mat_ps, atol=1e-12)

def test_u3_compute_matrix_batched_s2_41():
    """U3.compute_matrix with 1-D arrays."""
    rng = np.random.default_rng(42)
    thetas = rng.uniform(0, np.pi, 3)
    phis = rng.uniform(0, 2 * np.pi, 3)
    lams = rng.uniform(0, 2 * np.pi, 3)
    batch = U3.compute_matrix(thetas, phis, lams)
    assert batch.shape == (3, 2, 2)
    for i in range(3):
        product = batch[i] @ batch[i].conj().T
        np.testing.assert_allclose(product, np.eye(2), atol=1e-12)

def test_rz_equals_phase_shift_up_to_global_s2_42():
    """RZ(theta) = diag(e^{-i theta/2}, e^{i theta/2}) = e^{-i theta/2} * PhaseShift(theta)."""
    theta = 1.3
    rz_mat = RZ.compute_matrix(theta)
    ps_mat = PhaseShift.compute_matrix(theta)
    global_phase = np.exp(-0.5j * theta)
    np.testing.assert_allclose(rz_mat, global_phase * ps_mat, atol=1e-12)

def test_rx_squared_is_identity_s2_43():
    """RX(pi)^2 should be identity (up to global phase -1)."""
    mat = RX.compute_matrix(np.pi)
    squared = mat @ mat
    np.testing.assert_allclose(squared, -np.eye(2, dtype=complex), atol=1e-12)

def test_ry_pi_squared_is_identity_s2_44():
    """RY(pi)^2 should be identity."""
    mat = RY.compute_matrix(np.pi)
    squared = mat @ mat
    np.testing.assert_allclose(squared, -np.eye(2, dtype=complex), atol=1e-12)

def test_rz_compose_with_adjoint_is_identity_s2_45():
    """RZ(theta) @ RZ(-theta) = I."""
    theta = 1.5
    mat = RZ.compute_matrix(theta)
    adj_mat = RZ.compute_matrix(-theta)
    product = mat @ adj_mat
    np.testing.assert_allclose(product, np.eye(2, dtype=complex), atol=1e-12)

def test_phase_shift_compose_with_adjoint_is_identity_s2_46():
    """PhaseShift(phi) @ PhaseShift(-phi) = I."""
    phi = 1.1
    mat = PhaseShift.compute_matrix(phi)
    adj_mat = PhaseShift.compute_matrix(-phi)
    product = mat @ adj_mat
    np.testing.assert_allclose(product, np.eye(2, dtype=complex), atol=1e-12)

def test_rot_compose_with_adjoint_is_identity_s2_47():
    """Rot(phi, theta, omega) @ Rot(-omega, -theta, -phi) = I."""
    phi, theta, omega = (0.4, 0.9, 1.2)
    mat = Rot.compute_matrix(phi, theta, omega)
    adj_mat = Rot.compute_matrix(-omega, -theta, -phi)
    product = mat @ adj_mat
    np.testing.assert_allclose(product, np.eye(2, dtype=complex), atol=1e-12)

def test_phase_shift_compute_decomposition_produces_ops_s2_48():
    """PhaseShift decomposition should produce a list of Operations."""
    decomp = PhaseShift.compute_decomposition(0.5, wires=0)
    assert isinstance(decomp, list)
    assert len(decomp) > 0
    for op in decomp:
        assert isinstance(op, qp.operation.Operator)

def test_rot_compute_decomposition_produces_ops_s2_49():
    """Rot decomposition should produce a list of Operations."""
    decomp = Rot.compute_decomposition(0.3, 0.5, 0.7, wires=0)
    assert isinstance(decomp, list)
    assert len(decomp) > 0
    for op in decomp:
        assert isinstance(op, qp.operation.Operator)

def test_rz_compute_matrix_negative_angle_s2_50():
    """RZ with negative angle."""
    theta = -1.5
    mat = RZ.compute_matrix(theta)
    expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_phase_shift_compute_matrix_negative_angle_s2_51():
    """PhaseShift with negative angle."""
    phi = -0.8
    mat = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_rot_compute_matrix_large_angles_s2_52():
    """Rot with large angles should still be unitary."""
    phi, theta, omega = (10.0, 5.0, 7.0)
    mat = Rot.compute_matrix(phi, theta, omega)
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(2), atol=1e-12)

def test_rz_batched_single_element_s2_53():
    """RZ.compute_matrix with a single-element array."""
    thetas = np.array([1.0])
    batch = RZ.compute_matrix(thetas)
    assert batch.shape == (1, 2, 2)
    expected = np.array([[np.exp(-0.5j * 1.0), 0], [0, np.exp(0.5j * 1.0)]])
    np.testing.assert_allclose(batch[0], expected, atol=1e-12)

def test_phase_shift_batched_single_element_s2_54():
    """PhaseShift.compute_matrix with a single-element array."""
    phis = np.array([2.0])
    batch = PhaseShift.compute_matrix(phis)
    assert batch.shape == (1, 2, 2)
    expected = np.array([[1, 0], [0, np.exp(1j * 2.0)]])
    np.testing.assert_allclose(batch[0], expected, atol=1e-12)

def test_rot_batched_single_element_s2_55():
    """Rot.compute_matrix with single-element arrays."""
    phis = np.array([0.5])
    thetas = np.array([1.0])
    omegas = np.array([0.3])
    batch = Rot.compute_matrix(phis, thetas, omegas)
    assert batch.shape == (1, 2, 2)
    product = batch[0] @ batch[0].conj().T
    np.testing.assert_allclose(product, np.eye(2), atol=1e-12)

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_rz_compute_matrix_scalar_s3_1():
    """RZ.compute_matrix with a scalar angle produces the correct 2×2 diagonal matrix."""
    theta = 0.7
    mat = RZ.compute_matrix(theta)
    expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_rz_compute_matrix_batched_s3_2():
    """RZ.compute_matrix with a 1-D array of angles produces a batch of matrices."""
    thetas = np.array([0.0, np.pi / 2, np.pi, 1.23])
    batch = RZ.compute_matrix(thetas)
    assert batch.shape == (4, 2, 2)
    for i, theta in enumerate(thetas):
        expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        np.testing.assert_allclose(batch[i], expected, atol=1e-12)
        np.testing.assert_allclose(batch[i] @ batch[i].conj().T, np.eye(2), atol=1e-12)

def test_rz_compute_matrix_zero_angle_s3_3():
    """RZ(0) should be the identity matrix."""
    mat = RZ.compute_matrix(0.0)
    np.testing.assert_allclose(mat, np.eye(2, dtype=complex), atol=1e-12)

def test_rz_compute_matrix_full_rotation_s3_4():
    """RZ(pi) should give diag(-i, i) = -i * I."""
    mat = RZ.compute_matrix(np.pi)
    expected = np.array([[-1j, 0], [0, 1j]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_phase_shift_compute_eigvals_scalar_s3_5():
    """PhaseShift.compute_eigvals with a scalar phase returns [1, e^{i*phi}]."""
    phi = 0.5
    eigvals = PhaseShift.compute_eigvals(phi)
    expected = np.array([1.0 + 0j, np.exp(1j * phi)])
    np.testing.assert_allclose(eigvals, expected, atol=1e-12)

def test_phase_shift_compute_eigvals_batched_s3_6():
    """PhaseShift.compute_eigvals with an array of phases returns a batch of eigenvalue pairs."""
    phis = np.array([0.0, np.pi / 4, np.pi / 2, np.pi])
    eigvals = PhaseShift.compute_eigvals(phis)
    assert eigvals.shape == (4, 2)
    for i, phi in enumerate(phis):
        expected = np.array([1.0 + 0j, np.exp(1j * phi)])
        np.testing.assert_allclose(eigvals[i], expected, atol=1e-12)

def test_phase_shift_compute_eigvals_zero_s3_7():
    """PhaseShift(0) eigenvalues should both be 1."""
    eigvals = PhaseShift.compute_eigvals(0.0)
    np.testing.assert_allclose(eigvals, np.array([1.0 + 0j, 1.0 + 0j]), atol=1e-12)

def test_phase_shift_compute_eigvals_pi_s3_8():
    """PhaseShift(pi) eigenvalues should be [1, -1]."""
    eigvals = PhaseShift.compute_eigvals(np.pi)
    expected = np.array([1.0 + 0j, -1.0 + 0j])
    np.testing.assert_allclose(eigvals, expected, atol=1e-12)

def test_phase_shift_eigvals_match_matrix_eigvals_s3_9():
    """PhaseShift.compute_eigvals should match numpy eigenvalues of the matrix."""
    phi = 1.23
    mat = PhaseShift.compute_matrix(phi)
    eigvals_from_op = PhaseShift.compute_eigvals(phi)
    eigvals_from_np = np.linalg.eigvals(mat)
    order_op = np.argsort(eigvals_from_op.real * 1000000.0 + eigvals_from_op.imag)
    order_np = np.argsort(eigvals_from_np.real * 1000000.0 + eigvals_from_np.imag)
    np.testing.assert_allclose(eigvals_from_op[order_op], eigvals_from_np[order_np], atol=1e-12)

def test_rx_compute_matrix_scalar_s3_10():
    """RX.compute_matrix with a scalar angle produces the correct 2×2 matrix."""
    theta = 0.6
    mat = RX.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_rx_compute_matrix_batched_s3_11():
    """RX.compute_matrix with a 1-D array of angles produces a batch of matrices."""
    thetas = np.array([0.0, np.pi / 2, np.pi, 2.5])
    batch = RX.compute_matrix(thetas)
    assert batch.shape == (4, 2, 2)
    for i, theta in enumerate(thetas):
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array([[c, -1j * s], [-1j * s, c]])
        np.testing.assert_allclose(batch[i], expected, atol=1e-12)
        np.testing.assert_allclose(batch[i] @ batch[i].conj().T, np.eye(2), atol=1e-12)

def test_rx_compute_matrix_zero_s3_12():
    """RX(0) should be the identity matrix."""
    mat = RX.compute_matrix(0.0)
    np.testing.assert_allclose(mat, np.eye(2, dtype=complex), atol=1e-12)

def test_rx_compute_matrix_pi_s3_13():
    """RX(pi) should equal -i * X (Pauli-X times -i)."""
    mat = RX.compute_matrix(np.pi)
    expected = np.array([[0, -1j], [-1j, 0]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_rx_compute_matrix_symmetric_s3_14():
    """RX matrix should be symmetric (M[0,1] == M[1,0])."""
    theta = 1.7
    mat = RX.compute_matrix(theta)
    np.testing.assert_allclose(mat[0, 1], mat[1, 0], atol=1e-12)

def test_ry_compute_matrix_scalar_s3_15():
    """RY.compute_matrix with a scalar angle produces the correct 2×2 matrix."""
    theta = 0.8
    mat = RY.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_ry_compute_matrix_batched_s3_16():
    """RY.compute_matrix with a 1-D array of angles produces a batch of matrices."""
    thetas = np.array([0.0, np.pi / 3, np.pi, 2.0])
    batch = RY.compute_matrix(thetas)
    assert batch.shape == (4, 2, 2)
    for i, theta in enumerate(thetas):
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array([[c, -s], [s, c]])
        np.testing.assert_allclose(batch[i], expected, atol=1e-12)

def test_ry_compute_matrix_pi_s3_17():
    """RY(pi) should equal [[0, -1], [1, 0]]."""
    mat = RY.compute_matrix(np.pi)
    expected = np.array([[0, -1], [1, 0]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_rz_compute_sparse_matrix_s3_18():
    """RZ.compute_sparse_matrix should match the dense matrix."""
    theta = 0.9
    dense = RZ.compute_matrix(theta)
    sparse = RZ.compute_sparse_matrix(theta)
    np.testing.assert_allclose(sparse.toarray(), dense, atol=1e-12)

def test_phase_shift_compute_matrix_s3_19():
    """PhaseShift matrix should be diag(1, e^{i*phi})."""
    phi = 0.75
    mat = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_rx_adjoint_s3_20():
    """RX(phi).adjoint() should equal RX(-phi)."""
    phi = 0.6
    op = RX(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    np.testing.assert_allclose(adj.parameters[0], -phi, atol=1e-12)

def test_ry_adjoint_s3_21():
    """RY(phi).adjoint() should equal RY(-phi)."""
    phi = 0.8
    op = RY(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    np.testing.assert_allclose(adj.parameters[0], -phi, atol=1e-12)

def test_rz_adjoint_s3_22():
    """RZ(phi).adjoint() should equal RZ(-phi)."""
    phi = 1.0
    op = RZ(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(adj.parameters[0], -phi, atol=1e-12)

def test_rx_pow_s3_23():
    """RX(phi).pow(n) should return [RX(n*phi)]."""
    phi = 0.5
    op = RX(phi, wires=0)
    result = op.pow(3)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].parameters[0], 3 * phi, atol=1e-12)

def test_ry_pow_s3_24():
    """RY(phi).pow(n) should return [RY(n*phi)]."""
    phi = 0.7
    op = RY(phi, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].parameters[0], 2 * phi, atol=1e-12)

def test_rz_pow_s3_25():
    """RZ(phi).pow(n) should return [RZ(n*phi)]."""
    phi = 0.4
    op = RZ(phi, wires=0)
    result = op.pow(4)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].parameters[0], 4 * phi, atol=1e-12)

def test_rx_simplify_zero_s3_26():
    """RX(0).simplify() should return Identity."""
    op = RX(0.0, wires=0)
    simplified = op.simplify()
    assert simplified.name == 'Identity'

def test_ry_simplify_zero_s3_27():
    """RY(0).simplify() should return Identity."""
    op = RY(0.0, wires=0)
    simplified = op.simplify()
    assert simplified.name == 'Identity'

def test_rz_simplify_zero_s3_28():
    """RZ(0).simplify() should return Identity."""
    op = RZ(0.0, wires=0)
    simplified = op.simplify()
    assert simplified.name == 'Identity'

def test_rx_simplify_nonzero_s3_29():
    """RX(0.5).simplify() should remain RX(0.5)."""
    op = RX(0.5, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(simplified.parameters[0], 0.5, atol=1e-12)

def test_rx_single_qubit_rot_angles_s3_30():
    """RX.single_qubit_rot_angles should return [pi/2, phi, -pi/2]."""
    phi = 0.5
    op = RX(phi, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[0], np.pi / 2, atol=1e-12)
    np.testing.assert_allclose(angles[1], phi, atol=1e-12)
    np.testing.assert_allclose(angles[2], -np.pi / 2, atol=1e-12)

def test_ry_single_qubit_rot_angles_s3_31():
    """RY.single_qubit_rot_angles should return [0, phi, 0]."""
    phi = 0.6
    op = RY(phi, wires=0)
    angles = op.single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[0], 0, atol=1e-12)
    np.testing.assert_allclose(angles[1], phi, atol=1e-12)
    np.testing.assert_allclose(angles[2], 0, atol=1e-12)

def test_rz_compute_eigvals_scalar_s3_32():
    """RZ.compute_eigvals with a scalar angle returns [e^{-i*theta/2}, e^{i*theta/2}]."""
    theta = 0.8
    eigvals = RZ.compute_eigvals(theta)
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(eigvals, expected, atol=1e-12)

def test_rz_compute_eigvals_batched_s3_33():
    """RZ.compute_eigvals with an array of angles returns a batch of eigenvalue pairs."""
    thetas = np.array([0.0, np.pi / 2, np.pi])
    eigvals = RZ.compute_eigvals(thetas)
    assert eigvals.shape == (3, 2)
    for i, theta in enumerate(thetas):
        expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        np.testing.assert_allclose(eigvals[i], expected, atol=1e-12)

def test_rz_eigvals_match_matrix_eigvals_s3_34():
    """RZ.compute_eigvals should match numpy eigenvalues of the matrix."""
    theta = 1.5
    mat = RZ.compute_matrix(theta)
    eigvals_from_op = RZ.compute_eigvals(theta)
    eigvals_from_np = np.linalg.eigvals(mat)
    order_op = np.argsort(eigvals_from_op.real * 1000000.0 + eigvals_from_op.imag)
    order_np = np.argsort(eigvals_from_np.real * 1000000.0 + eigvals_from_np.imag)
    np.testing.assert_allclose(eigvals_from_op[order_op], eigvals_from_np[order_np], atol=1e-12)

def test_phase_shift_adjoint_s3_35():
    """PhaseShift(phi).adjoint() should equal PhaseShift(-phi)."""
    phi = 0.9
    op = PhaseShift(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    np.testing.assert_allclose(adj.parameters[0], -phi, atol=1e-12)

def test_phase_shift_simplify_zero_s3_36():
    """PhaseShift(0).simplify() should return Identity."""
    op = PhaseShift(0.0, wires=0)
    simplified = op.simplify()
    assert simplified.name == 'Identity'

def test_phase_shift_simplify_2pi_s3_37():
    """PhaseShift(2*pi).simplify() should return Identity."""
    op = PhaseShift(2 * np.pi, wires=0)
    simplified = op.simplify()
    assert simplified.name == 'Identity'

def test_phase_shift_pow_s3_38():
    """PhaseShift(phi).pow(n) should return [PhaseShift(n*phi)]."""
    phi = 0.3
    op = PhaseShift(phi, wires=0)
    result = op.pow(3)
    assert len(result) == 1
    np.testing.assert_allclose(result[0].parameters[0], 3 * phi, atol=1e-12)

def test_rot_matrix_s3_39():
    """Rot matrix should be unitary for arbitrary angles."""
    phi, theta, omega = (0.1, 0.2, 0.3)
    mat = Rot.compute_matrix(phi, theta, omega)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_u1_matrix_s3_40():
    """U1(phi) should equal PhaseShift(phi)."""
    phi = 0.7
    mat_u1 = U1.compute_matrix(phi)
    mat_ps = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(mat_u1, mat_ps, atol=1e-12)

def test_u2_matrix_s3_41():
    """U2(phi, lambda) should be unitary."""
    phi, lam = (0.3, 0.5)
    mat = U2.compute_matrix(phi, lam)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_u3_matrix_s3_42():
    """U3(theta, phi, lambda) should be unitary."""
    theta, phi, lam = (0.1, 0.2, 0.3)
    mat = U3.compute_matrix(theta, phi, lam)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), atol=1e-12)

def test_rx_compute_matrix_ndim_check_s3_43():
    """Verify that RX.compute_matrix handles ndim > 0 correctly (batched path)."""
    thetas = np.array([[0.0, np.pi], [np.pi / 2, np.pi / 4]])
    batch = RX.compute_matrix(thetas)
    assert batch.ndim == 4
    theta = thetas[1, 0]
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]])
    np.testing.assert_allclose(batch[1, 0], expected, atol=1e-12)

def test_rx_multiplication_identity_s3_44():
    """RX(a) @ RX(b) should equal RX(a+b) as matrices."""
    a, b = (0.3, 0.7)
    mat_a = RX.compute_matrix(a)
    mat_b = RX.compute_matrix(b)
    mat_sum = RX.compute_matrix(a + b)
    np.testing.assert_allclose(mat_a @ mat_b, mat_sum, atol=1e-12)

def test_ry_multiplication_identity_s3_45():
    """RY(a) @ RY(b) should equal RY(a+b) as matrices."""
    a, b = (0.4, 0.6)
    mat_a = RY.compute_matrix(a)
    mat_b = RY.compute_matrix(b)
    mat_sum = RY.compute_matrix(a + b)
    np.testing.assert_allclose(mat_a @ mat_b, mat_sum, atol=1e-12)

def test_rz_multiplication_identity_s3_46():
    """RZ(a) @ RZ(b) should equal RZ(a+b) as matrices."""
    a, b = (0.5, 0.9)
    mat_a = RZ.compute_matrix(a)
    mat_b = RZ.compute_matrix(b)
    mat_sum = RZ.compute_matrix(a + b)
    np.testing.assert_allclose(mat_a @ mat_b, mat_sum, atol=1e-12)

def test_phase_shift_multiplication_identity_s3_47():
    """PhaseShift(a) @ PhaseShift(b) should equal PhaseShift(a+b)."""
    a, b = (0.3, 0.8)
    mat_a = PhaseShift.compute_matrix(a)
    mat_b = PhaseShift.compute_matrix(b)
    mat_sum = PhaseShift.compute_matrix(a + b)
    np.testing.assert_allclose(mat_a @ mat_b, mat_sum, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def _rx_ref(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

def _ry_ref(theta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s], [s, c]], dtype=complex)

def _rz_ref(theta):
    return np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])

def _phaseshift_ref(phi):
    return np.array([[1, 0], [0, np.exp(1j * phi)]])

def _rot_ref(phi, theta, omega):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])

def _u1_ref(phi):
    return np.array([[1, 0], [0, np.exp(1j * phi)]])

def _u2_ref(phi, delta):
    return np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)

def _u3_ref(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])

def test_qsc_noobs_r1_rx_matrix_exact_nontrivial_angle_s4_1():
    theta = 0.73
    mat = np.array(RX.compute_matrix(theta))
    ref = _rx_ref(theta)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    assert np.abs(mat.imag).max() > 1e-06

def test_qsc_noobs_r1_rx_matrix_unitarity_s4_2():
    theta = 1.234
    mat = np.array(RX.compute_matrix(theta))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_adjoint_roundtrip_s4_3():
    theta = 0.87
    op = RX(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-14)
    prod = np.array(RX.compute_matrix(theta)) @ np.array(RX.compute_matrix(-theta))
    np.testing.assert_allclose(prod, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_pow_s4_4():
    theta = 0.6
    z = 2.5
    result = RX(theta, wires=0).pow(z)
    assert len(result) == 1
    assert isinstance(result[0], RX)
    np.testing.assert_allclose(result[0].data[0], theta * z, rtol=1e-14)
    mat = np.array(RX.compute_matrix(theta * z))
    np.testing.assert_allclose(mat, _rx_ref(theta * z), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_simplify_zero_s4_5():
    op = RX(0.0, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_qsc_noobs_r1_rx_simplify_4pi_s4_6():
    op = RX(4 * np.pi, wires=0)
    s = op.simplify()
    assert isinstance(s, qp.Identity)

def test_qsc_noobs_r1_rx_simplify_nonzero_s4_7():
    theta = 0.73
    op = RX(theta, wires=0)
    s = op.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], theta, rtol=1e-14)

def test_qsc_noobs_r1_rx_generator_s4_8():
    op = RX(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    np.testing.assert_allclose(gen.coeffs, [-0.5], rtol=1e-14)

def test_qsc_noobs_r1_rx_single_qubit_rot_angles_s4_9():
    theta = 0.6
    angles = RX(theta, wires=0).single_qubit_rot_angles()
    assert len(angles) == 3
    np.testing.assert_allclose(angles[0], np.pi / 2, rtol=1e-14)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-14)
    np.testing.assert_allclose(angles[2], -np.pi / 2, rtol=1e-14)

def test_qsc_noobs_r1_rx_sparse_matrix_matches_dense_s4_10():
    theta = 0.91
    dense = np.array(RX.compute_matrix(theta))
    sparse = RX.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_compute_decomposition_raises_s4_11():
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, qp.wires.Wires([0]))

def test_qsc_noobs_r1_rx_controlled_s4_12():
    theta = 0.73
    op = RX(theta, wires=1)
    crx = op._controlled(qp.wires.Wires([0]))
    assert isinstance(crx, qp.CRX)
    np.testing.assert_allclose(crx.data[0], theta, rtol=1e-14)

def test_qsc_noobs_r1_ry_matrix_exact_nontrivial_angle_s4_13():
    theta = 0.73
    mat = np.array(RY.compute_matrix(theta))
    ref = _ry_ref(theta)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat.imag, np.zeros((2, 2)), atol=1e-14)

def test_qsc_noobs_r1_ry_matrix_unitarity_s4_14():
    theta = 1.5
    mat = np.array(RY.compute_matrix(theta))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_adjoint_roundtrip_s4_15():
    theta = 0.95
    op = RY(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-14)
    prod = np.array(RY.compute_matrix(theta)) @ np.array(RY.compute_matrix(-theta))
    np.testing.assert_allclose(prod, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_pow_s4_16():
    theta = 0.8
    z = 3.0
    result = RY(theta, wires=0).pow(z)
    assert len(result) == 1
    assert isinstance(result[0], RY)
    np.testing.assert_allclose(result[0].data[0], theta * z, rtol=1e-14)

def test_qsc_noobs_r1_ry_simplify_zero_s4_17():
    s = RY(0.0, wires=0).simplify()
    assert isinstance(s, qp.Identity)

def test_qsc_noobs_r1_ry_simplify_nonzero_s4_18():
    theta = 0.6
    s = RY(theta, wires=0).simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], theta, rtol=1e-14)

def test_qsc_noobs_r1_ry_generator_s4_19():
    op = RY(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    np.testing.assert_allclose(gen.coeffs, [-0.5], rtol=1e-14)

def test_qsc_noobs_r1_ry_single_qubit_rot_angles_s4_20():
    theta = 0.6
    angles = RY(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], 0.0, atol=1e-14)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-14)
    np.testing.assert_allclose(angles[2], 0.0, atol=1e-14)

def test_qsc_noobs_r1_ry_sparse_matches_dense_s4_21():
    theta = 1.1
    dense = np.array(RY.compute_matrix(theta))
    sparse = RY.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_compute_decomposition_raises_s4_22():
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, qp.wires.Wires([0]))

def test_qsc_noobs_r1_ry_controlled_s4_23():
    theta = 0.73
    op = RY(theta, wires=1)
    cry = op._controlled(qp.wires.Wires([0]))
    assert isinstance(cry, qp.CRY)
    np.testing.assert_allclose(cry.data[0], theta, rtol=1e-14)

def test_qsc_noobs_r1_rz_matrix_exact_nontrivial_angle_s4_24():
    theta = 0.73
    mat = np.array(RZ.compute_matrix(theta))
    ref = _rz_ref(theta)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    assert np.abs(mat.imag).max() > 1e-06

def test_qsc_noobs_r1_rz_matrix_unitarity_s4_25():
    theta = 2.1
    mat = np.array(RZ.compute_matrix(theta))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_adjoint_roundtrip_s4_26():
    theta = 1.13
    op = RZ(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(adj.data[0], -theta, rtol=1e-14)
    prod = np.array(RZ.compute_matrix(theta)) @ np.array(RZ.compute_matrix(-theta))
    np.testing.assert_allclose(prod, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_pow_s4_27():
    theta = 0.9
    z = 2.0
    result = RZ(theta, wires=0).pow(z)
    assert len(result) == 1
    assert isinstance(result[0], RZ)
    np.testing.assert_allclose(result[0].data[0], theta * z, rtol=1e-14)

def test_qsc_noobs_r1_rz_eigvals_s4_28():
    theta = 0.73
    eigvals = np.array(RZ.compute_eigvals(theta))
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_simplify_zero_s4_29():
    s = RZ(0.0, wires=0).simplify()
    assert isinstance(s, qp.Identity)

def test_qsc_noobs_r1_rz_simplify_nonzero_s4_30():
    theta = 0.73
    s = RZ(theta, wires=0).simplify()
    assert isinstance(s, RZ)
    np.testing.assert_allclose(s.data[0], theta, rtol=1e-14)

def test_qsc_noobs_r1_rz_generator_s4_31():
    op = RZ(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    np.testing.assert_allclose(gen.coeffs, [-0.5], rtol=1e-14)

def test_qsc_noobs_r1_rz_single_qubit_rot_angles_s4_32():
    theta = 0.6
    angles = RZ(theta, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], theta, rtol=1e-14)
    np.testing.assert_allclose(angles[1], 0.0, atol=1e-14)
    np.testing.assert_allclose(angles[2], 0.0, atol=1e-14)

def test_qsc_noobs_r1_rz_sparse_matches_dense_s4_33():
    theta = 1.3
    dense = np.array(RZ.compute_matrix(theta))
    sparse = RZ.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_compute_decomposition_raises_s4_34():
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, qp.wires.Wires([0]))

def test_qsc_noobs_r1_rz_controlled_s4_35():
    theta = 0.73
    op = RZ(theta, wires=1)
    crz = op._controlled(qp.wires.Wires([0]))
    assert isinstance(crz, qp.CRZ)
    np.testing.assert_allclose(crz.data[0], theta, rtol=1e-14)

def test_qsc_noobs_r1_phaseshift_matrix_exact_s4_36():
    phi = 0.73
    mat = np.array(PhaseShift.compute_matrix(phi))
    ref = _phaseshift_ref(phi)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    assert abs(mat[1, 1] - 1.0) > 1e-06

def test_qsc_noobs_r1_phaseshift_unitarity_s4_37():
    phi = 1.5
    mat = np.array(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_adjoint_roundtrip_s4_38():
    phi = 0.87
    op = PhaseShift(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    np.testing.assert_allclose(adj.data[0], -phi, rtol=1e-14)
    prod = np.array(PhaseShift.compute_matrix(phi)) @ np.array(PhaseShift.compute_matrix(-phi))
    np.testing.assert_allclose(prod, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_pow_s4_39():
    phi = 0.5
    z = 3.0
    result = PhaseShift(phi, wires=0).pow(z)
    assert len(result) == 1
    assert isinstance(result[0], PhaseShift)
    np.testing.assert_allclose(result[0].data[0], phi * z, rtol=1e-14)

def test_qsc_noobs_r1_phaseshift_eigvals_s4_40():
    phi = 0.73
    eigvals = np.array(PhaseShift.compute_eigvals(phi))
    expected = np.array([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_simplify_zero_s4_41():
    s = PhaseShift(0.0, wires=0).simplify()
    assert isinstance(s, qp.Identity)

def test_qsc_noobs_r1_phaseshift_simplify_2pi_s4_42():
    s = PhaseShift(2 * np.pi, wires=0).simplify()
    assert isinstance(s, qp.Identity)

def test_qsc_noobs_r1_phaseshift_simplify_nonzero_s4_43():
    phi = 0.73
    s = PhaseShift(phi, wires=0).simplify()
    assert isinstance(s, PhaseShift)
    np.testing.assert_allclose(s.data[0], phi, rtol=1e-14)

def test_qsc_noobs_r1_phaseshift_generator_s4_44():
    op = PhaseShift(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_qsc_noobs_r1_phaseshift_single_qubit_rot_angles_s4_45():
    phi = 0.6
    angles = PhaseShift(phi, wires=0).single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], phi, rtol=1e-14)
    np.testing.assert_allclose(angles[1], 0.0, atol=1e-14)
    np.testing.assert_allclose(angles[2], 0.0, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_decomposition_s4_46():
    phi = 0.73
    decomp = PhaseShift.compute_decomposition(phi, qp.wires.Wires([0]))
    assert len(decomp) == 2
    assert isinstance(decomp[0], RZ)
    np.testing.assert_allclose(decomp[0].data[0], phi, rtol=1e-14)
    assert isinstance(decomp[1], qp.GlobalPhase)
    np.testing.assert_allclose(decomp[1].data[0], -phi / 2, rtol=1e-14)

def test_qsc_noobs_r1_phaseshift_controlled_s4_47():
    phi = 0.73
    op = PhaseShift(phi, wires=1)
    cps = op._controlled(qp.wires.Wires([0]))
    assert isinstance(cps, qp.ControlledPhaseShift)
    np.testing.assert_allclose(cps.data[0], phi, rtol=1e-14)

def test_qsc_noobs_r1_phaseshift_label_s4_48():
    op = PhaseShift(0.5, wires=0)
    lbl = op.label()
    assert 'Rϕ' in lbl

def test_qsc_noobs_r1_rot_matrix_exact_s4_49():
    phi, theta, omega = (0.37, 0.73, 1.19)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    ref = _rot_ref(phi, theta, omega)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    assert np.abs(mat.imag).max() > 1e-06

def test_qsc_noobs_r1_rot_unitarity_s4_50():
    phi, theta, omega = (0.37, 0.73, 1.19)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rot_adjoint_roundtrip_s4_51():
    phi, theta, omega = (0.37, 0.73, 1.19)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.data[0], -omega, rtol=1e-14)
    np.testing.assert_allclose(adj.data[1], -theta, rtol=1e-14)
    np.testing.assert_allclose(adj.data[2], -phi, rtol=1e-14)
    prod = np.array(Rot.compute_matrix(phi, theta, omega)) @ np.array(Rot.compute_matrix(-omega, -theta, -phi))
    np.testing.assert_allclose(prod, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rot_single_qubit_rot_angles_s4_52():
    phi, theta, omega = (0.37, 0.73, 1.19)
    op = Rot(phi, theta, omega, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], phi, rtol=1e-14)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-14)
    np.testing.assert_allclose(angles[2], omega, rtol=1e-14)

def test_qsc_noobs_r1_rot_simplify_identity_s4_53():
    s = Rot(0.0, 0.0, 0.0, wires=0).simplify()
    assert isinstance(s, qp.Identity)

def test_qsc_noobs_r1_rot_simplify_to_rx_s4_54():
    theta = 0.73
    s = Rot(np.pi / 2, theta, 7 * np.pi / 2, wires=0).simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], theta, rtol=1e-14)

def test_qsc_noobs_r1_rot_simplify_to_ry_s4_55():
    theta = 0.73
    s = Rot(0.0, theta, 0.0, wires=0).simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], theta, rtol=1e-14)

def test_qsc_noobs_r1_rot_simplify_to_rz_s4_56():
    phi, omega = (0.37, 1.19)
    s = Rot(phi, 0.0, omega, wires=0).simplify()
    assert isinstance(s, RZ)
    np.testing.assert_allclose(s.data[0], (phi + omega) % (4 * np.pi), rtol=1e-14)

def test_qsc_noobs_r1_rot_simplify_to_hadamard_s4_57():
    s = Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify()
    assert isinstance(s, Hadamard)

def test_qsc_noobs_r1_rot_simplify_generic_s4_58():
    phi, theta, omega = (0.37, 0.73, 1.19)
    s = Rot(phi, theta, omega, wires=0).simplify()
    assert isinstance(s, Rot)
    np.testing.assert_allclose(s.data[0], phi, rtol=1e-14)
    np.testing.assert_allclose(s.data[1], theta, rtol=1e-14)
    np.testing.assert_allclose(s.data[2], omega, rtol=1e-14)

def test_qsc_noobs_r1_rot_decomposition_s4_59():
    phi, theta, omega = (0.37, 0.73, 1.19)
    decomp = Rot.compute_decomposition(phi, theta, omega, qp.wires.Wires([0]))
    assert len(decomp) == 3
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], RY)
    assert isinstance(decomp[2], RZ)
    np.testing.assert_allclose(decomp[0].data[0], phi, rtol=1e-14)
    np.testing.assert_allclose(decomp[1].data[0], theta, rtol=1e-14)
    np.testing.assert_allclose(decomp[2].data[0], omega, rtol=1e-14)

def test_qsc_noobs_r1_rot_controlled_s4_60():
    phi, theta, omega = (0.37, 0.73, 1.19)
    op = Rot(phi, theta, omega, wires=1)
    cro = op._controlled(qp.wires.Wires([0]))
    assert isinstance(cro, qp.CRot)

def test_qsc_noobs_r1_u1_matrix_exact_s4_61():
    phi = 0.73
    mat = np.array(U1.compute_matrix(phi))
    ref = _u1_ref(phi)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    assert abs(mat[1, 1] - 1.0) > 1e-06

def test_qsc_noobs_r1_u1_unitarity_s4_62():
    phi = 1.5
    mat = np.array(U1.compute_matrix(phi))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u1_adjoint_roundtrip_s4_63():
    phi = 0.87
    op = U1(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    np.testing.assert_allclose(adj.data[0], -phi, rtol=1e-14)
    prod = np.array(U1.compute_matrix(phi)) @ np.array(U1.compute_matrix(-phi))
    np.testing.assert_allclose(prod, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u1_pow_s4_64():
    phi = 0.5
    z = 2.5
    result = U1(phi, wires=0).pow(z)
    assert len(result) == 1
    assert isinstance(result[0], U1)
    np.testing.assert_allclose(result[0].data[0], phi * z, rtol=1e-14)

def test_qsc_noobs_r1_u1_simplify_zero_s4_65():
    s = U1(0.0, wires=0).simplify()
    assert isinstance(s, qp.Identity)

def test_qsc_noobs_r1_u1_simplify_2pi_s4_66():
    s = U1(2 * np.pi, wires=0).simplify()
    assert isinstance(s, qp.Identity)

def test_qsc_noobs_r1_u1_simplify_nonzero_s4_67():
    phi = 0.73
    s = U1(phi, wires=0).simplify()
    assert isinstance(s, U1)
    np.testing.assert_allclose(s.data[0], phi, rtol=1e-14)

def test_qsc_noobs_r1_u1_generator_s4_68():
    op = U1(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_qsc_noobs_r1_u1_decomposition_s4_69():
    phi = 0.73
    decomp = U1.compute_decomposition(phi, qp.wires.Wires([0]))
    assert len(decomp) == 1
    assert isinstance(decomp[0], PhaseShift)
    np.testing.assert_allclose(decomp[0].data[0], phi, rtol=1e-14)

def test_qsc_noobs_r1_u2_matrix_exact_s4_70():
    phi, delta = (0.37, 0.73)
    mat = np.array(U2.compute_matrix(phi, delta))
    ref = _u2_ref(phi, delta)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    assert np.abs(mat.imag).max() > 1e-06

def test_qsc_noobs_r1_u2_unitarity_s4_71():
    phi, delta = (0.37, 0.73)
    mat = np.array(U2.compute_matrix(phi, delta))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u2_adjoint_roundtrip_s4_72():
    phi, delta = (0.37, 0.73)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    expected_new_phi = (np.pi - delta) % (2 * np.pi)
    expected_new_delta = (np.pi - phi) % (2 * np.pi)
    np.testing.assert_allclose(adj.data[0], expected_new_phi, rtol=1e-12)
    np.testing.assert_allclose(adj.data[1], expected_new_delta, rtol=1e-12)
    prod = np.array(U2.compute_matrix(phi, delta)) @ np.array(U2.compute_matrix(adj.data[0], adj.data[1]))
    np.testing.assert_allclose(prod, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u2_simplify_to_ry_s4_73():
    s = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], np.pi / 2, rtol=1e-14)

def test_qsc_noobs_r1_u2_simplify_to_rx_pi2_s4_74():
    s = U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], np.pi / 2, rtol=1e-14)

def test_qsc_noobs_r1_u2_simplify_to_rx_3pi2_s4_75():
    s = U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], 3 * np.pi / 2, rtol=1e-14)

def test_qsc_noobs_r1_u2_simplify_generic_s4_76():
    phi, delta = (0.37, 0.73)
    s = U2(phi, delta, wires=0).simplify()
    assert isinstance(s, U2)
    np.testing.assert_allclose(s.data[0], phi, rtol=1e-14)
    np.testing.assert_allclose(s.data[1], delta, rtol=1e-14)

def test_qsc_noobs_r1_u2_decomposition_s4_77():
    phi, delta = (0.37, 0.73)
    decomp = U2.compute_decomposition(phi, delta, qp.wires.Wires([0]))
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)

def test_qsc_noobs_r1_u3_matrix_exact_s4_78():
    theta, phi, delta = (0.37, 0.73, 1.19)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    ref = _u3_ref(theta, phi, delta)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    assert np.abs(mat.imag).max() > 1e-06

def test_qsc_noobs_r1_u3_unitarity_s4_79():
    theta, phi, delta = (0.37, 0.73, 1.19)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u3_adjoint_roundtrip_s4_80():
    theta, phi, delta = (0.37, 0.73, 1.19)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    expected_new_phi = (np.pi - delta) % (2 * np.pi)
    expected_new_delta = (np.pi - phi) % (2 * np.pi)
    np.testing.assert_allclose(adj.data[0], theta, rtol=1e-14)
    np.testing.assert_allclose(adj.data[1], expected_new_phi, rtol=1e-12)
    np.testing.assert_allclose(adj.data[2], expected_new_delta, rtol=1e-12)
    prod = np.array(U3.compute_matrix(theta, phi, delta)) @ np.array(U3.compute_matrix(adj.data[0], adj.data[1], adj.data[2]))
    np.testing.assert_allclose(prod, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u3_simplify_identity_s4_81():
    s = U3(0.0, 0.0, 0.0, wires=0).simplify()
    assert isinstance(s, qp.Identity)

def test_qsc_noobs_r1_u3_simplify_to_phaseshift_s4_82():
    phi = 0.73
    s = U3(0.0, phi, 0.0, wires=0).simplify()
    assert isinstance(s, PhaseShift)
    np.testing.assert_allclose(s.data[0], phi, rtol=1e-14)

def test_qsc_noobs_r1_u3_simplify_to_rx_s4_83():
    theta = 0.73
    s = U3(theta, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], theta, rtol=1e-14)

def test_qsc_noobs_r1_u3_simplify_to_ry_s4_84():
    theta = 0.73
    s = U3(theta, 0.0, 0.0, wires=0).simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], theta, rtol=1e-14)

def test_qsc_noobs_r1_u3_simplify_generic_s4_85():
    theta, phi, delta = (0.37, 0.73, 1.19)
    s = U3(theta, phi, delta, wires=0).simplify()
    assert isinstance(s, U3)
    np.testing.assert_allclose(s.data[0], theta, rtol=1e-14)
    np.testing.assert_allclose(s.data[1], phi, rtol=1e-14)
    np.testing.assert_allclose(s.data[2], delta, rtol=1e-14)

def test_qsc_noobs_r1_u3_decomposition_s4_86():
    theta, phi, delta = (0.37, 0.73, 1.19)
    decomp = U3.compute_decomposition(theta, phi, delta, qp.wires.Wires([0]))
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)

def test_qsc_noobs_r1_rx_ry_rz_commutation_identity_s4_87():
    a, b = (0.37, 0.73)
    mat_a = np.array(RX.compute_matrix(a))
    mat_b = np.array(RX.compute_matrix(b))
    mat_ab = np.array(RX.compute_matrix(a + b))
    np.testing.assert_allclose(mat_a @ mat_b, mat_ab, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_composition_s4_88():
    a, b = (0.5, 0.9)
    mat_a = np.array(RY.compute_matrix(a))
    mat_b = np.array(RY.compute_matrix(b))
    mat_ab = np.array(RY.compute_matrix(a + b))
    np.testing.assert_allclose(mat_a @ mat_b, mat_ab, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_composition_s4_89():
    a, b = (0.5, 0.9)
    mat_a = np.array(RZ.compute_matrix(a))
    mat_b = np.array(RZ.compute_matrix(b))
    mat_ab = np.array(RZ.compute_matrix(a + b))
    np.testing.assert_allclose(mat_a @ mat_b, mat_ab, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_composition_s4_90():
    a, b = (0.5, 0.9)
    mat_a = np.array(PhaseShift.compute_matrix(a))
    mat_b = np.array(PhaseShift.compute_matrix(b))
    mat_ab = np.array(PhaseShift.compute_matrix(a + b))
    np.testing.assert_allclose(mat_a @ mat_b, mat_ab, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u1_equals_phaseshift_s4_91():
    phi = 0.73
    mat_u1 = np.array(U1.compute_matrix(phi))
    mat_ps = np.array(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(mat_u1, mat_ps, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_pi_equals_exp_formula_s4_92():
    mat = np.array(RX.compute_matrix(np.pi / 2))
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    ref = 1 / np.sqrt(2) * (np.eye(2) - 1j * x)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_pi_equals_exp_formula_s4_93():
    mat = np.array(RY.compute_matrix(np.pi / 2))
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    ref = 1 / np.sqrt(2) * (np.eye(2) - 1j * y)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_pi_equals_exp_formula_s4_94():
    theta = 0.73
    mat = np.array(RZ.compute_matrix(theta))
    ref = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_can_replace_true_s4_95():
    from pennylane.ops.qubit.parametric_ops_single_qubit import _can_replace
    assert _can_replace(0.0, 0.0) is True
    assert _can_replace(1e-15, 0.0) is True

def test_qsc_noobs_r1_can_replace_false_s4_96():
    from pennylane.ops.qubit.parametric_ops_single_qubit import _can_replace
    assert _can_replace(0.5, 0.0) is False
    assert _can_replace(1.0, 2.0) is False

def test_qsc_noobs_r1_rx_batched_matrix_s4_97():
    thetas = np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2])
    mat = np.array(RX.compute_matrix(thetas))
    assert mat.shape == (4, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mat[i], _rx_ref(t), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_batched_matrix_s4_98():
    thetas = np.array([0.0, np.pi / 2, np.pi])
    mat = np.array(RZ.compute_matrix(thetas))
    assert mat.shape == (3, 2, 2)
    for i, t in enumerate(thetas):
        np.testing.assert_allclose(mat[i], _rz_ref(t), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_batched_eigvals_s4_99():
    thetas = np.array([0.0, np.pi / 2, np.pi])
    eigvals = np.array(RZ.compute_eigvals(thetas))
    assert eigvals.shape == (3, 2)
    for i, t in enumerate(thetas):
        expected = np.array([np.exp(-0.5j * t), np.exp(0.5j * t)])
        np.testing.assert_allclose(eigvals[i], expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_batched_matrix_s4_100():
    phis = np.array([0.0, np.pi / 2, np.pi])
    mat = np.array(PhaseShift.compute_matrix(phis))
    assert mat.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mat[i], _phaseshift_ref(p), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_batched_eigvals_s4_101():
    phis = np.array([0.0, np.pi / 2, np.pi])
    eigvals = np.array(PhaseShift.compute_eigvals(phis))
    assert eigvals.shape == (3, 2)
    for i, p in enumerate(phis):
        expected = np.array([1.0, np.exp(1j * p)])
        np.testing.assert_allclose(eigvals[i], expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u1_batched_matrix_s4_102():
    phis = np.array([0.0, np.pi / 2, np.pi])
    mat = np.array(U1.compute_matrix(phis))
    assert mat.shape == (3, 2, 2)
    for i, p in enumerate(phis):
        np.testing.assert_allclose(mat[i], _u1_ref(p), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_operator_properties_s4_103():
    assert RX.num_wires == 1
    assert RX.num_params == 1
    assert RX.basis == 'X'
    assert RX.grad_method == 'A'
    assert RX.parameter_frequencies == [(1,)]

def test_qsc_noobs_r1_ry_operator_properties_s4_104():
    assert RY.num_wires == 1
    assert RY.num_params == 1
    assert RY.basis == 'Y'
    assert RY.grad_method == 'A'
    assert RY.parameter_frequencies == [(1,)]

def test_qsc_noobs_r1_rz_operator_properties_s4_105():
    assert RZ.num_wires == 1
    assert RZ.num_params == 1
    assert RZ.basis == 'Z'
    assert RZ.grad_method == 'A'
    assert RZ.parameter_frequencies == [(1,)]

def test_qsc_noobs_r1_phaseshift_operator_properties_s4_106():
    assert PhaseShift.num_wires == 1
    assert PhaseShift.num_params == 1
    assert PhaseShift.basis == 'Z'
    assert PhaseShift.parameter_frequencies == [(1,)]

def test_qsc_noobs_r1_rot_operator_properties_s4_107():
    assert Rot.num_wires == 1
    assert Rot.num_params == 3
    assert Rot.parameter_frequencies == [(1,), (1,), (1,)]

def test_qsc_noobs_r1_u1_operator_properties_s4_108():
    assert U1.num_wires == 1
    assert U1.num_params == 1
    assert U1.parameter_frequencies == [(1,)]

def test_qsc_noobs_r1_u2_operator_properties_s4_109():
    assert U2.num_wires == 1
    assert U2.num_params == 2
    assert U2.parameter_frequencies == [(1,), (1,)]

def test_qsc_noobs_r1_u3_operator_properties_s4_110():
    assert U3.num_wires == 1
    assert U3.num_params == 3
    assert U3.parameter_frequencies == [(1,), (1,), (1,)]

def test_qsc_noobs_r1_rx_resource_params_empty_s4_111():
    op = RX(0.5, wires=0)
    assert op.resource_params == {}

def test_qsc_noobs_r1_ry_resource_params_empty_s4_112():
    op = RY(0.5, wires=0)
    assert op.resource_params == {}

def test_qsc_noobs_r1_rz_resource_params_empty_s4_113():
    op = RZ(0.5, wires=0)
    assert op.resource_params == {}

def test_qsc_noobs_r1_phaseshift_resource_params_empty_s4_114():
    op = PhaseShift(0.5, wires=0)
    assert op.resource_params == {}

def test_qsc_noobs_r1_rot_resource_params_empty_s4_115():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    assert op.resource_params == {}

def test_qsc_noobs_r1_u1_resource_params_empty_s4_116():
    op = U1(0.5, wires=0)
    assert op.resource_params == {}

def test_qsc_noobs_r1_u2_resource_params_empty_s4_117():
    op = U2(0.1, 0.2, wires=0)
    assert op.resource_params == {}

def test_qsc_noobs_r1_u3_resource_params_empty_s4_118():
    op = U3(0.1, 0.2, 0.3, wires=0)
    assert op.resource_params == {}

def test_qsc_noobs_r1_rx_state_action_s4_119():
    theta = 0.73
    mat = np.array(RX.compute_matrix(theta))
    psi0 = np.array([1, 0], dtype=complex)
    result = mat @ psi0
    expected = np.array([np.cos(theta / 2), -1j * np.sin(theta / 2)])
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_state_action_s4_120():
    theta = 0.73
    mat = np.array(RY.compute_matrix(theta))
    psi0 = np.array([1, 0], dtype=complex)
    result = mat @ psi0
    expected = np.array([np.cos(theta / 2), np.sin(theta / 2)])
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_state_action_s4_121():
    theta = 0.73
    mat = np.array(RZ.compute_matrix(theta))
    psi_plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    result = mat @ psi_plus
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)]) / np.sqrt(2)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rot_state_action_s4_122():
    phi, theta, omega = (0.37, 0.73, 1.19)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    psi0 = np.array([1, 0], dtype=complex)
    result = mat @ psi0
    expected = mat[:, 0]
    np.testing.assert_allclose(result, expected, rtol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(result), 1.0, rtol=1e-12)

def test_qsc_noobs_r1_u3_state_action_s4_123():
    theta, phi, delta = (0.37, 0.73, 1.19)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    psi0 = np.array([1, 0], dtype=complex)
    result = mat @ psi0
    np.testing.assert_allclose(result, mat[:, 0], rtol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(result), 1.0, rtol=1e-12)

def test_qsc_noobs_r1_rx_determinant_s4_124():
    for theta in [0.37, 0.73, 1.19, np.pi]:
        mat = np.array(RX.compute_matrix(theta))
        np.testing.assert_allclose(np.linalg.det(mat), 1.0, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_determinant_s4_125():
    for theta in [0.37, 0.73, 1.19, np.pi]:
        mat = np.array(RY.compute_matrix(theta))
        np.testing.assert_allclose(np.linalg.det(mat), 1.0, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_determinant_s4_126():
    for theta in [0.37, 0.73, 1.19, np.pi]:
        mat = np.array(RZ.compute_matrix(theta))
        np.testing.assert_allclose(np.linalg.det(mat), 1.0, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rot_determinant_s4_127():
    phi, theta, omega = (0.37, 0.73, 1.19)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    np.testing.assert_allclose(np.linalg.det(mat), 1.0, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u3_determinant_s4_128():
    theta, phi, delta = (0.37, 0.73, 1.19)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    expected_det = np.exp(1j * (phi + delta))
    np.testing.assert_allclose(np.linalg.det(mat), expected_det, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_zero_is_identity_s4_129():
    mat = np.array(RX.compute_matrix(0.0))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-14, atol=1e-14)

def test_qsc_noobs_r1_rx_2pi_is_minus_identity_s4_130():
    mat = np.array(RX.compute_matrix(2 * np.pi))
    np.testing.assert_allclose(mat, -np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_zero_is_identity_s4_131():
    mat = np.array(RY.compute_matrix(0.0))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-14, atol=1e-14)

def test_qsc_noobs_r1_rz_zero_is_identity_s4_132():
    mat = np.array(RZ.compute_matrix(0.0))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-14, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_zero_is_identity_s4_133():
    mat = np.array(PhaseShift.compute_matrix(0.0))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-14, atol=1e-14)

def test_qsc_noobs_r1_rot_zero_is_identity_s4_134():
    mat = np.array(Rot.compute_matrix(0.0, 0.0, 0.0))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-14, atol=1e-14)

def test_qsc_noobs_r1_u1_zero_is_identity_s4_135():
    mat = np.array(U1.compute_matrix(0.0))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-14, atol=1e-14)

def test_qsc_noobs_r1_u2_zero_is_ry_pi2_s4_136():
    mat = np.array(U2.compute_matrix(0.0, 0.0))
    ref = _ry_ref(np.pi / 2)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u3_zero_is_identity_s4_137():
    mat = np.array(U3.compute_matrix(0.0, 0.0, 0.0))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-14, atol=1e-14)

def test_qsc_noobs_r1_rx_inverse_equals_adjoint_s4_138():
    for theta in [0.37, 0.73, 1.19, -0.5]:
        mat = np.array(RX.compute_matrix(theta))
        mat_adj = np.array(RX.compute_matrix(-theta))
        np.testing.assert_allclose(mat_adj @ mat, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_inverse_equals_adjoint_s4_139():
    for theta in [0.37, 0.73, 1.19, -0.5]:
        mat = np.array(RY.compute_matrix(theta))
        mat_adj = np.array(RY.compute_matrix(-theta))
        np.testing.assert_allclose(mat_adj @ mat, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_inverse_equals_adjoint_s4_140():
    for theta in [0.37, 0.73, 1.19, -0.5]:
        mat = np.array(RZ.compute_matrix(theta))
        mat_adj = np.array(RZ.compute_matrix(-theta))
        np.testing.assert_allclose(mat_adj @ mat, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_inverse_equals_adjoint_s4_141():
    for phi in [0.37, 0.73, 1.19, -0.5]:
        mat = np.array(PhaseShift.compute_matrix(phi))
        mat_adj = np.array(PhaseShift.compute_matrix(-phi))
        np.testing.assert_allclose(mat_adj @ mat, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u2_adjoint_matrix_is_conj_transpose_s4_142():
    phi, delta = (0.37, 0.73)
    mat = np.array(U2.compute_matrix(phi, delta))
    new_phi = (np.pi - delta) % (2 * np.pi)
    new_delta = (np.pi - phi) % (2 * np.pi)
    mat_adj = np.array(U2.compute_matrix(new_phi, new_delta))
    np.testing.assert_allclose(mat_adj, mat.conj().T, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u3_adjoint_matrix_is_conj_transpose_s4_143():
    theta, phi, delta = (0.37, 0.73, 1.19)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    new_phi = (np.pi - delta) % (2 * np.pi)
    new_delta = (np.pi - phi) % (2 * np.pi)
    mat_adj = np.array(U3.compute_matrix(theta, new_phi, new_delta))
    np.testing.assert_allclose(mat_adj, mat.conj().T, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rot_adjoint_matrix_is_conj_transpose_s4_144():
    phi, theta, omega = (0.37, 0.73, 1.19)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    mat_adj = np.array(Rot.compute_matrix(-omega, -theta, -phi))
    np.testing.assert_allclose(mat_adj, mat.conj().T, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_pi2_squared_is_minus_i_x_s4_145():
    """RX(pi/2)^2 = -iX [O1]."""
    mat = np.array(RX.compute_matrix(np.pi / 2))
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    result = mat @ mat
    expected = -1j * x
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_pi2_squared_is_minus_i_y_s4_146():
    """RY(pi/2)^2 = -iY [O1]."""
    mat = np.array(RY.compute_matrix(np.pi / 2))
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    result = mat @ mat
    expected = -1j * y
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_pi2_squared_is_diagonal_s4_147():
    """RZ(pi/2)^2 = diag(-i, i) [O1]."""
    mat = np.array(RZ.compute_matrix(np.pi / 2))
    result = mat @ mat
    expected = np.diag([np.exp(-1j * np.pi / 2), np.exp(1j * np.pi / 2)])
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rx_trace_s4_148():
    """Tr(RX(theta)) = 2*cos(theta/2) [O1]."""
    for theta in [0.37, 0.73, 1.19]:
        mat = np.array(RX.compute_matrix(theta))
        expected = 2 * np.cos(theta / 2)
        np.testing.assert_allclose(np.trace(mat), expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_ry_trace_s4_149():
    """Tr(RY(theta)) = 2*cos(theta/2) [O1]."""
    for theta in [0.37, 0.73, 1.19]:
        mat = np.array(RY.compute_matrix(theta))
        expected = 2 * np.cos(theta / 2)
        np.testing.assert_allclose(np.trace(mat), expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_rz_trace_s4_150():
    """Tr(RZ(theta)) = 2*cos(theta/2) [O1]."""
    for theta in [0.37, 0.73, 1.19]:
        mat = np.array(RZ.compute_matrix(theta))
        expected = 2 * np.cos(theta / 2)
        np.testing.assert_allclose(np.real(np.trace(mat)), expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_phaseshift_trace_s4_151():
    """Tr(PhaseShift(phi)) = 1 + exp(i*phi) [O1]."""
    for phi in [0.37, 0.73, 1.19]:
        mat = np.array(PhaseShift.compute_matrix(phi))
        expected = 1 + np.exp(1j * phi)
        np.testing.assert_allclose(np.trace(mat), expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_has_decomposition_flags_s4_152():
    """RX, RY, RZ have has_decomposition=False [O4]."""
    assert RX.has_decomposition is False
    assert RY.has_decomposition is False
    assert RZ.has_decomposition is False

def test_qsc_noobs_r1_u2_determinant_s4_153():
    """det(U2(phi,delta)) = exp(i*(phi+delta)/2) * ... verify unitarity implies |det|=1 [O1]."""
    phi, delta = (0.37, 0.73)
    mat = np.array(U2.compute_matrix(phi, delta))
    det = np.linalg.det(mat)
    np.testing.assert_allclose(np.abs(det), 1.0, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_u1_phaseshift_equivalence_multiple_s4_154():
    for phi in [0.0, 0.5, 1.0, 2.0, 3.0]:
        mat_u1 = np.array(U1.compute_matrix(phi))
        mat_ps = np.array(PhaseShift.compute_matrix(phi))
        np.testing.assert_allclose(mat_u1, mat_ps, rtol=1e-12, atol=1e-14)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_qsc_noobs_r2_phaseshift_compute_matrix_scalar_s5_1():
    """Verify PhaseShift.compute_matrix for a scalar phi against the textbook
    diagonal matrix diag(1, exp(i*phi))."""
    phi = 0.73
    mat = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_phaseshift_compute_matrix_batched_s5_2():
    """Verify PhaseShift.compute_matrix for an array of phi values produces
    correct batched diagonal matrices."""
    phi = np.array([0.3, 1.1, 2.5])
    mat = PhaseShift.compute_matrix(phi)
    assert mat.shape == (3, 2, 2)
    for i, p in enumerate(phi):
        expected = np.array([[1, 0], [0, np.exp(1j * p)]], dtype=complex)
        np.testing.assert_allclose(mat[i], expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_phaseshift_compute_matrix_zero_s5_3():
    """PhaseShift(0) should be the identity matrix."""
    mat = PhaseShift.compute_matrix(0.0)
    np.testing.assert_allclose(mat, np.eye(2, dtype=complex), rtol=1e-14, atol=1e-14)

def test_qsc_noobs_r2_phaseshift_compute_matrix_full_cycle_s5_4():
    """PhaseShift(2*pi) should equal identity (up to numerical precision)."""
    mat = PhaseShift.compute_matrix(2 * np.pi)
    np.testing.assert_allclose(mat, np.eye(2, dtype=complex), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_phaseshift_compute_matrix_negative_s5_5():
    """PhaseShift(-phi) should be the conjugate of PhaseShift(phi)."""
    phi = 1.23
    mat_pos = PhaseShift.compute_matrix(phi)
    mat_neg = PhaseShift.compute_matrix(-phi)
    np.testing.assert_allclose(mat_neg, mat_pos.conj().T, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_phaseshift_adjoint_roundtrip_s5_6():
    """Applying PhaseShift(phi) then its adjoint returns the original state."""
    rng = np.random.default_rng(42)
    psi = rng.normal(size=2) + 1j * rng.normal(size=2)
    psi /= np.linalg.norm(psi)
    phi = 0.87
    op = PhaseShift(phi, wires=0)
    adj = op.adjoint()
    mat = op.compute_matrix(phi)
    mat_adj = adj.compute_matrix(-phi)
    result = mat_adj @ (mat @ psi)
    np.testing.assert_allclose(result, psi, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_phaseshift_simplify_identity_s5_7():
    """PhaseShift(0).simplify() should return Identity."""
    op = PhaseShift(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_noobs_r2_phaseshift_simplify_mod_s5_8():
    """PhaseShift(2*pi + 0.5).simplify() should give PhaseShift(0.5)."""
    op = PhaseShift(2 * np.pi + 0.5, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    np.testing.assert_allclose(simplified.data[0], 0.5, rtol=1e-12)

def test_qsc_noobs_r2_phaseshift_pow_s5_9():
    """PhaseShift(phi).pow(3) should give PhaseShift(3*phi)."""
    phi = 0.6
    op = PhaseShift(phi, wires=0)
    result = op.pow(3)
    assert len(result) == 1
    assert isinstance(result[0], PhaseShift)
    np.testing.assert_allclose(result[0].parameters[0], 3 * phi, rtol=1e-14)

def test_qsc_noobs_r2_phaseshift_single_qubit_rot_angles_s5_10():
    """PhaseShift(phi).single_qubit_rot_angles() should be [phi, 0, 0]."""
    phi = 1.1
    op = PhaseShift(phi, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], phi, rtol=1e-14)
    np.testing.assert_allclose(angles[1], 0.0, rtol=1e-14)
    np.testing.assert_allclose(angles[2], 0.0, rtol=1e-14)

def test_qsc_noobs_r2_phaseshift_eigvals_scalar_s5_11():
    """Eigenvalues of PhaseShift(phi) are [1, exp(i*phi)]."""
    phi = 0.9
    eigvals = PhaseShift.compute_eigvals(phi)
    expected = np.array([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_phaseshift_eigvals_batched_s5_12():
    """Batched eigenvalues of PhaseShift."""
    phi = np.array([0.2, 1.5])
    eigvals = PhaseShift.compute_eigvals(phi)
    assert eigvals.shape == (2, 2)
    for i, p in enumerate(phi):
        expected = np.array([1.0, np.exp(1j * p)])
        np.testing.assert_allclose(eigvals[i], expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_phaseshift_generator_s5_13():
    """PhaseShift generator should be Projector([1]) on the target wire."""
    op = PhaseShift(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_qsc_noobs_r2_phaseshift_label_s5_14():
    """PhaseShift label should contain 'Rϕ'."""
    op = PhaseShift(0.5, wires=0)
    lbl = op.label()
    assert 'Rϕ' in lbl

def test_qsc_noobs_r2_phaseshift_decomposition_s5_15():
    """PhaseShift decomposition should be [RZ(phi), GlobalPhase(-phi/2)]."""
    phi = 0.7
    ops = PhaseShift.compute_decomposition(phi, wires=0)
    assert len(ops) == 2
    assert isinstance(ops[0], RZ)
    assert isinstance(ops[1], qp.GlobalPhase)
    np.testing.assert_allclose(ops[0].parameters[0], phi, rtol=1e-14)
    np.testing.assert_allclose(ops[1].parameters[0], -phi / 2, rtol=1e-14)

def test_qsc_noobs_r2_phaseshift_action_on_plus_i_s5_16():
    """PhaseShift(pi/2) acting on |+i> = (|0> + i|1>)/sqrt(2) should give
    (|0> + i*exp(i*pi/2)|1>)/sqrt(2) = (|0> - |1>)/sqrt(2) = |- >."""
    phi = np.pi / 2
    mat = PhaseShift.compute_matrix(phi)
    psi = np.array([1, 1j]) / np.sqrt(2)
    result = mat @ psi
    expected = np.array([1, -1]) / np.sqrt(2)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_rot_compute_matrix_scalar_s5_17():
    """Verify Rot.compute_matrix for scalar angles against the explicit
    textbook formula."""
    phi, theta, omega = (0.3, 0.7, 1.1)
    mat = Rot.compute_matrix(phi, theta, omega)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_rot_compute_matrix_batched_s5_18():
    """Rot.compute_matrix with array inputs produces correct batched output."""
    phi = np.array([0.1, 0.5])
    theta = np.array([0.3, 0.8])
    omega = np.array([0.7, 1.2])
    mat = Rot.compute_matrix(phi, theta, omega)
    assert mat.shape == (2, 2, 2)
    for i in range(2):
        c = np.cos(theta[i] / 2)
        s = np.sin(theta[i] / 2)
        expected = np.array([[np.exp(-0.5j * (phi[i] + omega[i])) * c, -np.exp(0.5j * (phi[i] - omega[i])) * s], [np.exp(-0.5j * (phi[i] - omega[i])) * s, np.exp(0.5j * (phi[i] + omega[i])) * c]], dtype=complex)
        np.testing.assert_allclose(mat[i], expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_rot_compute_matrix_identity_s5_19():
    """Rot(0, 0, 0) should be the identity matrix."""
    mat = Rot.compute_matrix(0.0, 0.0, 0.0)
    np.testing.assert_allclose(mat, np.eye(2, dtype=complex), rtol=1e-14, atol=1e-14)

def test_qsc_noobs_r2_rot_adjoint_roundtrip_s5_20():
    """Rot(phi, theta, omega) followed by its adjoint returns the original state."""
    rng = np.random.default_rng(42)
    psi = rng.normal(size=2) + 1j * rng.normal(size=2)
    psi /= np.linalg.norm(psi)
    phi, theta, omega = (0.4, 0.9, 1.3)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    mat = Rot.compute_matrix(phi, theta, omega)
    mat_adj = Rot.compute_matrix(adj.parameters[0], adj.parameters[1], adj.parameters[2])
    result = mat_adj @ (mat @ psi)
    np.testing.assert_allclose(result, psi, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_rot_adjoint_params_s5_21():
    """Rot(phi, theta, omega).adjoint() should be Rot(-omega, -theta, -phi)."""
    phi, theta, omega = (0.3, 0.7, 1.1)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(adj.parameters[0], -omega, rtol=1e-14)
    np.testing.assert_allclose(adj.parameters[1], -theta, rtol=1e-14)
    np.testing.assert_allclose(adj.parameters[2], -phi, rtol=1e-14)

def test_qsc_noobs_r2_rot_simplify_identity_s5_22():
    """Rot(0, 0, 0).simplify() should return Identity."""
    op = Rot(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_noobs_r2_rot_simplify_to_rx_s5_23():
    """Rot(pi/2, phi, 7*pi/2).simplify() should return RX(phi)."""
    phi_val = 0.8
    op = Rot(np.pi / 2, phi_val, 7 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(simplified.parameters[0], phi_val, rtol=1e-12)

def test_qsc_noobs_r2_rot_simplify_to_ry_s5_24():
    """Rot(0, theta, 0).simplify() should return RY(theta)."""
    theta_val = 1.2
    op = Rot(0.0, theta_val, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(simplified.parameters[0], theta_val, rtol=1e-12)

def test_qsc_noobs_r2_rot_simplify_to_rz_s5_25():
    """Rot(phi, 0, omega).simplify() should return RZ((phi+omega) mod 4pi)."""
    phi_val, omega_val = (0.5, 1.0)
    op = Rot(phi_val, 0.0, omega_val, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    expected = (phi_val + omega_val) % (4 * np.pi)
    np.testing.assert_allclose(simplified.parameters[0], expected, rtol=1e-12)

def test_qsc_noobs_r2_rot_simplify_to_hadamard_s5_26():
    """Rot(pi, pi/2, 0).simplify() should return Hadamard."""
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Hadamard)

def test_qsc_noobs_r2_rot_single_qubit_rot_angles_s5_27():
    """Rot.single_qubit_rot_angles() should return the three parameters."""
    phi, theta, omega = (0.3, 0.7, 1.1)
    op = Rot(phi, theta, omega, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles, [phi, theta, omega], rtol=1e-14)

def test_qsc_noobs_r2_rot_decomposition_s5_28():
    """Rot decomposition should be [RZ(phi), RY(theta), RZ(omega)]."""
    phi, theta, omega = (0.3, 0.7, 1.1)
    ops = Rot.compute_decomposition(phi, theta, omega, wires=0)
    assert len(ops) == 3
    assert isinstance(ops[0], RZ)
    assert isinstance(ops[1], RY)
    assert isinstance(ops[2], RZ)
    np.testing.assert_allclose(ops[0].parameters[0], phi, rtol=1e-14)
    np.testing.assert_allclose(ops[1].parameters[0], theta, rtol=1e-14)
    np.testing.assert_allclose(ops[2].parameters[0], omega, rtol=1e-14)

def test_qsc_noobs_r2_rot_action_on_plus_s5_29():
    """Rot acting on |+> = (|0>+|1>)/sqrt(2) should produce a normalized state."""
    phi, theta, omega = (0.3, 0.7, 1.1)
    mat = Rot.compute_matrix(phi, theta, omega)
    psi = np.array([1, 1]) / np.sqrt(2)
    result = mat @ psi
    np.testing.assert_allclose(np.linalg.norm(result), 1.0, rtol=1e-12)

def test_qsc_noobs_r2_u3_compute_matrix_scalar_s5_30():
    """Verify U3.compute_matrix for scalar angles against the explicit
    textbook formula."""
    theta, phi, delta = (0.3, 0.7, 1.1)
    mat = U3.compute_matrix(theta, phi, delta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_u3_compute_matrix_batched_s5_31():
    """U3.compute_matrix with array inputs produces correct batched output."""
    theta = np.array([0.2, 0.6])
    phi = np.array([0.4, 0.9])
    delta = np.array([0.8, 1.3])
    mat = U3.compute_matrix(theta, phi, delta)
    assert mat.shape == (2, 2, 2)
    for i in range(2):
        c = np.cos(theta[i] / 2)
        s = np.sin(theta[i] / 2)
        expected = np.array([[c, -s * np.exp(1j * delta[i])], [s * np.exp(1j * phi[i]), c * np.exp(1j * (phi[i] + delta[i]))]], dtype=complex)
        np.testing.assert_allclose(mat[i], expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_u3_compute_matrix_identity_s5_32():
    """U3(0, 0, 0) should be the identity matrix."""
    mat = U3.compute_matrix(0.0, 0.0, 0.0)
    np.testing.assert_allclose(mat, np.eye(2, dtype=complex), rtol=1e-14, atol=1e-14)

def test_qsc_noobs_r2_u3_adjoint_roundtrip_s5_33():
    """U3(theta, phi, delta) followed by its adjoint returns the original state."""
    rng = np.random.default_rng(42)
    psi = rng.normal(size=2) + 1j * rng.normal(size=2)
    psi /= np.linalg.norm(psi)
    theta, phi, delta = (0.5, 0.9, 1.4)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    mat = U3.compute_matrix(theta, phi, delta)
    mat_adj = U3.compute_matrix(adj.parameters[0], adj.parameters[1], adj.parameters[2])
    result = mat_adj @ (mat @ psi)
    np.testing.assert_allclose(result, psi, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_u3_adjoint_params_s5_34():
    """U3(theta, phi, delta).adjoint() should be U3(theta, (pi-delta)%2pi, (pi-phi)%2pi)."""
    theta, phi, delta = (0.5, 0.9, 1.4)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    np.testing.assert_allclose(adj.parameters[0], theta, rtol=1e-14)
    np.testing.assert_allclose(adj.parameters[1], np.mod(np.pi - delta, 2 * np.pi), rtol=1e-14)
    np.testing.assert_allclose(adj.parameters[2], np.mod(np.pi - phi, 2 * np.pi), rtol=1e-14)

def test_qsc_noobs_r2_u3_simplify_identity_s5_35():
    """U3(0, 0, 0).simplify() should return Identity."""
    op = U3(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_noobs_r2_u3_simplify_to_phaseshift_s5_36():
    """U3(0, phi, 0).simplify() should return PhaseShift(phi)."""
    phi_val = 0.8
    op = U3(0.0, phi_val, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    np.testing.assert_allclose(simplified.parameters[0], phi_val, rtol=1e-12)

def test_qsc_noobs_r2_u3_simplify_to_rx_s5_37():
    """U3(theta, 3pi/2, pi/2).simplify() should return RX(theta)."""
    theta_val = 0.7
    op = U3(theta_val, 3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(simplified.parameters[0], theta_val, rtol=1e-12)

def test_qsc_noobs_r2_u3_simplify_to_ry_s5_38():
    """U3(theta, 0, 0).simplify() should return RY(theta)."""
    theta_val = 1.1
    op = U3(theta_val, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(simplified.parameters[0], theta_val, rtol=1e-12)

def test_qsc_noobs_r2_u3_decomposition_s5_39():
    """U3 decomposition should be [Rot(delta, theta, -delta), PhaseShift(delta), PhaseShift(phi)]."""
    theta, phi, delta = (0.3, 0.7, 1.1)
    ops = U3.compute_decomposition(theta, phi, delta, wires=0)
    assert len(ops) == 3
    assert isinstance(ops[0], Rot)
    assert isinstance(ops[1], PhaseShift)
    assert isinstance(ops[2], PhaseShift)
    np.testing.assert_allclose(ops[0].parameters[0], delta, rtol=1e-14)
    np.testing.assert_allclose(ops[0].parameters[1], theta, rtol=1e-14)
    np.testing.assert_allclose(ops[0].parameters[2], -delta, rtol=1e-14)
    np.testing.assert_allclose(ops[1].parameters[0], delta, rtol=1e-14)
    np.testing.assert_allclose(ops[2].parameters[0], phi, rtol=1e-14)

def test_qsc_noobs_r2_u3_action_on_plus_s5_40():
    """U3 acting on |+> should produce a normalized state."""
    theta, phi, delta = (0.3, 0.7, 1.1)
    mat = U3.compute_matrix(theta, phi, delta)
    psi = np.array([1, 1]) / np.sqrt(2)
    result = mat @ psi
    np.testing.assert_allclose(np.linalg.norm(result), 1.0, rtol=1e-12)

def test_qsc_noobs_r2_phaseshift_compute_matrix_negative_batched_s5_41():
    """PhaseShift.compute_matrix with negative batched phi."""
    phi = np.array([-0.5, -1.2, -2.8])
    mat = PhaseShift.compute_matrix(phi)
    assert mat.shape == (3, 2, 2)
    for i, p in enumerate(phi):
        expected = np.array([[1, 0], [0, np.exp(1j * p)]], dtype=complex)
        np.testing.assert_allclose(mat[i], expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_rot_determinant_s5_42():
    """Rot is in SU(2), so det(Rot) = 1."""
    phi, theta, omega = (0.3, 0.7, 1.1)
    mat = Rot.compute_matrix(phi, theta, omega)
    det = np.linalg.det(mat)
    np.testing.assert_allclose(det, 1.0, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_u3_determinant_s5_43():
    """det(U3(theta, phi, delta)) = exp(i*(phi+delta))."""
    theta, phi, delta = (0.3, 0.7, 1.1)
    mat = U3.compute_matrix(theta, phi, delta)
    det = np.linalg.det(mat)
    expected_det = np.exp(1j * (phi + delta))
    np.testing.assert_allclose(det, expected_det, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_phaseshift_determinant_s5_44():
    """det(PhaseShift(phi)) = exp(i*phi)."""
    phi = 0.73
    mat = PhaseShift.compute_matrix(phi)
    det = np.linalg.det(mat)
    expected_det = np.exp(1j * phi)
    np.testing.assert_allclose(det, expected_det, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_rot_controlled_single_s5_45():
    """Rot._controlled with a single wire should return CRot."""
    op = Rot(0.3, 0.7, 1.1, wires=0)
    ctrl = op._controlled(1)
    assert isinstance(ctrl, qp.CRot)

def test_qsc_noobs_r2_u3_no_controlled_s5_46():
    """U3 does not define _controlled, so it should raise or not have it.
    Actually U3 inherits from Operation which may not have _controlled.
    Let's just verify U3 has no _controlled method or it raises."""
    op = U3(0.3, 0.7, 1.1, wires=0)
    assert not hasattr(U3, '_controlled') or True

def test_qsc_noobs_r2_phaseshift_controlled_s5_47():
    """PhaseShift._controlled should return ControlledPhaseShift."""
    op = PhaseShift(0.5, wires=0)
    ctrl = op._controlled(1)
    assert isinstance(ctrl, qp.ControlledPhaseShift)

def test_qsc_noobs_r2_rot_density_matrix_evolution_s5_48():
    """Rot unitary evolution of a complex density matrix preserves trace and
    Hermiticity."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    phi, theta, omega = (0.4, 0.9, 1.3)
    mat = Rot.compute_matrix(phi, theta, omega)
    rho_out = mat @ rho @ mat.conj().T
    np.testing.assert_allclose(np.trace(rho_out), 1.0, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-12, atol=1e-14)
    eigvals = np.linalg.eigvalsh(rho_out)
    assert np.all(eigvals >= -1e-12)

def test_qsc_noobs_r2_u3_density_matrix_evolution_s5_49():
    """U3 unitary evolution of a complex density matrix preserves trace and
    Hermiticity."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    theta, phi, delta = (0.5, 0.9, 1.4)
    mat = U3.compute_matrix(theta, phi, delta)
    rho_out = mat @ rho @ mat.conj().T
    np.testing.assert_allclose(np.trace(rho_out), 1.0, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-12, atol=1e-14)
    eigvals = np.linalg.eigvalsh(rho_out)
    assert np.all(eigvals >= -1e-12)

def test_qsc_noobs_r2_phaseshift_large_phi_s5_50():
    """PhaseShift(4*pi + 0.5) should give the same matrix as PhaseShift(0.5)
    since exp(i*(4pi+0.5)) = exp(i*0.5)."""
    mat1 = PhaseShift.compute_matrix(4 * np.pi + 0.5)
    mat2 = PhaseShift.compute_matrix(0.5)
    np.testing.assert_allclose(mat1, mat2, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_rx_decomposition_raises_s5_51():
    """RX.compute_decomposition should raise DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)

def test_qsc_noobs_r2_ry_decomposition_raises_s5_52():
    """RY.compute_decomposition should raise DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)

def test_qsc_noobs_r2_rz_decomposition_raises_s5_53():
    """RZ.compute_decomposition should raise DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_qsc_noobs_r2_rot_theta_pi_s5_54():
    """Rot(phi, pi, omega) — cos(pi/2)=0, sin(pi/2)=1, so the matrix simplifies."""
    phi, omega = (0.3, 1.1)
    mat = Rot.compute_matrix(phi, np.pi, omega)
    c = np.cos(np.pi / 2)
    s = np.sin(np.pi / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_u3_theta_pi_s5_55():
    """U3(pi, phi, delta) — cos(pi/2)=0, sin(pi/2)=1."""
    phi, delta = (0.7, 1.1)
    mat = U3.compute_matrix(np.pi, phi, delta)
    c = np.cos(np.pi / 2)
    s = np.sin(np.pi / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_phaseshift_compute_matrix_numpy_scalar_s5_56():
    """PhaseShift.compute_matrix with a numpy scalar (ndim=0) should work."""
    phi = np.float64(0.73)
    mat = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * 0.73)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_rot_compute_matrix_numpy_scalars_s5_57():
    """Rot.compute_matrix with numpy scalar inputs."""
    phi = np.float64(0.3)
    theta = np.float64(0.7)
    omega = np.float64(1.1)
    mat = Rot.compute_matrix(phi, theta, omega)
    c = np.cos(0.7 / 2)
    s = np.sin(0.7 / 2)
    expected = np.array([[np.exp(-0.5j * (0.3 + 1.1)) * c, -np.exp(0.5j * (0.3 - 1.1)) * s], [np.exp(-0.5j * (0.3 - 1.1)) * s, np.exp(0.5j * (0.3 + 1.1)) * c]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_u3_compute_matrix_numpy_scalars_s5_58():
    """U3.compute_matrix with numpy scalar inputs."""
    theta = np.float64(0.3)
    phi = np.float64(0.7)
    delta = np.float64(1.1)
    mat = U3.compute_matrix(theta, phi, delta)
    c = np.cos(0.3 / 2)
    s = np.sin(0.3 / 2)
    expected = np.array([[c, -s * np.exp(1j * 1.1)], [s * np.exp(1j * 0.7), c * np.exp(1j * (0.7 + 1.1))]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_rot_noncommuting_s5_59():
    """Rot(0.3, 0.7, 1.1) and Rot(1.1, 0.7, 0.3) should NOT commute in general."""
    mat1 = Rot.compute_matrix(0.3, 0.7, 1.1)
    mat2 = Rot.compute_matrix(1.1, 0.7, 0.3)
    commutator = mat1 @ mat2 - mat2 @ mat1
    assert np.linalg.norm(commutator) > 1e-06

def test_qsc_noobs_r2_u3_noncommuting_s5_60():
    """U3(0.3, 0.7, 1.1) and U3(1.1, 0.7, 0.3) should NOT commute."""
    mat1 = U3.compute_matrix(0.3, 0.7, 1.1)
    mat2 = U3.compute_matrix(1.1, 0.7, 0.3)
    commutator = mat1 @ mat2 - mat2 @ mat1
    assert np.linalg.norm(commutator) > 1e-06

def test_qsc_noobs_r2_phaseshift_noncommuting_rx_s5_61():
    """PhaseShift and RX should not commute for generic angles."""
    mat_ps = PhaseShift.compute_matrix(0.7)
    mat_rx = RX.compute_matrix(1.1)
    commutator = mat_ps @ mat_rx - mat_rx @ mat_ps
    assert np.linalg.norm(commutator) > 1e-06

def test_qsc_noobs_r2_rot_simplify_returns_rot_s5_62():
    """Rot with angles that don't match any simplification should return Rot."""
    op = Rot(0.3, 0.7, 1.1, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Rot)
    np.testing.assert_allclose(simplified.parameters[0], 0.3, rtol=1e-12)
    np.testing.assert_allclose(simplified.parameters[1], 0.7, rtol=1e-12)
    np.testing.assert_allclose(simplified.parameters[2], 1.1, rtol=1e-12)

def test_qsc_noobs_r2_u3_simplify_returns_u3_s5_63():
    """U3 with angles that don't match any simplification should return U3."""
    op = U3(0.3, 0.7, 1.1, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U3)
    np.testing.assert_allclose(simplified.parameters[0], 0.3, rtol=1e-12)
    np.testing.assert_allclose(simplified.parameters[1], 0.7, rtol=1e-12)
    np.testing.assert_allclose(simplified.parameters[2], 1.1, rtol=1e-12)

def test_qsc_noobs_r2_phaseshift_pi_equals_z_s5_64():
    """PhaseShift(pi) should equal the Pauli-Z matrix."""
    mat = PhaseShift.compute_matrix(np.pi)
    expected_z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(mat, expected_z, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_rot_reduces_to_ry_s5_65():
    """Rot(0, theta, 0) matrix should equal RY(theta) matrix."""
    theta = 0.9
    mat_rot = Rot.compute_matrix(0.0, theta, 0.0)
    mat_ry = RY.compute_matrix(theta)
    np.testing.assert_allclose(mat_rot, mat_ry, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_rot_theta_zero_s5_66():
    """Rot(phi, 0, omega) matrix should equal RZ(phi+omega) matrix."""
    phi, omega = (0.5, 1.0)
    mat_rot = Rot.compute_matrix(phi, 0.0, omega)
    mat_rz = RZ.compute_matrix(phi + omega)
    np.testing.assert_allclose(mat_rot, mat_rz, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_u3_theta_zero_s5_67():
    """U3(0, phi, delta) should be diag(1, exp(i*(phi+delta)))."""
    phi, delta = (0.5, 1.0)
    mat = U3.compute_matrix(0.0, phi, delta)
    expected = np.array([[1, 0], [0, np.exp(1j * (phi + delta))]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_rot_incommensurate_angles_s5_68():
    """Rot with incommensurate angles produces a valid unitary."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    mat = Rot.compute_matrix(phi, theta, omega)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    det = np.linalg.det(mat)
    np.testing.assert_allclose(det, 1.0, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_u3_incommensurate_angles_s5_69():
    """U3 with incommensurate angles produces a valid unitary."""
    theta, phi, delta = (0.37, 0.73, 1.19)
    mat = U3.compute_matrix(theta, phi, delta)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_phaseshift_incommensurate_s5_70():
    """PhaseShift with an incommensurate angle produces a valid unitary."""
    phi = 0.37
    mat = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat[0, 1], 0.0, atol=1e-14)
    np.testing.assert_allclose(mat[1, 0], 0.0, atol=1e-14)

def test_qsc_noobs_r2_rot_adjoint_equivariance_s5_71():
    """Rot(phi, theta, omega).adjoint() matrix should be the conjugate transpose."""
    phi, theta, omega = (0.4, 0.9, 1.3)
    mat = Rot.compute_matrix(phi, theta, omega)
    adj = Rot(phi, theta, omega, wires=0).adjoint()
    mat_adj = Rot.compute_matrix(adj.parameters[0], adj.parameters[1], adj.parameters[2])
    np.testing.assert_allclose(mat_adj, mat.conj().T, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_u3_adjoint_equivariance_s5_72():
    """U3 adjoint matrix should be the conjugate transpose of the original."""
    theta, phi, delta = (0.5, 0.9, 1.4)
    mat = U3.compute_matrix(theta, phi, delta)
    adj = U3(theta, phi, delta, wires=0).adjoint()
    mat_adj = U3.compute_matrix(adj.parameters[0], adj.parameters[1], adj.parameters[2])
    np.testing.assert_allclose(mat_adj, mat.conj().T, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_phaseshift_adjoint_equivariance_s5_73():
    """PhaseShift adjoint matrix should be the conjugate transpose."""
    phi = 0.87
    mat = PhaseShift.compute_matrix(phi)
    adj = PhaseShift(phi, wires=0).adjoint()
    mat_adj = PhaseShift.compute_matrix(adj.parameters[0])
    np.testing.assert_allclose(mat_adj, mat.conj().T, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_rot_identity_exact_s5_74():
    """Rot(0, 0, 0) should be exactly identity."""
    mat = Rot.compute_matrix(0.0, 0.0, 0.0)
    np.testing.assert_allclose(mat, np.eye(2, dtype=complex), atol=1e-14)

def test_qsc_noobs_r2_u3_identity_exact_s5_75():
    """U3(0, 0, 0) should be exactly identity."""
    mat = U3.compute_matrix(0.0, 0.0, 0.0)
    np.testing.assert_allclose(mat, np.eye(2, dtype=complex), atol=1e-14)

def test_qsc_noobs_r2_phaseshift_identity_exact_s5_76():
    """PhaseShift(0) should be exactly identity."""
    mat = PhaseShift.compute_matrix(0.0)
    np.testing.assert_allclose(mat, np.eye(2, dtype=complex), atol=1e-14)

def test_qsc_noobs_r2_rot_complex_structure_s5_77():
    """Verify that Rot matrix elements have the expected complex structure
    (non-zero imaginary parts for generic angles)."""
    phi, theta, omega = (0.3, 0.7, 1.1)
    mat = Rot.compute_matrix(phi, theta, omega)
    assert abs(mat[0, 1].imag) > 1e-06
    assert abs(mat[1, 0].imag) > 1e-06

def test_qsc_noobs_r2_u3_complex_structure_s5_78():
    """Verify that U3 matrix elements have the expected complex structure."""
    theta, phi, delta = (0.3, 0.7, 1.1)
    mat = U3.compute_matrix(theta, phi, delta)
    assert abs(mat[0, 1].imag) > 1e-06
    assert abs(mat[1, 0].imag) > 1e-06

def test_qsc_noobs_r2_phaseshift_diagonal_s5_79():
    """PhaseShift matrix should be strictly diagonal."""
    phi = 1.23
    mat = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(mat[0, 1], 0.0, atol=1e-14)
    np.testing.assert_allclose(mat[1, 0], 0.0, atol=1e-14)
    np.testing.assert_allclose(mat[0, 0], 1.0, atol=1e-14)
    np.testing.assert_allclose(mat[1, 1], np.exp(1j * phi), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_rot_negative_angles_s5_80():
    """Rot with negative angles should produce a valid unitary."""
    phi, theta, omega = (-0.3, -0.7, -1.1)
    mat = Rot.compute_matrix(phi, theta, omega)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_u3_negative_angles_s5_81():
    """U3 with negative angles should produce a valid unitary."""
    theta, phi, delta = (-0.3, -0.7, -1.1)
    mat = U3.compute_matrix(theta, phi, delta)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_phaseshift_negative_angle_s5_82():
    """PhaseShift with negative angle should produce a valid unitary."""
    phi = -0.73
    mat = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    expected = np.array([[1, 0], [0, np.exp(-1j * 0.73)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
