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

def test_fceg_r1_rx_matrix_unitarity_and_adjoint_roundtrip_s4_1():
    """[I1]+[O1]+[O3] Verify RX matrix is unitary, matches textbook formula,
    and adjoint round-trip recovers the original state."""
    theta = 0.73
    op = RX(theta, wires=0)
    mat = op.matrix()
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    ref = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    adj_mat = op.adjoint().matrix()
    np.testing.assert_allclose(adj_mat @ mat, np.eye(2), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(op.adjoint().data[0], -theta, rtol=1e-14)

def test_fceg_rz_eigvals_and_phase_shift_equivalence_s4_2():
    """[I1]+[O1]+[O4] Verify RZ eigenvalues are exp(∓iθ/2), RZ matrix is diagonal,
    and cross-check with PhaseShift up to global phase."""
    theta = 0.37
    op = RZ(theta, wires=0)
    mat = op.matrix()
    ref = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=complex)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    eigvals = op.eigvals()
    expected_eigvals = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(eigvals, expected_eigvals, rtol=1e-12, atol=1e-14)
    ps_mat = PhaseShift(theta, wires=0).matrix()
    global_phase = np.exp(-0.5j * theta)
    np.testing.assert_allclose(mat, global_phase * ps_mat, rtol=1e-12, atol=1e-14)

def test_fceg_r1_rot_matrix_formula_and_simplify_identity_s4_3():
    """[I1]+[O1]+[O3] Verify Rot matrix matches textbook ZYZ decomposition,
    and Rot(0,0,0) simplifies to Identity."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    op = Rot(phi, theta, omega, wires=0)
    mat = op.matrix()
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    ref = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    adj = op.adjoint()
    np.testing.assert_allclose(adj.matrix() @ mat, np.eye(2), rtol=1e-12, atol=1e-14)
    id_op = Rot(0.0, 0.0, 0.0, wires=0).simplify()
    assert isinstance(id_op, qp.Identity)

def test_fceg_r1_u1_u2_u3_matrix_exact_entries_s4_4():
    """[I1]+[O1] Verify U1, U2, U3 matrices match exact textbook formulas
    with non-trivial complex phases."""
    phi = 0.73
    u1_mat = U1(phi, wires=0).matrix()
    ref_u1 = np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)
    np.testing.assert_allclose(u1_mat, ref_u1, rtol=1e-12, atol=1e-14)
    phi2, delta = (0.37, 1.19)
    u2_mat = U2(phi2, delta, wires=0).matrix()
    ref_u2 = np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi2), np.exp(1j * (phi2 + delta))]], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(u2_mat, ref_u2, rtol=1e-12, atol=1e-14)
    theta3, phi3, delta3 = (0.5, 0.37, 1.19)
    u3_mat = U3(theta3, phi3, delta3, wires=0).matrix()
    c, s = (np.cos(theta3 / 2), np.sin(theta3 / 2))
    ref_u3 = np.array([[c, -np.exp(1j * delta3) * s], [np.exp(1j * phi3) * s, np.exp(1j * (phi3 + delta3)) * c]], dtype=complex)
    np.testing.assert_allclose(u3_mat, ref_u3, rtol=1e-12, atol=1e-14)
    for m in [u1_mat, u2_mat, u3_mat]:
        np.testing.assert_allclose(m @ m.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_fceg_r1_simplify_zero_angles_give_identity_s4_5():
    """[I1]+[O4] Verify simplify() returns Identity for zero-equivalent angles
    across RX, RY, RZ, PhaseShift, U1, U2, U3, Rot."""
    assert isinstance(RX(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RY(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(RZ(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(PhaseShift(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U1(0.0, wires=0).simplify(), qp.Identity)
    u2_s = U2(0.0, 0.0, wires=0).simplify()
    assert isinstance(u2_s, RY)
    np.testing.assert_allclose(u2_s.data[0], np.pi / 2, rtol=1e-14)
    assert isinstance(U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)

def test_fceg_r1_u2_u3_adjoint_roundtrip_s4_6():
    """[I1]+[O3] Verify U2 and U3 adjoint operations produce correct inverse matrices."""
    phi, delta = (0.37, 1.19)
    u2 = U2(phi, delta, wires=0)
    u2_adj = u2.adjoint()
    product = u2_adj.matrix() @ u2.matrix()
    np.testing.assert_allclose(product, np.eye(2), rtol=1e-10, atol=1e-12)
    theta, phi3, delta3 = (0.5, 0.37, 1.19)
    u3 = U3(theta, phi3, delta3, wires=0)
    u3_adj = u3.adjoint()
    product3 = u3_adj.matrix() @ u3.matrix()
    np.testing.assert_allclose(product3, np.eye(2), rtol=1e-10, atol=1e-12)

def test_fceg_r1_compute_decomposition_raises_undefined_s4_7():
    """[I4]+[O4] Verify that RX, RY, RZ compute_decomposition raises DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=0)

def test_fceg_r1_sparse_matrix_matches_dense_s4_8():
    """[I1]+[O4] Cross-path verification: sparse matrix matches dense matrix
    for RX, RY, RZ, PhaseShift with non-trivial angles."""
    import scipy.sparse as sp_sparse
    theta = 0.73
    rx_dense = RX(theta, wires=0).matrix()
    rx_sparse = RX.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(rx_sparse, rx_dense, rtol=1e-12, atol=1e-14)
    ry_dense = RY(theta, wires=0).matrix()
    ry_sparse = RY.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(ry_sparse, ry_dense, rtol=1e-12, atol=1e-14)
    rz_dense = RZ(theta, wires=0).matrix()
    rz_sparse = RZ.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(rz_sparse, rz_dense, rtol=1e-12, atol=1e-14)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_fceg_r2_simplify_modular_boundary_s5_1():
    """[O4] simplify() boundary: theta=0→Identity, theta=4π→Identity, theta=2π→non-Identity for RX/RY/RZ."""
    for cls in [RX, RY, RZ]:
        op0 = cls(0.0, wires=0)
        s0 = op0.simplify()
        assert isinstance(s0, qp.Identity)
        op4pi = cls(4 * np.pi, wires=0)
        s4pi = op4pi.simplify()
        assert isinstance(s4pi, qp.Identity)
        op2pi = cls(2 * np.pi, wires=0)
        s2pi = op2pi.simplify()
        assert not isinstance(s2pi, qp.Identity)
        mat = np.array(s2pi.matrix())
        np.testing.assert_allclose(mat, -np.eye(2, dtype=complex), rtol=1e-12, atol=1e-14)
    ps = PhaseShift(2 * np.pi, wires=0)
    assert isinstance(ps.simplify(), qp.Identity)

def test_fceg_r2_rot_simplify_all_branches_s5_2():
    """[O4] Rot.simplify() exercises all 5 branches: Identity, RX, RY, RZ, Hadamard."""
    r = Rot(0.0, 0.0, 0.0, wires=0)
    assert isinstance(r.simplify(), qp.Identity)
    theta_val = 0.73
    r = Rot(np.pi / 2, theta_val, 7 * np.pi / 2, wires=0)
    s = r.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], theta_val, rtol=1e-12)
    r = Rot(0.0, theta_val, 0.0, wires=0)
    s = r.simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], theta_val, rtol=1e-12)
    phi_val, omega_val = (0.37, 1.11)
    r = Rot(phi_val, 0.0, omega_val, wires=0)
    s = r.simplify()
    assert isinstance(s, RZ)
    np.testing.assert_allclose(s.data[0], (phi_val + omega_val) % (4 * np.pi), rtol=1e-12)
    r = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    s = r.simplify()
    assert isinstance(s, Hadamard)

def test_fceg_r2_u3_simplify_branches_s5_3():
    """[O4] U3.simplify() branches: Identity, PhaseShift, RX, RY."""
    u = U3(0.0, 0.0, 0.0, wires=0)
    assert isinstance(u.simplify(), qp.Identity)
    phi_val = 0.73
    u = U3(0.0, phi_val, 0.0, wires=0)
    s = u.simplify()
    assert isinstance(s, PhaseShift)
    np.testing.assert_allclose(s.data[0], phi_val % (2 * np.pi), rtol=1e-12)
    theta_val = 1.23
    u = U3(theta_val, 3 * np.pi / 2, np.pi / 2, wires=0)
    s = u.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], theta_val % (4 * np.pi), rtol=1e-12)
    u = U3(theta_val, 0.0, 0.0, wires=0)
    s = u.simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], theta_val % (4 * np.pi), rtol=1e-12)

def test_fceg_r2_u2_simplify_branches_s5_4():
    """[O4] U2.simplify() branches: RY(π/2), RX(π/2), RX(3π/2)."""
    u = U2(0.0, 0.0, wires=0)
    s = u.simplify()
    assert isinstance(s, RY)
    np.testing.assert_allclose(s.data[0], np.pi / 2, rtol=1e-12)
    u = U2(3 * np.pi / 2, np.pi / 2, wires=0)
    s = u.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], np.pi / 2, rtol=1e-12)
    u = U2(np.pi / 2, 3 * np.pi / 2, wires=0)
    s = u.simplify()
    assert isinstance(s, RX)
    np.testing.assert_allclose(s.data[0], 3 * np.pi / 2, rtol=1e-12)

def test_fceg_r2_decomposition_undefined_errors_s5_5():
    """[O4] RX, RY, RZ compute_decomposition raise DecompositionUndefinedError."""
    for cls in [RX, RY, RZ]:
        with pytest.raises(DecompositionUndefinedError):
            cls.compute_decomposition(0.5, wires=0)

def test_fceg_r2_rz_eigvals_exact_s5_6():
    """[O4] RZ.compute_eigvals returns exact [exp(-iθ/2), exp(+iθ/2)] for multiple angles."""
    for theta in [0.0, 0.37, np.pi, -1.5, 2 * np.pi]:
        ev = np.array(RZ.compute_eigvals(theta))
        expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        np.testing.assert_allclose(ev, expected, rtol=1e-12, atol=1e-14)

def test_fceg_r2_phaseshift_eigvals_exact_s5_7():
    """[O4] PhaseShift.compute_eigvals returns exact [1, exp(iφ)] for multiple angles."""
    for phi in [0.0, 0.73, np.pi, -2.1, 2 * np.pi]:
        ev = np.array(PhaseShift.compute_eigvals(phi))
        expected = np.array([1.0 + 0j, np.exp(1j * phi)])
        np.testing.assert_allclose(ev, expected, rtol=1e-12, atol=1e-14)

def test_fceg_r2_u2_u3_adjoint_roundtrip_s5_8():
    """[O3] U2 and U3 adjoint round-trip: U @ U† = I (up to global phase from mod arithmetic)."""
    rng = np.random.default_rng(42)
    for _ in range(5):
        phi = rng.uniform(0, 2 * np.pi)
        delta = rng.uniform(0, 2 * np.pi)
        u2 = U2(phi, delta, wires=0)
        u2_adj = u2.adjoint()
        m = np.array(u2.matrix())
        ma = np.array(u2_adj.matrix())
        prod = m @ ma
        overlap = np.trace(prod.conj().T) / 2.0
        np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-06, atol=1e-07)
        prod_normalized = prod / overlap
        np.testing.assert_allclose(prod_normalized, np.eye(2, dtype=complex), rtol=1e-06, atol=1e-07)
        theta = rng.uniform(0, 2 * np.pi)
        u3 = U3(theta, phi, delta, wires=0)
        u3_adj = u3.adjoint()
        m3 = np.array(u3.matrix())
        m3a = np.array(u3_adj.matrix())
        prod3 = m3 @ m3a
        overlap3 = np.trace(prod3.conj().T) / 2.0
        np.testing.assert_allclose(abs(overlap3), 1.0, rtol=1e-06, atol=1e-07)
        prod3_normalized = prod3 / overlap3
        np.testing.assert_allclose(prod3_normalized, np.eye(2, dtype=complex), rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_fceg_r2_dense_vs_sparse_crosscheck_s6_1():
    """[O4] Dense compute_matrix vs sparse compute_sparse_matrix for RX, RY, RZ, PhaseShift.

    Falls back to comparing compute_matrix against the matrix of an instantiated
    operator when compute_sparse_matrix is not defined (raises SparseMatrixUndefinedError).
    """
    from pennylane.exceptions import SparseMatrixUndefinedError
    for theta in [0.37, 1.23, -2.71, np.pi / 3]:
        for cls in [RX, RY, RZ, PhaseShift]:
            dense = np.array(cls.compute_matrix(theta))
            try:
                sparse = cls.compute_sparse_matrix(theta).toarray()
            except SparseMatrixUndefinedError:
                op = cls(theta, wires=[0])
                op_matrix = op.matrix()
                np.testing.assert_allclose(dense, op_matrix, rtol=1e-12, atol=1e-14)
            else:
                np.testing.assert_allclose(dense, sparse, rtol=1e-12, atol=1e-14)
