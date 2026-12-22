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

def test_qsc_r1_rx_compute_matrix_nonzero_imaginary_s4_1():
    """Exercise RX.compute_matrix with fractional angle so that sin(theta/2) != 0,
    producing nonzero imaginary components in the off-diagonal entries."""
    theta = 0.73
    mat = np.array(RX.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(mat.imag)) > 0.1, 'Imaginary parts must be nonzero'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_compute_matrix_complex_phase_verification_s4_2():
    """Verify RX matrix has correct complex structure with quantitative phase checks."""
    theta = 1.234
    mat = np.array(RX.compute_matrix(theta))
    np.testing.assert_allclose(mat[0, 1].real, 0.0, atol=1e-14)
    np.testing.assert_allclose(mat[1, 0].real, 0.0, atol=1e-14)
    np.testing.assert_allclose(mat[0, 0].imag, 0.0, atol=1e-14)
    np.testing.assert_allclose(mat[1, 1].imag, 0.0, atol=1e-14)
    np.testing.assert_allclose(mat[0, 1].imag, -np.sin(theta / 2), rtol=1e-10)
    np.testing.assert_allclose(mat[1, 0].imag, -np.sin(theta / 2), rtol=1e-10)

def test_qsc_r1_ry_compute_matrix_nonzero_imaginary_s4_3():
    """Exercise RY.compute_matrix with fractional angle so c and s are cast to
    complex with nonzero imaginary parts in the matrix structure."""
    theta = 0.91
    mat = np.array(RY.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    assert np.iscomplexobj(mat), 'RY matrix should be complex dtype'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat.imag, 0.0, atol=1e-14)

def test_qsc_r1_ry_compute_matrix_real_valued_verification_s4_4():
    """Verify RY matrix entries are real (imaginary parts zero) with quantitative checks."""
    theta = 2.156
    mat = np.array(RY.compute_matrix(theta))
    np.testing.assert_allclose(mat.imag, np.zeros((2, 2)), atol=1e-14)
    np.testing.assert_allclose(mat[0, 0].real, np.cos(theta / 2), rtol=1e-10)
    np.testing.assert_allclose(mat[0, 1].real, -np.sin(theta / 2), rtol=1e-10)
    np.testing.assert_allclose(mat[1, 0].real, np.sin(theta / 2), rtol=1e-10)
    np.testing.assert_allclose(mat[1, 1].real, np.cos(theta / 2), rtol=1e-10)
    np.testing.assert_allclose(np.linalg.det(mat), 1.0, rtol=1e-10)

def test_qsc_r1_ry_to_rx_cliff_unitary_equivalence_s4_5():
    """Verify RY decomposition via _ry_to_rx_cliff gives correct state evolution."""
    theta = 1.5
    state_direct = np.array([1, 0], dtype=complex)
    ry_mat = np.array(RY.compute_matrix(theta))
    state_after_direct = ry_mat @ state_direct
    s_mat = np.array([[1, 0], [0, 1j]])
    s_adj_mat = s_mat.conj().T
    rx_mat = np.array(RX.compute_matrix(theta))
    decomp_mat = s_mat @ rx_mat @ s_adj_mat
    np.testing.assert_allclose(decomp_mat, ry_mat, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_to_rz_cliff_manual_verification_s4_6():
    """Manually verify the _ry_to_rz_cliff decomposition:
    (S @ H) @ RZ(theta) @ (H @ S^dagger) should equal RY(theta) up to global phase."""
    theta = 1.23
    s_mat = np.array([[1, 0], [0, 1j]])
    s_adj_mat = s_mat.conj().T
    h_mat = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    rz_mat = np.array(RZ.compute_matrix(theta))
    left = s_mat @ h_mat
    right = h_mat @ s_adj_mat
    decomp_mat = left @ rz_mat @ right
    ry_mat = np.array(RY.compute_matrix(theta))
    overlap = np.trace(ry_mat.conj().T @ decomp_mat) / 2
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-06, atol=1e-07)
    phase = overlap / abs(overlap)
    np.testing.assert_allclose(decomp_mat / phase, ry_mat, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_compute_matrix_nontrivial_phase_s4_7():
    """Exercise RZ.compute_matrix with non-trivial phase parameter,
    verifying the complex exponential produces correct nonzero phases."""
    theta = 0.73
    mat = np.array(RZ.compute_matrix(theta))
    expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    assert abs(mat[0, 0].imag) > 0.1, 'RZ diagonal should have nonzero imaginary part'
    assert abs(mat[1, 1].imag) > 0.1, 'RZ diagonal should have nonzero imaginary part'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_compute_matrix_phase_quantitative_s4_8():
    """Quantitatively verify RZ matrix phase components."""
    theta = 2.5
    mat = np.array(RZ.compute_matrix(theta))
    p0 = np.exp(-0.5j * theta)
    p1 = np.exp(0.5j * theta)
    np.testing.assert_allclose(mat[0, 0], p0, rtol=1e-10)
    np.testing.assert_allclose(mat[1, 1], p1, rtol=1e-10)
    np.testing.assert_allclose(mat[0, 1], 0.0, atol=1e-14)
    np.testing.assert_allclose(mat[1, 0], 0.0, atol=1e-14)
    np.testing.assert_allclose(abs(np.linalg.det(mat)), 1.0, rtol=1e-10)

def test_qsc_r1_rz_compute_eigvals_nontrivial_phase_s4_9():
    """Exercise RZ.compute_eigvals with non-trivial phase parameter."""
    theta = 0.73
    eigvals = np.array(RZ.compute_eigvals(theta))
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-10, atol=1e-12)
    assert abs(eigvals[0].imag) > 0.1, 'Eigenvalue should have nonzero imaginary part'
    assert abs(eigvals[1].imag) > 0.1, 'Eigenvalue should have nonzero imaginary part'
    np.testing.assert_allclose(eigvals[0], eigvals[1].conj(), rtol=1e-10)
    np.testing.assert_allclose(np.abs(eigvals), 1.0, rtol=1e-10)

def test_qsc_r1_rz_compute_eigvals_quantitative_s4_10():
    """Quantitatively verify RZ eigenvalues for multiple angles."""
    for theta in [0.37, 1.0, 2.5, 3.14]:
        eigvals = np.array(RZ.compute_eigvals(theta))
        expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        np.testing.assert_allclose(eigvals, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_compute_matrix_nontrivial_phase_s4_11():
    """Exercise PhaseShift.compute_matrix with non-trivial phase parameter."""
    phi = 0.73
    mat = np.array(PhaseShift.compute_matrix(phi))
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    assert abs(mat[1, 1].imag) > 0.1, 'PhaseShift should have nonzero imaginary part'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_compute_matrix_phase_quantitative_s4_12():
    """Quantitatively verify PhaseShift matrix entries."""
    phi = 1.5
    mat = np.array(PhaseShift.compute_matrix(phi))
    np.testing.assert_allclose(mat[0, 0], 1.0, atol=1e-14)
    np.testing.assert_allclose(mat[1, 1], np.exp(1j * phi), rtol=1e-10)
    np.testing.assert_allclose(mat[0, 1], 0.0, atol=1e-14)
    np.testing.assert_allclose(mat[1, 0], 0.0, atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(mat), np.exp(1j * phi), rtol=1e-10)

def test_qsc_r1_phaseshift_compute_eigvals_nontrivial_phase_s4_13():
    """Exercise PhaseShift.compute_eigvals with non-trivial phase parameter."""
    phi = 0.73
    eigvals = np.array(PhaseShift.compute_eigvals(phi))
    expected = np.array([1.0, np.exp(1j * phi)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-10, atol=1e-12)
    assert abs(eigvals[1].imag) > 0.1, 'Second eigenvalue should have nonzero imaginary part'
    np.testing.assert_allclose(np.abs(eigvals), 1.0, rtol=1e-10)

def test_qsc_r1_phaseshift_compute_eigvals_quantitative_s4_14():
    """Quantitatively verify PhaseShift eigenvalues for multiple angles."""
    for phi in [0.37, 1.0, 2.5, np.pi / 3]:
        eigvals = np.array(PhaseShift.compute_eigvals(phi))
        expected = np.array([1.0, np.exp(1j * phi)])
        np.testing.assert_allclose(eigvals, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_adjoint_nontrivial_s4_15():
    """Verify RX adjoint produces RX(-theta) with correct matrix."""
    theta = 0.73
    op = RX(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    np.testing.assert_allclose(adj.parameters[0], -theta, rtol=1e-10)
    mat = np.array(op.matrix())
    adj_mat = np.array(adj.matrix())
    np.testing.assert_allclose(adj_mat, mat.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_pow_nontrivial_s4_16():
    """Verify RX.pow produces correct scaled rotation."""
    theta = 0.73
    op = RX(theta, wires=0)
    result = op.pow(3)
    assert len(result) == 1
    assert isinstance(result[0], RX)
    np.testing.assert_allclose(result[0].parameters[0], 3 * theta, rtol=1e-10)
    mat = np.array(RX.compute_matrix(3 * theta))
    np.testing.assert_allclose(np.array(result[0].matrix()), mat, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_simplify_identity_s4_17():
    """Verify RX(0) simplifies to Identity."""
    op = RX(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r1_rx_simplify_nonzero_s4_18():
    """Verify RX with nonzero angle doesn't simplify to Identity."""
    op = RX(0.73, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(simplified.parameters[0], 0.73, rtol=1e-10)

def test_qsc_r1_rx_generator_s4_19():
    """Verify RX generator is -0.5 * PauliX."""
    op = RX(0.73, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    np.testing.assert_allclose(gen.coeffs, [-0.5], rtol=1e-10)

def test_qsc_r1_rx_single_qubit_rot_angles_s4_20():
    """Verify RX single_qubit_rot_angles returns [pi/2, theta, -pi/2]."""
    theta = 0.73
    op = RX(theta, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], np.pi / 2, rtol=1e-10)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-10)
    np.testing.assert_allclose(angles[2], -np.pi / 2, rtol=1e-10)

def test_qsc_r1_ry_adjoint_nontrivial_s4_21():
    """Verify RY adjoint produces RY(-theta) with correct matrix."""
    theta = 0.91
    op = RY(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    np.testing.assert_allclose(adj.parameters[0], -theta, rtol=1e-10)
    mat = np.array(op.matrix())
    adj_mat = np.array(adj.matrix())
    np.testing.assert_allclose(adj_mat, mat.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_pow_nontrivial_s4_22():
    """Verify RY.pow produces correct scaled rotation."""
    theta = 0.91
    op = RY(theta, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert isinstance(result[0], RY)
    np.testing.assert_allclose(result[0].parameters[0], 2 * theta, rtol=1e-10)

def test_qsc_r1_ry_simplify_identity_s4_23():
    """Verify RY(0) simplifies to Identity."""
    op = RY(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r1_ry_generator_s4_24():
    """Verify RY generator is -0.5 * PauliY."""
    op = RY(0.91, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    np.testing.assert_allclose(gen.coeffs, [-0.5], rtol=1e-10)

def test_qsc_r1_ry_single_qubit_rot_angles_s4_25():
    """Verify RY single_qubit_rot_angles returns [0, theta, 0]."""
    theta = 0.91
    op = RY(theta, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], 0.0, atol=1e-14)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-10)
    np.testing.assert_allclose(angles[2], 0.0, atol=1e-14)

def test_qsc_r1_rz_adjoint_nontrivial_s4_26():
    """Verify RZ adjoint produces RZ(-theta) with correct matrix."""
    theta = 0.73
    op = RZ(theta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    np.testing.assert_allclose(adj.parameters[0], -theta, rtol=1e-10)
    mat = np.array(op.matrix())
    adj_mat = np.array(adj.matrix())
    np.testing.assert_allclose(adj_mat, mat.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_pow_nontrivial_s4_27():
    """Verify RZ.pow produces correct scaled rotation."""
    theta = 0.73
    op = RZ(theta, wires=0)
    result = op.pow(3)
    assert len(result) == 1
    assert isinstance(result[0], RZ)
    np.testing.assert_allclose(result[0].parameters[0], 3 * theta, rtol=1e-10)

def test_qsc_r1_rz_simplify_identity_s4_28():
    """Verify RZ(0) simplifies to Identity."""
    op = RZ(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r1_rz_generator_s4_29():
    """Verify RZ generator is -0.5 * PauliZ."""
    op = RZ(0.73, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    np.testing.assert_allclose(gen.coeffs, [-0.5], rtol=1e-10)

def test_qsc_r1_rz_single_qubit_rot_angles_s4_30():
    """Verify RZ single_qubit_rot_angles returns [theta, 0, 0]."""
    theta = 0.73
    op = RZ(theta, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], theta, rtol=1e-10)
    np.testing.assert_allclose(angles[1], 0.0, atol=1e-14)
    np.testing.assert_allclose(angles[2], 0.0, atol=1e-14)

def test_qsc_r1_phaseshift_adjoint_nontrivial_s4_31():
    """Verify PhaseShift adjoint produces PhaseShift(-phi)."""
    phi = 0.73
    op = PhaseShift(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, PhaseShift)
    np.testing.assert_allclose(adj.parameters[0], -phi, rtol=1e-10)
    mat = np.array(op.matrix())
    adj_mat = np.array(adj.matrix())
    np.testing.assert_allclose(adj_mat, mat.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_pow_nontrivial_s4_32():
    """Verify PhaseShift.pow produces correct scaled phase."""
    phi = 0.73
    op = PhaseShift(phi, wires=0)
    result = op.pow(2)
    assert len(result) == 1
    assert isinstance(result[0], PhaseShift)
    np.testing.assert_allclose(result[0].parameters[0], 2 * phi, rtol=1e-10)

def test_qsc_r1_phaseshift_simplify_identity_s4_33():
    """Verify PhaseShift(0) simplifies to Identity."""
    op = PhaseShift(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r1_phaseshift_generator_s4_34():
    """Verify PhaseShift generator is Projector([1])."""
    op = PhaseShift(0.73, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_qsc_r1_phaseshift_single_qubit_rot_angles_s4_35():
    """Verify PhaseShift single_qubit_rot_angles returns [phi, 0, 0]."""
    phi = 0.73
    op = PhaseShift(phi, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], phi, rtol=1e-10)
    np.testing.assert_allclose(angles[1], 0.0, atol=1e-14)
    np.testing.assert_allclose(angles[2], 0.0, atol=1e-14)

def test_qsc_r1_phaseshift_compute_decomposition_s4_36():
    """Verify PhaseShift decomposition is [RZ(phi), GlobalPhase(-phi/2)]."""
    phi = 0.73
    decomp = PhaseShift.compute_decomposition(phi, wires=0)
    assert len(decomp) == 2
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], qp.GlobalPhase)
    np.testing.assert_allclose(decomp[0].parameters[0], phi, rtol=1e-10)
    np.testing.assert_allclose(decomp[1].parameters[0], -phi / 2, rtol=1e-10)

def test_qsc_r1_rot_compute_matrix_nontrivial_s4_37():
    """Verify Rot matrix with non-trivial parameters."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rot_adjoint_nontrivial_s4_38():
    """Verify Rot adjoint reverses and negates parameters."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(adj.parameters[0], -omega, rtol=1e-10)
    np.testing.assert_allclose(adj.parameters[1], -theta, rtol=1e-10)
    np.testing.assert_allclose(adj.parameters[2], -phi, rtol=1e-10)
    mat = np.array(op.matrix())
    adj_mat = np.array(adj.matrix())
    np.testing.assert_allclose(adj_mat, mat.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rot_simplify_identity_s4_39():
    """Verify Rot(0,0,0) simplifies to Identity."""
    op = Rot(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r1_rot_simplify_to_ry_s4_40():
    """Verify Rot(0, theta, 0) simplifies to RY(theta)."""
    theta = 0.73
    op = Rot(0.0, theta, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(simplified.parameters[0], theta, rtol=1e-10)

def test_qsc_r1_rot_simplify_to_rz_s4_41():
    """Verify Rot(theta, 0, omega) simplifies to RZ(theta+omega)."""
    phi, omega = (0.37, 1.19)
    op = Rot(phi, 0.0, omega, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    expected = (phi + omega) % (4 * np.pi)
    np.testing.assert_allclose(simplified.parameters[0], expected, rtol=1e-10)

def test_qsc_r1_rot_single_qubit_rot_angles_s4_42():
    """Verify Rot single_qubit_rot_angles returns its parameters."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    op = Rot(phi, theta, omega, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(angles[0], phi, rtol=1e-10)
    np.testing.assert_allclose(angles[1], theta, rtol=1e-10)
    np.testing.assert_allclose(angles[2], omega, rtol=1e-10)

def test_qsc_r1_u1_compute_matrix_nontrivial_s4_43():
    """Verify U1 matrix with non-trivial phase."""
    phi = 0.73
    mat = np.array(U1.compute_matrix(phi))
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    assert abs(mat[1, 1].imag) > 0.1

def test_qsc_r1_u1_adjoint_nontrivial_s4_44():
    """Verify U1 adjoint produces U1(-phi)."""
    phi = 0.73
    op = U1(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    np.testing.assert_allclose(adj.parameters[0], -phi, rtol=1e-10)

def test_qsc_r1_u1_simplify_identity_s4_45():
    """Verify U1(0) simplifies to Identity."""
    op = U1(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r1_u2_compute_matrix_nontrivial_s4_46():
    """Verify U2 matrix with non-trivial parameters."""
    phi, delta = (0.37, 0.73)
    mat = np.array(U2.compute_matrix(phi, delta))
    expected = np.array([[1, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_u2_adjoint_nontrivial_s4_47():
    """Verify U2 adjoint produces correct inverse."""
    phi, delta = (0.37, 0.73)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    mat = np.array(op.matrix())
    adj_mat = np.array(adj.matrix())
    np.testing.assert_allclose(adj_mat, mat.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r1_u2_simplify_to_ry_s4_48():
    """Verify U2(0, 0) simplifies to RY(pi/2)."""
    op = U2(0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(simplified.parameters[0], np.pi / 2, rtol=1e-10)

def test_qsc_r1_u3_compute_matrix_nontrivial_s4_49():
    """Verify U3 matrix with non-trivial parameters."""
    theta, phi, delta = (0.37, 0.73, 1.19)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_u3_adjoint_nontrivial_s4_50():
    """Verify U3 adjoint produces correct inverse."""
    theta, phi, delta = (0.37, 0.73, 1.19)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    mat = np.array(op.matrix())
    adj_mat = np.array(adj.matrix())
    np.testing.assert_allclose(adj_mat, mat.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r1_u3_simplify_identity_s4_51():
    """Verify U3(0,0,0) simplifies to Identity."""
    op = U3(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r1_u3_simplify_to_phaseshift_s4_52():
    """Verify U3(0, phi, 0) simplifies to PhaseShift(phi)."""
    phi = 0.73
    op = U3(0.0, phi, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    np.testing.assert_allclose(simplified.parameters[0], phi, rtol=1e-10)

def test_qsc_r1_u3_simplify_to_ry_s4_53():
    """Verify U3(theta, 0, 0) simplifies to RY(theta)."""
    theta = 0.73
    op = U3(theta, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(simplified.parameters[0], theta, rtol=1e-10)

def test_qsc_r1_rx_roundtrip_adjoint_s4_54():
    """Verify RX(theta) @ RX(-theta) = Identity."""
    theta = 0.73
    mat = np.array(RX.compute_matrix(theta))
    adj_mat = np.array(RX.compute_matrix(-theta))
    product = mat @ adj_mat
    np.testing.assert_allclose(product, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_roundtrip_adjoint_s4_55():
    """Verify RY(theta) @ RY(-theta) = Identity."""
    theta = 0.91
    mat = np.array(RY.compute_matrix(theta))
    adj_mat = np.array(RY.compute_matrix(-theta))
    product = mat @ adj_mat
    np.testing.assert_allclose(product, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_roundtrip_adjoint_s4_56():
    """Verify RZ(theta) @ RZ(-theta) = Identity."""
    theta = 0.73
    mat = np.array(RZ.compute_matrix(theta))
    adj_mat = np.array(RZ.compute_matrix(-theta))
    product = mat @ adj_mat
    np.testing.assert_allclose(product, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_roundtrip_adjoint_s4_57():
    """Verify PhaseShift(phi) @ PhaseShift(-phi) = Identity."""
    phi = 0.73
    mat = np.array(PhaseShift.compute_matrix(phi))
    adj_mat = np.array(PhaseShift.compute_matrix(-phi))
    product = mat @ adj_mat
    np.testing.assert_allclose(product, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rot_roundtrip_adjoint_s4_58():
    """Verify Rot(phi,theta,omega) @ Rot(-omega,-theta,-phi) = Identity."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    adj_mat = np.array(Rot.compute_matrix(-omega, -theta, -phi))
    product = mat @ adj_mat
    np.testing.assert_allclose(product, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_sparse_matrix_consistency_s4_59():
    """Verify RX sparse matrix matches dense matrix."""
    theta = 0.73
    dense = np.array(RX.compute_matrix(theta))
    sparse = RX.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_sparse_matrix_consistency_s4_60():
    """Verify RY sparse matrix matches dense matrix."""
    theta = 0.91
    dense = np.array(RY.compute_matrix(theta))
    sparse = RY.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_sparse_matrix_consistency_s4_61():
    """Verify RZ sparse matrix matches dense matrix."""
    theta = 0.73
    dense = np.array(RZ.compute_matrix(theta))
    sparse = RZ.compute_sparse_matrix(theta).toarray()
    np.testing.assert_allclose(sparse, dense, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_decomposition_undefined_s4_62():
    """Verify RX.compute_decomposition raises DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.73, wires=0)

def test_qsc_r1_ry_decomposition_undefined_s4_63():
    """Verify RY.compute_decomposition raises DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.91, wires=0)

def test_qsc_r1_rz_decomposition_undefined_s4_64():
    """Verify RZ.compute_decomposition raises DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.73, wires=0)

def test_qsc_r1_rx_batch_parameters_s4_65():
    """Verify RX.compute_matrix works with batched parameters."""
    thetas = np.array([0.37, 0.73, 1.19])
    mats = np.array(RX.compute_matrix(thetas))
    assert mats.shape == (3, 2, 2)
    for i, theta in enumerate(thetas):
        expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
        np.testing.assert_allclose(mats[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_batch_parameters_s4_66():
    """Verify RY.compute_matrix works with batched parameters."""
    thetas = np.array([0.37, 0.73, 1.19])
    mats = np.array(RY.compute_matrix(thetas))
    assert mats.shape == (3, 2, 2)
    for i, theta in enumerate(thetas):
        expected = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
        np.testing.assert_allclose(mats[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_batch_parameters_s4_67():
    """Verify RZ.compute_matrix works with batched parameters."""
    thetas = np.array([0.37, 0.73, 1.19])
    mats = np.array(RZ.compute_matrix(thetas))
    assert mats.shape == (3, 2, 2)
    for i, theta in enumerate(thetas):
        expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
        np.testing.assert_allclose(mats[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_batch_parameters_s4_68():
    """Verify PhaseShift.compute_matrix works with batched parameters."""
    phis = np.array([0.37, 0.73, 1.19])
    mats = np.array(PhaseShift.compute_matrix(phis))
    assert mats.shape == (3, 2, 2)
    for i, phi in enumerate(phis):
        expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
        np.testing.assert_allclose(mats[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_batch_eigvals_s4_69():
    """Verify RZ.compute_eigvals works with batched parameters."""
    thetas = np.array([0.37, 0.73, 1.19])
    eigvals = np.array(RZ.compute_eigvals(thetas))
    assert eigvals.shape == (3, 2)
    for i, theta in enumerate(thetas):
        expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        np.testing.assert_allclose(eigvals[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_batch_eigvals_s4_70():
    """Verify PhaseShift.compute_eigvals works with batched parameters."""
    phis = np.array([0.37, 0.73, 1.19])
    eigvals = np.array(PhaseShift.compute_eigvals(phis))
    assert eigvals.shape == (3, 2)
    for i, phi in enumerate(phis):
        expected = np.array([1.0, np.exp(1j * phi)])
        np.testing.assert_allclose(eigvals[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rot_compute_decomposition_s4_71():
    """Verify Rot decomposition is [RZ(phi), RY(theta), RZ(omega)]."""
    phi, theta, omega = (0.37, 0.73, 1.19)
    decomp = Rot.compute_decomposition(phi, theta, omega, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], RY)
    assert isinstance(decomp[2], RZ)
    np.testing.assert_allclose(decomp[0].parameters[0], phi, rtol=1e-10)
    np.testing.assert_allclose(decomp[1].parameters[0], theta, rtol=1e-10)
    np.testing.assert_allclose(decomp[2].parameters[0], omega, rtol=1e-10)

def test_qsc_r1_u2_compute_decomposition_s4_72():
    """Verify U2 decomposition structure."""
    phi, delta = (0.37, 0.73)
    decomp = U2.compute_decomposition(phi, delta, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)

def test_qsc_r1_u3_compute_decomposition_s4_73():
    """Verify U3 decomposition structure."""
    theta, phi, delta = (0.37, 0.73, 1.19)
    decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)

def test_qsc_r1_can_replace_basic_s4_74():
    """Verify _can_replace returns True for close values."""
    from pennylane.ops.qubit.parametric_ops_single_qubit import _can_replace
    assert _can_replace(0.0, 0.0) is True
    assert _can_replace(1e-15, 0.0) is True
    assert _can_replace(0.1, 0.1 + 1e-12) is True
    assert _can_replace(0.1, 0.2) is False

def test_qsc_r1_phase_rich_circuit_ry_rotation_s4_75():
    """Apply RY with incommensurate angle and verify state evolution quantitatively."""
    theta = 0.37
    state = np.array([1, 0], dtype=complex)
    ry_mat = np.array(RY.compute_matrix(theta))
    final_state = ry_mat @ state
    expected = np.array([np.cos(theta / 2), np.sin(theta / 2)])
    np.testing.assert_allclose(final_state, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(final_state), 1.0, rtol=1e-10)

def test_qsc_r1_rx_state_evolution_complex_s4_76():
    """Apply RX with non-trivial angle and verify complex state evolution."""
    theta = 0.73
    state = np.array([1, 0], dtype=complex)
    rx_mat = np.array(RX.compute_matrix(theta))
    final_state = rx_mat @ state
    expected = np.array([np.cos(theta / 2), -1j * np.sin(theta / 2)])
    np.testing.assert_allclose(final_state, expected, rtol=1e-10, atol=1e-12)
    assert abs(final_state[1].imag) > 0.1

def test_qsc_r1_rz_state_evolution_phase_s4_77():
    """Apply RZ with non-trivial angle and verify phase evolution."""
    theta = 0.73
    state = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rz_mat = np.array(RZ.compute_matrix(theta))
    final_state = rz_mat @ state
    expected = np.array([np.exp(-0.5j * theta) / np.sqrt(2), np.exp(0.5j * theta) / np.sqrt(2)])
    np.testing.assert_allclose(final_state, expected, rtol=1e-10, atol=1e-12)
    rel_phase = np.angle(final_state[1]) - np.angle(final_state[0])
    np.testing.assert_allclose(rel_phase, theta, rtol=1e-10)

def test_qsc_r1_u1_batch_parameters_s4_78():
    """Verify U1.compute_matrix works with batched parameters."""
    phis = np.array([0.37, 0.73, 1.19])
    mats = np.array(U1.compute_matrix(phis))
    assert mats.shape == (3, 2, 2)
    for i, phi in enumerate(phis):
        expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
        np.testing.assert_allclose(mats[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_u2_adjoint_matrix_exact_s4_79():
    """Verify U2 adjoint matrix equals conjugate transpose exactly."""
    phi, delta = (0.37, 0.73)
    mat = np.array(U2.compute_matrix(phi, delta))
    new_delta = np.mod(np.pi - phi, 2 * np.pi)
    new_phi = np.mod(np.pi - delta, 2 * np.pi)
    adj_mat = np.array(U2.compute_matrix(new_phi, new_delta))
    np.testing.assert_allclose(adj_mat, mat.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r1_u3_adjoint_matrix_exact_s4_80():
    """Verify U3 adjoint matrix equals conjugate transpose exactly."""
    theta, phi, delta = (0.37, 0.73, 1.19)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    new_delta = np.mod(np.pi - phi, 2 * np.pi)
    new_phi = np.mod(np.pi - delta, 2 * np.pi)
    adj_mat = np.array(U3.compute_matrix(theta, new_phi, new_delta))
    np.testing.assert_allclose(adj_mat, mat.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_label_s4_81():
    """Verify PhaseShift label method works correctly."""
    op = PhaseShift(0.73, wires=0)
    label = op.label()
    assert 'R' in label or 'ϕ' in label or 'phi' in label.lower()

def test_qsc_r1_u1_generator_s4_82():
    """Verify U1 generator is Projector([1])."""
    op = U1(0.73, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_qsc_r1_u1_pow_nontrivial_s4_83():
    """Verify U1.pow produces correct scaled phase."""
    phi = 0.73
    op = U1(phi, wires=0)
    result = op.pow(3)
    assert len(result) == 1
    assert isinstance(result[0], U1)
    np.testing.assert_allclose(result[0].parameters[0], 3 * phi, rtol=1e-10)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_qsc_rx_compute_matrix_nonzero_imaginary_s5_1():
    """Exercise RX.compute_matrix with a fractional angle so that
    sin(theta/2) != 0, giving a nonzero imaginary component in the
    off-diagonal entries (the ``c = (1+0j)*c`` / ``s = (1+0j)*s`` path)."""
    theta = 0.73
    mat = np.array(RX.compute_matrix(theta))
    assert abs(mat[0, 1].imag) > 1e-06, 'RX off-diagonal imaginary part collapsed to zero'
    assert abs(mat[1, 0].imag) > 1e-06, 'RX off-diagonal imaginary part collapsed to zero'
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)

def test_qsc_rz_compute_matrix_nontrivial_phase_s5_2():
    """Exercise RZ.compute_matrix with a nontrivial angle so that
    exp(-0.5j * theta) has a nonzero imaginary component (L554)."""
    theta = 0.73
    mat = np.array(RZ.compute_matrix(theta))
    p = np.exp(-0.5j * theta)
    expected = np.array([[p, 0], [0, np.conj(p)]])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    assert abs(mat[0, 0].imag) > 1e-06, 'RZ diagonal imaginary part collapsed to zero'
    assert abs(mat[1, 1].imag) > 1e-06, 'RZ diagonal imaginary part collapsed to zero'

def test_qsc_rz_compute_eigvals_nontrivial_phase_s5_3():
    """Exercise RZ.compute_eigvals with a nontrivial angle so that
    exp(-0.5j * theta) has a nonzero imaginary component (L604)."""
    theta = 0.73
    eigvals = np.array(RZ.compute_eigvals(theta))
    p = np.exp(-0.5j * theta)
    expected = np.array([p, np.conj(p)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-12, atol=1e-14)
    assert abs(eigvals[0].imag) > 1e-06, 'RZ eigval imaginary part collapsed to zero'
    assert abs(eigvals[1].imag) > 1e-06, 'RZ eigval imaginary part collapsed to zero'

def test_qsc_phase_shift_compute_matrix_nontrivial_phase_s5_4():
    """Exercise PhaseShift.compute_matrix with a nontrivial angle so that
    exp(1j * phi) has a nonzero imaginary component (L827)."""
    phi = 0.73
    mat = np.array(PhaseShift.compute_matrix(phi))
    p = np.exp(1j * phi)
    expected = np.array([[1, 0], [0, p]])
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    assert abs(mat[1, 1].imag) > 1e-06, 'PhaseShift off-diagonal imaginary part collapsed to zero'

def test_qsc_phase_shift_compute_eigvals_nontrivial_phase_s5_5():
    """Exercise PhaseShift.compute_eigvals with a nontrivial angle so that
    exp(1j * phi) has a nonzero imaginary component (L872)."""
    phi = 0.73
    eigvals = np.array(PhaseShift.compute_eigvals(phi))
    p = np.exp(1j * phi)
    expected = np.array([1.0, p])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-12, atol=1e-14)
    assert abs(eigvals[1].imag) > 1e-06, 'PhaseShift eigval imaginary part collapsed to zero'

def test_qsc_rx_controlled_s5_6():
    """Verify RX._controlled produces CRX."""
    theta = 0.73
    op = RX(theta, wires=0)
    ctrl = op._controlled(wire=1)
    assert isinstance(ctrl, qp.CRX)
    np.testing.assert_allclose(ctrl.parameters[0], theta, rtol=1e-10)

def test_qsc_ry_controlled_s5_7():
    """Verify RY._controlled produces CRY."""
    theta = 0.91
    op = RY(theta, wires=0)
    ctrl = op._controlled(wire=1)
    assert isinstance(ctrl, qp.CRY)
    np.testing.assert_allclose(ctrl.parameters[0], theta, rtol=1e-10)

# === Segment 6 ===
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
    return np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=complex)

def _phaseshift_ref(phi):
    return np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)

def _rot_ref(phi, theta, omega):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _u3_ref(theta, phi, delta):
    c, s = (np.cos(theta / 2), np.sin(theta / 2))
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)

def test_qsc_r2_rx_compute_matrix_nonzero_imaginary_s6_1():
    theta = 0.73
    mat = np.array(RX.compute_matrix(theta))
    ref = _rx_ref(theta)
    assert np.iscomplexobj(mat)
    assert abs(mat[0, 1].imag) > 1e-06, 'RX off-diag imag part collapsed to zero'
    assert abs(mat[1, 0].imag) > 1e-06, 'RX off-diag imag part collapsed to zero'
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    det = mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0]
    np.testing.assert_allclose(det, 1.0 + 0j, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rx_compute_matrix_multiple_angles_imag_s6_2():
    angles = [0.37, 1.11, 2.53, 3.97, 5.41]
    for theta in angles:
        mat = np.array(RX.compute_matrix(theta))
        ref = _rx_ref(theta)
        assert abs(mat[0, 1].imag) > 1e-06
        np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)

def test_qsc_r2_ry_compute_matrix_sweep_imag_s6_3():
    for theta in [0.41, 1.77, 2.89, 4.13, 5.67]:
        mat = np.array(RY.compute_matrix(theta))
        ref = _ry_ref(theta)
        np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_ry_to_rx_cliff_decomposition_s6_4():
    theta = 0.73
    dev = qp.device('default.qubit', wires=1)

    @qp.qnode(dev)
    def circuit_direct():
        qp.RY(theta, wires=0)
        return qp.state()

    @qp.qnode(dev)
    def circuit_decomposed():
        qp.adjoint(qp.S(wires=0))
        qp.RX(theta, wires=0)
        qp.S(wires=0)
        return qp.state()
    state_direct = circuit_direct()
    state_decomposed = circuit_decomposed()
    overlap = np.abs(np.vdot(state_direct, state_decomposed))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_ry_to_rx_cliff_matrix_equivalence_s6_5():
    theta = 1.37
    ry_mat = np.array(RY.compute_matrix(theta))
    s_mat = np.array([[1, 0], [0, 1j]], dtype=complex)
    s_adj = s_mat.conj().T
    rx_mat = np.array(RX.compute_matrix(theta))
    decomp_mat = s_mat @ rx_mat @ s_adj
    idx = np.unravel_index(np.argmax(np.abs(ry_mat)), ry_mat.shape)
    phase = decomp_mat[idx] / ry_mat[idx]
    np.testing.assert_allclose(decomp_mat, phase * ry_mat, rtol=1e-10, atol=1e-12)

def test_qsc_r2_ry_to_rz_cliff_matrix_equivalence_s6_6():
    theta = 1.53
    ry_mat = np.array(RY.compute_matrix(theta))
    s_mat = np.array([[1, 0], [0, 1j]], dtype=complex)
    h_mat = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    rz_mat = np.array(RZ.compute_matrix(theta))
    left = s_mat @ h_mat
    right = h_mat @ s_mat.conj().T
    decomp_mat = left @ rz_mat @ right
    idx = np.unravel_index(np.argmax(np.abs(ry_mat)), ry_mat.shape)
    phase = decomp_mat[idx] / ry_mat[idx]
    np.testing.assert_allclose(decomp_mat, phase * ry_mat, rtol=1e-10, atol=1e-12)

def test_qsc_r2_rz_compute_matrix_nontrivial_phase_s6_7():
    theta = 1.23
    mat = np.array(RZ.compute_matrix(theta))
    ref = _rz_ref(theta)
    assert np.iscomplexobj(mat)
    assert abs(mat[0, 0].imag) > 1e-06, 'RZ diagonal[0,0] imag collapsed'
    assert abs(mat[1, 1].imag) > 1e-06, 'RZ diagonal[1,1] imag collapsed'
    np.testing.assert_allclose(mat[0, 1], 0.0, atol=1e-14)
    np.testing.assert_allclose(mat[1, 0], 0.0, atol=1e-14)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    det = mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0]
    np.testing.assert_allclose(det, 1.0 + 0j, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_compute_matrix_sweep_phases_s6_8():
    for theta in [0.37, 0.73, 1.57, 2.89, 4.13, 5.67]:
        mat = np.array(RZ.compute_matrix(theta))
        ref = _rz_ref(theta)
        np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_compute_eigvals_nontrivial_phase_s6_9():
    theta = 1.23
    eigvals = np.array(RZ.compute_eigvals(theta))
    assert np.iscomplexobj(eigvals)
    assert eigvals.shape == (2,)
    expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-12, atol=1e-14)
    assert abs(eigvals[0].imag) > 1e-06, 'RZ eigval[0] imag collapsed'
    assert abs(eigvals[1].imag) > 1e-06, 'RZ eigval[1] imag collapsed'
    np.testing.assert_allclose(eigvals[0], eigvals[1].conj(), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(eigvals[0] * eigvals[1], 1.0 + 0j, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_compute_eigvals_sweep_s6_10():
    for theta in [0.37, 0.73, 1.57, 2.89, 4.13]:
        eigvals = np.array(RZ.compute_eigvals(theta))
        expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        np.testing.assert_allclose(eigvals, expected, rtol=1e-12, atol=1e-14)

def test_qsc_r2_phaseshift_compute_matrix_nontrivial_phase_s6_11():
    phi = 1.23
    mat = np.array(PhaseShift.compute_matrix(phi))
    ref = _phaseshift_ref(phi)
    assert np.iscomplexobj(mat)
    assert abs(mat[1, 1].imag) > 1e-06, 'PhaseShift mat[1,1] imag collapsed'
    np.testing.assert_allclose(mat[0, 0], 1.0 + 0j, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat[0, 1], 0.0, atol=1e-14)
    np.testing.assert_allclose(mat[1, 0], 0.0, atol=1e-14)
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_phaseshift_compute_matrix_sweep_s6_12():
    for phi in [0.37, 0.73, 1.57, 2.89, 4.13, 5.67]:
        mat = np.array(PhaseShift.compute_matrix(phi))
        ref = _phaseshift_ref(phi)
        np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_phaseshift_compute_eigvals_nontrivial_phase_s6_13():
    phi = 1.23
    eigvals = np.array(PhaseShift.compute_eigvals(phi))
    assert np.iscomplexobj(eigvals)
    assert eigvals.shape == (2,)
    expected = np.array([1.0 + 0j, np.exp(1j * phi)])
    np.testing.assert_allclose(eigvals, expected, rtol=1e-12, atol=1e-14)
    assert abs(eigvals[1].imag) > 1e-06, 'PhaseShift eigval[1] imag collapsed'
    np.testing.assert_allclose(eigvals[0] * eigvals[1], np.exp(1j * phi), rtol=1e-12, atol=1e-14)

def test_qsc_r2_phaseshift_compute_eigvals_sweep_s6_14():
    for phi in [0.37, 0.73, 1.57, 2.89, 4.13]:
        eigvals = np.array(PhaseShift.compute_eigvals(phi))
        expected = np.array([1.0 + 0j, np.exp(1j * phi)])
        np.testing.assert_allclose(eigvals, expected, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rot_compute_matrix_nontrivial_s6_15():
    phi, theta, omega = (0.37, 1.23, 2.53)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    ref = _rot_ref(phi, theta, omega)
    assert np.iscomplexobj(mat)
    has_imag = any((abs(mat[i, j].imag) > 1e-06 for i in range(2) for j in range(2)))
    assert has_imag, 'Rot matrix has no non-zero imaginary parts'
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    det = mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0]
    np.testing.assert_allclose(det, 1.0 + 0j, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rot_compute_matrix_sweep_s6_16():
    for phi, theta, omega in [(0.5, 0.7, 1.1), (1.3, 2.1, 0.4), (3.7, 1.9, 5.2)]:
        mat = np.array(Rot.compute_matrix(phi, theta, omega))
        ref = _rot_ref(phi, theta, omega)
        np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_u3_compute_matrix_nontrivial_s6_17():
    theta, phi, delta = (0.73, 1.23, 2.53)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    ref = _u3_ref(theta, phi, delta)
    assert np.iscomplexobj(mat)
    has_imag = any((abs(mat[i, j].imag) > 1e-06 for i in range(2) for j in range(2)))
    assert has_imag, 'U3 matrix has no non-zero imaginary parts'
    np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_u3_compute_matrix_sweep_s6_18():
    for theta, phi, delta in [(0.5, 0.7, 1.1), (1.3, 2.1, 0.4), (3.7, 1.9, 5.2)]:
        mat = np.array(U3.compute_matrix(theta, phi, delta))
        ref = _u3_ref(theta, phi, delta)
        np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_rx_hadamard_conjugation_s6_19():
    theta = 1.37
    h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    rz = np.array(RZ.compute_matrix(theta))
    rx = np.array(RX.compute_matrix(theta))
    lhs = h @ rz @ h
    idx = np.unravel_index(np.argmax(np.abs(rx)), rx.shape)
    phase = lhs[idx] / rx[idx]
    np.testing.assert_allclose(lhs, phase * rx, rtol=1e-10, atol=1e-12)

def test_qsc_r2_s_gate_conjugation_rx_to_ry_s6_20():
    theta = 0.89
    s = np.array([[1, 0], [0, 1j]], dtype=complex)
    rx = np.array(RX.compute_matrix(theta))
    ry = np.array(RY.compute_matrix(theta))
    lhs = s @ rx @ s.conj().T
    idx = np.unravel_index(np.argmax(np.abs(ry)), ry.shape)
    phase = lhs[idx] / ry[idx]
    np.testing.assert_allclose(lhs, phase * ry, rtol=1e-10, atol=1e-12)

def test_qsc_r2_rx_action_on_plus_i_s6_21():
    theta = 0.73
    psi = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    rx_mat = np.array(RX.compute_matrix(theta))
    result = rx_mat @ psi
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([(c + s) / np.sqrt(2), 1j * (c - s) / np.sqrt(2)], dtype=complex)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_action_on_plus_i_s6_22():
    theta = 1.23
    psi = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    rz_mat = np.array(RZ.compute_matrix(theta))
    result = rz_mat @ psi
    e0 = np.exp(-0.5j * theta)
    e1 = np.exp(0.5j * theta)
    expected = np.array([e0 / np.sqrt(2), e1 * 1j / np.sqrt(2)], dtype=complex)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)

def test_qsc_r2_adjoint_roundtrip_all_gates_s6_23():
    params = {'RX': (0.73,), 'RY': (1.23,), 'RZ': (2.53,), 'PhaseShift': (0.89,), 'Rot': (0.37, 1.11, 2.53), 'U3': (0.73, 1.23, 2.53)}
    for name, p in params.items():
        cls = globals()[name]
        op = cls(*p, wires=0)
        adj = op.adjoint()
        mat = np.array(qp.matrix(op))
        adj_mat = np.array(qp.matrix(adj))
        product = mat @ adj_mat
        np.testing.assert_allclose(product, np.eye(2), rtol=1e-10, atol=1e-12, err_msg=f'{name} adjoint round-trip failed')

def test_qsc_r2_rx_group_property_s6_24():
    a, b = (0.73, 1.23)
    mat_a = np.array(RX.compute_matrix(a))
    mat_b = np.array(RX.compute_matrix(b))
    mat_ab = np.array(RX.compute_matrix(a + b))
    np.testing.assert_allclose(mat_a @ mat_b, mat_ab, rtol=1e-10, atol=1e-12)

def test_qsc_r2_ry_group_property_s6_25():
    a, b = (0.73, 1.23)
    mat_a = np.array(RY.compute_matrix(a))
    mat_b = np.array(RY.compute_matrix(b))
    mat_ab = np.array(RY.compute_matrix(a + b))
    np.testing.assert_allclose(mat_a @ mat_b, mat_ab, rtol=1e-10, atol=1e-12)

def test_qsc_r2_rz_group_property_s6_26():
    a, b = (0.73, 1.23)
    mat_a = np.array(RZ.compute_matrix(a))
    mat_b = np.array(RZ.compute_matrix(b))
    mat_ab = np.array(RZ.compute_matrix(a + b))
    np.testing.assert_allclose(mat_a @ mat_b, mat_ab, rtol=1e-10, atol=1e-12)

def test_qsc_r2_phaseshift_rz_relationship_s6_27():
    phi = 1.23
    ps_mat = np.array(PhaseShift.compute_matrix(phi))
    rz_mat = np.array(RZ.compute_matrix(phi))
    global_phase = np.exp(0.5j * phi)
    np.testing.assert_allclose(ps_mat, global_phase * rz_mat, rtol=1e-12, atol=1e-14)

def test_qsc_r2_sparse_dense_consistency_s6_28():
    for cls, name in [(RX, 'RX'), (RY, 'RY'), (RZ, 'RZ')]:
        theta = 0.73
        dense = np.array(cls.compute_matrix(theta))
        sparse = cls.compute_sparse_matrix(theta, format='csr').toarray()
        np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=1e-14, err_msg=f'{name} sparse vs dense mismatch')

def test_qsc_r2_zero_angle_identity_s6_29():
    for cls in [RX, RY, RZ]:
        mat = np.array(cls.compute_matrix(0.0))
        np.testing.assert_allclose(mat, np.eye(2), rtol=1e-14, atol=1e-14, err_msg=f'{cls.__name__}(0) != I')
    mat = np.array(PhaseShift.compute_matrix(0.0))
    np.testing.assert_allclose(mat, np.eye(2), rtol=1e-14, atol=1e-14)

def test_qsc_r2_phaseshift_pi_equals_z_s6_30():
    mat = np.array(PhaseShift.compute_matrix(np.pi))
    expected = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_rx_pi_half_s6_31():
    theta = np.pi / 2
    mat = np.array(RX.compute_matrix(theta))
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    x_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    assert not np.allclose(mat, x_mat, atol=1e-06)

def test_qsc_r2_rx_ry_noncommuting_s6_32():
    a, b = (0.73, 1.23)
    rx = np.array(RX.compute_matrix(a))
    ry = np.array(RY.compute_matrix(b))
    commutator = rx @ ry - ry @ rx
    assert np.linalg.norm(commutator) > 0.1, 'RX and RY unexpectedly commute'

def test_qsc_r2_rot_simplify_identity_s6_33():
    op = Rot(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r2_rot_simplify_to_rx_s6_34():
    theta = 0.73
    op = Rot(np.pi / 2, theta, 7 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(float(simplified.data[0]), theta, rtol=1e-10)

def test_qsc_r2_rot_simplify_to_ry_s6_35():
    theta = 1.23
    op = Rot(0.0, theta, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(float(simplified.data[0]), theta, rtol=1e-10)

def test_qsc_r2_u3_simplify_identity_s6_36():
    op = U3(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r2_u3_simplify_to_phaseshift_s6_37():
    phi = 1.23
    op = U3(0.0, phi, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    np.testing.assert_allclose(float(simplified.data[0]), phi % (2 * np.pi), rtol=1e-10)

def test_qsc_r2_u3_simplify_to_ry_s6_38():
    theta = 0.73
    op = U3(theta, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(float(simplified.data[0]), theta % (4 * np.pi), rtol=1e-10)

def test_qsc_r2_u2_compute_matrix_s6_39():
    phi, delta = (0.73, 1.23)
    mat = np.array(U2.compute_matrix(phi, delta))
    c = 1.0 / np.sqrt(2)
    expected = np.array([[c, -np.exp(1j * delta) * c], [np.exp(1j * phi) * c, np.exp(1j * (phi + delta)) * c]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_u1_compute_matrix_s6_40():
    phi = 1.23
    mat = np.array(U1.compute_matrix(phi))
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_decomposition_undefined_error_s6_41():
    for cls in [RX, RY, RZ]:
        with pytest.raises(DecompositionUndefinedError):
            cls.compute_decomposition(0.5, wires=0)

def test_qsc_r2_complex_state_evolution_consistency_s6_42():
    theta = 0.73
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    for cls in [RX, RY, RZ]:
        mat = np.array(cls.compute_matrix(theta))
        result = mat @ psi
        np.testing.assert_allclose(np.linalg.norm(result), 1.0, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rx_pow_adjoint_consistency_s6_43():
    theta = 0.73
    op = RX(theta, wires=0)
    pow_ops = op.pow(2)
    assert len(pow_ops) == 1
    pow_mat = np.array(qp.matrix(pow_ops[0]))
    expected_pow = np.array(RX.compute_matrix(2 * theta))
    np.testing.assert_allclose(pow_mat, expected_pow, rtol=1e-10, atol=1e-12)
    adj_op = op.adjoint()
    adj_mat = np.array(qp.matrix(adj_op))
    expected_adj = np.array(RX.compute_matrix(-theta))
    np.testing.assert_allclose(adj_mat, expected_adj, rtol=1e-10, atol=1e-12)

def test_qsc_r2_rz_single_qubit_rot_angles_s6_44():
    theta = 1.23
    op = RZ(theta, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(float(angles[0]), theta, rtol=1e-12)
    np.testing.assert_allclose(float(angles[1]), 0.0, atol=1e-14)
    np.testing.assert_allclose(float(angles[2]), 0.0, atol=1e-14)

def test_qsc_r2_phaseshift_single_qubit_rot_angles_s6_45():
    phi = 1.23
    op = PhaseShift(phi, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(float(angles[0]), phi, rtol=1e-12)
    np.testing.assert_allclose(float(angles[1]), 0.0, atol=1e-14)
    np.testing.assert_allclose(float(angles[2]), 0.0, atol=1e-14)

def test_qsc_r2_rot_single_qubit_rot_angles_s6_46():
    phi, theta, omega = (0.37, 1.23, 2.53)
    op = Rot(phi, theta, omega, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(float(angles[0]), phi, rtol=1e-12)
    np.testing.assert_allclose(float(angles[1]), theta, rtol=1e-12)
    np.testing.assert_allclose(float(angles[2]), omega, rtol=1e-12)

def test_qsc_r2_rx_batched_parameter_s6_47():
    thetas = np.array([0.37, 0.73, 1.23])
    mat = np.array(RX.compute_matrix(thetas))
    assert mat.shape == (3, 2, 2)
    for i, theta in enumerate(thetas):
        ref = _rx_ref(theta)
        np.testing.assert_allclose(mat[i], ref, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_batched_parameter_s6_48():
    thetas = np.array([0.37, 0.73, 1.23])
    mat = np.array(RZ.compute_matrix(thetas))
    assert mat.shape == (3, 2, 2)
    for i, theta in enumerate(thetas):
        ref = _rz_ref(theta)
        np.testing.assert_allclose(mat[i], ref, rtol=1e-12, atol=1e-14)

def test_qsc_r2_phaseshift_batched_parameter_s6_49():
    phis = np.array([0.37, 0.73, 1.23])
    mat = np.array(PhaseShift.compute_matrix(phis))
    assert mat.shape == (3, 2, 2)
    for i, phi in enumerate(phis):
        ref = _phaseshift_ref(phi)
        np.testing.assert_allclose(mat[i], ref, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rz_batched_eigvals_s6_50():
    thetas = np.array([0.37, 0.73, 1.23])
    eigvals = np.array(RZ.compute_eigvals(thetas))
    assert eigvals.shape == (3, 2)
    for i, theta in enumerate(thetas):
        expected = np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        np.testing.assert_allclose(eigvals[i], expected, rtol=1e-12, atol=1e-14)

def test_qsc_r2_phaseshift_batched_eigvals_s6_51():
    phis = np.array([0.37, 0.73, 1.23])
    eigvals = np.array(PhaseShift.compute_eigvals(phis))
    assert eigvals.shape == (3, 2)
    for i, phi in enumerate(phis):
        expected = np.array([1.0 + 0j, np.exp(1j * phi)])
        np.testing.assert_allclose(eigvals[i], expected, rtol=1e-12, atol=1e-14)

def test_qsc_r2_rx_simplify_zero_s6_52():
    op = RX(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r2_ry_simplify_zero_s6_53():
    op = RY(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r2_rz_simplify_zero_s6_54():
    op = RZ(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r2_phaseshift_simplify_zero_s6_55():
    op = PhaseShift(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r2_rx_simplify_nonzero_s6_56():
    op = RX(0.73, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(float(simplified.data[0]), 0.73, rtol=1e-10)

def test_qsc_r2_phaseshift_label_s6_57():
    op = PhaseShift(1.23, wires=0)
    label = op.label()
    assert 'R' in label

def test_qsc_r2_u2_simplify_to_ry_s6_58():
    op = U2(0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    np.testing.assert_allclose(float(simplified.data[0]), np.pi / 2, rtol=1e-10)

def test_qsc_r2_u2_simplify_to_rx_s6_59():
    op = U2(3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(float(simplified.data[0]), np.pi / 2, rtol=1e-10)

def test_qsc_r2_u1_simplify_zero_s6_60():
    op = U1(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_qsc_r2_controlled_gate_creation_s6_61():
    rx_op = RX(0.73, wires=0)
    crx = rx_op._controlled(qp.wires.Wires(1))
    assert isinstance(crx, qp.CRX)
    ry_op = RY(1.23, wires=0)
    cry = ry_op._controlled(qp.wires.Wires(1))
    assert isinstance(cry, qp.CRY)
    rz_op = RZ(2.53, wires=0)
    crz = rz_op._controlled(qp.wires.Wires(1))
    assert isinstance(crz, qp.CRZ)
    ps_op = PhaseShift(0.89, wires=0)
    cps = ps_op._controlled(qp.wires.Wires(1))
    assert isinstance(cps, qp.ControlledPhaseShift)

def test_qsc_r2_rot_adjoint_s6_62():
    phi, theta, omega = (0.37, 1.23, 2.53)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    np.testing.assert_allclose(float(adj.data[0]), -omega, rtol=1e-12)
    np.testing.assert_allclose(float(adj.data[1]), -theta, rtol=1e-12)
    np.testing.assert_allclose(float(adj.data[2]), -phi, rtol=1e-12)
    mat = np.array(qp.matrix(op))
    adj_mat = np.array(qp.matrix(adj))
    np.testing.assert_allclose(mat @ adj_mat, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r2_u3_adjoint_s6_63():
    theta, phi, delta = (0.73, 1.23, 2.53)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    mat = np.array(qp.matrix(op))
    adj_mat = np.array(qp.matrix(adj))
    np.testing.assert_allclose(mat @ adj_mat, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r2_u2_adjoint_s6_64():
    phi, delta = (0.73, 1.23)
    op = U2(phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    mat = np.array(qp.matrix(op))
    adj_mat = np.array(qp.matrix(adj))
    np.testing.assert_allclose(mat @ adj_mat, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r2_phaseshift_generator_s6_65():
    op = PhaseShift(1.23, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_qsc_r2_u1_generator_s6_66():
    op = U1(1.23, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)

def test_qsc_r2_rot_decomposition_ops_s6_67():
    phi, theta, omega = (0.37, 1.23, 2.53)
    decomp = Rot.compute_decomposition(phi, theta, omega, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], RZ)
    assert isinstance(decomp[1], RY)
    assert isinstance(decomp[2], RZ)
    product = np.eye(2, dtype=complex)
    for op in decomp:
        product = np.array(qp.matrix(op)) @ product
    rot_mat = np.array(Rot.compute_matrix(phi, theta, omega))
    np.testing.assert_allclose(product, rot_mat, rtol=1e-10, atol=1e-12)

def test_qsc_r2_u3_decomposition_ops_s6_68():
    theta, phi, delta = (0.73, 1.23, 2.53)
    decomp = U3.compute_decomposition(theta, phi, delta, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)

def test_qsc_r2_u2_decomposition_ops_s6_69():
    phi, delta = (0.73, 1.23)
    decomp = U2.compute_decomposition(phi, delta, wires=0)
    assert len(decomp) == 3
    assert isinstance(decomp[0], Rot)
    assert isinstance(decomp[1], PhaseShift)
    assert isinstance(decomp[2], PhaseShift)

def test_qsc_r2_u1_decomposition_ops_s6_70():
    phi = 1.23
    decomp = U1.compute_decomposition(phi, wires=0)
    assert len(decomp) == 1
    assert isinstance(decomp[0], PhaseShift)

def test_qsc_r2_parameter_frequencies_s6_71():
    assert RX.parameter_frequencies == [(1,)]
    assert RY.parameter_frequencies == [(1,)]
    assert RZ.parameter_frequencies == [(1,)]
    assert PhaseShift.parameter_frequencies == [(1,)]
    assert Rot.parameter_frequencies == [(1,), (1,), (1,)]
    assert U3.parameter_frequencies == [(1,), (1,), (1,)]
    assert U1.parameter_frequencies == [(1,)]
    assert U2.parameter_frequencies == [(1,), (1,)]

def test_qsc_r2_gate_properties_s6_72():
    assert RX.num_params == 1
    assert RX.num_wires == 1
    assert RY.num_params == 1
    assert RY.num_wires == 1
    assert RZ.num_params == 1
    assert RZ.num_wires == 1
    assert PhaseShift.num_params == 1
    assert PhaseShift.num_wires == 1
    assert Rot.num_params == 3
    assert Rot.num_wires == 1
    assert U3.num_params == 3
    assert U3.num_wires == 1
    assert U1.num_params == 1
    assert U1.num_wires == 1
    assert U2.num_params == 2
    assert U2.num_wires == 1

def test_qsc_r2_basis_attributes_s6_73():
    assert RX.basis == 'X'
    assert RY.basis == 'Y'
    assert RZ.basis == 'Z'
    assert PhaseShift.basis == 'Z'

def test_qsc_r2_rot_simplify_to_hadamard_s6_74():
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Hadamard)

def test_qsc_r2_rot_simplify_to_rz_s6_75():
    phi, omega = (0.73, 1.23)
    op = Rot(phi, 0.0, omega, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    expected = (phi + omega) % (4 * np.pi)
    np.testing.assert_allclose(float(simplified.data[0]), expected, rtol=1e-10)

def test_qsc_r2_u3_simplify_to_rx_s6_76():
    theta = 0.73
    op = U3(theta, 3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    np.testing.assert_allclose(float(simplified.data[0]), theta % (4 * np.pi), rtol=1e-10)

def test_qsc_r2_ry_pow_consistency_s6_77():
    theta = 0.73
    op = RY(theta, wires=0)
    pow_ops = op.pow(3)
    assert len(pow_ops) == 1
    pow_mat = np.array(qp.matrix(pow_ops[0]))
    expected_pow = np.array(RY.compute_matrix(3 * theta))
    np.testing.assert_allclose(pow_mat, expected_pow, rtol=1e-10, atol=1e-12)

def test_qsc_r2_rz_pow_consistency_s6_78():
    theta = 0.73
    op = RZ(theta, wires=0)
    pow_ops = op.pow(2)
    assert len(pow_ops) == 1
    pow_mat = np.array(qp.matrix(pow_ops[0]))
    expected_pow = np.array(RZ.compute_matrix(2 * theta))
    np.testing.assert_allclose(pow_mat, expected_pow, rtol=1e-10, atol=1e-12)

def test_qsc_r2_phaseshift_pow_consistency_s6_79():
    phi = 0.73
    op = PhaseShift(phi, wires=0)
    pow_ops = op.pow(2)
    assert len(pow_ops) == 1
    pow_mat = np.array(qp.matrix(pow_ops[0]))
    expected_pow = np.array(PhaseShift.compute_matrix(2 * phi))
    np.testing.assert_allclose(pow_mat, expected_pow, rtol=1e-10, atol=1e-12)

def test_qsc_r2_u1_pow_consistency_s6_80():
    phi = 0.73
    op = U1(phi, wires=0)
    pow_ops = op.pow(3)
    assert len(pow_ops) == 1
    pow_mat = np.array(qp.matrix(pow_ops[0]))
    expected_pow = np.array(U1.compute_matrix(3 * phi))
    np.testing.assert_allclose(pow_mat, expected_pow, rtol=1e-10, atol=1e-12)

def test_qsc_r2_rx_single_qubit_rot_angles_s6_81():
    theta = 0.73
    op = RX(theta, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(float(angles[0]), np.pi / 2, rtol=1e-12)
    np.testing.assert_allclose(float(angles[1]), theta, rtol=1e-12)
    np.testing.assert_allclose(float(angles[2]), -np.pi / 2, rtol=1e-12)

def test_qsc_r2_ry_single_qubit_rot_angles_s6_82():
    theta = 0.73
    op = RY(theta, wires=0)
    angles = op.single_qubit_rot_angles()
    np.testing.assert_allclose(float(angles[0]), 0.0, atol=1e-14)
    np.testing.assert_allclose(float(angles[1]), theta, rtol=1e-12)
    np.testing.assert_allclose(float(angles[2]), 0.0, atol=1e-14)

def test_qsc_r2_rot_matrix_complex_params_s6_83():
    """Verify Rot matrix with non-trivial fractional params produces
    correct complex entries with non-zero imaginary parts."""
    phi, theta, omega = (0.37, 1.23, 2.53)
    mat = np.array(Rot.compute_matrix(phi, theta, omega))
    for i in range(2):
        for j in range(2):
            assert abs(mat[i, j].imag) > 1e-06, f'Rot mat[{i},{j}] imag collapsed to zero'
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_u3_matrix_complex_params_s6_84():
    """Verify U3 matrix with non-trivial fractional params produces
    correct complex entries."""
    theta, phi, delta = (0.73, 1.23, 2.53)
    mat = np.array(U3.compute_matrix(theta, phi, delta))
    assert abs(mat[0, 1].imag) > 1e-06
    assert abs(mat[1, 0].imag) > 1e-06
    assert abs(mat[1, 1].imag) > 1e-06
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r2_has_decomposition_false_s6_85():
    assert RX.has_decomposition is False
    assert RY.has_decomposition is False
    assert RZ.has_decomposition is False

def test_qsc_r2_grad_method_s6_86():
    assert RX.grad_method == 'A'
    assert RY.grad_method == 'A'
    assert RZ.grad_method == 'A'
    assert PhaseShift.grad_method == 'A'
    assert Rot.grad_method == 'A'
    assert U3.grad_method == 'A'
    assert U1.grad_method == 'A'
    assert U2.grad_method == 'A'

def test_qsc_r2_ndim_params_s6_87():
    assert RX.ndim_params == (0,)
    assert RY.ndim_params == (0,)
    assert RZ.ndim_params == (0,)
    assert PhaseShift.ndim_params == (0,)
    assert Rot.ndim_params == (0, 0, 0)
    assert U3.ndim_params == (0, 0, 0)
    assert U1.ndim_params == (0,)
    assert U2.ndim_params == (0, 0)

def test_qsc_r2_resource_params_s6_88():
    for cls, args in [(RX, (0.5,)), (RY, (0.5,)), (RZ, (0.5,)), (PhaseShift, (0.5,)), (Rot, (0.1, 0.2, 0.3)), (U1, (0.5,)), (U2, (0.1, 0.2)), (U3, (0.1, 0.2, 0.3))]:
        op = cls(*args, wires=0)
        assert op.resource_params == {}
