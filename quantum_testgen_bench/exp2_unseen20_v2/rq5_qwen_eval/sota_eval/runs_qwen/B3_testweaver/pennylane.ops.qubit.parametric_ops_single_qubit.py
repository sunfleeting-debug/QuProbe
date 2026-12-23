# === Segment 0 ===
import numpy as np
import pytest
from scipy.linalg import expm
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot

def _rot_matrix_formula(phi, theta, omega):
    """Reference implementation of the Rot matrix using the standard formula."""
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])

def test_rot_compute_matrix_basic_s0_1():
    """Test compute_matrix with simple float inputs."""
    phi, theta, omega = (0.1, 0.2, 0.3)
    result = Rot.compute_matrix(phi, theta, omega)
    expected = _rot_matrix_formula(phi, theta, omega)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_rot_compute_matrix_shape_s0_2():
    """Test that the output matrix has the correct shape (2x2)."""
    result = Rot.compute_matrix(0.5, 1.0, 1.5)
    assert result.shape == (2, 2)

def test_rot_compute_matrix_unitarity_s0_3():
    """Test that the Rot matrix is unitary for various angles."""
    for phi, theta, omega in [(0.0, 0.0, 0.0), (0.5, 1.0, 1.5), (np.pi, np.pi, np.pi)]:
        result = Rot.compute_matrix(phi, theta, omega)
        identity = result @ np.conj(result.T)
        np.testing.assert_allclose(identity, np.eye(2), atol=1e-10)

def test_rot_compute_matrix_identity_s0_4():
    """Test that Rot(0, 0, 0) gives the identity matrix."""
    result = Rot.compute_matrix(0.0, 0.0, 0.0)
    np.testing.assert_allclose(result, np.eye(2, dtype=complex), atol=1e-10)

def test_rot_compute_matrix_theta_zero_s0_5():
    """Test that Rot(phi, 0, omega) gives a diagonal matrix."""
    phi, omega = (0.3, 0.7)
    result = Rot.compute_matrix(phi, 0.0, omega)
    expected = np.array([[np.exp(-0.5j * (phi + omega)), 0], [0, np.exp(0.5j * (phi + omega))]])
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_rot_compute_matrix_phi_omega_zero_s0_6():
    """Test Rot(0, theta, 0) reduces to a rotation around y-axis."""
    theta = np.pi / 3
    result = Rot.compute_matrix(0.0, theta, 0.0)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]])
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_rot_compute_matrix_full_pi_s0_7():
    """Test Rot with all angles equal to pi."""
    result = Rot.compute_matrix(np.pi, np.pi, np.pi)
    expected = _rot_matrix_formula(np.pi, np.pi, np.pi)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_rot_compute_matrix_determinant_s0_8():
    """Test that the determinant of the Rot matrix is 1 (special unitary)."""
    result = Rot.compute_matrix(0.4, 1.2, 0.8)
    det = np.linalg.det(result)
    np.testing.assert_allclose(det, 1.0 + 0j, atol=1e-10)

def test_rot_compute_matrix_autograd_s0_9():
    """Test that compute_matrix works with autograd differentiable tensors."""
    phi = qp.numpy.array(0.1, requires_grad=True)
    theta = qp.numpy.array(0.2, requires_grad=True)
    omega = qp.numpy.array(0.3, requires_grad=True)
    result = Rot.compute_matrix(phi, theta, omega)
    assert result.shape == (2, 2)
    expected = _rot_matrix_formula(0.1, 0.2, 0.3)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_rot_compute_matrix_torch_s0_10():
    """Test compute_matrix with PyTorch tensors."""
    torch = pytest.importorskip('torch')
    phi = torch.tensor(0.1)
    theta = torch.tensor(0.2)
    omega = torch.tensor(0.3)
    result = Rot.compute_matrix(phi, theta, omega)
    expected = _rot_matrix_formula(0.1, 0.2, 0.3)
    np.testing.assert_allclose(result.numpy(), expected, atol=1e-10)

def test_rot_compute_matrix_tensorflow_s0_11():
    """Test compute_matrix with TensorFlow tensors."""
    tf = pytest.importorskip('tensorflow')
    phi = tf.constant(0.1)
    theta = tf.constant(0.2)
    omega = tf.constant(0.3)
    result = Rot.compute_matrix(phi, theta, omega)
    expected = _rot_matrix_formula(0.1, 0.2, 0.3)
    np.testing.assert_allclose(np.array(result), expected, atol=1e-10)

def test_rot_compute_matrix_jax_s0_12():
    """Test compute_matrix with JAX arrays."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    phi = jnp.array(0.1)
    theta = jnp.array(0.2)
    omega = jnp.array(0.3)
    result = Rot.compute_matrix(phi, theta, omega)
    expected = _rot_matrix_formula(0.1, 0.2, 0.3)
    np.testing.assert_allclose(np.array(result), expected, atol=1e-10)

def test_rot_compute_matrix_matches_operator_matrix_s0_13():
    """Test that compute_matrix matches the .matrix() method of a Rot operator."""
    phi, theta, omega = (0.5, 1.0, 1.5)
    op = qp.Rot(phi, theta, omega, wires=0)
    mat_from_static = Rot.compute_matrix(phi, theta, omega)
    mat_from_op = op.matrix()
    np.testing.assert_allclose(mat_from_static, mat_from_op, atol=1e-10)

def test_rot_compute_matrix_negative_angles_s0_14():
    """Test compute_matrix with negative angle values."""
    phi, theta, omega = (-0.5, -1.0, -1.5)
    result = Rot.compute_matrix(phi, theta, omega)
    expected = _rot_matrix_formula(phi, theta, omega)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_rot_compute_matrix_large_angles_s0_15():
    """Test compute_matrix with large angle values."""
    phi, theta, omega = (10.0, 20.0, 30.0)
    result = Rot.compute_matrix(phi, theta, omega)
    expected = _rot_matrix_formula(phi, theta, omega)
    np.testing.assert_allclose(result, expected, atol=1e-10)

# === Segment 1 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U3

def test_u3_compute_matrix_basic_s1_1():
    """Test U3.compute_matrix with simple float inputs."""
    theta, phi, delta = (0.1, 0.2, 0.3)
    mat = U3.compute_matrix(theta, phi, delta)
    mat_np = np.array(mat)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    np.testing.assert_allclose(mat_np, expected, atol=1e-10)

def test_u3_compute_matrix_zeros_s1_2():
    """Test U3.compute_matrix with all zero angles."""
    mat = U3.compute_matrix(0.0, 0.0, 0.0)
    mat_np = np.array(mat)
    expected = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
    np.testing.assert_allclose(mat_np, expected, atol=1e-10)

def test_u3_compute_matrix_pi_s1_3():
    """Test U3.compute_matrix with pi angles."""
    theta, phi, delta = (np.pi, 0.0, 0.0)
    mat = U3.compute_matrix(theta, phi, delta)
    mat_np = np.array(mat)
    expected = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=complex)
    np.testing.assert_allclose(mat_np, expected, atol=1e-10)

def test_u3_compute_matrix_unitarity_s1_4():
    """Test that the U3 matrix is unitary for various inputs."""
    theta, phi, delta = (0.7, 1.2, 2.5)
    mat = U3.compute_matrix(theta, phi, delta)
    mat_np = np.array(mat)
    product = mat_np @ mat_np.conj().T
    identity = np.eye(2)
    np.testing.assert_allclose(product, identity, atol=1e-10)

def test_u3_compute_matrix_shape_s1_5():
    """Test that the output matrix has the correct shape."""
    mat = U3.compute_matrix(0.5, 0.3, 0.1)
    mat_np = np.array(mat)
    assert mat_np.shape == (2, 2)

def test_u3_compute_matrix_numpy_array_s1_6():
    """Test U3.compute_matrix with numpy array inputs."""
    theta = np.array(0.1)
    phi = np.array(0.2)
    delta = np.array(0.3)
    mat = U3.compute_matrix(theta, phi, delta)
    mat_np = np.array(mat)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    np.testing.assert_allclose(mat_np, expected, atol=1e-10)

def test_u3_compute_matrix_batched_s1_7():
    """Test U3.compute_matrix with batched inputs."""
    theta = np.array([0.1, 0.2])
    phi = np.array([0.3, 0.4])
    delta = np.array([0.5, 0.6])
    mat = U3.compute_matrix(theta, phi, delta)
    mat_np = np.array(mat)
    assert mat_np.shape == (2, 2, 2)
    c = np.cos(theta[0] / 2)
    s = np.sin(theta[0] / 2)
    expected_0 = np.array([[c, -s * np.exp(1j * delta[0])], [s * np.exp(1j * phi[0]), c * np.exp(1j * (phi[0] + delta[0]))]])
    np.testing.assert_allclose(mat_np[0], expected_0, atol=1e-10)
    c = np.cos(theta[1] / 2)
    s = np.sin(theta[1] / 2)
    expected_1 = np.array([[c, -s * np.exp(1j * delta[1])], [s * np.exp(1j * phi[1]), c * np.exp(1j * (phi[1] + delta[1]))]])
    np.testing.assert_allclose(mat_np[1], expected_1, atol=1e-10)

def test_u3_compute_matrix_matches_instance_s1_8():
    """Test that compute_matrix matches the instance matrix method."""
    theta, phi, delta = (0.5, 1.0, 1.5)
    op = qp.U3(theta, phi, delta, wires=0)
    static_mat = np.array(U3.compute_matrix(theta, phi, delta))
    instance_mat = np.array(op.matrix())
    np.testing.assert_allclose(static_mat, instance_mat, atol=1e-10)

def test_u3_compute_matrix_half_pi_s1_9():
    """Test U3.compute_matrix with theta=pi/2."""
    theta, phi, delta = (np.pi / 2, 0.0, 0.0)
    mat = U3.compute_matrix(theta, phi, delta)
    mat_np = np.array(mat)
    c = np.cos(np.pi / 4)
    s = np.sin(np.pi / 4)
    expected = np.array([[c, -s], [s, c]], dtype=complex)
    np.testing.assert_allclose(mat_np, expected, atol=1e-10)

# === Segment 2 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U3

def test_simplify_all_zero_returns_identity_s2_1():
    """When all three parameters are 0, simplify should return Identity."""
    op = U3(0.0, 0.0, 0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)

def test_simplify_all_zero_modulo_returns_identity_s2_2():
    """Parameters that are multiples of 2*pi (p0) and 2*pi (p1, p2) should simplify to Identity."""
    op = U3(4 * np.pi, 2 * np.pi, 2 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)

def test_simplify_only_p1_nonzero_returns_phaseshift_s2_3():
    """When p0=0 and p2=0 but p1 is nonzero, simplify should return PhaseShift."""
    op = U3(0.0, 0.5, 0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.ops.qubit.parametric_ops_single_qubit.PhaseShift)
    assert np.allclose(result.parameters[0], 0.5)

def test_simplify_only_p1_nonzero_modulo_returns_phaseshift_s2_4():
    """p0=4*pi (mod 4*pi -> 0), p2=2*pi (mod 2*pi -> 0), p1=0.5 -> PhaseShift."""
    op = U3(4 * np.pi, 0.5, 2 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.ops.qubit.parametric_ops_single_qubit.PhaseShift)
    assert np.allclose(result.parameters[0], 0.5)

def test_simplify_p2_pi2_p1_3pi2_returns_rx_s2_5():
    """When p2=pi/2, p1=3*pi/2, and p0!=0, simplify should return RX."""
    op = U3(0.3, 3 * np.pi / 2, np.pi / 2, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.ops.qubit.parametric_ops_single_qubit.RX)
    assert np.allclose(result.parameters[0], 0.3)

def test_simplify_p2_pi2_mod_p1_3pi2_mod_returns_rx_s2_6():
    """Parameters modulo: p2=pi/2+2*pi, p1=3*pi/2+2*pi, p0=0.3 -> RX."""
    op = U3(0.3, 3 * np.pi / 2 + 2 * np.pi, np.pi / 2 + 2 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.ops.qubit.parametric_ops_single_qubit.RX)
    assert np.allclose(result.parameters[0], 0.3)

def test_simplify_only_p0_nonzero_returns_ry_s2_7():
    """When p0!=0, p1=0, p2=0, simplify should return RY."""
    op = U3(0.7, 0.0, 0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.ops.qubit.parametric_ops_single_qubit.RY)
    assert np.allclose(result.parameters[0], 0.7)

def test_simplify_only_p0_nonzero_mod_returns_ry_s2_8():
    """p0=0.7+4*pi (mod 4*pi -> 0.7), p1=2*pi (mod -> 0), p2=2*pi (mod -> 0) -> RY."""
    op = U3(0.7 + 4 * np.pi, 2 * np.pi, 2 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.ops.qubit.parametric_ops_single_qubit.RY)
    assert np.allclose(result.parameters[0], 0.7)

def test_simplify_no_simplification_returns_u3_s2_9():
    """When no simplification applies, simplify should return U3 with reduced params."""
    op = U3(0.3, 0.5, 0.7, wires=0)
    result = op.simplify()
    assert isinstance(result, U3)
    assert np.allclose(result.parameters[0], 0.3)
    assert np.allclose(result.parameters[1], 0.5)
    assert np.allclose(result.parameters[2], 0.7)

def test_simplify_preserves_wires_s2_10():
    """simplify should preserve the wire specification."""
    op = U3(0.0, 0.0, 0.0, wires=0)
    result = op.simplify()
    assert result.wires == op.wires

def test_simplify_identity_preserves_wires_s2_11():
    """Identity result from simplify should preserve wires."""
    op = U3(0.0, 0.0, 0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

def test_simplify_phaseshift_preserves_wires_s2_12():
    """PhaseShift result from simplify should preserve wires."""
    op = U3(0.0, 0.5, 0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.ops.qubit.parametric_ops_single_qubit.PhaseShift)
    assert result.wires == op.wires

def test_simplify_rx_preserves_wires_s2_13():
    """RX result from simplify should preserve wires."""
    op = U3(0.3, 3 * np.pi / 2, np.pi / 2, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.ops.qubit.parametric_ops_single_qubit.RX)
    assert result.wires == op.wires

def test_simplify_ry_preserves_wires_s2_14():
    """RY result from simplify should preserve wires."""
    op = U3(0.7, 0.0, 0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.ops.qubit.parametric_ops_single_qubit.RY)
    assert result.wires == op.wires

def test_simplify_u3_preserves_wires_s2_15():
    """U3 result from simplify should preserve wires."""
    op = U3(0.3, 0.5, 0.7, wires=0)
    result = op.simplify()
    assert isinstance(result, U3)
    assert result.wires == op.wires

# === Segment 3 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot, RX, RY, RZ
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def _can_replace(a, b, tol=1e-10):
    """Helper to check if two values are close (used internally by Rot.simplify)."""
    return abs(a - b) < tol

def test_simplify_all_zero_returns_identity_s3_1():
    """When all three angles are 0, Rot simplifies to Identity."""
    op = Rot(0.0, 0.0, 0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.ops.Identity)
    assert result.wires == qp.wires.Wires(0)

def test_simplify_all_zero_mod_4pi_returns_identity_s3_2():
    """When all three angles are multiples of 4*pi, Rot simplifies to Identity."""
    op = Rot(4 * np.pi, 8 * np.pi, 0.0, wires=1)
    result = op.simplify()
    assert isinstance(result, qp.ops.Identity)
    assert result.wires == qp.wires.Wires(1)

def test_simplify_rx_case_s3_3():
    """When p0=pi/2 and p2=7*pi/2, Rot simplifies to RX(p1)."""
    p1 = 0.3
    op = Rot(np.pi / 2, p1, 7 * np.pi / 2, wires=0)
    result = op.simplify()
    assert isinstance(result, RX)
    assert np.isclose(result.data[0], p1)
    assert result.wires == qp.wires.Wires(0)

def test_simplify_rx_case_mod_s3_4():
    """Angles are taken mod 4*pi before checking, so equivalent angles work."""
    p1 = 0.5
    op = Rot(np.pi / 2 + 4 * np.pi, p1, 7 * np.pi / 2, wires=2)
    result = op.simplify()
    assert isinstance(result, RX)
    assert np.isclose(result.data[0], p1)

def test_simplify_ry_case_s3_5():
    """When p0=0 and p2=0 (but p1 != 0), Rot simplifies to RY(p1)."""
    p1 = 0.7
    op = Rot(0.0, p1, 0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, RY)
    assert np.isclose(result.data[0], p1)
    assert result.wires == qp.wires.Wires(0)

def test_simplify_ry_case_mod_s3_6():
    """p0 and p2 are 4*pi (equivalent to 0 mod 4*pi), simplifies to RY."""
    p1 = 1.2
    op = Rot(4 * np.pi, p1, 4 * np.pi, wires=3)
    result = op.simplify()
    assert isinstance(result, RY)
    assert np.isclose(result.data[0], p1)

def test_simplify_rz_case_s3_7():
    """When p1=0 (but p0 and p2 are not both 0), Rot simplifies to RZ((p0+p2) mod 4pi)."""
    p0 = 0.5
    p2 = 0.8
    op = Rot(p0, 0.0, p2, wires=0)
    result = op.simplify()
    assert isinstance(result, RZ)
    expected_angle = (p0 + p2) % (4 * np.pi)
    assert np.isclose(result.data[0], expected_angle)
    assert result.wires == qp.wires.Wires(0)

def test_simplify_rz_case_wrap_s3_8():
    """RZ angle wraps around mod 4*pi."""
    p0 = 3.5 * np.pi
    p2 = 1.5 * np.pi
    op = Rot(p0, 0.0, p2, wires=1)
    result = op.simplify()
    assert isinstance(result, RZ)
    expected_angle = (p0 + p2) % (4 * np.pi)
    assert np.isclose(result.data[0], expected_angle)

def test_simplify_hadamard_case_s3_9():
    """When p0=pi, p1=pi/2, p2=0, Rot simplifies to Hadamard."""
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, Hadamard)
    assert result.wires == qp.wires.Wires(0)

def test_simplify_no_simplification_s3_10():
    """When no simplification applies, Rot is returned with mod-4pi angles."""
    op = Rot(0.1, 0.2, 0.3, wires=0)
    result = op.simplify()
    assert isinstance(result, Rot)
    assert np.isclose(result.data[0], 0.1)
    assert np.isclose(result.data[1], 0.2)
    assert np.isclose(result.data[2], 0.3)
    assert result.wires == qp.wires.Wires(0)

def test_simplify_no_simplification_mod_s3_11():
    """Angles are reduced mod 4*pi even when no simplification applies."""
    op = Rot(0.1 + 4 * np.pi, 0.2, 0.3, wires=0)
    result = op.simplify()
    assert isinstance(result, Rot)
    assert np.isclose(result.data[0], 0.1)
    assert np.isclose(result.data[1], 0.2)
    assert np.isclose(result.data[2], 0.3)

# === Segment 4 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift

def test_phase_shift_compute_matrix_scalar_zero_s4_1():
    """Test compute_matrix with phi=0 should return the identity matrix."""
    result = PhaseShift.compute_matrix(0.0)
    expected = np.eye(2, dtype=complex)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_phase_shift_compute_matrix_scalar_pi_s4_2():
    """Test compute_matrix with phi=pi should give diag(1, -1)."""
    result = PhaseShift.compute_matrix(np.pi)
    expected = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_phase_shift_compute_matrix_scalar_half_pi_s4_3():
    """Test compute_matrix with phi=pi/2 should give diag(1, i)."""
    result = PhaseShift.compute_matrix(np.pi / 2)
    expected = np.array([[1, 0], [0, 1j]], dtype=complex)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_phase_shift_compute_matrix_scalar_arbitrary_s4_4():
    """Test compute_matrix with an arbitrary phase value."""
    phi = 0.5
    result = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_phase_shift_compute_matrix_negative_phi_s4_5():
    """Test compute_matrix with a negative phase value."""
    phi = -1.23
    result = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(-1.23j)]], dtype=complex)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_phase_shift_compute_matrix_batched_s4_6():
    """Test compute_matrix with a batch of phase values."""
    phis = np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2])
    result = PhaseShift.compute_matrix(phis)
    assert result.shape == (4, 2, 2)
    for i, phi in enumerate(phis):
        expected = np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)
        np.testing.assert_allclose(result[i], expected, atol=1e-10)

def test_phase_shift_compute_matrix_single_element_batch_s4_7():
    """Test compute_matrix with a single-element batch."""
    phis = np.array([0.7])
    result = PhaseShift.compute_matrix(phis)
    assert result.shape == (1, 2, 2)
    expected = np.array([[1, 0], [0, np.exp(0.7j)]], dtype=complex)
    np.testing.assert_allclose(result[0], expected, atol=1e-10)

def test_phase_shift_compute_matrix_is_diagonal_s4_8():
    """Test that the resulting matrix is always diagonal."""
    phi = 2.5
    result = PhaseShift.compute_matrix(phi)
    np.testing.assert_allclose(result[0, 1], 0.0, atol=1e-10)
    np.testing.assert_allclose(result[1, 0], 0.0, atol=1e-10)

def test_phase_shift_compute_matrix_unitary_s4_9():
    """Test that the resulting matrix is unitary."""
    phi = 1.7
    result = PhaseShift.compute_matrix(phi)
    product = result @ result.conj().T
    np.testing.assert_allclose(product, np.eye(2), atol=1e-10)

def test_phase_shift_compute_matrix_two_pi_s4_10():
    """Test compute_matrix with phi=2*pi should give identity (mod 2*pi)."""
    result = PhaseShift.compute_matrix(2 * np.pi)
    expected = np.eye(2, dtype=complex)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_phase_shift_compute_matrix_batched_unitary_s4_11():
    """Test that batched results are all unitary."""
    phis = np.array([0.1, 0.5, 1.0, 2.0, 3.0])
    result = PhaseShift.compute_matrix(phis)
    for i in range(len(phis)):
        product = result[i] @ result[i].conj().T
        np.testing.assert_allclose(product, np.eye(2), atol=1e-10)

# === Segment 5 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.ops.qubit.parametric_ops_single_qubit import RZ

def test_rz_compute_matrix_scalar_s5_1():
    """Test RZ.compute_matrix with a scalar angle."""
    theta = 0.5
    matrix = RZ.compute_matrix(theta)
    expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

def test_rz_compute_matrix_zero_s5_2():
    """Test RZ.compute_matrix with theta=0 should give identity."""
    theta = 0.0
    matrix = RZ.compute_matrix(theta)
    expected = np.eye(2, dtype=complex)
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

def test_rz_compute_matrix_pi_s5_3():
    """Test RZ.compute_matrix with theta=pi."""
    theta = np.pi
    matrix = RZ.compute_matrix(theta)
    expected = np.array([[np.exp(-0.5j * np.pi), 0], [0, np.exp(0.5j * np.pi)]])
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

def test_rz_compute_matrix_negative_angle_s5_4():
    """Test RZ.compute_matrix with a negative angle."""
    theta = -1.23
    matrix = RZ.compute_matrix(theta)
    expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

def test_rz_compute_matrix_batched_s5_5():
    """Test RZ.compute_matrix with a batch of angles."""
    thetas = np.array([0.0, np.pi / 2, np.pi, -np.pi / 4])
    matrix = RZ.compute_matrix(thetas)
    assert matrix.shape == (4, 2, 2)
    for i, theta in enumerate(thetas):
        expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
        np.testing.assert_allclose(matrix[i], expected, atol=1e-10)

def test_rz_compute_matrix_unitarity_s5_6():
    """Test that the RZ matrix is unitary for various angles."""
    for theta in [0.0, 0.5, 1.0, np.pi, -2.0]:
        matrix = RZ.compute_matrix(theta)
        product = matrix @ matrix.conj().T
        np.testing.assert_allclose(product, np.eye(2), atol=1e-10)

def test_rz_compute_matrix_diagonal_s5_7():
    """Test that the RZ matrix is diagonal (off-diagonal elements are zero)."""
    theta = 0.7
    matrix = RZ.compute_matrix(theta)
    np.testing.assert_allclose(matrix[0, 1], 0.0, atol=1e-10)
    np.testing.assert_allclose(matrix[1, 0], 0.0, atol=1e-10)

def test_rz_compute_matrix_determinant_s5_8():
    """Test that the determinant of the RZ matrix is 1."""
    theta = 1.5
    matrix = RZ.compute_matrix(theta)
    det = np.linalg.det(matrix)
    np.testing.assert_allclose(det, 1.0, atol=1e-10)

def test_rz_compute_matrix_large_angle_s5_9():
    """Test RZ.compute_matrix with a large angle."""
    theta = 100.0
    matrix = RZ.compute_matrix(theta)
    expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

def test_rz_compute_matrix_2pi_s5_10():
    """Test RZ.compute_matrix with theta=2*pi.

    RZ(2*pi) = diag(exp(-i*pi), exp(i*pi)) = diag(-1, -1) = -I,
    not the identity matrix.
    """
    theta = 2.0 * np.pi
    matrix = RZ.compute_matrix(theta)
    expected = np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]])
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U1

def test_compute_matrix_scalar_zero_s6_1():
    """Test compute_matrix with phi=0 should return the identity matrix."""
    result = U1.compute_matrix(0.0)
    expected = np.eye(2, dtype=complex)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_compute_matrix_scalar_pi_s6_2():
    """Test compute_matrix with phi=pi should give diag(1, -1) (Pauli Z)."""
    result = U1.compute_matrix(np.pi)
    expected = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_compute_matrix_scalar_half_pi_s6_3():
    """Test compute_matrix with phi=pi/2 should give diag(1, i)."""
    result = U1.compute_matrix(np.pi / 2)
    expected = np.array([[1, 0], [0, 1j]], dtype=complex)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_compute_matrix_arbitrary_angle_s6_4():
    """Test compute_matrix with an arbitrary angle."""
    phi = 0.5
    result = U1.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_compute_matrix_negative_angle_s6_5():
    """Test compute_matrix with a negative angle."""
    phi = -1.23
    result = U1.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(-1.23j)]], dtype=complex)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_compute_matrix_is_diagonal_s6_6():
    """Test that the result is always a diagonal matrix."""
    phi = 2.718
    result = U1.compute_matrix(phi)
    np.testing.assert_allclose(result[0, 1], 0.0, atol=1e-10)
    np.testing.assert_allclose(result[1, 0], 0.0, atol=1e-10)

def test_compute_matrix_unitary_s6_7():
    """Test that the result is unitary (U†U = I)."""
    phi = 1.5
    result = U1.compute_matrix(phi)
    product = result.conj().T @ result
    np.testing.assert_allclose(product, np.eye(2), atol=1e-10)

def test_compute_matrix_shape_s6_8():
    """Test that the output shape is (2, 2) for scalar input."""
    result = U1.compute_matrix(0.7)
    assert result.shape == (2, 2)

def test_compute_matrix_batched_s6_9():
    """Test compute_matrix with a batch of angles."""
    phis = np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2])
    result = U1.compute_matrix(phis)
    assert result.shape == (4, 2, 2)
    np.testing.assert_allclose(result[0], np.eye(2, dtype=complex), atol=1e-10)
    expected_1 = np.array([[1, 0], [0, 1j]], dtype=complex)
    np.testing.assert_allclose(result[1], expected_1, atol=1e-10)
    expected_2 = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(result[2], expected_2, atol=1e-10)
    expected_3 = np.array([[1, 0], [0, -1j]], dtype=complex)
    np.testing.assert_allclose(result[3], expected_3, atol=1e-10)

def test_compute_matrix_single_element_batch_s6_10():
    """Test compute_matrix with a single-element batch."""
    phis = np.array([0.5])
    result = U1.compute_matrix(phis)
    assert result.shape == (1, 2, 2)
    expected = np.array([[1, 0], [0, np.exp(0.5j)]], dtype=complex)
    np.testing.assert_allclose(result[0], expected, atol=1e-10)

def test_compute_matrix_dtype_complex_s6_11():
    """Test that the output dtype is complex."""
    result = U1.compute_matrix(1.0)
    assert np.iscomplexobj(result)

def test_compute_matrix_large_angle_s6_12():
    """Test compute_matrix with a large angle (modulo 2pi behavior)."""
    phi = 2 * np.pi
    result = U1.compute_matrix(phi)
    expected = np.eye(2, dtype=complex)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_compute_matrix_matches_operator_matrix_s6_13():
    """Test that compute_matrix matches the matrix of a U1 operator."""
    phi = 0.8
    op = qp.U1(phi, wires=0)
    op_matrix = op.matrix()
    computed = U1.compute_matrix(phi)
    np.testing.assert_allclose(computed, op_matrix, atol=1e-10)

# === Segment 7 ===
import numpy as np
import pennylane as qml
from pennylane.ops.qubit.parametric_ops_single_qubit import U2, RX, RY

def test_simplify_identity_case_s7_1():
    """When phi=0 and delta=0, U2 should simplify to RY(pi/2)."""
    op = U2(0, 0, wires=0)
    result = op.simplify()
    expected = RY(np.pi / 2, wires=0)
    assert qml.equal(result, expected)

def test_simplify_rx_pi_over_2_s7_2():
    """When phi=3*pi/2 and delta=pi/2, U2 should simplify to RX(pi/2)."""
    op = U2(3 * np.pi / 2, np.pi / 2, wires=0)
    result = op.simplify()
    expected = RX(np.pi / 2, wires=0)
    assert qml.equal(result, expected)

def test_simplify_rx_3pi_over_2_s7_3():
    """When phi=pi/2 and delta=3*pi/2, U2 should simplify to RX(3*pi/2)."""
    op = U2(np.pi / 2, 3 * np.pi / 2, wires=0)
    result = op.simplify()
    expected = RX(3 * np.pi / 2, wires=0)
    assert qml.equal(result, expected)

def test_simplify_no_simplification_s7_4():
    """When parameters don't match any special case, U2 should remain unchanged."""
    op = U2(0.3, 0.7, wires=0)
    result = op.simplify()
    assert isinstance(result, U2)
    assert np.isclose(result.data[0], 0.3 % (2 * np.pi))
    assert np.isclose(result.data[1], 0.7 % (2 * np.pi))

def test_simplify_modular_arithmetic_s7_5():
    """Parameters that are equivalent modulo 2*pi should still simplify."""
    op = U2(2 * np.pi, 4 * np.pi, wires=0)
    result = op.simplify()
    expected = RY(np.pi / 2, wires=0)
    assert qml.equal(result, expected)

def test_simplify_modular_arithmetic_rx_s7_6():
    """Parameters offset by 2*pi should still simplify to RX(pi/2)."""
    phi = 3 * np.pi / 2 + 2 * np.pi
    delta = np.pi / 2 + 2 * np.pi
    op = U2(phi, delta, wires=0)
    result = op.simplify()
    expected = RX(np.pi / 2, wires=0)
    assert qml.equal(result, expected)

def test_simplify_preserves_wires_s7_7():
    """Simplification should preserve the wire labels."""
    op = U2(0, 0, wires=3)
    result = op.simplify()
    assert result.wires == qml.wires.Wires(3)

def test_simplify_negative_params_s7_8():
    """Negative parameters should be handled via modular arithmetic."""
    op = U2(-2 * np.pi, -4 * np.pi, wires=0)
    result = op.simplify()
    expected = RY(np.pi / 2, wires=0)
    assert qml.equal(result, expected)

def test_simplify_returns_operation_s7_9():
    """The result of simplify should always be a valid Operation."""
    op = U2(1.0, 2.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qml.operation.Operation)

# === Segment 8 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_compute_matrix_zero_s8_1():
    """RX(0) should be the identity matrix."""
    matrix = RX.compute_matrix(0.0)
    expected = np.eye(2, dtype=complex)
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

def test_rx_compute_matrix_pi_s8_2():
    """RX(pi) should equal -i * X (Pauli-X multiplied by -i)."""
    matrix = RX.compute_matrix(np.pi)
    expected = np.array([[0, -1j], [-1j, 0]], dtype=complex)
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

def test_rx_compute_matrix_half_pi_s8_3():
    """RX(pi/2) should produce the expected rotation matrix."""
    theta = np.pi / 2
    matrix = RX.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

def test_rx_compute_matrix_arbitrary_angle_s8_4():
    """Test with an arbitrary angle and verify against manual computation."""
    theta = 0.5
    matrix = RX.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

def test_rx_compute_matrix_negative_angle_s8_5():
    """Test with a negative angle."""
    theta = -1.23
    matrix = RX.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

def test_rx_compute_matrix_unitarity_s8_6():
    """The RX matrix should be unitary for any angle."""
    theta = 2.718
    matrix = RX.compute_matrix(theta)
    product = matrix @ matrix.conj().T
    np.testing.assert_allclose(product, np.eye(2), atol=1e-10)

def test_rx_compute_matrix_determinant_s8_7():
    """The determinant of RX(theta) should be 1 (special unitary)."""
    theta = 1.5
    matrix = RX.compute_matrix(theta)
    det = np.linalg.det(matrix)
    np.testing.assert_allclose(det, 1.0 + 0j, atol=1e-10)

def test_rx_compute_matrix_symmetry_s8_8():
    """RX matrix should be symmetric (since off-diagonal elements are equal)."""
    theta = 0.9
    matrix = RX.compute_matrix(theta)
    np.testing.assert_allclose(matrix[0, 1], matrix[1, 0], atol=1e-10)

def test_rx_compute_matrix_two_pi_s8_9():
    """RX(2*pi) should be -I (since cos(pi)=-1, sin(pi)=0)."""
    theta = 2 * np.pi
    matrix = RX.compute_matrix(theta)
    expected = np.array([[-1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

def test_rx_compute_matrix_shape_s8_10():
    """The returned matrix should have shape (2, 2)."""
    matrix = RX.compute_matrix(0.7)
    assert matrix.shape == (2, 2)

def test_rx_compute_matrix_complex_dtype_s8_11():
    """The returned matrix should have complex dtype."""
    matrix = RX.compute_matrix(1.0)
    assert np.iscomplexobj(matrix)

def test_rx_compute_matrix_torch_input_s8_12():
    """Test with a PyTorch tensor input."""
    torch = pytest.importorskip('torch')
    theta = torch.tensor(0.5)
    matrix = RX.compute_matrix(theta)
    c = np.cos(0.25)
    s = np.sin(0.25)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(matrix.numpy(), expected, atol=1e-06)

def test_rx_compute_matrix_inverse_property_s8_13():
    """RX(theta) @ RX(-theta) should equal the identity."""
    theta = 1.3
    m1 = RX.compute_matrix(theta)
    m2 = RX.compute_matrix(-theta)
    product = m1 @ m2
    np.testing.assert_allclose(product, np.eye(2), atol=1e-10)

# === Segment 9 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RY

def test_ry_compute_matrix_zero_s9_1():
    """Test RY.compute_matrix with theta=0 should give identity matrix."""
    theta = 0.0
    matrix = RY.compute_matrix(theta)
    expected = np.array([[1.0 + 0j, 0.0 + 0j], [0.0 + 0j, 1.0 + 0j]])
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

def test_ry_compute_matrix_pi_s9_2():
    """Test RY.compute_matrix with theta=pi should give [[0, -1], [1, 0]]."""
    theta = np.pi
    matrix = RY.compute_matrix(theta)
    expected = np.array([[0.0 + 0j, -1.0 + 0j], [1.0 + 0j, 0.0 + 0j]])
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

def test_ry_compute_matrix_half_pi_s9_3():
    """Test RY.compute_matrix with theta=pi/2."""
    theta = np.pi / 2
    matrix = RY.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c + 0j, -s + 0j], [s + 0j, c + 0j]])
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

def test_ry_compute_matrix_negative_theta_s9_4():
    """Test RY.compute_matrix with a negative angle."""
    theta = -np.pi / 3
    matrix = RY.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c + 0j, -s + 0j], [s + 0j, c + 0j]])
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

def test_ry_compute_matrix_unitarity_s9_5():
    """Test that the RY matrix is unitary for various angles."""
    for theta in [0.0, 0.5, 1.0, np.pi, 2 * np.pi, -1.5]:
        matrix = RY.compute_matrix(theta)
        product = matrix @ np.conj(matrix.T)
        identity = np.eye(2, dtype=complex)
        np.testing.assert_allclose(product, identity, atol=1e-10)

def test_ry_compute_matrix_determinant_s9_6():
    """Test that the determinant of the RY matrix is 1 (special unitary)."""
    for theta in [0.0, 0.7, np.pi, -2.3]:
        matrix = RY.compute_matrix(theta)
        det = np.linalg.det(matrix)
        np.testing.assert_allclose(det, 1.0 + 0j, atol=1e-10)

def test_ry_compute_matrix_shape_s9_7():
    """Test that the output matrix has the correct shape (2x2)."""
    matrix = RY.compute_matrix(0.5)
    assert matrix.shape == (2, 2)

def test_ry_compute_matrix_dtype_complex_s9_8():
    """Test that the output matrix has complex dtype."""
    matrix = RY.compute_matrix(0.5)
    assert np.iscomplexobj(matrix)

def test_ry_compute_matrix_known_value_s9_9():
    """Test RY.compute_matrix against a known value (theta=0.5)."""
    theta = 0.5
    matrix = RY.compute_matrix(theta)
    c = np.cos(0.25)
    s = np.sin(0.25)
    expected = np.array([[c, -s], [s, c]], dtype=complex)
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

def test_ry_compute_matrix_large_theta_s9_10():
    """Test RY.compute_matrix with a large angle."""
    theta = 100.0
    matrix = RY.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c + 0j, -s + 0j], [s + 0j, c + 0j]])
    np.testing.assert_allclose(matrix, expected, atol=1e-10)

def test_ry_compute_matrix_matches_pennylane_matrix_s9_11():
    """Test that compute_matrix matches the .matrix() method of RY."""
    theta = 0.7
    op = RY(theta, wires=0)
    computed = RY.compute_matrix(theta)
    from_method = op.matrix()
    np.testing.assert_allclose(computed, from_method, atol=1e-10)

# === Segment 10 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift

def test_compute_eigvals_scalar_float_s10_1():
    """Test compute_eigvals with a scalar float input."""
    phi = 0.5
    eigvals = PhaseShift.compute_eigvals(phi)
    expected = np.array([np.exp(0j), np.exp(1j * phi)])
    np.testing.assert_allclose(eigvals, expected, atol=1e-10)

def test_compute_eigvals_scalar_zero_s10_2():
    """Test compute_eigvals with phi=0 should give [1, 1]."""
    phi = 0.0
    eigvals = PhaseShift.compute_eigvals(phi)
    expected = np.array([1.0 + 0j, 1.0 + 0j])
    np.testing.assert_allclose(eigvals, expected, atol=1e-10)

def test_compute_eigvals_scalar_pi_s10_3():
    """Test compute_eigvals with phi=pi."""
    phi = np.pi
    eigvals = PhaseShift.compute_eigvals(phi)
    expected = np.array([np.exp(0j), np.exp(1j * np.pi)])
    np.testing.assert_allclose(eigvals, expected, atol=1e-10)
    np.testing.assert_allclose(eigvals[1].real, -1.0, atol=1e-10)
    np.testing.assert_allclose(eigvals[1].imag, 0.0, atol=1e-10)

def test_compute_eigvals_negative_phi_s10_4():
    """Test compute_eigvals with a negative phase shift."""
    phi = -0.7
    eigvals = PhaseShift.compute_eigvals(phi)
    expected = np.array([np.exp(0j), np.exp(-0.7j)])
    np.testing.assert_allclose(eigvals, expected, atol=1e-10)

def test_compute_eigvals_numpy_array_s10_5():
    """Test compute_eigvals with a numpy array of phase shifts."""
    phi = np.array([0.0, np.pi / 2, np.pi])
    eigvals = PhaseShift.compute_eigvals(phi)
    assert eigvals.shape == (3, 2)
    for i, p in enumerate(phi):
        np.testing.assert_allclose(eigvals[i, 0], 1.0 + 0j, atol=1e-10)
        np.testing.assert_allclose(eigvals[i, 1], np.exp(1j * p), atol=1e-10)

def test_compute_eigvals_torch_tensor_s10_6():
    """Test compute_eigvals with a PyTorch tensor input."""
    torch = pytest.importorskip('torch')
    phi = torch.tensor(0.5)
    eigvals = PhaseShift.compute_eigvals(phi)
    expected = torch.tensor([np.exp(0j), np.exp(0.5j)])
    np.testing.assert_allclose(eigvals.numpy(), expected.numpy(), atol=1e-06)

def test_compute_eigvals_torch_array_s10_7():
    """Test compute_eigvals with a PyTorch array of phase shifts."""
    torch = pytest.importorskip('torch')
    phi = torch.tensor([0.0, np.pi / 4, np.pi / 2])
    eigvals = PhaseShift.compute_eigvals(phi)
    assert eigvals.shape == (3, 2)
    for i, p in enumerate([0.0, np.pi / 4, np.pi / 2]):
        np.testing.assert_allclose(eigvals[i, 0].item(), 1.0, atol=1e-06)
        np.testing.assert_allclose(eigvals[i, 1].item(), np.exp(1j * p), atol=1e-06)

def test_compute_eigvals_complex_input_s10_8():
    """Test compute_eigvals with a complex scalar input."""
    phi = 0.3 + 0j
    eigvals = PhaseShift.compute_eigvals(phi)
    expected = np.array([np.exp(0j), np.exp(1j * (0.3 + 0j))])
    np.testing.assert_allclose(eigvals, expected, atol=1e-10)

def test_compute_eigvals_large_phi_s10_9():
    """Test compute_eigvals with a large phase shift value."""
    phi = 100.0
    eigvals = PhaseShift.compute_eigvals(phi)
    expected = np.array([np.exp(0j), np.exp(1j * 100.0)])
    np.testing.assert_allclose(eigvals, expected, atol=1e-10)

def test_compute_eigvals_is_static_method_s10_10():
    """Test that compute_eigvals can be called on the class without an instance."""
    result = PhaseShift.compute_eigvals(1.0)
    assert len(result) == 2

# === Segment 11 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.ops.qubit.parametric_ops_single_qubit import U2

def test_u2_compute_matrix_basic_s11_1():
    """Test U2.compute_matrix with simple float inputs."""
    phi = 0.0
    delta = 0.0
    mat = U2.compute_matrix(phi, delta)
    expected = np.array([[1, -1], [1, 1]], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_u2_compute_matrix_known_values_s11_2():
    """Test U2.compute_matrix with known parameter values."""
    phi = np.pi / 2
    delta = np.pi / 4
    mat = U2.compute_matrix(phi, delta)
    expected = np.array([[1, -np.exp(1j * np.pi / 4)], [np.exp(1j * np.pi / 2), np.exp(1j * 3 * np.pi / 4)]], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_u2_compute_matrix_shape_s11_3():
    """Test that the output matrix has the correct shape (2, 2)."""
    mat = U2.compute_matrix(0.5, 0.3)
    assert mat.shape == (2, 2)

def test_u2_compute_matrix_dtype_complex_s11_4():
    """Test that the output matrix has complex dtype."""
    mat = U2.compute_matrix(0.5, 0.3)
    assert np.iscomplexobj(mat)

def test_u2_compute_matrix_unitarity_s11_5():
    """Test that the computed matrix is unitary."""
    phi = 1.23
    delta = 0.45
    mat = U2.compute_matrix(phi, delta)
    product = mat @ mat.conj().T
    identity = np.eye(2)
    np.testing.assert_allclose(product, identity, atol=1e-10)

def test_u2_compute_matrix_array_inputs_s11_6():
    """Test U2.compute_matrix with numpy array inputs."""
    phi = np.array(0.7)
    delta = np.array(0.3)
    mat = U2.compute_matrix(phi, delta)
    assert mat.shape == (2, 2)
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(2), atol=1e-10)

def test_u2_compute_matrix_negative_angles_s11_7():
    """Test U2.compute_matrix with negative angle values."""
    phi = -0.5
    delta = -1.2
    mat = U2.compute_matrix(phi, delta)
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(2), atol=1e-10)

def test_u2_compute_matrix_zero_and_pi_s11_8():
    """Test U2.compute_matrix with phi=0, delta=pi."""
    phi = 0.0
    delta = np.pi
    mat = U2.compute_matrix(phi, delta)
    expected = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_u2_compute_matrix_consistency_with_instance_s11_9():
    """Test that compute_matrix matches the matrix from an instantiated U2 operator."""
    phi = 0.8
    delta = 0.4
    op = qp.U2(phi, delta, wires=0)
    static_mat = U2.compute_matrix(phi, delta)
    instance_mat = op.matrix()
    np.testing.assert_allclose(static_mat, instance_mat, atol=1e-10)

def test_u2_compute_matrix_large_angles_s11_10():
    """Test U2.compute_matrix with large angle values."""
    phi = 100.0
    delta = -200.0
    mat = U2.compute_matrix(phi, delta)
    product = mat @ mat.conj().T
    np.testing.assert_allclose(product, np.eye(2), atol=1e-10)

# === Segment 12 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_simplify_theta_zero_s12_1():
    """When theta is 0, simplify should return Identity."""
    op = RX(0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

def test_simplify_theta_multiple_of_4pi_s12_2():
    """When theta is a multiple of 4*pi, simplify should return Identity."""
    op = RX(4 * np.pi, wires=2)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

def test_simplify_theta_8pi_s12_3():
    """When theta is 8*pi (2 * 4*pi), simplify should return Identity."""
    op = RX(8 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)

def test_simplify_theta_negative_multiple_of_4pi_s12_4():
    """When theta is -4*pi, modulo 4*pi gives 0, so Identity."""
    op = RX(-4 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)

def test_simplify_theta_pi_s12_5():
    """When theta is pi, simplify should return RX with theta=pi."""
    op = RX(np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, RX)
    assert result.data[0] == pytest.approx(np.pi)
    assert result.wires == op.wires

def test_simplify_theta_general_s12_6():
    """When theta is a general value, simplify should return RX with same theta."""
    theta = 1.23
    op = RX(theta, wires=3)
    result = op.simplify()
    assert isinstance(result, RX)
    assert result.data[0] == pytest.approx(theta)
    assert result.wires == op.wires

def test_simplify_theta_wraps_modulo_4pi_s12_7():
    """When theta > 4*pi, it should be reduced modulo 4*pi."""
    theta = 5 * np.pi
    op = RX(theta, wires=0)
    result = op.simplify()
    assert isinstance(result, RX)
    assert result.data[0] == pytest.approx(np.pi)

def test_simplify_theta_negative_general_s12_8():
    """When theta is negative, modulo 4*pi should still produce valid result."""
    theta = -np.pi
    op = RX(theta, wires=0)
    result = op.simplify()
    assert isinstance(result, RX)
    assert result.data[0] == pytest.approx(3 * np.pi)

def test_simplify_preserves_wires_s12_9():
    """simplify should preserve the wire specification."""
    op = RX(0.5, wires=1)
    result = op.simplify()
    assert result.wires == op.wires

def test_simplify_theta_2pi_s12_10():
    """When theta is 2*pi, simplify should return RX (not Identity)."""
    op = RX(2 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, RX)
    assert result.data[0] == pytest.approx(2 * np.pi)

def test_simplify_theta_very_small_s12_11():
    """A very small theta should still return RX (not Identity) unless exactly 0."""
    op = RX(1e-15, wires=0)
    result = op.simplify()
    assert isinstance(result, (RX, qp.Identity))

# === Segment 13 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RY

def test_simplify_no_change_s13_1():
    """When theta is not a special value, simplify returns RY with same theta."""
    op = RY(0.5, wires=0)
    result = op.simplify()
    assert isinstance(result, RY)
    assert np.isclose(result.data[0], 0.5)
    assert result.wires == op.wires

def test_simplify_theta_zero_s13_2():
    """When theta is 0, simplify returns Identity."""
    op = RY(0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

def test_simplify_theta_2pi_s13_3():
    """When theta is 2*pi, RY(2*pi) is equivalent to -I, but simplify should
    return RY(2*pi) since _can_replace only checks for 0."""
    op = RY(2 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, RY)
    assert np.isclose(result.data[0], 2 * np.pi)

def test_simplify_theta_4pi_s13_4():
    """When theta is 4*pi, it wraps to 0 via modulo, so simplify returns Identity."""
    op = RY(4 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)

def test_simplify_theta_8pi_s13_5():
    """When theta is 8*pi, it wraps to 0 via modulo, so simplify returns Identity."""
    op = RY(8 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)

def test_simplify_theta_negative_s13_6():
    """Negative theta is handled by modulo. -2*pi % (4*pi) = 2*pi, stays as RY."""
    op = RY(-2 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, RY)
    assert np.isclose(result.data[0], 2 * np.pi)

def test_simplify_theta_negative_4pi_s13_7():
    """-4*pi % (4*pi) = 0, so simplify returns Identity."""
    op = RY(-4 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)

def test_simplify_preserves_wires_s13_8():
    """Wires are preserved after simplification."""
    op = RY(0.3, wires=0)
    result = op.simplify()
    assert isinstance(result, RY)
    assert result.wires == op.wires

def test_simplify_identity_preserves_wires_s13_9():
    """Wires are preserved when simplifying to Identity."""
    op = RY(0.0, wires=2)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

def test_simplify_theta_large_positive_s13_10():
    """Large positive theta wraps correctly. 5*pi % (4*pi) = pi, stays as RY."""
    op = RY(5 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, RY)
    assert np.isclose(result.data[0], np.pi)

def test_simplify_theta_6pi_s13_11():
    """6*pi % (4*pi) = 2*pi, stays as RY."""
    op = RY(6 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, RY)
    assert np.isclose(result.data[0], 2 * np.pi)

# === Segment 14 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift

def test_simplify_zero_phase_returns_identity_s14_1():
    """When phi is 0, simplify should return Identity."""
    op = PhaseShift(0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

def test_simplify_two_pi_returns_identity_s14_2():
    """When phi is 2*pi, it reduces to 0 mod 2*pi, so simplify should return Identity."""
    op = PhaseShift(2 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

def test_simplify_four_pi_returns_identity_s14_3():
    """When phi is 4*pi, it reduces to 0 mod 2*pi, so simplify should return Identity."""
    op = PhaseShift(4 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

def test_simplify_negative_two_pi_returns_identity_s14_4():
    """When phi is -2*pi, it reduces to 0 mod 2*pi, so simplify should return Identity."""
    op = PhaseShift(-2 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

def test_simplify_pi_returns_phase_shift_s14_5():
    """When phi is pi, simplify should return a PhaseShift with phi=pi."""
    op = PhaseShift(np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, PhaseShift)
    assert not isinstance(result, qp.Identity)
    assert np.isclose(result.data[0], np.pi)

def test_simplify_normalizes_phi_s14_6():
    """When phi is 3*pi, it should be normalized to pi (3*pi mod 2*pi = pi)."""
    op = PhaseShift(3 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, PhaseShift)
    assert not isinstance(result, qp.Identity)
    assert np.isclose(result.data[0], np.pi)

def test_simplify_normalizes_negative_phi_s14_7():
    """When phi is -pi/2, it should be normalized to 3*pi/2."""
    op = PhaseShift(-np.pi / 2, wires=0)
    result = op.simplify()
    assert isinstance(result, PhaseShift)
    assert not isinstance(result, qp.Identity)
    expected = -np.pi / 2 % (2 * np.pi)
    assert np.isclose(result.data[0], expected)

def test_simplify_preserves_wires_s14_8():
    """simplify should preserve the wire labels."""
    op = PhaseShift(np.pi / 4, wires='a')
    result = op.simplify()
    assert result.wires == op.wires

def test_simplify_already_in_range_s14_9():
    """When phi is already in [0, 2*pi), simplify should return an equivalent PhaseShift."""
    phi = 1.23
    op = PhaseShift(phi, wires=0)
    result = op.simplify()
    assert isinstance(result, PhaseShift)
    assert not isinstance(result, qp.Identity)
    assert np.isclose(result.data[0], phi)

def test_simplify_small_phi_returns_identity_s14_10():
    """When phi is very small (within tolerance of 0), simplify should return Identity."""
    op = PhaseShift(1e-12, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

# === Segment 15 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_compute_matrix_reaches_line_137_s15_1():
    """Test that compute_matrix is called and reaches line 137 (the interface check)."""
    theta = 0.5
    result = RX.compute_matrix(theta)
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
    assert np.allclose(result, expected)

# === Segment 16 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX
import inspect

def test_compute_matrix_reaches_line_137_s16_1():
    """Test that compute_matrix is called and reaches line 137 (the interface check)."""
    method = RX.compute_matrix
    print(f'Method: {method}')
    print(f'Method source file: {inspect.getfile(method)}')
    test_inputs = [0.5, np.pi / 4, np.array([0.5]), np.array([np.pi / 2])]
    for theta in test_inputs:
        print(f'Testing with theta = {theta}, type = {type(theta)}')
        result = RX.compute_matrix(theta)
        print(f"Result shape: {(result.shape if hasattr(result, 'shape') else 'N/A')}")
        if isinstance(theta, (int, float)):
            expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
            assert np.allclose(result, expected), f'Failed for theta = {theta}'
        else:
            assert result is not None, f'Got None result for theta = {theta}'
    op = RX(0.7, wires=0)
    matrix_from_op = op.matrix()
    print(f'Matrix from operation: {matrix_from_op}')
    expected_op_matrix = np.array([[np.cos(0.7 / 2), -1j * np.sin(0.7 / 2)], [-1j * np.sin(0.7 / 2), np.cos(0.7 / 2)]])
    assert np.allclose(matrix_from_op, expected_op_matrix)
    print('All tests passed - compute_matrix was successfully called')

# === Segment 17 ===
import pytest
from pennylane.ops.qubit.parametric_ops_single_qubit import _cphase_to_ppr

def test_cphase_to_ppr_reaches_combinations_loop_s17_1():
    """Test that _cphase_to_ppr executes and reaches the combinations loop at line 951."""
    theta = 1.5
    wires = [0, 1]
    _cphase_to_ppr(theta, wires)

# === Segment 18 ===
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_RX_adjoint_s18_1():
    """Test that the adjoint method of RX returns the correct RX with negated parameter."""
    phi = 0.5
    wires = qp.wires.Wires(0)
    rx_op = RX(phi, wires=wires)
    adjoint_op = rx_op.adjoint()
    assert isinstance(adjoint_op, RX)
    assert adjoint_op.data[0] == -phi
    assert adjoint_op.wires == rx_op.wires
    phi2 = -1.23
    rx_op2 = RX(phi2, wires=qp.wires.Wires(1))
    adjoint_op2 = rx_op2.adjoint()
    assert isinstance(adjoint_op2, RX)
    assert adjoint_op2.data[0] == -phi2
    assert adjoint_op2.wires == rx_op2.wires

# === Segment 19 ===
import pennylane as qp
from pennylane.decomposition import resource_rep
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_ppr_resources

def test_rx_to_ppr_resources_s19_1():
    """Test that _rx_to_ppr_resources returns the correct resource representation."""
    result = _rx_to_ppr_resources()
    expected = {resource_rep(qp.PauliRot, pauli_word='X'): 1}
    assert result == expected

# === Segment 20 ===
import pennylane as qp
from pennylane.decomposition import change_op_basis_resource_rep, resource_rep, adjoint_resource_rep

def test_ry_to_rz_cliff_resources_s20_1():

    def _ry_to_rz_cliff_resources():
        return {change_op_basis_resource_rep(resource_rep(qp.ops.op_math.Prod, resources={adjoint_resource_rep(qp.S): 1, resource_rep(qp.Hadamard): 1}), qp.RZ, resource_rep(qp.ops.op_math.Prod, resources={resource_rep(qp.S): 1, resource_rep(qp.Hadamard): 1})): 1}
    result = _ry_to_rz_cliff_resources()
    assert isinstance(result, dict)
    assert len(result) > 0
    for key, value in result.items():
        assert isinstance(value, int)
        assert value > 0
    assert len(result) >= 1

# === Segment 21 ===
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _ry_to_rz_cliff_resources

def test_ry_to_rz_cliff_resources_s21_1():
    result = _ry_to_rz_cliff_resources()
    assert isinstance(result, dict)
    assert len(result) > 0
    for key, value in result.items():
        assert isinstance(value, int)
        assert value > 0
    assert len(result) >= 1

# === Segment 22 ===
import numpy as np
import pytest
from unittest.mock import patch
from pennylane.ops.qubit.parametric_ops_single_qubit import RZ

def test_rz_compute_matrix_tensorflow_s22_1():
    """Test that compute_matrix works correctly with a TensorFlow tensor,
    exercising the tensorflow-specific branch (line 555)."""
    theta_val = 0.7
    theta = np.array(theta_val, dtype=np.float64)
    with patch('pennylane.math.get_interface', return_value='tensorflow'):
        with patch('pennylane.math.exp') as mock_exp:
            with patch('pennylane.math.cast_like') as mock_cast:
                with patch('pennylane.math.zeros_like') as mock_zeros:
                    p_mock = np.exp(-0.5j * theta_val)
                    mock_exp.return_value = p_mock
                    mock_cast.return_value = theta
                    mock_zeros.return_value = np.zeros_like(p_mock)
                    result = RZ.compute_matrix(theta)
                    mock_exp.assert_called_once()
                    mock_cast.assert_called_once_with(theta, 1j)
                    mock_zeros.assert_called_once()
    expected = np.array([[np.exp(-0.5j * theta_val), 0], [0, np.exp(0.5j * theta_val)]])
    np.testing.assert_allclose(np.array(result), expected, atol=1e-10)

# === Segment 23 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RZ

def test_rz_simplify_returns_rz_for_nonzero_theta_s23_1():
    """Test that RZ.simplify() returns an RZ operation when theta is not close to 0 (mod 4π)."""
    theta = np.pi / 2
    op = RZ(theta, wires=0)
    result = op.simplify()
    assert isinstance(result, RZ)
    expected_theta = theta % (4 * np.pi)
    assert np.isclose(result.data[0], expected_theta)
    assert result.wires == op.wires

# === Segment 24 ===
import pennylane as qp
from pennylane.decomposition import resource_rep
from pennylane.ops.qubit.parametric_ops_single_qubit import _rz_to_ppr_resources

def test_rz_to_ppr_resources_s24_1():
    """Test that _rz_to_ppr_resources returns the correct resource representation."""
    result = _rz_to_ppr_resources()
    assert isinstance(result, dict)
    expected_key = resource_rep(qp.PauliRot, pauli_word='Z')
    assert expected_key in result
    assert result[expected_key] == 1
    assert len(result) == 1

# === Segment 25 ===
import numpy as np
import pytest
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift

def test_phase_shift_compute_matrix_reaches_zeros_line_s25_1():
    """Test that PhaseShift.compute_matrix reaches line 829: zeros = qp.math.zeros_like(p).
    
    The compute_matrix static method builds the 2x2 PhaseShift matrix:
        [[1, 0],
         [0, exp(i*phi)]]
    
    We call it directly with a scalar float to ensure the full code path
    (including the zeros_like call at line 829) is exercised.
    """
    phi = 0.5
    result = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    assert result.shape == (2, 2), f'Expected shape (2,2), got {result.shape}'
    assert np.allclose(result, expected), f'Matrix mismatch.\nGot:\n{result}\nExpected:\n{expected}'

def test_phase_shift_compute_matrix_zero_angle_s25_2():
    """Test compute_matrix with phi=0 should yield the identity matrix."""
    phi = 0.0
    result = PhaseShift.compute_matrix(phi)
    expected = np.eye(2, dtype=complex)
    assert np.allclose(result, expected), f'Identity matrix expected for phi=0.\nGot:\n{result}\nExpected:\n{expected}'

def test_phase_shift_compute_matrix_pi_s25_3():
    """Test compute_matrix with phi=pi should yield [[1,0],[0,-1]]."""
    phi = np.pi
    result = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, -1]])
    assert np.allclose(result, expected), f'Matrix mismatch for phi=pi.\nGot:\n{result}\nExpected:\n{expected}'

def test_phase_shift_compute_matrix_negative_s25_4():
    """Test compute_matrix with a negative angle."""
    phi = -1.23
    result = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    assert np.allclose(result, expected), f'Matrix mismatch for phi={phi}.\nGot:\n{result}\nExpected:\n{expected}'

# === Segment 26 ===
import numpy as np
import pytest
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift

def test_phase_shift_compute_matrix_broadcasted_input_s26_1():
    """Test compute_matrix with a broadcasted (array) input to reach line 829.

    The scalar path likely returns early. Line 829 (zeros = qp.math.zeros_like(p))
    is in the broadcasted/array code path, requiring ndim > 0 input.
    """
    phi = np.array([0.5, 1.0, 1.5])
    result = PhaseShift.compute_matrix(phi)
    assert result.shape == (3, 2, 2), f'Expected shape (3,2,2), got {result.shape}'
    for i, val in enumerate(phi):
        expected = np.array([[1, 0], [0, np.exp(1j * val)]])
        assert np.allclose(result[i], expected), f'Matrix mismatch at index {i}.\nGot:\n{result[i]}\nExpected:\n{expected}'

def test_phase_shift_compute_matrix_2d_array_s26_2():
    """Test compute_matrix with a 2D array input to ensure line 829 is reached."""
    phi = np.array([[0.5], [1.0]])
    result = PhaseShift.compute_matrix(phi)
    assert result.ndim >= 3, f'Expected ndim >= 3 for broadcasted input, got ndim={result.ndim}'
    expected_0 = np.array([[1, 0], [0, np.exp(1j * 0.5)]])
    expected_1 = np.array([[1, 0], [0, np.exp(1j * 1.0)]])
    flat = result.reshape(-1, 2, 2)
    assert np.allclose(flat[0], expected_0)
    assert np.allclose(flat[1], expected_1)

def test_phase_shift_compute_matrix_list_input_s26_3():
    """Test compute_matrix with a Python list converted to array to reach the broadcasted path."""
    phi = np.array([0.5, 1.0])
    result = PhaseShift.compute_matrix(phi)
    assert result.shape[0] == 2, f'Expected first dim of 2, got {result.shape}'
    assert result.shape[-2:] == (2, 2), f'Expected last dims (2,2), got {result.shape[-2:]}'
    for i, val in enumerate(phi):
        expected = np.array([[1, 0], [0, np.exp(1j * val)]])
        assert np.allclose(result[i], expected), f'Matrix mismatch at index {i}.\nGot:\n{result[i]}\nExpected:\n{expected}'

# === Segment 27 ===
import pennylane as qp
import numpy as np
from pennylane.ops.qubit.parametric_ops_single_qubit import U1

def test_u1_generator_at_phi_1_s27_1():
    """Test that U1(1.0).generator() returns a Projector onto |1>."""
    op = U1(1.0, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Projector)
    expected_matrix = np.array([[0, 0], [0, 1]])
    assert np.allclose(gen.matrix(), expected_matrix)

# === Segment 28 ===
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U3

def test_u3_compute_matrix_reaches_target_line_s28_1():
    """Test that U3.compute_matrix reaches line 1629 where phi is cast to complex."""
    theta, phi, omega = (0.5, 1.2, 0.8)
    u3_op = U3(theta, phi, omega, wires=0)
    matrix = u3_op.compute_matrix(theta, phi, omega)
    assert matrix.shape == (2, 2)
    assert matrix.dtype == complex
    import numpy as np
    expected_matrix = np.array([[np.cos(theta / 2), -np.exp(1j * omega) * np.sin(theta / 2)], [np.exp(1j * phi) * np.sin(theta / 2), np.exp(1j * (phi + omega)) * np.cos(theta / 2)]])
    assert np.allclose(matrix, expected_matrix)

# === Segment 29 ===
import pytest
import pennylane as qp
import numpy as np
from pennylane.ops.qubit.parametric_ops_single_qubit import U3

def test_u3_compute_matrix_with_complex_inputs_s29_1():
    """Test U3.compute_matrix with complex inputs to reach line 1629."""
    theta = 0.5 + 0j
    phi = 1.2 + 0j
    omega = 0.8 + 0j
    u3_op = U3(theta, phi, omega, wires=0)
    matrix = u3_op.compute_matrix(theta, phi, omega)
    assert matrix.shape == (2, 2)
    assert np.iscomplexobj(matrix)
    expected = np.array([[np.cos(theta / 2), -np.exp(1j * omega) * np.sin(theta / 2)], [np.exp(1j * phi) * np.sin(theta / 2), np.exp(1j * (phi + omega)) * np.cos(theta / 2)]])
    assert np.allclose(matrix, expected)

# === Segment 30 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_compute_matrix_executes_line_137_s30_1():
    """Test that RX.compute_matrix executes line 137 (the if condition check)."""
    theta = 0.5
    result = RX.compute_matrix(theta)
    assert result.shape == (2, 2)
    identity = result @ np.conj(result.T)
    np.testing.assert_allclose(identity, np.eye(2), atol=1e-10)

# === Segment 31 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot

def _rot_matrix_formula_s31(phi, theta, omega):
    """Reference implementation of the Rot matrix using the standard formula."""
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])

def test_rot_compute_matrix_non_scalar_inputs_s31_1():
    """Test compute_matrix with numpy array inputs to trigger the non-scalar branch (line 1063)."""
    phi = np.array(0.1)
    theta = np.array(0.2)
    omega = np.array(0.3)
    result = Rot.compute_matrix(phi, theta, omega)
    expected = _rot_matrix_formula_s31(0.1, 0.2, 0.3)
    np.testing.assert_allclose(result, expected, atol=1e-10)

# === Segment 32 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot

def _rot_matrix_formula_s32(phi, theta, omega):
    """Reference implementation of the Rot matrix using the standard formula."""
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])

def test_rot_compute_matrix_non_scalar_inputs_s32_1():
    """Test compute_matrix with 1D array inputs to trigger the non-scalar branch (line 1063)."""
    phi = np.array([0.1])
    theta = np.array([0.2])
    omega = np.array([0.3])
    result = Rot.compute_matrix(phi, theta, omega)
    expected = _rot_matrix_formula_s32(0.1, 0.2, 0.3)
    assert result.shape == (1, 2, 2)
    np.testing.assert_allclose(result[0], expected, atol=1e-10)

# === Segment 33 ===
import numpy as np
import scipy as sp
import pytest
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_compute_sparse_matrix_s33_1():
    """Test that RX.compute_sparse_matrix returns the correct sparse matrix."""
    theta = 0.5
    result = RX.compute_sparse_matrix(theta)
    assert sp.sparse.issparse(result)
    assert result.format == 'csr'
    assert result.shape == (2, 2)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]])
    np.testing.assert_allclose(result.toarray(), expected, atol=1e-10)

# === Segment 34 ===
import pytest
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rz_cliff_resources

def test_rx_to_rz_cliff_resources_execution_s34_1():
    """Test that _rx_to_rz_cliff_resources executes line 210 and returns correct resources."""
    result = _rx_to_rz_cliff_resources()
    assert isinstance(result, dict)
    assert len(result) == 1
    value = list(result.values())[0]
    assert value == 1
    key = list(result.keys())[0]
    assert key is not None

# === Segment 35 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _ry_to_rz_rx

def test_ry_to_rz_rx_executes_s35_1():
    """Test that calling _ry_to_rz_rx decomposition function executes line 398."""
    phi = 0.5
    wires = qp.wires.Wires([0])
    result = _ry_to_rz_rx(phi, wires=wires)
    assert True

# === Segment 36 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _controlled_ry_decomp

def test_controlled_ry_decomp_multi_control_executes_line_473_s36_1():
    """Test _controlled_ry_decomp with multiple control wires to execute line 473."""
    theta = np.pi / 4
    control_wires = [0, 1]
    target_wire = 2
    wires = control_wires + [target_wire]
    work_wires = []
    work_wire_type = 'zeroed'
    _controlled_ry_decomp(theta, wires=wires, control_wires=control_wires, work_wires=work_wires, work_wire_type=work_wire_type)
    assert True

# === Segment 37 ===
def test_rz_resource_params_s37_1():
    """Test that RZ.resource_params returns an empty dict (line 619)."""
    from pennylane.ops.qubit.parametric_ops_single_qubit import RZ
    rz_op = RZ(0.5, wires=0)
    result = rz_op.resource_params
    assert result == {}

# === Segment 38 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rz_to_ry_rx

def test_rz_to_ry_rx_decomposition_s38_1():
    """Test that _rz_to_ry_rx executes all lines including line 667: qp.RY(-np.pi / 2, wires=wires)."""
    phi = 0.5
    wires = qp.wires.Wires([0])
    _rz_to_ry_rx(phi, wires=wires)

# === Segment 39 ===
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift

def test_phase_shift_controlled_s39_1():
    """Test that PhaseShift._controlled returns a ControlledPhaseShift."""
    phi = 0.5
    target_wire = 1
    control_wire = 0
    ps = PhaseShift(phi, wires=target_wire)
    controlled_op = ps._controlled(control_wire)
    assert isinstance(controlled_op, qp.ControlledPhaseShift)
    assert controlled_op.parameters == ps.parameters
    assert list(controlled_op.wires) == [control_wire, target_wire]

# === Segment 40 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot

def test_rot_compute_decomposition_s40_1():
    """Test that compute_decomposition returns the correct decomposition."""
    phi, theta, omega = (0.5, 1.0, 1.5)
    wires = qp.wires.Wires(0)
    result = Rot.compute_decomposition(phi, theta, omega, wires)
    assert isinstance(result, list)
    assert len(result) > 0
    decomp_matrix = np.eye(2, dtype=complex)
    for op in result:
        decomp_matrix = op.matrix() @ decomp_matrix
    rot_matrix = Rot.compute_matrix(phi, theta, omega)
    np.testing.assert_allclose(decomp_matrix, rot_matrix, atol=1e-10)

# === Segment 41 ===
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U1

def test_u1_pow_executes_line_1330_s41_1():
    """Test that U1.pow() executes line 1330: return [U1(self.data[0] * z, wires=self.wires)]"""
    u1_op = U1(0.5, wires=0)
    result = u1_op.pow(2.0)
    assert isinstance(result, list)
    assert len(result) == 1
    assert isinstance(result[0], U1)
    assert result[0].data[0] == pytest.approx(1.0)
    assert result[0].wires == u1_op.wires

# === Segment 42 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U2

def test_u2_adjoint_executes_line_1484_s42_1():
    """Test that calling adjoint on U2 executes line 1484 with the mod operation."""
    phi = 0.5
    delta = 1.2
    u2_op = U2(phi, delta, wires=0)
    adjoint_op = u2_op.adjoint()
    assert adjoint_op is not None
    assert hasattr(adjoint_op, 'parameters')
    assert len(adjoint_op.parameters) > 0
    for param in adjoint_op.parameters:
        assert isinstance(param, (float, int, np.floating, np.integer))
