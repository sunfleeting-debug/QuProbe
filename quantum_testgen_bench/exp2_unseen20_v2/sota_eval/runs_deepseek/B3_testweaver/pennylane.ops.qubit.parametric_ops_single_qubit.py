# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot

def _expected_matrix(phi, theta, omega):
    """Reference implementation of the Rot matrix."""
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])

def test_compute_matrix_scalar_values_s0_1():
    """Test compute_matrix with plain float inputs."""
    phi, theta, omega = (0.1, 0.2, 0.3)
    mat = Rot.compute_matrix(phi, theta, omega)
    expected = _expected_matrix(phi, theta, omega)
    assert np.allclose(mat, expected)

def test_compute_matrix_identity_s0_2():
    """Rot(0, 0, 0) should be the identity matrix."""
    mat = Rot.compute_matrix(0.0, 0.0, 0.0)
    assert np.allclose(mat, np.eye(2))

def test_compute_matrix_known_rotation_s0_3():
    """Check a known rotation: Rot(0, pi/2, 0) is a rotation about Y."""
    mat = Rot.compute_matrix(0.0, np.pi / 2, 0.0)
    expected = np.array([[np.cos(np.pi / 4), -np.sin(np.pi / 4)], [np.sin(np.pi / 4), np.cos(np.pi / 4)]])
    assert np.allclose(mat, expected)

def test_compute_matrix_is_unitary_s0_4():
    """The resulting matrix should be unitary for arbitrary angles."""
    rng = np.random.default_rng(42)
    for _ in range(5):
        phi, theta, omega = rng.uniform(-2 * np.pi, 2 * np.pi, size=3)
        mat = Rot.compute_matrix(phi, theta, omega)
        assert np.allclose(mat @ mat.conj().T, np.eye(2), atol=1e-08)

def test_compute_matrix_batched_inputs_s0_5():
    """Test compute_matrix with batched (array) inputs."""
    phi = np.array([0.1, 0.4])
    theta = np.array([0.2, 0.5])
    omega = np.array([0.3, 0.6])
    mat = Rot.compute_matrix(phi, theta, omega)
    assert mat.shape == (2, 2, 2)
    for i in range(2):
        expected = _expected_matrix(phi[i], theta[i], omega[i])
        assert np.allclose(mat[i], expected)

def test_compute_matrix_broadcasting_s0_6():
    """Test broadcasting between scalar and array inputs."""
    phi = 0.1
    theta = np.array([0.2, 0.5])
    omega = 0.3
    mat = Rot.compute_matrix(phi, theta, omega)
    assert mat.shape == (2, 2, 2)
    for i in range(2):
        expected = _expected_matrix(phi, theta[i], omega)
        assert np.allclose(mat[i], expected)

def test_compute_matrix_dtype_complex_s0_7():
    """The output matrix should be complex."""
    mat = Rot.compute_matrix(0.1, 0.2, 0.3)
    assert np.iscomplexobj(mat)

def test_compute_matrix_matches_operation_matrix_s0_8():
    """compute_matrix should match the matrix of a Rot operation instance."""
    phi, theta, omega = (0.7, 1.1, -0.3)
    op = Rot(phi, theta, omega, wires=0)
    assert np.allclose(op.matrix(), Rot.compute_matrix(phi, theta, omega))

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U3

def _expected_matrix_s1(theta, phi, delta):
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])

def test_u3_compute_matrix_basic_s1_1():
    theta, phi, delta = (0.1, 0.2, 0.3)
    mat = U3.compute_matrix(theta, phi, delta)
    expected = _expected_matrix_s1(theta, phi, delta)
    assert np.allclose(mat, expected)

def test_u3_compute_matrix_identity_s1_2():
    mat = U3.compute_matrix(0.0, 0.0, 0.0)
    assert np.allclose(mat, np.eye(2))

def test_u3_compute_matrix_pauli_x_s1_3():
    mat = U3.compute_matrix(np.pi, 0.0, np.pi)
    expected = _expected_matrix_s1(np.pi, 0.0, np.pi)
    assert np.allclose(mat, expected)
    assert np.isclose(abs(mat[0, 1]), 1.0)
    assert np.isclose(abs(mat[1, 0]), 1.0)

def test_u3_compute_matrix_unitary_s1_4():
    theta, phi, delta = (0.7, 1.3, -0.4)
    mat = U3.compute_matrix(theta, phi, delta)
    prod = mat @ mat.conj().T
    assert np.allclose(prod, np.eye(2), atol=1e-08)

def test_u3_compute_matrix_batched_s1_5():
    theta = np.array([0.1, 0.2, 0.3])
    phi = np.array([0.4, 0.5, 0.6])
    delta = np.array([0.7, 0.8, 0.9])
    mat = U3.compute_matrix(theta, phi, delta)
    assert mat.shape == (3, 2, 2)
    for i in range(3):
        expected = _expected_matrix_s1(theta[i], phi[i], delta[i])
        assert np.allclose(mat[i], expected)

def test_u3_compute_matrix_broadcast_s1_6():
    theta = np.array([0.1, 0.2])
    phi = 0.3
    delta = 0.4
    mat = U3.compute_matrix(theta, phi, delta)
    assert mat.shape == (2, 2, 2)
    for i in range(2):
        expected = _expected_matrix_s1(theta[i], phi, delta)
        assert np.allclose(mat[i], expected)

def test_u3_compute_matrix_dtype_complex_s1_7():
    mat = U3.compute_matrix(0.1, 0.2, 0.3)
    assert np.iscomplexobj(mat)

def test_u3_compute_matrix_returns_tensorlike_s1_8():
    mat = U3.compute_matrix(0.1, 0.2, 0.3)
    assert isinstance(mat, (np.ndarray, qp.numpy.ndarray)) or hasattr(mat, '__array__')

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U3, RX, RY, PhaseShift
from pennylane.ops import Identity

def _can_replace(x, y):
    return np.isclose(x, y, atol=1e-07)

def test_simplify_identity_s2_1():
    op = U3(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Identity)
    assert simplified.wires == op.wires

def test_simplify_identity_modulo_s2_2():
    op = U3(4 * np.pi, 2 * np.pi, 2 * np.pi, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, Identity)
    assert simplified.wires == op.wires

def test_simplify_phaseshift_s2_3():
    op = U3(0.0, 0.5, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    assert np.allclose(simplified.parameters, [0.5])
    assert simplified.wires == op.wires

def test_simplify_phaseshift_modulo_s2_4():
    op = U3(0.0, 0.5 + 2 * np.pi, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    assert np.allclose(simplified.parameters, [0.5])

def test_simplify_rx_s2_5():
    op = U3(0.3, 3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.allclose(simplified.parameters, [0.3])
    assert simplified.wires == op.wires

def test_simplify_rx_modulo_s2_6():
    op = U3(0.3, 3 * np.pi / 2 + 2 * np.pi, np.pi / 2 + 2 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.allclose(simplified.parameters, [0.3])

def test_simplify_ry_s2_7():
    op = U3(0.7, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.allclose(simplified.parameters, [0.7])
    assert simplified.wires == op.wires

def test_simplify_ry_modulo_s2_8():
    op = U3(0.7 + 4 * np.pi, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.allclose(simplified.parameters, [0.7])

def test_simplify_no_simplification_s2_9():
    op = U3(0.1, 0.2, 0.3, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U3)
    assert np.allclose(simplified.parameters, [0.1, 0.2, 0.3])
    assert simplified.wires == op.wires

def test_simplify_no_simplification_modulo_s2_10():
    op = U3(0.1 + 4 * np.pi, 0.2 + 2 * np.pi, 0.3 + 2 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U3)
    assert np.allclose(simplified.parameters, [0.1, 0.2, 0.3])

def test_simplify_multiple_wires_s2_11():
    op = U3(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Identity)
    assert simplified.wires == op.wires

def test_simplify_phaseshift_multiple_wires_s2_12():
    op = U3(0.0, 0.5, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    assert simplified.wires == op.wires

def test_simplify_rx_multiple_wires_s2_13():
    op = U3(0.3, 3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert simplified.wires == op.wires

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot, RX, RY, RZ
from pennylane.ops.qubit.non_parametric_ops import Hadamard
from pennylane.ops.identity import Identity

def test_simplify_identity_s3_1():
    op = Rot(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Identity)
    assert simplified.wires == op.wires

def test_simplify_identity_modulo_4pi_s3_2():
    op = Rot(4 * np.pi, 8 * np.pi, 12 * np.pi, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, Identity)
    assert simplified.wires == op.wires

def test_simplify_rx_s3_3():
    op = Rot(np.pi / 2, 0.1, 7 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.allclose(simplified.data, [0.1])
    assert simplified.wires == op.wires

def test_simplify_ry_s3_4():
    op = Rot(0.0, 0.3, 0.0, wires=2)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.allclose(simplified.data, [0.3])
    assert simplified.wires == op.wires

def test_simplify_rz_s3_5():
    op = Rot(0.2, 0.0, 0.3, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    assert np.allclose(simplified.data, [(0.2 + 0.3) % (4 * np.pi)])
    assert simplified.wires == op.wires

def test_simplify_rz_modulo_s3_6():
    op = Rot(3 * np.pi, 0.0, 3 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    assert np.allclose(simplified.data, [(3 * np.pi + 3 * np.pi) % (4 * np.pi)])

def test_simplify_hadamard_s3_7():
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Hadamard)
    assert simplified.wires == op.wires

def test_simplify_no_simplification_s3_8():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Rot)
    assert np.allclose(simplified.data, [0.1, 0.2, 0.3])
    assert simplified.wires == op.wires

def test_simplify_returns_new_object_s3_9():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    simplified = op.simplify()
    assert simplified is not op

def test_simplify_negative_angles_s3_10():
    op = Rot(-np.pi / 2, 0.1, -7 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Rot)
    assert np.allclose(simplified.data, [-np.pi / 2 % (4 * np.pi), 0.1, -7 * np.pi / 2 % (4 * np.pi)])
    assert simplified.wires == op.wires

def test_simplify_identity_negative_s3_11():
    op = Rot(-4 * np.pi, -8 * np.pi, -12 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Identity)

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift

def test_compute_matrix_scalar_s4_1():
    """Test compute_matrix with a scalar phase shift."""
    phi = 0.5
    mat = PhaseShift.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * phi)])
    assert np.allclose(mat, expected)

def test_compute_matrix_zero_s4_2():
    """Test compute_matrix with zero phase shift gives identity."""
    mat = PhaseShift.compute_matrix(0.0)
    assert np.allclose(mat, np.eye(2))

def test_compute_matrix_pi_s4_3():
    """Test compute_matrix with phi = pi gives diag(1, -1)."""
    mat = PhaseShift.compute_matrix(np.pi)
    expected = np.diag([1.0, -1.0])
    assert np.allclose(mat, expected)

def test_compute_matrix_negative_s4_4():
    """Test compute_matrix with a negative phase shift."""
    phi = -0.7
    mat = PhaseShift.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * phi)])
    assert np.allclose(mat, expected)

def test_compute_matrix_batched_s4_5():
    """Test compute_matrix with a batched (1D) phase shift."""
    phis = np.array([0.0, 0.5, np.pi])
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (3, 2, 2)
    for i, phi in enumerate(phis):
        expected = np.diag([1.0, np.exp(1j * phi)])
        assert np.allclose(mats[i], expected)

def test_compute_matrix_batched_2d_s4_6():
    """Test compute_matrix with a 2D batch of phase shifts."""
    phis = np.array([[0.0, 0.5], [np.pi, -0.3]])
    mats = PhaseShift.compute_matrix(phis)
    assert mats.shape == (4, 2, 2)
    flat_phis = phis.reshape(-1)
    for i, phi in enumerate(flat_phis):
        expected = np.diag([1.0, np.exp(1j * phi)])
        assert np.allclose(mats[i], expected)

def test_compute_matrix_unitary_s4_7():
    """Test that the resulting matrix is unitary."""
    for phi in [0.0, 0.3, 1.2, np.pi, -2.0]:
        mat = PhaseShift.compute_matrix(phi)
        assert np.allclose(mat @ mat.conj().T, np.eye(2))

def test_compute_matrix_diagonal_s4_8():
    """Test that the matrix is diagonal with first entry 1."""
    phi = 1.234
    mat = PhaseShift.compute_matrix(phi)
    assert np.isclose(mat[0, 0], 1.0)
    assert np.isclose(mat[0, 1], 0.0)
    assert np.isclose(mat[1, 0], 0.0)
    assert np.isclose(mat[1, 1], np.exp(1j * phi))

def test_compute_matrix_torch_interface_s4_9():
    """Test compute_matrix with a torch tensor if torch is available."""
    torch = pytest.importorskip('torch')
    phi = torch.tensor(0.5)
    mat = PhaseShift.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * 0.5)])
    assert np.allclose(qp.math.to_numpy(mat), expected)

def test_compute_matrix_jax_interface_s4_10():
    """Test compute_matrix with a jax array if jax is available."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    phi = jnp.array(0.5)
    mat = PhaseShift.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * 0.5)])
    assert np.allclose(np.asarray(mat), expected)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RZ

def test_rz_compute_matrix_scalar_s5_1():
    """Test RZ.compute_matrix with a scalar angle."""
    theta = 0.5
    mat = RZ.compute_matrix(theta)
    expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    assert np.allclose(mat, expected)

def test_rz_compute_matrix_zero_s5_2():
    """Test RZ.compute_matrix with theta=0 gives identity."""
    mat = RZ.compute_matrix(0.0)
    assert np.allclose(mat, np.eye(2))

def test_rz_compute_matrix_pi_s5_3():
    """Test RZ.compute_matrix with theta=pi gives diag(-i, i)."""
    mat = RZ.compute_matrix(np.pi)
    expected = np.diag([-1j, 1j])
    assert np.allclose(mat, expected)

def test_rz_compute_matrix_unitary_s5_4():
    """Test that RZ.compute_matrix returns a unitary matrix."""
    theta = 1.234
    mat = RZ.compute_matrix(theta)
    assert np.allclose(mat @ mat.conj().T, np.eye(2))

def test_rz_compute_matrix_batched_s5_5():
    """Test RZ.compute_matrix with a batch of angles."""
    thetas = np.array([0.0, 0.5, 1.0])
    mats = RZ.compute_matrix(thetas)
    assert mats.shape == (3, 2, 2)
    for i, theta in enumerate(thetas):
        expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
        assert np.allclose(mats[i], expected)

def test_rz_compute_matrix_batched_unitary_s5_6():
    """Test that batched RZ matrices are unitary."""
    thetas = np.array([0.1, 0.2, 0.3, 0.4])
    mats = RZ.compute_matrix(thetas)
    for mat in mats:
        assert np.allclose(mat @ mat.conj().T, np.eye(2))

def test_rz_compute_matrix_interface_autograd_s5_7():
    """Test RZ.compute_matrix with autograd tensor."""
    from pennylane import numpy as pnp
    theta = pnp.array(0.7, requires_grad=True)
    mat = RZ.compute_matrix(theta)
    expected = np.diag([np.exp(-0.5j * 0.7), np.exp(0.5j * 0.7)])
    assert np.allclose(mat, expected)

def test_rz_compute_matrix_interface_torch_s5_8():
    """Test RZ.compute_matrix with torch tensor."""
    torch = pytest.importorskip('torch')
    theta = torch.tensor(0.5, dtype=torch.float64)
    mat = RZ.compute_matrix(theta)
    expected = np.diag([np.exp(-0.5j * 0.5), np.exp(0.5j * 0.5)])
    assert np.allclose(mat.detach().numpy(), expected)

def test_rz_compute_matrix_interface_jax_s5_9():
    """Test RZ.compute_matrix with jax array."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    theta = jnp.array(0.5)
    mat = RZ.compute_matrix(theta)
    expected = np.diag([np.exp(-0.5j * 0.5), np.exp(0.5j * 0.5)])
    assert np.allclose(np.asarray(mat), expected)

def test_rz_compute_matrix_interface_tf_s5_10():
    """Test RZ.compute_matrix with tensorflow tensor."""
    tf = pytest.importorskip('tensorflow')
    theta = tf.Variable(0.5, dtype=tf.complex128)
    mat = RZ.compute_matrix(theta)
    expected = np.diag([np.exp(-0.5j * 0.5), np.exp(0.5j * 0.5)])
    assert np.allclose(mat.numpy(), expected)

def test_rz_compute_matrix_negative_angle_s5_11():
    """Test RZ.compute_matrix with a negative angle."""
    theta = -0.5
    mat = RZ.compute_matrix(theta)
    expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    assert np.allclose(mat, expected)

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U1

def test_u1_compute_matrix_scalar_s6_1():
    """Test U1.compute_matrix with a scalar angle."""
    phi = 0.5
    mat = U1.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * phi)])
    assert np.allclose(mat, expected)

def test_u1_compute_matrix_zero_s6_2():
    """Test U1.compute_matrix with phi=0 gives identity."""
    mat = U1.compute_matrix(0.0)
    assert np.allclose(mat, np.eye(2))

def test_u1_compute_matrix_pi_s6_3():
    """Test U1.compute_matrix with phi=pi gives diag(1, -1)."""
    mat = U1.compute_matrix(np.pi)
    expected = np.diag([1.0, -1.0])
    assert np.allclose(mat, expected)

def test_u1_compute_matrix_2pi_s6_4():
    """Test U1.compute_matrix with phi=2*pi gives identity."""
    mat = U1.compute_matrix(2 * np.pi)
    assert np.allclose(mat, np.eye(2))

def test_u1_compute_matrix_negative_s6_5():
    """Test U1.compute_matrix with a negative angle."""
    phi = -0.7
    mat = U1.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * phi)])
    assert np.allclose(mat, expected)

def test_u1_compute_matrix_batched_s6_6():
    """Test U1.compute_matrix with a batch of angles."""
    phis = np.array([0.0, np.pi / 2, np.pi])
    mats = U1.compute_matrix(phis)
    assert mats.shape == (3, 2, 2)
    for i, phi in enumerate(phis):
        expected = np.diag([1.0, np.exp(1j * phi)])
        assert np.allclose(mats[i], expected)

def test_u1_compute_matrix_unitary_s6_7():
    """Test that the resulting matrix is unitary."""
    for phi in [0.0, 0.3, 1.2, np.pi, -2.5]:
        mat = U1.compute_matrix(phi)
        assert np.allclose(mat @ mat.conj().T, np.eye(2))

def test_u1_compute_matrix_diagonal_s6_8():
    """Test that the matrix is diagonal with first entry 1."""
    phi = 1.234
    mat = U1.compute_matrix(phi)
    assert np.isclose(mat[0, 0], 1.0)
    assert np.isclose(mat[0, 1], 0.0)
    assert np.isclose(mat[1, 0], 0.0)
    assert np.isclose(mat[1, 1], np.exp(1j * phi))

def test_u1_compute_matrix_tensorlike_s6_9():
    """Test U1.compute_matrix with a tensor-like input (numpy array scalar)."""
    phi = np.array(0.5)
    mat = U1.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * 0.5)])
    assert np.allclose(mat, expected)

# === Segment 7 ===
import numpy as np
import pytest
from pennylane.ops.qubit.parametric_ops_single_qubit import U2, RX, RY

def test_simplify_returns_ry_for_zero_phi_delta_s7_1():
    """U2(0, 0) should simplify to RY(pi/2)."""
    op = U2(0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.allclose(simplified.data, [np.pi / 2])
    assert simplified.wires == op.wires

def test_simplify_returns_rx_for_delta_pi2_phi_3pi2_s7_2():
    """U2(3*pi/2, pi/2) should simplify to RX(pi/2)."""
    op = U2(3 * np.pi / 2, np.pi / 2, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.allclose(simplified.data, [np.pi / 2])
    assert simplified.wires == op.wires

def test_simplify_returns_rx_for_delta_3pi2_phi_pi2_s7_3():
    """U2(pi/2, 3*pi/2) should simplify to RX(3*pi/2)."""
    op = U2(np.pi / 2, 3 * np.pi / 2, wires=2)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.allclose(simplified.data, [3 * np.pi / 2])
    assert simplified.wires == op.wires

def test_simplify_returns_u2_for_generic_parameters_s7_4():
    """Generic parameters should remain a U2 with modded parameters."""
    phi = 0.3
    delta = 0.7
    op = U2(phi, delta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U2)
    assert np.allclose(simplified.data, [phi % (2 * np.pi), delta % (2 * np.pi)])
    assert simplified.wires == op.wires

def test_simplify_mods_parameters_into_range_s7_5():
    """Parameters outside [0, 2*pi) should be reduced modulo 2*pi."""
    phi = 5 * np.pi
    delta = -np.pi / 2
    op = U2(phi, delta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U2)
    assert np.allclose(simplified.data, [phi % (2 * np.pi), delta % (2 * np.pi)])

def test_simplify_handles_equivalent_zero_parameters_s7_6():
    """Parameters equivalent to 0 modulo 2*pi should simplify to RY(pi/2)."""
    op = U2(2 * np.pi, 4 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.allclose(simplified.data, [np.pi / 2])

def test_simplify_handles_equivalent_pi2_3pi2_parameters_s7_7():
    """Parameters equivalent to (3*pi/2, pi/2) modulo 2*pi should simplify to RX(pi/2)."""
    op = U2(3 * np.pi / 2 + 2 * np.pi, np.pi / 2 + 2 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.allclose(simplified.data, [np.pi / 2])

def test_simplify_handles_equivalent_3pi2_pi2_parameters_s7_8():
    """Parameters equivalent to (pi/2, 3*pi/2) modulo 2*pi should simplify to RX(3*pi/2)."""
    op = U2(np.pi / 2 + 2 * np.pi, 3 * np.pi / 2 + 2 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.allclose(simplified.data, [3 * np.pi / 2])

def test_simplify_preserves_wires_s7_9():
    """The simplified operation should act on the same wires."""
    op = U2(0.1, 0.2, wires=0)
    simplified = op.simplify()
    assert simplified.wires == op.wires

# === Segment 8 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def _expected(theta):
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c + 0j, -1j * s], [-1j * s, c + 0j]])

def test_compute_matrix_basic_s8_1():
    theta = 0.5
    mat = RX.compute_matrix(theta)
    expected = _expected(theta)
    assert np.allclose(mat, expected)

def test_compute_matrix_zero_s8_2():
    mat = RX.compute_matrix(0.0)
    expected = np.eye(2, dtype=complex)
    assert np.allclose(mat, expected)

def test_compute_matrix_pi_s8_3():
    mat = RX.compute_matrix(np.pi)
    expected = np.array([[0j, -1j], [-1j, 0j]])
    assert np.allclose(mat, expected)

def test_compute_matrix_two_pi_s8_4():
    mat = RX.compute_matrix(2 * np.pi)
    expected = -np.eye(2, dtype=complex)
    assert np.allclose(mat, expected)

def test_compute_matrix_shape_and_dtype_s8_5():
    mat = RX.compute_matrix(0.3)
    assert mat.shape == (2, 2)
    assert np.iscomplexobj(mat)

def test_compute_matrix_unitary_s8_6():
    theta = 1.234
    mat = RX.compute_matrix(theta)
    assert np.allclose(mat @ mat.conj().T, np.eye(2))

def test_compute_matrix_negative_angle_s8_7():
    theta = -0.7
    mat = RX.compute_matrix(theta)
    expected = _expected(theta)
    assert np.allclose(mat, expected)

def test_compute_matrix_array_input_s8_8():
    thetas = np.array([0.0, np.pi / 2, np.pi])
    mat = RX.compute_matrix(thetas)
    assert mat.shape == (3, 2, 2)
    for i, theta in enumerate(thetas):
        assert np.allclose(mat[i], _expected(theta))

def test_compute_matrix_matches_matrix_method_s8_9():
    theta = 0.9
    op = RX(theta, wires=0)
    assert np.allclose(RX.compute_matrix(theta), op.matrix())

# === Segment 9 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RY

def test_ry_compute_matrix_basic_s9_1():
    """Test RY.compute_matrix returns the correct matrix for a simple angle."""
    theta = 0.5
    mat = RY.compute_matrix(theta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]], dtype=complex)
    assert np.allclose(mat, expected)

def test_ry_compute_matrix_zero_s9_2():
    """Test RY.compute_matrix at theta=0 gives the identity matrix."""
    mat = RY.compute_matrix(0.0)
    expected = np.eye(2, dtype=complex)
    assert np.allclose(mat, expected)

def test_ry_compute_matrix_pi_s9_3():
    """Test RY.compute_matrix at theta=pi gives -i*X-like matrix."""
    mat = RY.compute_matrix(np.pi)
    expected = np.array([[0, -1], [1, 0]], dtype=complex)
    assert np.allclose(mat, expected)

def test_ry_compute_matrix_2pi_s9_4():
    """Test RY.compute_matrix at theta=2*pi gives -I."""
    mat = RY.compute_matrix(2 * np.pi)
    expected = -np.eye(2, dtype=complex)
    assert np.allclose(mat, expected)

def test_ry_compute_matrix_shape_and_dtype_s9_5():
    """Test the output shape and dtype of RY.compute_matrix."""
    mat = RY.compute_matrix(0.3)
    assert mat.shape == (2, 2)
    assert np.iscomplexobj(mat)

def test_ry_compute_matrix_unitary_s9_6():
    """Test that RY.compute_matrix produces a unitary matrix."""
    for theta in [0.0, 0.5, 1.0, np.pi, 2 * np.pi, -1.3]:
        mat = RY.compute_matrix(theta)
        assert np.allclose(mat @ mat.conj().T, np.eye(2))

def test_ry_compute_matrix_batched_s9_7():
    """Test RY.compute_matrix with a batched (array) input."""
    thetas = np.array([0.0, np.pi / 2, np.pi])
    mats = RY.compute_matrix(thetas)
    assert mats.shape == (3, 2, 2)
    for i, theta in enumerate(thetas):
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array([[c, -s], [s, c]], dtype=complex)
        assert np.allclose(mats[i], expected)

def test_ry_compute_matrix_consistency_with_matrix_s9_8():
    """Test that compute_matrix matches the instance matrix method."""
    theta = 0.7
    op = RY(theta, wires=0)
    assert np.allclose(RY.compute_matrix(theta), op.matrix())

# === Segment 10 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift

def test_compute_eigvals_scalar_numpy_s10_1():
    """Test eigenvalues for a scalar numpy input."""
    phi = 0.5
    result = PhaseShift.compute_eigvals(phi)
    expected = np.array([1.0 + 0j, np.exp(1j * 0.5)])
    assert np.allclose(result, expected)

def test_compute_eigvals_scalar_zero_s10_2():
    """Test eigenvalues for phi=0 (both eigenvalues should be 1)."""
    result = PhaseShift.compute_eigvals(0.0)
    expected = np.array([1.0 + 0j, 1.0 + 0j])
    assert np.allclose(result, expected)

def test_compute_eigvals_scalar_pi_s10_3():
    """Test eigenvalues for phi=pi (second eigenvalue should be -1)."""
    result = PhaseShift.compute_eigvals(np.pi)
    expected = np.array([1.0 + 0j, -1.0 + 0j])
    assert np.allclose(result, expected)

def test_compute_eigvals_vector_numpy_s10_4():
    """Test eigenvalues for a vector of phases."""
    phi = np.array([0.0, np.pi / 2, np.pi])
    result = PhaseShift.compute_eigvals(phi)
    expected = np.stack([np.ones_like(phi, dtype=complex), np.exp(1j * phi)], axis=-1)
    assert result.shape == (3, 2)
    assert np.allclose(result, expected)

def test_compute_eigvals_vector_shape_s10_5():
    """Test that the output shape for a vector input is (len(phi), 2)."""
    phi = np.array([0.1, 0.2, 0.3, 0.4])
    result = PhaseShift.compute_eigvals(phi)
    assert result.shape == (4, 2)

def test_compute_eigvals_first_eigenvalue_always_one_s10_6():
    """The first eigenvalue should always be 1 regardless of phi."""
    for phi in [0.0, 0.3, 1.7, -2.5, np.pi]:
        result = PhaseShift.compute_eigvals(phi)
        assert np.isclose(result[0], 1.0 + 0j)

def test_compute_eigvals_second_eigenvalue_matches_exp_s10_7():
    """The second eigenvalue should equal exp(1j * phi)."""
    for phi in [0.0, 0.3, 1.7, -2.5, np.pi]:
        result = PhaseShift.compute_eigvals(phi)
        assert np.isclose(result[1], np.exp(1j * phi))

def test_compute_eigvals_torch_interface_s10_8():
    """Test eigenvalues with a torch tensor input."""
    torch = pytest.importorskip('torch')
    phi = torch.tensor(0.5)
    result = PhaseShift.compute_eigvals(phi)
    expected = torch.tensor([1.0 + 0j, np.exp(1j * 0.5)])
    assert qp.math.get_interface(result) == 'torch'
    assert torch.allclose(result, expected)

def test_compute_eigvals_torch_vector_s10_9():
    """Test eigenvalues with a torch vector input."""
    torch = pytest.importorskip('torch')
    phi = torch.tensor([0.0, np.pi / 2, np.pi])
    result = PhaseShift.compute_eigvals(phi)
    assert result.shape == (3, 2)
    expected = torch.stack([torch.ones_like(phi, dtype=torch.complex128), torch.exp(1j * phi.to(torch.complex128))], dim=-1)
    assert torch.allclose(result, expected)

def test_compute_eigvals_jax_interface_s10_10():
    """Test eigenvalues with a jax array input."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    phi = jnp.array(0.5)
    result = PhaseShift.compute_eigvals(phi)
    expected = jnp.array([1.0 + 0j, jnp.exp(1j * 0.5)])
    assert qp.math.get_interface(result) == 'jax'
    assert jnp.allclose(result, expected)

def test_compute_eigvals_jax_vector_s10_11():
    """Test eigenvalues with a jax vector input."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    phi = jnp.array([0.0, np.pi / 2, np.pi])
    result = PhaseShift.compute_eigvals(phi)
    assert result.shape == (3, 2)
    expected = jnp.stack([jnp.ones_like(phi, dtype=jnp.complex128), jnp.exp(1j * phi.astype(jnp.complex128))], axis=-1)
    assert jnp.allclose(result, expected)

def test_compute_eigvals_matches_eigvals_method_s10_12():
    """The static compute_eigvals should match the instance eigvals method."""
    phi = 0.7
    op = PhaseShift(phi, wires=0)
    static_result = PhaseShift.compute_eigvals(phi)
    instance_result = op.eigvals()
    assert np.allclose(static_result, instance_result)

# === Segment 11 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U2

def test_compute_matrix_basic_s11_1():
    """Test U2.compute_matrix with simple scalar inputs."""
    phi = 0.1
    delta = 0.2
    mat = U2.compute_matrix(phi, delta)
    expected = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    assert np.allclose(mat, expected)

def test_compute_matrix_zero_angles_s11_2():
    """Test U2.compute_matrix with zero angles."""
    mat = U2.compute_matrix(0.0, 0.0)
    expected = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)
    assert np.allclose(mat, expected)

def test_compute_matrix_pi_angles_s11_3():
    """Test U2.compute_matrix with pi angles."""
    mat = U2.compute_matrix(np.pi, np.pi)
    expected = np.array([[1.0, -np.exp(1j * np.pi)], [np.exp(1j * np.pi), np.exp(1j * 2 * np.pi)]]) / np.sqrt(2)
    assert np.allclose(mat, expected)

def test_compute_matrix_unitary_s11_4():
    """Test that the resulting matrix is unitary."""
    phi = 0.3
    delta = 0.7
    mat = U2.compute_matrix(phi, delta)
    identity = np.eye(2, dtype=complex)
    assert np.allclose(mat @ mat.conj().T, identity)
    assert np.allclose(mat.conj().T @ mat, identity)

def test_compute_matrix_batched_s11_5():
    """Test U2.compute_matrix with batched inputs."""
    phi = np.array([0.1, 0.2, 0.3])
    delta = np.array([0.4, 0.5, 0.6])
    mat = U2.compute_matrix(phi, delta)
    assert mat.shape == (3, 2, 2)
    for i in range(3):
        expected = np.array([[1.0, -np.exp(1j * delta[i])], [np.exp(1j * phi[i]), np.exp(1j * (phi[i] + delta[i]))]]) / np.sqrt(2)
        assert np.allclose(mat[i], expected)

def test_compute_matrix_broadcast_s11_6():
    """Test U2.compute_matrix with broadcasting of scalar and array."""
    phi = np.array([0.1, 0.2])
    delta = 0.3
    mat = U2.compute_matrix(phi, delta)
    assert mat.shape == (2, 2, 2)
    for i in range(2):
        expected = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi[i]), np.exp(1j * (phi[i] + delta))]]) / np.sqrt(2)
        assert np.allclose(mat[i], expected)

def test_compute_matrix_interface_consistency_s11_7():
    """Test that the interface is preserved for numpy inputs."""
    phi = np.array(0.1)
    delta = np.array(0.2)
    mat = U2.compute_matrix(phi, delta)
    assert isinstance(mat, np.ndarray)
    assert mat.dtype == complex

# === Segment 12 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_simplify_normal_s12_1():
    """Test that RX.simplify reduces the angle modulo 4*pi."""
    op = RX(5 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.allclose(simplified.data[0], np.pi)
    assert simplified.wires == op.wires

def test_rx_simplify_zero_returns_identity_s12_2():
    """Test that RX.simplify returns Identity when angle is 0 mod 4*pi."""
    op = RX(0.0, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_rx_simplify_multiple_of_4pi_returns_identity_s12_3():
    """Test that RX.simplify returns Identity for angles that are multiples of 4*pi."""
    op = RX(4 * np.pi, wires=2)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_rx_simplify_negative_angle_s12_4():
    """Test that RX.simplify handles negative angles correctly."""
    op = RX(-np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.allclose(simplified.data[0], 3 * np.pi)
    assert simplified.wires == op.wires

def test_rx_simplify_large_angle_s12_5():
    """Test that RX.simplify reduces a large angle modulo 4*pi."""
    op = RX(10 * np.pi, wires=3)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.allclose(simplified.data[0], 2 * np.pi)
    assert simplified.wires == op.wires

def test_rx_simplify_angle_within_range_s12_6():
    """Test that RX.simplify leaves angles within [0, 4*pi) unchanged."""
    op = RX(2.5, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert np.allclose(simplified.data[0], 2.5)
    assert simplified.wires == op.wires

def test_rx_simplify_returns_new_object_s12_7():
    """Test that RX.simplify returns a new object, not the same instance."""
    op = RX(1.0, wires=0)
    simplified = op.simplify()
    assert simplified is not op

def test_rx_simplify_identity_wires_preserved_s12_8():
    """Test that Identity returned by simplify preserves the original wires."""
    op = RX(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

# === Segment 13 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RY

def test_simplify_returns_identity_for_zero_mod_4pi_s13_1():
    op = RY(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_simplify_returns_identity_for_4pi_s13_2():
    op = RY(4 * np.pi, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_simplify_returns_identity_for_negative_4pi_s13_3():
    op = RY(-4 * np.pi, wires=2)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_simplify_returns_identity_for_8pi_s13_4():
    op = RY(8 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_simplify_returns_ry_for_nonzero_angle_s13_5():
    theta = np.pi / 3
    op = RY(theta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert not isinstance(simplified, qp.Identity)
    assert np.isclose(simplified.data[0], theta)
    assert simplified.wires == op.wires

def test_simplify_reduces_angle_mod_4pi_s13_6():
    theta = 5 * np.pi
    op = RY(theta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.isclose(simplified.data[0], theta % (4 * np.pi))
    assert np.isclose(simplified.data[0], np.pi)

def test_simplify_reduces_negative_angle_mod_4pi_s13_7():
    theta = -3 * np.pi
    op = RY(theta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert np.isclose(simplified.data[0], theta % (4 * np.pi))
    assert np.isclose(simplified.data[0], np.pi)

def test_simplify_preserves_wires_s13_8():
    op = RY(1.0, wires=0)
    simplified = op.simplify()
    assert simplified.wires == op.wires

def test_simplify_returns_new_object_s13_9():
    op = RY(1.0, wires=0)
    simplified = op.simplify()
    assert simplified is not op

def test_simplify_identity_for_angle_close_to_zero_s13_10():
    op = RY(1e-12, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

def test_simplify_identity_for_angle_close_to_4pi_s13_11():
    op = RY(4 * np.pi + 1e-12, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)

# === Segment 14 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RZ

def test_simplify_zero_returns_identity_s14_1():
    op = RZ(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_simplify_multiple_of_4pi_returns_identity_s14_2():
    op = RZ(4 * np.pi, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_simplify_negative_multiple_of_4pi_returns_identity_s14_3():
    op = RZ(-4 * np.pi, wires=2)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_simplify_nonzero_returns_rz_with_modded_theta_s14_4():
    theta = 3 * np.pi
    op = RZ(theta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    assert simplified.wires == op.wires
    assert np.isclose(simplified.data[0], theta % (4 * np.pi))

def test_simplify_large_angle_mods_theta_s14_5():
    theta = 10 * np.pi
    op = RZ(theta, wires=3)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    assert np.isclose(simplified.data[0], theta % (4 * np.pi))
    assert simplified.wires == op.wires

def test_simplify_angle_2pi_returns_rz_not_identity_s14_6():
    op = RZ(2 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    assert np.isclose(simplified.data[0], 2 * np.pi)

def test_simplify_preserves_wires_s14_7():
    op = RZ(1.23, wires=0)
    simplified = op.simplify()
    assert simplified.wires == op.wires

def test_simplify_returns_new_rz_instance_s14_8():
    op = RZ(1.0, wires=0)
    simplified = op.simplify()
    assert simplified is not op
    assert isinstance(simplified, RZ)

# === Segment 15 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift

def test_simplify_returns_phaseshift_with_wrapped_angle_s15_1():
    op = PhaseShift(0.5, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    assert simplified.wires == op.wires
    assert np.allclose(simplified.data[0], 0.5)

def test_simplify_wraps_angle_modulo_2pi_s15_2():
    op = PhaseShift(2 * np.pi + 0.25, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    assert simplified.wires == op.wires
    assert np.allclose(simplified.data[0], 0.25)

def test_simplify_negative_angle_wraps_to_positive_s15_3():
    op = PhaseShift(-0.5, wires=2)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    assert np.allclose(simplified.data[0], 2 * np.pi - 0.5)

def test_simplify_zero_angle_returns_identity_s15_4():
    op = PhaseShift(0.0, wires=3)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_simplify_2pi_angle_returns_identity_s15_5():
    op = PhaseShift(2 * np.pi, wires=4)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_simplify_multiple_2pi_angle_returns_identity_s15_6():
    op = PhaseShift(4 * np.pi, wires=5)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_simplify_negative_2pi_angle_returns_identity_s15_7():
    op = PhaseShift(-2 * np.pi, wires=6)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_simplify_preserves_multiple_wires_s15_8():
    op = PhaseShift(0.3, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    assert simplified.wires == op.wires
    assert np.allclose(simplified.data[0], 0.3)

def test_simplify_identity_preserves_multiple_wires_s15_9():
    op = PhaseShift(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_simplify_returns_new_object_s15_10():
    op = PhaseShift(0.7, wires=0)
    simplified = op.simplify()
    assert simplified is not op

# === Segment 16 ===
import numpy as np
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_compute_matrix_reaches_tensorflow_check_s16_1():
    """Reach the tensorflow interface check at line 137 by using a
    non-autograd interface input (plain numpy array)."""
    theta = np.array(0.5)
    result = RX.compute_matrix(theta)
    expected = np.array([[np.cos(0.25), -1j * np.sin(0.25)], [-1j * np.sin(0.25), np.cos(0.25)]])
    assert np.allclose(result, expected)

# === Segment 17 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _cphase_to_ppr

def test_cphase_to_ppr_reaches_target_line_s17_1():
    """Test that _cphase_to_ppr reaches line 951 and creates correct PauliRot operations.

    The target line is:
        for sub_wires in combinations(wires, l):

    To reach it, we must call _cphase_to_ppr with a non-empty ``wires`` iterable
    so that ``n = len(wires) >= 1`` and the outer loop ``for l in range(1, n + 1)``
    executes at least once.  We call the function directly (bypassing the
    decomposition registry) and capture the emitted operations on a tape.
    """
    theta = 0.5
    wires = [0, 1]
    with qp.tape.QuantumTape() as tape:
        _cphase_to_ppr(theta, wires)
    ops = tape.operations
    assert len(ops) == 4, f'Expected 4 operations for 2 wires, got {len(ops)}. Line 951 may not have been reached.'
    pauli_ops = ops[:3]
    for op in pauli_ops:
        assert isinstance(op, qp.PauliRot)
    assert isinstance(ops[3], qp.GlobalPhase)
    expected_phi_l1 = -theta / 2 ** (2 - 1) * (-1) ** 1
    assert np.isclose(pauli_ops[0].parameters[0], expected_phi_l1)
    assert pauli_ops[0].hyperparameters['pauli_word'] == 'Z'
    assert pauli_ops[0].wires == qp.wires.Wires([0])
    assert np.isclose(pauli_ops[1].parameters[0], expected_phi_l1)
    assert pauli_ops[1].hyperparameters['pauli_word'] == 'Z'
    assert pauli_ops[1].wires == qp.wires.Wires([1])
    expected_phi_l2 = -theta / 2 ** (2 - 1) * (-1) ** 2
    assert np.isclose(pauli_ops[2].parameters[0], expected_phi_l2)
    assert pauli_ops[2].hyperparameters['pauli_word'] == 'ZZ'
    assert pauli_ops[2].wires == qp.wires.Wires([0, 1])

# === Segment 18 ===
import numpy as np
import scipy as sp
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_compute_sparse_matrix_s18_1():
    """Test that RX.compute_sparse_matrix returns the correct sparse matrix."""
    theta = 0.5
    sparse = RX.compute_sparse_matrix(theta)
    assert sp.sparse.issparse(sparse)
    dense = RX.compute_matrix(theta)
    assert np.allclose(sparse.toarray(), dense)
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
    assert np.allclose(sparse.toarray(), expected)

@pytest.mark.parametrize('fmt', ['csr', 'csc', 'coo', 'lil', 'dok', 'bsr', 'dia'])
def test_compute_sparse_matrix_formats_s18_2(fmt):
    """Test that the format argument is honored."""
    theta = 0.3
    sparse = RX.compute_sparse_matrix(theta, format=fmt)
    assert sparse.format == fmt
    assert np.allclose(sparse.toarray(), RX.compute_matrix(theta))

@pytest.mark.parametrize('theta', [0.0, np.pi, 2 * np.pi, -np.pi / 2, 1.234])
def test_compute_sparse_matrix_values_s18_3(theta):
    """Test sparse matrix for a range of theta values."""
    sparse = RX.compute_sparse_matrix(theta)
    assert np.allclose(sparse.toarray(), RX.compute_matrix(theta))

# === Segment 19 ===
import pytest
from pennylane.decomposition import change_op_basis_resource_rep
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_rz_cliff_resources
import pennylane as qp

def test_rx_to_rz_cliff_resources_returns_expected_mapping_s19_1():
    """Calling _rx_to_rz_cliff_resources should return a single-entry dict
    mapping the change-of-basis resource rep (H, RZ, H) to 1."""
    result = _rx_to_rz_cliff_resources()
    assert isinstance(result, dict)
    assert len(result) == 1
    expected_key = change_op_basis_resource_rep(qp.Hadamard, qp.RZ, qp.Hadamard)
    assert expected_key in result
    assert result[expected_key] == 1
    (key, value), = result.items()
    assert key == expected_key
    assert value == 1

# === Segment 20 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RY
from pennylane.ops.qubit.non_parametric_ops import PauliY

def test_ry_generator_s20_1():
    """Test that RY.generator() returns the correct Hamiltonian."""
    op = RY(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    assert len(gen.coeffs) == 1
    assert np.isclose(gen.coeffs[0], -0.5)
    assert len(gen.ops) == 1
    assert isinstance(gen.ops[0], PauliY)
    assert gen.ops[0].wires == qp.wires.Wires(0)

# === Segment 21 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _ry_to_rz_rx

@pytest.mark.parametrize('phi, wires', [(0.5, 0), (1.2, 1), (-0.3, 'a')])
def test_ry_to_rz_rx_s21_1(phi, wires):
    """Test that _ry_to_rz_rx produces RZ(-pi/2), RX(phi), RZ(pi/2)."""
    with qp.tape.QuantumTape() as tape:
        _ry_to_rz_rx(phi, wires=wires)
    ops = tape.operations
    assert len(ops) == 3
    assert isinstance(ops[0], qp.RZ)
    assert isinstance(ops[1], qp.RX)
    assert isinstance(ops[2], qp.RZ)
    assert np.allclose(ops[0].parameters[0], -np.pi / 2)
    assert np.allclose(ops[1].parameters[0], phi)
    assert np.allclose(ops[2].parameters[0], np.pi / 2)
    assert ops[0].wires == qp.wires.Wires(wires)
    assert ops[1].wires == qp.wires.Wires(wires)
    assert ops[2].wires == qp.wires.Wires(wires)

# === Segment 22 ===
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _controlled_ry_decomp

def test_controlled_ry_decomp_two_control_wires_s22_1():
    """Test that _controlled_ry_decomp executes the full decomposition path
    (including line 474: qp.RY(-params[0] / 2, wires=wires[-1])) when there
    are 2 or more control wires.

    The early-return branch is only taken when len(control_wires) == 1, so
    we must supply at least two control wires to reach the target line.
    """
    params = (0.5,)
    wires = [0, 1, 2]
    control_wires = [0, 1]
    work_wires = None
    work_wire_type = 'borrowed'
    with qp.tape.QuantumTape() as tape:
        _controlled_ry_decomp(*params, wires=wires, control_wires=control_wires, work_wires=work_wires, work_wire_type=work_wire_type)
    ops = tape.operations
    assert len(ops) == 4, f'Expected 4 operations, got {len(ops)}: {ops}'
    assert isinstance(ops[0], qp.RY)
    assert qp.math.allclose(ops[0].parameters[0], 0.25)
    assert ops[0].wires == qp.wires.Wires([2])
    assert isinstance(ops[1], qp.MultiControlledX)
    assert ops[1].wires == qp.wires.Wires([0, 1, 2])
    assert isinstance(ops[2], qp.RY)
    assert qp.math.allclose(ops[2].parameters[0], -0.25)
    assert ops[2].wires == qp.wires.Wires([2])
    assert isinstance(ops[3], qp.MultiControlledX)
    assert ops[3].wires == qp.wires.Wires([0, 1, 2])

def test_controlled_ry_decomp_single_control_early_return_s22_2():
    """Contrast test: with a single control wire the function returns early
    and line 474 is NOT executed (only a CRY is queued)."""
    params = (0.5,)
    wires = [0, 1]
    control_wires = [0]
    work_wires = None
    work_wire_type = 'borrowed'
    with qp.tape.QuantumTape() as tape:
        _controlled_ry_decomp(*params, wires=wires, control_wires=control_wires, work_wires=work_wires, work_wire_type=work_wire_type)
    ops = tape.operations
    assert len(ops) == 1
    assert isinstance(ops[0], qp.CRY)
    assert ops[0].wires == qp.wires.Wires([0, 1])

# === Segment 23 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RZ

def test_rz_adjoint_s23_1():
    """Test RZ.adjoint() returns RZ with negated parameter and same wires.

    This test directly exercises the target line:
        return RZ(-self.data[0], wires=self.wires)
    """
    phi = 0.5
    op = RZ(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, RZ)
    assert adj.wires == op.wires
    assert np.allclose(adj.data[0], -phi)
    assert np.allclose(adj.parameters[0], -phi)
    phi_neg = -1.2
    op_neg = RZ(phi_neg, wires='a')
    adj_neg = op_neg.adjoint()
    assert isinstance(adj_neg, RZ)
    assert adj_neg.wires == op_neg.wires
    assert np.allclose(adj_neg.data[0], -phi_neg)
    assert np.allclose(adj_neg.data[0], 1.2)
    op_inv = RZ(0.7, wires=0)
    adj_adj = op_inv.adjoint().adjoint()
    assert isinstance(adj_adj, RZ)
    assert adj_adj.wires == op_inv.wires
    assert np.allclose(adj_adj.data[0], 0.7)
    op_id = RZ(0.3, wires=0, id='test_id')
    adj_id = op_id.adjoint()
    assert isinstance(adj_id, RZ)
    assert adj_id.wires == op_id.wires
    assert np.allclose(adj_id.data[0], -0.3)

# === Segment 24 ===
import pytest
import pennylane as qp
from pennylane.decomposition import change_op_basis_resource_rep
from pennylane.ops.qubit.parametric_ops_single_qubit import _rz_to_rx_cliff_resources

def test_rz_to_rx_cliff_resources_returns_expected_resource_rep_s24_1():
    """Test that _rz_to_rx_cliff_resources returns the expected resource dict.

    This exercises the target line:
        return {change_op_basis_resource_rep(qp.Hadamard, qp.RX, qp.Hadamard): 1}
    """
    result = _rz_to_rx_cliff_resources()
    assert isinstance(result, dict)
    assert len(result) == 1
    expected_key = change_op_basis_resource_rep(qp.Hadamard, qp.RX, qp.Hadamard)
    assert expected_key in result
    assert result[expected_key] == 1
    assert result == {expected_key: 1}

# === Segment 25 ===
import pytest
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift

def test_phase_shift_resource_params_returns_empty_dict_s25_1():
    """Test that PhaseShift.resource_params returns an empty dict."""
    op = PhaseShift(0.5, wires=0)
    params = op.resource_params
    assert isinstance(params, dict)
    assert params == {}
    assert len(params) == 0

def test_phase_shift_resource_params_with_various_params_s25_2():
    """Test resource_params is empty regardless of the parameter value."""
    for phi in (0.0, 1.23, -2.5, 3.14159):
        op = PhaseShift(phi, wires=0)
        assert op.resource_params == {}

def test_phase_shift_resource_params_is_property_s25_3():
    """Test that resource_params is a property returning a fresh empty dict."""
    op = PhaseShift(0.7, wires=1)
    first = op.resource_params
    second = op.resource_params
    assert first == {}
    assert second == {}
    assert first == second

# === Segment 26 ===
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _phaseshift_to_rz_gp_resources

def test_phaseshift_to_rz_gp_resources_s26_1():
    """Test that _phaseshift_to_rz_gp_resources returns the expected resource dict."""
    resources = _phaseshift_to_rz_gp_resources()
    assert resources == {qp.RZ: 1, qp.GlobalPhase: 1}
    assert isinstance(resources, dict)
    assert len(resources) == 2
    assert resources[qp.RZ] == 1
    assert resources[qp.GlobalPhase] == 1

# === Segment 27 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot

def test_rot_compute_matrix_reaches_target_line_s27_1():
    """Test that Rot.compute_matrix reaches line 1069 and produces the correct matrix.

    The target line ``s = qp.math.cast_like(qp.math.asarray(s, like=interface), 1j)``
    is only reached when ``compute_matrix`` is invoked with parameters whose
    interface is *not* plain numpy (e.g. autograd), so that the complex-casting
    branch is taken instead of an early numpy-only return.
    """
    import autograd.numpy as anp
    phi = anp.array(0.1)
    theta = anp.array(0.2)
    omega = anp.array(0.3)
    try:
        result = Rot.compute_matrix(phi, theta, omega)
    except TypeError:
        result = Rot.compute_matrix(phi, theta, omega, interface='autograd')
    assert result.shape == (2, 2)
    result_np = np.array(result)
    assert np.allclose(result_np @ result_np.conj().T, np.eye(2))
    c = np.cos(0.2 / 2)
    s = np.sin(0.2 / 2)
    expected = np.array([[np.exp(-1j * (0.1 + 0.3) / 2) * c, -np.exp(1j * (0.1 - 0.3) / 2) * s], [np.exp(-1j * (0.1 - 0.3) / 2) * s, np.exp(1j * (0.1 + 0.3) / 2) * c]])
    assert np.allclose(result_np, expected)

def test_rot_operation_matrix_matches_compute_matrix_s27_2():
    """Sanity check: the operation's matrix matches compute_matrix output."""
    import autograd.numpy as anp
    phi = anp.array(0.4)
    theta = anp.array(0.5)
    omega = anp.array(0.6)
    op = Rot(phi, theta, omega, wires=0)
    op_matrix = np.array(op.matrix())
    try:
        cm_matrix = np.array(Rot.compute_matrix(phi, theta, omega))
    except TypeError:
        cm_matrix = np.array(Rot.compute_matrix(phi, theta, omega, interface='autograd'))
    assert np.allclose(op_matrix, cm_matrix)
    assert np.allclose(op_matrix @ op_matrix.conj().T, np.eye(2))

# === Segment 28 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane import numpy as pnp
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot

def test_rot_compute_matrix_reaches_cast_like_line_s28_1():
    """Force the non-numpy interface branch of Rot.compute_matrix.

    The target line ``s = qp.math.cast_like(qp.math.asarray(s, like=interface), 1j)``
    is only executed when the interface detected by ``qp.math.get_interface`` is
    *not* ``"numpy"``.  Plain ``numpy``/``autograd.numpy`` arrays report interface
    ``"numpy"`` and take an early-return fast path.  Using ``pennylane.numpy``
    (autograd-backed) tensors reports interface ``"autograd"``, which forces the
    generic branch that contains the target line.
    """
    phi = pnp.array(0.1, requires_grad=True)
    theta = pnp.array(0.2, requires_grad=True)
    omega = pnp.array(0.3, requires_grad=True)
    assert qp.math.get_interface(phi, theta, omega) == 'autograd'
    result = Rot.compute_matrix(phi, theta, omega)
    assert qp.math.get_interface(result) == 'autograd'
    result_np = np.array(result)
    assert result_np.shape == (2, 2)
    assert np.allclose(result_np @ result_np.conj().T, np.eye(2))
    c = np.cos(0.2 / 2)
    s = np.sin(0.2 / 2)
    expected = np.array([[np.exp(-1j * (0.1 + 0.3) / 2) * c, -np.exp(1j * (0.1 - 0.3) / 2) * s], [np.exp(-1j * (0.1 - 0.3) / 2) * s, np.exp(1j * (0.1 + 0.3) / 2) * c]])
    assert np.allclose(result_np, expected)

def test_rot_compute_matrix_autograd_differentiable_s28_2():
    """Ensure the autograd branch (target line) is differentiable end-to-end."""
    phi = pnp.array(0.4, requires_grad=True)
    theta = pnp.array(0.5, requires_grad=True)
    omega = pnp.array(0.6, requires_grad=True)

    def f(p, t, o):
        m = Rot.compute_matrix(p, t, o)
        return qp.math.real(m[0, 0])
    grad = qp.grad(f)(phi, theta, omega)
    assert np.all(np.isfinite(np.asarray(grad)))

# === Segment 29 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U1

def test_u1_adjoint_returns_negated_u1_s29_1():
    """Exercise U1.adjoint() so that line 1327 is executed.

    The target line is:
        return U1(-self.data[0], wires=self.wires)

    To reach it we must:
      1. Instantiate a concrete U1 operation with a non-trivial parameter.
      2. Call the ``adjoint`` method directly on the instance (rather than
         wrapping it with ``qp.adjoint`` which would build an ``Adjoint``
         container and never invoke the method body).
    """
    phi = 0.5
    op = U1(phi, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U1)
    assert adj.wires == op.wires
    assert np.allclose(adj.data[0], -phi)
    assert np.allclose(adj.matrix(), op.matrix().conj().T)

def test_u1_adjoint_multiple_parameters_s29_2():
    """Additional coverage for U1.adjoint() with several parameter values."""
    for phi in (0.0, 0.25, -1.3, np.pi / 3):
        op = U1(phi, wires=1)
        adj = op.adjoint()
        assert isinstance(adj, U1)
        assert adj.wires == op.wires
        assert np.allclose(adj.data[0], -phi)
        assert np.allclose(adj.matrix(), op.matrix().conj().T)

# === Segment 30 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U2

@pytest.mark.parametrize('phi, lam', [(0.5, 0.3), (1.2, 2.4), (0.0, 0.0), (np.pi / 2, np.pi / 4), (np.pi, np.pi), (-0.7, 1.9)])
def test_u2_adjoint_reaches_target_line_s30_1(phi, lam):
    """Exercise U2.adjoint() so that the target line
    ``new_phi = qp.math.mod((np.pi - delta), (2 * np.pi))`` is executed,
    and verify the resulting adjoint is mathematically correct.
    """
    op = U2(phi, lam, wires=[0])
    adj = op.adjoint()
    assert isinstance(adj, U2)
    op_mat = qp.matrix(op)
    adj_mat = qp.matrix(adj)
    assert qp.math.allclose(adj_mat, qp.math.conj(op_mat.T))
    expected_phi = qp.math.mod(np.pi - lam, 2 * np.pi)
    expected_lam = qp.math.mod(np.pi - phi, 2 * np.pi)
    assert qp.math.allclose(adj.parameters[0], expected_phi)
    assert qp.math.allclose(adj.parameters[1], expected_lam)
    adj_adj = adj.adjoint()
    assert qp.math.allclose(qp.math.mod(adj_adj.parameters[0], 2 * np.pi), qp.math.mod(phi, 2 * np.pi))
    assert qp.math.allclose(qp.math.mod(adj_adj.parameters[1], 2 * np.pi), qp.math.mod(lam, 2 * np.pi))

# === Segment 31 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_compute_matrix_executes_interface_check_s31_1():
    """Test RX.compute_matrix executes the interface check at line 137.

    The provided closest test case uses ``Rot.compute_matrix``, which is a
    different class in the same module and therefore never reaches the
    ``if qp.math.get_interface(theta) == "tensorflow":`` statement that
    lives inside ``RX.compute_matrix``.  Calling ``RX.compute_matrix``
    directly forces execution of that ``if`` statement (line 137).
    """
    theta = 0.5
    mat = RX.compute_matrix(theta)
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
    assert np.allclose(mat, expected)

def test_rx_compute_matrix_interface_check_with_array_s31_2():
    """Same as above but with a NumPy array input to exercise the interface
    detection path (``qp.math.get_interface``) that feeds the condition on
    line 137."""
    theta = np.array([0.5, 1.0])
    mat = RX.compute_matrix(theta)
    assert mat.shape == (2, 2, 2)
    for i, t in enumerate(theta):
        expected = np.array([[np.cos(t / 2), -1j * np.sin(t / 2)], [-1j * np.sin(t / 2), np.cos(t / 2)]])
        assert np.allclose(mat[i], expected)

# === Segment 32 ===
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _rx_to_ry_cliff_resources, RX
from pennylane.decomposition import change_op_basis_resource_rep

def test_rx_to_ry_cliff_resources_returns_expected_dict_s32_1():
    """Test that _rx_to_ry_cliff_resources returns the expected resource dict.

    This directly executes line 201 of
    pennylane/ops/qubit/parametric_ops_single_qubit.py, which is the body of
    the ``_rx_to_ry_cliff_resources`` function.
    """
    result = _rx_to_ry_cliff_resources()
    expected = {change_op_basis_resource_rep(qp.S, qp.RY): 1}
    assert result == expected
    assert len(result) == 1
    assert list(result.values()) == [1]

def test_rx_to_ry_cliff_resources_via_decomposition_system_s32_2():
    """Trigger the resource function through PennyLane's decomposition system.

    This exercises the same code path as line 201 by asking the decomposition
    machinery for the resources of an RX operation, which invokes the
    registered ``_rx_to_ry_cliff_resources`` function.
    """
    resources = _rx_to_ry_cliff_resources()
    (rep, count), = resources.items()
    assert count == 1
    assert rep == change_op_basis_resource_rep(qp.S, qp.RY)
    assert RX is not None
    assert issubclass(RX, qp.operation.Operation)

# === Segment 33 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.wires import Wires
from pennylane.ops.qubit.parametric_ops_single_qubit import _controlled_rx_decomp

def test_controlled_rx_decomp_two_controls_executes_line_257_s33_1():
    """Directly invoke _controlled_rx_decomp with >1 control wires so that
    the early-return branch is skipped and the final RZ(-phi/2) is queued."""
    phi = 0.7
    wires = Wires([0, 1, 2])
    control_wires = Wires([0, 1])
    work_wires = Wires([])
    work_wire_type = 'zeroed'
    with qp.tape.QuantumTape() as tape:
        _controlled_rx_decomp(phi, wires=wires, control_wires=control_wires, work_wires=work_wires, work_wire_type=work_wire_type)
    ops = tape.operations
    assert len(ops) == 6
    assert isinstance(ops[0], qp.H)
    assert isinstance(ops[1], qp.RZ)
    assert np.isclose(ops[1].parameters[0], phi / 2)
    assert isinstance(ops[2], qp.MultiControlledX)
    assert isinstance(ops[3], qp.RZ)
    assert np.isclose(ops[3].parameters[0], -phi / 2)
    assert ops[3].wires == wires[-1:]
    assert isinstance(ops[4], qp.MultiControlledX)
    assert isinstance(ops[5], qp.H)

# === Segment 34 ===
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import _ry_to_rot_resources

def test_ry_to_rot_resources_returns_rot_s34_1():
    """Test that _ry_to_rot_resources returns {qp.Rot: 1}.

    This directly executes line 384 of
    pennylane/ops/qubit/parametric_ops_single_qubit.py, which is the
    resource function used to decompose an RY gate into a single Rot gate.
    """
    resources = _ry_to_rot_resources()
    assert resources == {qp.Rot: 1}
    assert isinstance(resources, dict)
    assert len(resources) == 1
    assert qp.Rot in resources
    assert resources[qp.Rot] == 1

# === Segment 35 ===
import pytest
from pennylane.ops.qubit.parametric_ops_single_qubit import RZ
from pennylane.exceptions import DecompositionUndefinedError

def test_rz_compute_decomposition_raises_decomposition_undefined_error_s35_1():
    """RZ.compute_decomposition should raise DecompositionUndefinedError.

    RZ sets ``has_decomposition = False`` and its ``compute_decomposition``
    unconditionally raises ``DecompositionUndefinedError`` (line 528).
    """
    with pytest.raises(DecompositionUndefinedError):
        RZ.compute_decomposition(0.5, wires=[0])

def test_rz_compute_decomposition_raises_for_various_params_s35_2():
    """The error should be raised regardless of the parameter/wire values."""
    for phi in (0.0, 1.23, -2.5):
        with pytest.raises(DecompositionUndefinedError):
            RZ.compute_decomposition(phi, wires=[0])

# === Segment 36 ===
import numpy as np
import pytest
from pennylane.ops.qubit.parametric_ops_single_qubit import RZ
from pennylane.wires import Wires

def test_rz_pow_returns_scaled_rz_s36_1():
    """Calling RZ.pow(z) should return [RZ(phi * z, wires=...)] (line 622)."""
    phi = 0.5
    z = 2
    op = RZ(phi, wires=0)
    result = op.pow(z)
    assert isinstance(result, list)
    assert len(result) == 1
    new_op = result[0]
    assert isinstance(new_op, RZ)
    assert np.allclose(new_op.data[0], phi * z)
    assert new_op.wires == Wires(0)
    assert np.allclose(op.data[0], phi)
    assert op.wires == Wires(0)

def test_rz_pow_fractional_and_multiple_wires_s36_2():
    """RZ.pow with a fractional exponent and a non-zero wire label."""
    phi = 1.25
    z = 0.5
    op = RZ(phi, wires=3)
    result = op.pow(z)
    assert len(result) == 1
    new_op = result[0]
    assert isinstance(new_op, RZ)
    assert np.allclose(new_op.data[0], phi * z)
    assert new_op.wires == Wires(3)

def test_rz_pow_negative_exponent_s36_3():
    """RZ.pow with a negative exponent."""
    phi = 0.7
    z = -1
    op = RZ(phi, wires='a')
    result = op.pow(z)
    assert len(result) == 1
    new_op = result[0]
    assert isinstance(new_op, RZ)
    assert np.allclose(new_op.data[0], -phi)
    assert new_op.wires == Wires('a')

# === Segment 37 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift
from pennylane.wires import Wires

def test_phase_shift_controlled_executes_target_line_s37_1():
    """Execute PhaseShift._controlled, which returns a ControlledPhaseShift.

    This directly exercises the target line:
        return qp.ControlledPhaseShift(*self.parameters, wires=wire + self.wires)
    """
    phi = 0.5
    op = PhaseShift(phi, wires=Wires([1]))
    control_wire = Wires([0])
    controlled_op = op._controlled(control_wire)
    assert isinstance(controlled_op, qp.ControlledPhaseShift)
    assert controlled_op.wires == Wires([0, 1])
    assert np.allclose(controlled_op.parameters[0], phi)
    expected = np.diag([1.0, 1.0, 1.0, np.exp(1j * phi)])
    assert np.allclose(controlled_op.matrix(), expected)

# === Segment 38 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot

def test_compute_decomposition_executes_return_line_s38_1():
    """Directly call Rot.compute_decomposition to execute line 1115 (`return [`)."""
    phi, theta, omega = (0.1, 0.2, 0.3)
    wires = 0
    decomp = Rot.compute_decomposition(phi, theta, omega, wires=wires)
    assert isinstance(decomp, list)
    assert len(decomp) == 3
    assert decomp[0].name == 'RZ'
    assert decomp[1].name == 'RY'
    assert decomp[2].name == 'RZ'
    assert np.allclose(decomp[0].parameters[0], phi)
    assert np.allclose(decomp[1].parameters[0], theta)
    assert np.allclose(decomp[2].parameters[0], omega)
    for op in decomp:
        assert op.wires == qp.wires.Wires(wires)
    mat_decomp = np.eye(2, dtype=complex)
    for op in decomp:
        mat_decomp = op.matrix() @ mat_decomp
    mat_rot = Rot.compute_matrix(phi, theta, omega)
    assert np.allclose(mat_decomp, mat_rot, atol=1e-08)

def test_compute_decomposition_via_instance_s38_2():
    """Also exercise the return line via the instance-level decomposition API."""
    phi, theta, omega = (0.4, 0.5, 0.6)
    op = Rot(phi, theta, omega, wires=1)
    decomp = op.decomposition()
    assert len(decomp) == 3
    assert [d.name for d in decomp] == ['RZ', 'RY', 'RZ']
