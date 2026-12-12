# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot, RX, RY, RZ
from pennylane.ops.qubit.non_parametric_ops import Hadamard

def test_simplify_identity_s0_1():
    """Rot(0,0,0) simplifies to Identity."""
    op = Rot(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_simplify_rx_s0_2():
    """Rot(pi/2, p1, 7*pi/2) simplifies to RX."""
    op = Rot(np.pi / 2, 0.1, 7 * np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert qp.math.allclose(simplified.data[0], 0.1)
    assert simplified.wires == op.wires

def test_simplify_ry_s0_3():
    """Rot(0, p1, 0) simplifies to RY."""
    op = Rot(0.0, 0.3, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert qp.math.allclose(simplified.data[0], 0.3)
    assert simplified.wires == op.wires

def test_simplify_rz_s0_4():
    """Rot(p0, 0, p2) simplifies to RZ with summed angle."""
    op = Rot(0.2, 0.0, 0.3, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    assert qp.math.allclose(simplified.data[0], (0.2 + 0.3) % (4 * np.pi))
    assert simplified.wires == op.wires

def test_simplify_hadamard_s0_5():
    """Rot(pi, pi/2, 0) simplifies to Hadamard."""
    op = Rot(np.pi, np.pi / 2, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Hadamard)
    assert simplified.wires == op.wires

def test_simplify_no_replacement_s0_6():
    """Rot with generic angles returns a Rot with modded parameters."""
    op = Rot(0.1, 0.2, 0.3, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, Rot)
    assert qp.math.allclose(simplified.data[0], 0.1 % (4 * np.pi))
    assert qp.math.allclose(simplified.data[1], 0.2 % (4 * np.pi))
    assert qp.math.allclose(simplified.data[2], 0.3 % (4 * np.pi))
    assert simplified.wires == op.wires

def test_simplify_modulo_wraps_s0_7():
    """Parameters are taken modulo 4*pi before simplification."""
    op = Rot(4 * np.pi, 4 * np.pi, 4 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qp

def test_u3_simplify_identity_s1_1(monkeypatch):
    op = qp.U3(0.0, 0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == qp.wires.Wires([0])

def test_u3_simplify_phaseshift_s1_2(monkeypatch):
    op = qp.U3(0.0, 0.5, 0.0, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, qp.PhaseShift)
    assert np.allclose(simplified.parameters[0], 0.5)
    assert simplified.wires == qp.wires.Wires([1])

def test_u3_simplify_rx_s1_3(monkeypatch):
    op = qp.U3(0.3, 3 * np.pi / 2, np.pi / 2, wires=2)
    simplified = op.simplify()
    assert isinstance(simplified, qp.RX)
    assert np.allclose(simplified.parameters[0], 0.3)
    assert simplified.wires == qp.wires.Wires([2])

def test_u3_simplify_ry_s1_4(monkeypatch):
    op = qp.U3(0.7, 0.0, 0.0, wires=3)
    simplified = op.simplify()
    assert isinstance(simplified, qp.RY)
    assert np.allclose(simplified.parameters[0], 0.7)
    assert simplified.wires == qp.wires.Wires([3])

def test_u3_simplify_fallback_s1_5(monkeypatch):
    op = qp.U3(0.1, 0.2, 0.3, wires=4)
    simplified = op.simplify()
    assert isinstance(simplified, qp.U3)
    assert np.allclose(simplified.parameters, [0.1, 0.2, 0.3])
    assert simplified.wires == qp.wires.Wires([4])

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift

def test_phase_shift_compute_matrix_scalar_s2_1():
    """Test compute_matrix with a scalar (0-dim) input, covering lines 833-837."""
    phi = 0.5
    mat = PhaseShift.compute_matrix(phi)
    expected = np.diag(np.exp(1j * phi * np.array([0, 1])))
    assert np.allclose(mat, expected)

def test_phase_shift_compute_matrix_batched_s2_2():
    """Test compute_matrix with a batched (non-0-dim) input, covering lines 839-840."""
    phi = np.array([0.1, 0.2, 0.3])
    mat = PhaseShift.compute_matrix(phi)
    signs = np.array([0, 1])
    arg = 1j * phi
    diags = np.exp(np.outer(arg, signs))
    expected = diags[:, :, np.newaxis] * np.eye(2)
    assert mat.shape == (3, 2, 2)
    assert np.allclose(mat, expected)

def test_phase_shift_compute_matrix_tensorflow_s2_3(monkeypatch):
    """Test the tensorflow branch (lines 824-831) by faking the interface and math ops."""
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    phi = np.array([0.1, 0.2])
    monkeypatch.setattr(qp.math, 'get_interface', lambda x: 'tensorflow')

    def fake_cast_like(tensor1, tensor2):
        return np.asarray(tensor1, dtype=np.complex128)
    monkeypatch.setattr(qp.math, 'cast_like', fake_cast_like)
    mat = PhaseShift.compute_matrix(phi)
    p = np.exp(1j * phi)
    ones = np.ones_like(p)
    zeros = np.zeros_like(p)
    expected = np.stack([np.stack([ones, zeros], axis=-1), np.stack([zeros, p], axis=-1)], axis=-2)
    assert np.allclose(mat, expected)

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot

def test_rot_compute_matrix_numpy_s3_1():
    """Test compute_matrix with plain numpy scalars (default interface)."""
    phi, theta, omega = (0.1, 0.2, 0.3)
    mat = Rot.compute_matrix(phi, theta, omega)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    assert np.allclose(mat, expected)

def test_rot_compute_matrix_mixed_interfaces_s3_2():
    """Test compute_matrix with mixed interfaces (autograd + numpy)."""
    phi = qp.numpy.array(0.1)
    theta = 0.2
    omega = qp.numpy.array(0.3)
    mat = Rot.compute_matrix(phi, theta, omega)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    assert np.allclose(mat, expected)

def test_rot_compute_matrix_batched_s3_3():
    """Test compute_matrix with batched (broadcasted) inputs."""
    phi = np.array([0.1, 0.4])
    theta = np.array([0.2, 0.5])
    omega = np.array([0.3, 0.6])
    mat = Rot.compute_matrix(phi, theta, omega)
    assert mat.shape == (2, 2, 2)
    for i in range(2):
        c = np.cos(theta[i] / 2)
        s = np.sin(theta[i] / 2)
        expected = np.array([[np.exp(-0.5j * (phi[i] + omega[i])) * c, -np.exp(0.5j * (phi[i] - omega[i])) * s], [np.exp(-0.5j * (phi[i] - omega[i])) * s, np.exp(0.5j * (phi[i] + omega[i])) * c]])
        assert np.allclose(mat[i], expected)

def test_rot_compute_matrix_broadcast_mismatch_s3_4():
    """Test that broadcasting phi and omega together works via the `one` variable."""
    phi = np.array([0.1, 0.2, 0.3])
    theta = 0.5
    omega = np.array([0.4, 0.5, 0.6])
    mat = Rot.compute_matrix(phi, theta, omega)
    assert mat.shape == (3, 2, 2)
    for i in range(3):
        c = np.cos(theta / 2)
        s = np.sin(theta / 2)
        expected = np.array([[np.exp(-0.5j * (phi[i] + omega[i])) * c, -np.exp(0.5j * (phi[i] - omega[i])) * s], [np.exp(-0.5j * (phi[i] - omega[i])) * s, np.exp(0.5j * (phi[i] + omega[i])) * c]])
        assert np.allclose(mat[i], expected)

def test_rot_compute_matrix_tensorflow_s3_5(monkeypatch):
    """Test the tensorflow branch of compute_matrix."""
    tf = pytest.importorskip('tensorflow')
    phi = tf.Variable(0.1)
    theta = tf.Variable(0.2)
    omega = tf.Variable(0.3)
    mat = Rot.compute_matrix(phi, theta, omega)
    c = np.cos(0.2 / 2)
    s = np.sin(0.2 / 2)
    expected = np.array([[np.exp(-0.5j * (0.1 + 0.3)) * c, -np.exp(0.5j * (0.1 - 0.3)) * s], [np.exp(-0.5j * (0.1 - 0.3)) * s, np.exp(0.5j * (0.1 + 0.3)) * c]])
    assert np.allclose(np.array(mat), expected)

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U2

def test_u2_simplify_to_ry_s4_1():
    """U2(0, 0) simplifies to RY(pi/2)."""
    op = U2(0.0, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.RY)
    assert qp.math.allclose(simplified.data[0], np.pi / 2)
    assert simplified.wires == op.wires

def test_u2_simplify_to_ry_modulo_s4_2():
    """U2 with angles equivalent to (0, 0) modulo 2*pi simplifies to RY(pi/2)."""
    op = U2(2 * np.pi, 4 * np.pi, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, qp.RY)
    assert qp.math.allclose(simplified.data[0], np.pi / 2)
    assert simplified.wires == op.wires

def test_u2_simplify_to_rx_pi_half_s4_3():
    """U2(3*pi/2, pi/2) simplifies to RX(pi/2)."""
    op = U2(3 * np.pi / 2, np.pi / 2, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.RX)
    assert qp.math.allclose(simplified.data[0], np.pi / 2)
    assert simplified.wires == op.wires

def test_u2_simplify_to_rx_three_pi_half_s4_4():
    """U2(pi/2, 3*pi/2) simplifies to RX(3*pi/2)."""
    op = U2(np.pi / 2, 3 * np.pi / 2, wires=2)
    simplified = op.simplify()
    assert isinstance(simplified, qp.RX)
    assert qp.math.allclose(simplified.data[0], 3 * np.pi / 2)
    assert simplified.wires == op.wires

def test_u2_simplify_no_replacement_s4_5():
    """U2 with generic angles returns a U2 with angles reduced modulo 2*pi."""
    phi = 0.3
    delta = 0.7
    op = U2(phi, delta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U2)
    assert qp.math.allclose(simplified.data[0], phi % (2 * np.pi))
    assert qp.math.allclose(simplified.data[1], delta % (2 * np.pi))
    assert simplified.wires == op.wires

def test_u2_simplify_no_replacement_modulo_s4_6():
    """U2 with large generic angles reduces them modulo 2*pi and stays a U2."""
    phi = 0.3 + 2 * np.pi
    delta = 0.7 + 4 * np.pi
    op = U2(phi, delta, wires=3)
    simplified = op.simplify()
    assert isinstance(simplified, U2)
    assert qp.math.allclose(simplified.data[0], 0.3)
    assert qp.math.allclose(simplified.data[1], 0.7)
    assert simplified.wires == op.wires

def test_u2_simplify_requires_grad_not_replaced_s4_7():
    """When parameters require grad, simplify does not replace with RX/RY."""
    phi = qp.numpy.array(0.0, requires_grad=True)
    delta = qp.numpy.array(0.0, requires_grad=True)
    op = U2(phi, delta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U2)
    assert simplified.wires == op.wires

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U3

def test_u3_compute_matrix_numpy_s5_1():
    """Test compute_matrix with numpy inputs executes all lines 1620-1644."""
    theta = 0.1
    phi = 0.2
    delta = 0.3
    mat = U3.compute_matrix(theta, phi, delta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    assert np.allclose(mat, expected)

def test_u3_compute_matrix_mixed_interfaces_s5_2():
    """Test compute_matrix with mixed interfaces (float + array) to hit interface detection."""
    theta = np.array(0.1)
    phi = 0.2
    delta = np.array(0.3)
    mat = U3.compute_matrix(theta, phi, delta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    assert np.allclose(mat, expected)

def test_u3_compute_matrix_batched_s5_3():
    """Test compute_matrix with batched inputs to exercise ones_like broadcasting."""
    theta = np.array([0.1, 0.4])
    phi = np.array([0.2, 0.5])
    delta = np.array([0.3, 0.6])
    mat = U3.compute_matrix(theta, phi, delta)
    assert mat.shape == (2, 2, 2)
    for i in range(2):
        c = np.cos(theta[i] / 2)
        s = np.sin(theta[i] / 2)
        expected = np.array([[c, -s * np.exp(1j * delta[i])], [s * np.exp(1j * phi[i]), c * np.exp(1j * (phi[i] + delta[i]))]])
        assert np.allclose(mat[i], expected)

def test_u3_compute_matrix_tensorflow_branch_s5_4(monkeypatch):
    """Test the tensorflow interface branch (lines 1626-1632) by faking the interface.

    TensorFlow is not installed, so we monkeypatch the interface detection to return
    "tensorflow" and also patch the tensorflow-specific math helpers to numpy
    equivalents so the branch executes without requiring the real tensorflow module.
    """
    import pennylane.math as pmath

    def fake_get_interface(*args, **kwargs):
        return 'tensorflow'

    def fake_asarray(x, like=None, **kwargs):
        return np.asarray(x)

    def fake_cast_like(x, y, **kwargs):
        return np.asarray(x, dtype=np.asarray(y).dtype)
    monkeypatch.setattr(pmath, 'get_interface', fake_get_interface)
    monkeypatch.setattr(pmath, 'asarray', fake_asarray)
    monkeypatch.setattr(pmath, 'cast_like', fake_cast_like)
    theta = np.array(0.1)
    phi = np.array(0.2)
    delta = np.array(0.3)
    mat = U3.compute_matrix(theta, phi, delta)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]])
    assert np.allclose(mat, expected)

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RZ

def test_rz_compute_matrix_tensorflow_branch_s6_1(monkeypatch):
    """Execute the tensorflow branch (lines 551-557) by faking the interface."""
    monkeypatch.setattr(qp.math, 'get_interface', lambda theta: 'tensorflow')

    def fake_cast_like(tensor1, tensor2):
        return np.asarray(tensor1, dtype=complex)
    monkeypatch.setattr(qp.math, 'cast_like', fake_cast_like)
    theta = 0.5
    result = RZ.compute_matrix(theta)
    p = np.exp(-0.5j * theta)
    z = np.zeros_like(p)
    expected = np.stack([np.stack([p, z], axis=-1), np.stack([z, np.conj(p)], axis=-1)], axis=-2)
    assert np.allclose(result, expected)

def test_rz_compute_matrix_scalar_branch_s6_2():
    """Execute the scalar branch (lines 559-563)."""
    theta = 0.7
    result = RZ.compute_matrix(theta)
    signs = np.array([-1, 1])
    arg = 0.5j * theta
    expected = np.diag(np.exp(arg * signs))
    assert np.allclose(result, expected)

def test_rz_compute_matrix_tensor_branch_s6_3():
    """Execute the tensor branch (lines 565-566)."""
    theta = np.array([0.1, 0.2, 0.3])
    result = RZ.compute_matrix(theta)
    signs = np.array([-1, 1])
    arg = 0.5j * theta
    diags = np.exp(np.outer(arg, signs))
    expected = diags[:, :, np.newaxis] * np.eye(2)
    assert np.allclose(result, expected)
    assert result.shape == (3, 2, 2)

# === Segment 7 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U1

def test_u1_compute_matrix_scalar_s7_1():
    """Test compute_matrix with a scalar angle (ndim == 0 branch)."""
    phi = 0.5
    result = U1.compute_matrix(phi)
    expected = qp.math.diag(qp.math.exp(1j * phi * np.array([0, 1])))
    assert qp.math.allclose(result, expected)
    assert qp.math.shape(result) == (2, 2)

def test_u1_compute_matrix_batched_s7_2():
    """Test compute_matrix with a batched angle (ndim > 0 branch, lines 1299-1300)."""
    phi = np.array([0.1, 0.2, 0.3])
    result = U1.compute_matrix(phi)
    assert qp.math.shape(result) == (3, 2, 2)
    for i, p in enumerate(phi):
        expected = qp.math.diag(qp.math.exp(1j * p * np.array([0, 1])))
        assert qp.math.allclose(result[i], expected)

def test_u1_compute_matrix_batched_multidim_s7_3():
    """Test compute_matrix with a multi-dimensional batched angle."""
    phi = np.array([[0.1, 0.2], [0.3, 0.4]])
    result = U1.compute_matrix(phi)
    assert qp.math.shape(result) == (4, 2, 2)
    flat_phi = phi.reshape(-1)
    for i, p in enumerate(flat_phi):
        expected = qp.math.diag(qp.math.exp(1j * p * np.array([0, 1])))
        assert qp.math.allclose(result[i], expected)

def test_u1_compute_matrix_tensorflow_branch_s7_4(monkeypatch):
    """Test the tensorflow interface branch (lines 1285-1289)."""
    phi = np.array([0.1, 0.2])

    def fake_get_interface(val):
        return 'tensorflow'

    def fake_cast_like(val, like):
        return np.asarray(val, dtype=complex)

    def fake_convert_like(tensor1, tensor2):
        return np.asarray(tensor1)
    monkeypatch.setattr(qp.math, 'get_interface', fake_get_interface)
    monkeypatch.setattr(qp.math, 'cast_like', fake_cast_like)
    monkeypatch.setattr(qp.math, 'convert_like', fake_convert_like)
    result = U1.compute_matrix(phi)
    assert qp.math.shape(result) == (2, 2, 2)
    for i, p in enumerate(phi):
        expected = np.diag(np.exp(1j * p * np.array([0, 1])))
        assert np.allclose(result[i], expected)

# === Segment 8 ===
import numpy as np
import pytest
import pennylane as qp

def test_rz_compute_eigvals_scalar_s8_1():
    """Test compute_eigvals with a scalar (0-dim) theta, covering lines 607-609, 612."""
    theta = 0.5
    result = qp.RZ.compute_eigvals(theta)
    expected = np.exp(np.array([-0.5j, 0.5j]) * theta)
    assert np.allclose(result, expected)

def test_rz_compute_eigvals_batched_s8_2():
    """Test compute_eigvals with a batched (non-0-dim) theta, covering lines 611-612."""
    theta = np.array([0.1, 0.2, 0.3])
    result = qp.RZ.compute_eigvals(theta)
    prefactors = np.array([-0.5j, 0.5j])
    expected = np.exp(np.outer(theta, prefactors))
    assert np.allclose(result, expected)
    assert result.shape == (3, 2)

def test_rz_compute_eigvals_tensorflow_s8_3(monkeypatch):
    """Test the tensorflow branch (lines 601-605) by faking the interface and helpers."""
    monkeypatch.setattr(qp.math, 'get_interface', lambda theta: 'tensorflow')
    monkeypatch.setattr(qp.math, 'cast_like', lambda tensor1, tensor2: tensor1)
    theta = 0.5
    result = qp.RZ.compute_eigvals(theta)
    expected = np.exp(np.array([-0.5j, 0.5j]) * theta)
    assert np.allclose(result, expected)

# === Segment 9 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift

def test_compute_eigvals_scalar_phi_s9_1():
    """Test compute_eigvals with a scalar phi (ndim == 0 branch)."""
    phi = 0.5
    result = PhaseShift.compute_eigvals(phi)
    expected = np.exp(np.array([0, 1j]) * phi)
    assert np.allclose(result, expected)

def test_compute_eigvals_vector_phi_s9_2():
    """Test compute_eigvals with a vector phi (outer product branch)."""
    phi = np.array([0.1, 0.2, 0.3])
    result = PhaseShift.compute_eigvals(phi)
    expected = np.exp(np.outer(phi, np.array([0, 1j])))
    assert np.allclose(result, expected)
    assert result.shape == (3, 2)

def test_compute_eigvals_tensorflow_branch_s9_3(monkeypatch):
    """Test the tensorflow interface branch of compute_eigvals."""
    phi = np.array([0.1, 0.2])
    monkeypatch.setattr(qp.math, 'get_interface', lambda x: 'tensorflow')
    monkeypatch.setattr(qp.math, 'cast_like', lambda x, y: x)
    monkeypatch.setattr(qp.math, 'exp', np.exp)
    monkeypatch.setattr(qp.math, 'ones_like', np.ones_like)
    result = PhaseShift.compute_eigvals(phi)
    expected = np.stack([np.ones_like(phi), np.exp(1j * phi)], axis=-1)
    assert np.allclose(result, expected)

# === Segment 10 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_compute_matrix_tensorflow_branch_s10_1(monkeypatch):
    """Test that the tensorflow branch casts c and s to complex."""
    original_get_interface = qp.math.get_interface
    original_cast_like = qp.math.cast_like
    cast_calls = []

    def fake_get_interface(x):
        return 'tensorflow'

    def fake_cast_like(tensor, like):
        cast_calls.append((tensor, like))
        return tensor + 0j
    monkeypatch.setattr(qp.math, 'get_interface', fake_get_interface)
    monkeypatch.setattr(qp.math, 'cast_like', fake_cast_like)
    theta = 0.5
    result = RX.compute_matrix(theta)
    assert len(cast_calls) == 2
    assert cast_calls[0][1] == 1j
    assert cast_calls[1][1] == 1j
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected_matrix = np.array([[c + 0j, -1j * s], [-1j * s, c + 0j]])
    assert np.allclose(np.array(result), expected_matrix)
    monkeypatch.undo()
    assert qp.math.get_interface is original_get_interface
    assert qp.math.cast_like is original_cast_like

# === Segment 11 ===
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RY

def test_ry_compute_matrix_tensorflow_branch_s11_1(monkeypatch):
    """Test that the tensorflow branch (lines 345-346) executes and casts to complex."""
    original_get_interface = qp.math.get_interface

    def fake_get_interface(x):
        return 'tensorflow'
    cast_calls = []

    def fake_cast_like(x, y):
        cast_calls.append((x, y))
        return complex(x)
    monkeypatch.setattr(qp.math, 'get_interface', fake_get_interface)
    monkeypatch.setattr(qp.math, 'cast_like', fake_cast_like)
    theta = 0.5
    result = RY.compute_matrix(theta)
    assert len(cast_calls) == 2
    assert all((y == 1j for _, y in cast_calls))
    expected = qp.math.stack([qp.math.stack([qp.math.cos(theta / 2), -qp.math.sin(theta / 2)]), qp.math.stack([qp.math.sin(theta / 2), qp.math.cos(theta / 2)])], axis=-2)
    assert qp.math.allclose(result, expected)

def test_ry_compute_matrix_non_tensorflow_branch_s11_2(monkeypatch):
    """Test the non-tensorflow path (lines 340-342, 348-350) without casting."""

    def fake_get_interface(x):
        return 'numpy'
    monkeypatch.setattr(qp.math, 'get_interface', fake_get_interface)
    theta = 0.5
    result = RY.compute_matrix(theta)
    expected = qp.math.stack([qp.math.stack([qp.math.cos(theta / 2), -qp.math.sin(theta / 2)]), qp.math.stack([qp.math.sin(theta / 2), qp.math.cos(theta / 2)])], axis=-2)
    assert qp.math.allclose(result, expected)
    assert qp.math.get_interface(result) == 'numpy'

# === Segment 12 ===
import numpy as np
import pytest
import pennylane as qp

def test_u2_compute_matrix_tensorflow_interface_s12_1(monkeypatch):
    """Test that U2.compute_matrix casts inputs when the interface is tensorflow."""
    import types
    fake_tf = types.SimpleNamespace()

    def fake_get_interface(*args, **kwargs):
        return 'tensorflow'
    cast_calls = []

    def fake_cast_like(tensor, like):
        cast_calls.append((tensor, like))
        return np.asarray(tensor, dtype=complex)

    def fake_asarray(tensor, like=None):
        return np.asarray(tensor, dtype=complex)
    monkeypatch.setattr(qp.math, 'get_interface', fake_get_interface)
    monkeypatch.setattr(qp.math, 'cast_like', fake_cast_like)
    monkeypatch.setattr(qp.math, 'asarray', fake_asarray)
    phi = 0.1
    delta = 0.2
    result = qp.U2.compute_matrix(phi, delta)
    assert len(cast_calls) == 2
    assert cast_calls[0][1] == 1j
    assert cast_calls[1][1] == 1j
    expected = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    assert np.allclose(result, expected)

def test_u2_compute_matrix_non_tensorflow_interface_s12_2(monkeypatch):
    """Test the non-tensorflow branch of U2.compute_matrix."""

    def fake_get_interface(*args, **kwargs):
        return 'numpy'
    monkeypatch.setattr(qp.math, 'get_interface', fake_get_interface)
    phi = 0.3
    delta = 0.4
    result = qp.U2.compute_matrix(phi, delta)
    expected = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]]) / np.sqrt(2)
    assert np.allclose(result, expected)

# === Segment 13 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_simplify_rx_zero_returns_identity_s13_1():
    """RX.simplify with theta == 0 (mod 4*pi) returns Identity on same wires."""
    op = RX(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_simplify_rx_multiple_of_4pi_returns_identity_s13_2():
    """RX.simplify with theta a nonzero multiple of 4*pi returns Identity."""
    op = RX(4 * np.pi, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_simplify_rx_nonzero_returns_rx_with_reduced_theta_s13_3():
    """RX.simplify with generic theta returns RX with theta mod 4*pi."""
    theta = 5 * np.pi
    op = RX(theta, wires=2)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert not isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires
    assert np.allclose(simplified.data[0], theta % (4 * np.pi))

def test_simplify_rx_negative_theta_returns_rx_s13_4():
    """RX.simplify with negative theta returns RX with reduced theta."""
    theta = -np.pi / 2
    op = RX(theta, wires=3)
    simplified = op.simplify()
    assert isinstance(simplified, RX)
    assert simplified.wires == op.wires
    assert np.allclose(simplified.data[0], theta % (4 * np.pi))

# === Segment 14 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RY

def test_simplify_returns_identity_when_theta_is_zero_s14_1():
    """Line 373-374: theta reduces to 0 -> returns Identity on same wires."""
    op = RY(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_simplify_returns_identity_when_theta_is_multiple_of_4pi_s14_2():
    """Line 371 + 373-374: theta % 4pi == 0 -> returns Identity."""
    op = RY(4 * np.pi, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_simplify_returns_identity_when_theta_is_negative_multiple_of_4pi_s14_3():
    """Line 371 + 373-374: negative multiple of 4pi reduces to 0 -> Identity."""
    op = RY(-4 * np.pi, wires=2)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_simplify_returns_ry_with_reduced_theta_s14_4():
    """Line 371 + 376: theta not a multiple of 4pi -> returns RY with reduced theta."""
    theta = 5 * np.pi
    op = RY(theta, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert not isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires
    assert np.allclose(simplified.data[0], theta % (4 * np.pi))
    assert np.allclose(simplified.data[0], np.pi)

def test_simplify_returns_ry_for_small_nonzero_theta_s14_5():
    """Line 371 + 376: small nonzero theta stays as RY (not replaced by Identity)."""
    theta = 0.5
    op = RY(theta, wires=3)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert not isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires
    assert np.allclose(simplified.data[0], theta)

def test_simplify_returns_ry_when_theta_requires_grad_s14_6(monkeypatch):
    """Line 373 branch False via requires_grad: even theta==0 stays RY when grad required."""
    op = RY(0.0, wires=0)
    import pennylane.ops.qubit.parametric_ops_single_qubit as mod
    monkeypatch.setattr(mod.qp.math, 'requires_grad', lambda x: True)
    simplified = op.simplify()
    assert isinstance(simplified, RY)
    assert not isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires
    assert np.allclose(simplified.data[0], 0.0)

# === Segment 15 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RZ

def test_rz_simplify_returns_identity_when_theta_is_multiple_of_4pi_s15_1():
    """Covers lines 628-631: theta reduces to 0 -> returns Identity."""
    op = RZ(4 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_rz_simplify_returns_identity_when_theta_is_zero_s15_2():
    """Covers the _can_replace True branch with theta == 0."""
    op = RZ(0.0, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_rz_simplify_returns_rz_when_theta_not_multiple_of_4pi_s15_3():
    """Covers line 633: theta does not reduce to 0 -> returns RZ."""
    op = RZ(np.pi / 2, wires=2)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    assert not isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires
    assert np.allclose(simplified.data[0], np.pi / 2)

def test_rz_simplify_wraps_theta_modulo_4pi_s15_4():
    """Covers line 628: theta is reduced modulo 4*pi before the check."""
    op = RZ(4 * np.pi + np.pi / 3, wires=3)
    simplified = op.simplify()
    assert isinstance(simplified, RZ)
    assert not isinstance(simplified, qp.Identity)
    assert np.allclose(simplified.data[0], np.pi / 3)
    assert simplified.wires == op.wires

def test_rz_simplify_negative_multiple_of_4pi_returns_identity_s15_5():
    """Covers line 628-631 with a negative multiple of 4*pi."""
    op = RZ(-4 * np.pi, wires=4)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

# === Segment 16 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift

def test_phase_shift_simplify_zero_returns_identity_s16_1():
    """simplify() with phi a multiple of 2*pi returns Identity on same wires."""
    op = PhaseShift(2 * np.pi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_phase_shift_simplify_zero_float_returns_identity_s16_2():
    """simplify() with phi == 0.0 returns Identity (covers _can_replace True branch)."""
    op = PhaseShift(0.0, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_phase_shift_simplify_nonzero_returns_phase_shift_s16_3():
    """simplify() with a non-trivial phi returns a PhaseShift with reduced angle."""
    phi = 3 * np.pi / 2
    op = PhaseShift(phi, wires=2)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    assert not isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires
    assert np.allclose(simplified.data[0], phi % (2 * np.pi))

def test_phase_shift_simplify_wraps_large_angle_s16_4():
    """simplify() reduces angles larger than 2*pi modulo 2*pi."""
    phi = 5 * np.pi
    op = PhaseShift(phi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, PhaseShift)
    assert np.allclose(simplified.data[0], phi % (2 * np.pi))
    assert np.allclose(simplified.data[0], np.pi)

# === Segment 17 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U1

def test_u1_simplify_returns_identity_when_phi_is_zero_s17_1():
    """Test that simplify returns Identity when phi is 0 (covers lines 1333-1336)."""
    op = U1(0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_u1_simplify_returns_identity_when_phi_is_multiple_of_2pi_s17_2():
    """Test that simplify returns Identity when phi is a multiple of 2*pi (covers line 1333, 1335-1336)."""
    op = U1(4 * np.pi, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires

def test_u1_simplify_returns_u1_when_phi_nonzero_s17_3():
    """Test that simplify returns a U1 with reduced phi when phi is not 0 (covers lines 1333, 1335, 1338)."""
    phi = 3 * np.pi
    op = U1(phi, wires=2)
    simplified = op.simplify()
    assert isinstance(simplified, U1)
    assert not isinstance(simplified, qp.Identity)
    assert simplified.wires == op.wires
    assert np.allclose(simplified.data[0], phi % (2 * np.pi))

def test_u1_simplify_negative_phi_wraps_correctly_s17_4():
    """Test that simplify wraps a negative phi into [0, 2*pi) and returns U1 (covers line 1333, 1338)."""
    phi = -np.pi / 2
    op = U1(phi, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, U1)
    assert not isinstance(simplified, qp.Identity)
    assert np.allclose(simplified.data[0], phi % (2 * np.pi))
    assert np.allclose(simplified.data[0], 3 * np.pi / 2)

# === Segment 18 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U2

def test_u2_adjoint_returns_expected_parameters_and_wires_s18_1():
    """Test that U2.adjoint executes lines 1482-1485 and returns the correct gate."""
    phi = 0.3
    delta = 0.7
    wires = [0]
    op = U2(phi, delta, wires=wires)
    adj = op.adjoint()
    assert isinstance(adj, U2)
    assert adj.wires == op.wires
    expected_new_delta = qp.math.mod(np.pi - phi, 2 * np.pi)
    expected_new_phi = qp.math.mod(np.pi - delta, 2 * np.pi)
    new_phi, new_delta = adj.parameters
    assert np.allclose(new_phi, expected_new_phi)
    assert np.allclose(new_delta, expected_new_delta)

def test_u2_adjoint_matrix_is_inverse_s18_2():
    """Test that the adjoint's matrix is the conjugate transpose of the original."""
    phi = 0.4
    delta = 1.1
    wires = [0]
    op = U2(phi, delta, wires=wires)
    adj = op.adjoint()
    original_matrix = qp.matrix(op)
    adjoint_matrix = qp.matrix(adj)
    assert np.allclose(adjoint_matrix, original_matrix.conj().T)

def test_u2_adjoint_is_involution_s18_3():
    """Test that applying adjoint twice returns the original parameters (mod 2pi)."""
    phi = 0.9
    delta = 2.5
    wires = [1]
    op = U2(phi, delta, wires=wires)
    double_adj = op.adjoint().adjoint()
    assert isinstance(double_adj, U2)
    assert double_adj.wires == op.wires
    new_phi, new_delta = double_adj.parameters
    assert np.allclose(new_phi, phi % (2 * np.pi))
    assert np.allclose(new_delta, delta % (2 * np.pi))

# === Segment 19 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U3

def test_u3_adjoint_returns_expected_parameters_s19_1():
    """Test that U3.adjoint() computes the correct new phi/delta and wires."""
    theta, phi, delta = (0.3, 0.7, 1.1)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, U3)
    assert adj.wires == op.wires
    expected_new_delta = qp.math.mod(np.pi - phi, 2 * np.pi)
    expected_new_phi = qp.math.mod(np.pi - delta, 2 * np.pi)
    assert np.allclose(adj.parameters[0], theta)
    assert np.allclose(adj.parameters[1], expected_new_phi)
    assert np.allclose(adj.parameters[2], expected_new_delta)

def test_u3_adjoint_is_involution_s19_2():
    """Applying adjoint twice should recover the original parameters."""
    theta, phi, delta = (0.9, 2.5, 4.2)
    op = U3(theta, phi, delta, wires=1)
    adj2 = op.adjoint().adjoint()
    assert np.allclose(adj2.parameters[0], theta)
    assert np.allclose(adj2.parameters[1], phi)
    assert np.allclose(adj2.parameters[2], delta)
    assert adj2.wires == op.wires

def test_u3_adjoint_matches_matrix_conjugate_transpose_s19_3():
    """The adjoint's matrix should equal the conjugate transpose of the original."""
    theta, phi, delta = (0.4, 1.3, 2.9)
    op = U3(theta, phi, delta, wires=0)
    adj = op.adjoint()
    original_matrix = qp.matrix(op)
    adj_matrix = qp.matrix(adj)
    assert np.allclose(adj_matrix, original_matrix.conj().T)

def test_u3_adjoint_with_multiple_wires_s19_4():
    """Adjoint should preserve the wires attribute for non-trivial wire labels."""
    theta, phi, delta = (0.1, 0.2, 0.3)
    op = U3(theta, phi, delta, wires=['a'])
    adj = op.adjoint()
    assert adj.wires == op.wires
    assert isinstance(adj, U3)

# === Segment 20 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_single_qubit_rot_angles_scalar_s20_1():
    """Test that RX.single_qubit_rot_angles returns the expected rotation angles
    for a scalar parameter, executing lines 176-177."""
    phi = 0.7
    op = RX(phi, wires=0)
    angles = op.single_qubit_rot_angles()
    assert isinstance(angles, list)
    assert len(angles) == 3
    pi_half = np.pi / 2
    assert qp.math.allclose(angles[0], pi_half)
    assert qp.math.allclose(angles[1], phi)
    assert qp.math.allclose(angles[2], -pi_half)
    expected = qp.matrix(qp.RZ(-pi_half, wires=0)) @ qp.matrix(qp.RY(phi, wires=0)) @ qp.matrix(qp.RZ(pi_half, wires=0))
    assert qp.math.allclose(qp.matrix(op), expected)

def test_rx_single_qubit_rot_angles_tensor_s20_2():
    """Test that RX.single_qubit_rot_angles works with a tensor parameter,
    exercising the ones_like branch on line 176."""
    phi = qp.numpy.array([0.3, 1.2, -0.5])
    op = RX(phi, wires=0)
    angles = op.single_qubit_rot_angles()
    assert isinstance(angles, list)
    assert len(angles) == 3
    pi_half = np.pi / 2
    assert qp.math.allclose(angles[0], np.ones_like(phi) * pi_half)
    assert qp.math.allclose(angles[1], phi)
    assert qp.math.allclose(angles[2], -np.ones_like(phi) * pi_half)
    assert qp.math.shape(angles[0]) == qp.math.shape(phi)
    assert qp.math.shape(angles[2]) == qp.math.shape(phi)

# === Segment 21 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot

def test_rot_adjoint_returns_negated_reversed_parameters_s21_1():
    """Test that Rot.adjoint negates and reverses the parameters (lines 1122-1123)."""
    phi, theta, omega = (0.1, 0.2, 0.3)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    assert isinstance(adj, Rot)
    assert adj.wires == op.wires
    assert np.allclose(adj.parameters, [-omega, -theta, -phi])
    assert np.allclose(adj.parameters, [-0.3, -0.2, -0.1])

def test_rot_adjoint_is_inverse_s21_2():
    """Test that the adjoint matrix is the conjugate transpose of the original."""
    phi, theta, omega = (0.4, 0.5, 0.6)
    op = Rot(phi, theta, omega, wires=0)
    adj = op.adjoint()
    assert np.allclose(adj.matrix(), op.matrix().conj().T)

def test_rot_adjoint_double_adjoint_roundtrip_s21_3():
    """Test that applying adjoint twice returns the original parameters."""
    phi, theta, omega = (0.7, 0.8, 0.9)
    op = Rot(phi, theta, omega, wires=1)
    double_adj = op.adjoint().adjoint()
    assert isinstance(double_adj, Rot)
    assert double_adj.wires == op.wires
    assert np.allclose(double_adj.parameters, [phi, theta, omega])

def test_rot_adjoint_preserves_wire_s21_4():
    """Test that adjoint preserves the wire of the original operation."""
    op = Rot(0.1, 0.2, 0.3, wires='a')
    adj = op.adjoint()
    assert adj.wires == qml.wires.Wires('a')

# === Segment 22 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U2
from pennylane.ops import Rot, PhaseShift

def test_u2_compute_decomposition_executes_missing_lines_s22_1():
    """Directly call U2.compute_decomposition to execute lines 1474-1475."""
    phi = 1.23
    delta = 2.34
    wires = 0
    decomp = U2.compute_decomposition(phi, delta, wires=wires)
    assert isinstance(decomp, list)
    assert len(decomp) == 3
    rot, ps_delta, ps_phi = decomp
    assert isinstance(rot, Rot)
    assert isinstance(ps_delta, PhaseShift)
    assert isinstance(ps_phi, PhaseShift)
    assert np.allclose(rot.parameters[0], delta)
    assert np.allclose(rot.parameters[1], np.pi / 2)
    assert np.allclose(rot.parameters[2], -delta)
    assert rot.wires == qp.wires.Wires(wires)
    assert np.allclose(ps_delta.parameters[0], delta)
    assert ps_delta.wires == qp.wires.Wires(wires)
    assert np.allclose(ps_phi.parameters[0], phi)
    assert ps_phi.wires == qp.wires.Wires(wires)

def test_u2_compute_decomposition_tensor_delta_s22_2():
    """Call compute_decomposition with a tensor delta to exercise ones_like branch."""
    phi = np.array(0.5)
    delta = np.array(1.5)
    wires = [1]
    decomp = U2.compute_decomposition(phi, delta, wires=wires)
    assert len(decomp) == 3
    rot, ps_delta, ps_phi = decomp
    assert np.allclose(rot.parameters[1], np.pi / 2)
    assert np.shape(rot.parameters[1]) == np.shape(delta)
    assert np.allclose(rot.parameters[0], delta)
    assert np.allclose(rot.parameters[2], -delta)
    assert np.allclose(ps_delta.parameters[0], delta)
    assert np.allclose(ps_phi.parameters[0], phi)
    assert rot.wires == qp.wires.Wires(wires)
    assert ps_delta.wires == qp.wires.Wires(wires)
    assert ps_phi.wires == qp.wires.Wires(wires)

def test_u2_decomposition_matches_matrix_s22_3():
    """Verify the decomposition reproduces the U2 matrix."""
    phi = 0.7
    delta = 1.1
    decomp = U2.compute_decomposition(phi, delta, wires=0)
    mat = np.eye(2, dtype=complex)
    for op in decomp:
        mat = op.matrix() @ mat
    expected = U2.compute_matrix(phi, delta)
    assert np.allclose(mat, expected)

# === Segment 23 ===
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX
from pennylane.ops.qubit.non_parametric_ops import PauliX

def test_rx_generator_returns_hamiltonian_s23_1():
    """Test that RX.generator() executes line 97 and returns the correct Hamiltonian."""
    op = RX(0.5, wires=0)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    assert len(gen.ops) == 1
    assert isinstance(gen.ops[0], PauliX)
    assert gen.ops[0].wires == op.wires
    assert gen.coeffs == [-0.5]

def test_rx_generator_multiple_wires_s23_2():
    """Test RX.generator() with a non-default wire label."""
    op = RX(1.23, wires='a')
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    assert gen.ops[0].wires == qp.wires.Wires('a')
    assert gen.coeffs == [-0.5]

# === Segment 24 ===
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_resource_params_returns_empty_dict_s24_1():
    """Test that RX.resource_params returns an empty dict (line 104)."""
    op = RX(0.5, wires=0)
    result = op.resource_params
    assert result == {}
    assert isinstance(result, dict)

def test_rx_resource_params_is_property_on_class_s24_2():
    """Test that resource_params is a property accessed on the class."""
    assert isinstance(RX.resource_params, property)
    op = RX(1.23, wires=1)
    assert op.resource_params == {}

def test_rx_resource_params_does_not_mutate_between_calls_s24_3():
    """Test that repeated access returns equal (empty) dicts without state pollution."""
    op = RX(0.0, wires=0)
    first = op.resource_params
    second = op.resource_params
    assert first == second == {}
    assert first is not second

# === Segment 25 ===
import pytest
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_compute_decomposition_raises_s25_1():
    """Test that RX.compute_decomposition raises DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RX.compute_decomposition(0.5, wires=0)

def test_rx_has_decomposition_false_s25_2():
    """Test that RX has_decomposition is False, consistent with the raise."""
    assert RX.has_decomposition is False

# === Segment 26 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_compute_sparse_matrix_default_format_s26_1():
    """Test that compute_sparse_matrix executes line 150 and returns a CSR matrix by default."""
    theta = 0.5
    result = RX.compute_sparse_matrix(theta)
    assert sp.sparse.issparse(result)
    assert result.format == 'csr'
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
    assert np.allclose(result.toarray(), expected)

def test_compute_sparse_matrix_explicit_csr_format_s26_2():
    """Test compute_sparse_matrix with an explicit 'csr' format argument."""
    theta = 1.2
    result = RX.compute_sparse_matrix(theta, format='csr')
    assert sp.sparse.issparse(result)
    assert result.format == 'csr'
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
    assert np.allclose(result.toarray(), expected)

def test_compute_sparse_matrix_alternative_format_s26_3():
    """Test compute_sparse_matrix with a non-default format to exercise asformat."""
    theta = 0.7
    result = RX.compute_sparse_matrix(theta, format='csc')
    assert sp.sparse.issparse(result)
    assert result.format == 'csc'
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
    assert np.allclose(result.toarray(), expected)

def test_compute_sparse_matrix_matches_dense_matrix_s26_4():
    """Test that the sparse matrix matches the dense canonical matrix."""
    theta = 2.3
    sparse = RX.compute_sparse_matrix(theta)
    dense = RX.compute_matrix(theta)
    assert np.allclose(sparse.toarray(), np.asarray(dense))

def test_compute_sparse_matrix_zero_angle_s26_5():
    """Test compute_sparse_matrix at theta=0 yields the identity."""
    result = RX.compute_sparse_matrix(0.0)
    assert sp.sparse.issparse(result)
    assert np.allclose(result.toarray(), np.eye(2))

def test_compute_sparse_matrix_via_instance_s26_6():
    """Test that the sparse matrix is reachable through an RX instance's sparse_matrix."""
    theta = 0.9
    op = RX(theta, wires=0)
    result = op.sparse_matrix()
    assert sp.sparse.issparse(result)
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
    assert np.allclose(result.toarray(), expected)

# === Segment 27 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_adjoint_returns_negated_rotation_s27_1():
    """Test that RX.adjoint returns an RX with negated parameter on same wires."""
    phi = 0.7
    wires = [0]
    op = RX(phi, wires=wires)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    assert np.allclose(adj.data[0], -phi)
    assert adj.wires == op.wires

def test_rx_adjoint_multiple_wires_and_parameter_s27_2():
    """Test adjoint preserves wires and negates the parameter value."""
    phi = -1.234
    wires = ['a']
    op = RX(phi, wires=wires)
    adj = op.adjoint()
    assert isinstance(adj, RX)
    assert np.allclose(adj.data[0], -phi)
    assert adj.wires == op.wires
    assert np.allclose(adj.adjoint().data[0], phi)

def test_rx_adjoint_is_unitary_inverse_s27_3():
    """Test that adjoint matrix is the conjugate transpose of the original."""
    phi = 0.9
    op = RX(phi, wires=0)
    adj = op.adjoint()
    assert np.allclose(adj.matrix(), op.matrix().conj().T)

# === Segment 28 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_pow_returns_scaled_rx_s28_1():
    """Test that RX.pow returns a list with a single RX whose parameter is scaled by z."""
    phi = 0.7
    wires = ['a']
    op = RX(phi, wires=wires)
    z = 3
    result = op.pow(z)
    assert isinstance(result, list)
    assert len(result) == 1
    new_op = result[0]
    assert isinstance(new_op, RX)
    assert np.allclose(new_op.data[0], phi * z)
    assert new_op.wires == op.wires

def test_rx_pow_float_exponent_s28_2():
    """Test RX.pow with a float exponent scales the parameter accordingly."""
    phi = 1.25
    op = RX(phi, wires=0)
    z = 0.5
    result = op.pow(z)
    assert len(result) == 1
    assert isinstance(result[0], RX)
    assert np.allclose(result[0].data[0], phi * z)
    assert result[0].wires == op.wires

def test_rx_pow_identity_exponent_s28_3():
    """Test RX.pow with z=1 returns an equivalent RX operator."""
    phi = 0.3
    op = RX(phi, wires=2)
    result = op.pow(1)
    assert len(result) == 1
    assert isinstance(result[0], RX)
    assert np.allclose(result[0].data[0], phi)
    assert result[0].wires == op.wires
    assert np.allclose(qp.matrix(result[0]), qp.matrix(op))

# === Segment 29 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RY
from pennylane.ops.qubit.non_parametric_ops import PauliY

def test_ry_generator_returns_hamiltonian_s29_1():
    """Test that RY.generator() executes line 301 and returns the correct Hamiltonian."""
    wires = [0]
    op = RY(0.5, wires=wires)
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    assert len(gen.ops) == 1
    assert isinstance(gen.ops[0], PauliY)
    assert gen.ops[0].wires == op.wires
    coeffs = gen.coeffs
    assert len(coeffs) == 1
    assert np.allclose(coeffs, [-0.5])
    expected = -0.5 * np.array([[0, -1j], [1j, 0]])
    assert np.allclose(qp.matrix(gen), expected)

def test_ry_generator_multiple_wires_s29_2():
    """Test RY.generator() on a non-zero wire index."""
    op = RY(1.2, wires=[3])
    gen = op.generator()
    assert isinstance(gen, qp.Hamiltonian)
    assert gen.ops[0].wires == op.wires
    assert np.allclose(gen.coeffs, [-0.5])
    assert np.allclose(qp.matrix(gen), -0.5 * np.array([[0, -1j], [1j, 0]]))

# === Segment 30 ===
import pytest
from pennylane.ops.qubit.parametric_ops_single_qubit import RY

def test_ry_resource_params_returns_empty_dict_s30_1():
    """Test that RY.resource_params returns an empty dict (line 308)."""
    op = RY(0.5, wires=0)
    result = op.resource_params
    assert result == {}
    assert isinstance(result, dict)

def test_ry_resource_params_is_empty_for_various_angles_s30_2():
    """Test resource_params is empty regardless of the rotation angle."""
    for phi in (0.0, 1.23, -2.5, 3.14):
        op = RY(phi, wires=0)
        assert op.resource_params == {}

def test_ry_resource_params_consistent_with_resource_keys_s30_3():
    """Test that resource_params keys match the declared resource_keys."""
    op = RY(0.7, wires=1)
    assert set(op.resource_params.keys()) == set(RY.resource_keys)
    assert RY.resource_keys == set()

# === Segment 31 ===
import pytest
from pennylane.exceptions import DecompositionUndefinedError
from pennylane.ops.qubit.parametric_ops_single_qubit import RY

def test_ry_compute_decomposition_raises_s31_1():
    """Test that RY.compute_decomposition raises DecompositionUndefinedError."""
    with pytest.raises(DecompositionUndefinedError):
        RY.compute_decomposition(0.5, wires=0)

def test_ry_decomposition_raises_s31_2():
    """Test that calling decomposition on an RY instance raises DecompositionUndefinedError."""
    op = RY(0.5, wires=0)
    with pytest.raises(DecompositionUndefinedError):
        op.decomposition()

# === Segment 32 ===
import numpy as np
import scipy as sp
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RY

def test_ry_compute_sparse_matrix_default_format_s32_1():
    """Test that compute_sparse_matrix executes line 354 and returns a CSR matrix
    matching the dense canonical matrix for the default format."""
    theta = 0.7
    result = RY.compute_sparse_matrix(theta)
    assert sp.sparse.issparse(result)
    assert result.format == 'csr'
    expected = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
    assert np.allclose(result.toarray(), expected)

def test_ry_compute_sparse_matrix_explicit_csr_format_s32_2():
    """Test compute_sparse_matrix with an explicit 'csr' format argument."""
    theta = -1.3
    result = RY.compute_sparse_matrix(theta, format='csr')
    assert sp.sparse.issparse(result)
    assert result.format == 'csr'
    expected = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
    assert np.allclose(result.toarray(), expected)

def test_ry_compute_sparse_matrix_alternate_format_s32_3():
    """Test compute_sparse_matrix with a non-default format to exercise asformat."""
    theta = 2.1
    result = RY.compute_sparse_matrix(theta, format='csc')
    assert sp.sparse.issparse(result)
    assert result.format == 'csc'
    expected = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
    assert np.allclose(result.toarray(), expected)

def test_ry_compute_sparse_matrix_matches_compute_matrix_s32_4():
    """Test that the sparse matrix agrees with the dense canonical matrix."""
    theta = 0.123
    sparse = RY.compute_sparse_matrix(theta)
    dense = RY.compute_matrix(theta)
    assert np.allclose(sparse.toarray(), np.asarray(dense))

# === Segment 33 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RY

def test_ry_adjoint_returns_negated_rotation_s33_1():
    """Test that RY.adjoint returns an RY with negated parameter on the same wires."""
    phi = 0.4321
    wires = ['a']
    op = RY(phi, wires=wires)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    assert adj.wires == op.wires
    assert np.allclose(adj.data[0], -phi)
    assert np.allclose(adj.matrix(), op.matrix().conj().T)

def test_ry_adjoint_is_involution_s33_2():
    """Test that applying adjoint twice returns the original parameter."""
    phi = 1.234
    op = RY(phi, wires=0)
    adj_adj = op.adjoint().adjoint()
    assert isinstance(adj_adj, RY)
    assert np.allclose(adj_adj.data[0], phi)
    assert adj_adj.wires == op.wires

def test_ry_adjoint_preserves_wire_label_s33_3():
    """Test adjoint preserves a non-integer wire label."""
    phi = -0.75
    wires = ['wire_a']
    op = RY(phi, wires=wires)
    adj = op.adjoint()
    assert isinstance(adj, RY)
    assert adj.wires == op.wires
    assert np.allclose(adj.data[0], -phi)

# === Segment 34 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RY

def test_ry_pow_returns_scaled_ry_s34_1():
    """Test that RY.pow returns a single RY with the angle scaled by z."""
    phi = 0.7
    wires = ['a']
    op = RY(phi, wires=wires)
    result = op.pow(2)
    assert isinstance(result, list)
    assert len(result) == 1
    assert isinstance(result[0], RY)
    assert result[0].wires == op.wires
    assert np.allclose(result[0].data[0], phi * 2)

def test_ry_pow_fractional_and_negative_s34_2():
    """Test RY.pow with fractional and negative exponents."""
    phi = 1.3
    op = RY(phi, wires=0)
    for z in (0.5, -1, 3.0):
        result = op.pow(z)
        assert len(result) == 1
        assert isinstance(result[0], RY)
        assert result[0].wires == op.wires
        assert np.allclose(result[0].data[0], phi * z)

def test_ry_pow_does_not_mutate_original_s34_3():
    """Test that RY.pow does not mutate the original operator."""
    phi = 0.9
    op = RY(phi, wires=1)
    original_data = op.data[0]
    op.pow(4)
    assert op.data[0] == original_data
    assert np.allclose(op.data[0], phi)

# === Segment 35 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RY

def test_ry_single_qubit_rot_angles_returns_expected_angles_s35_1():
    """RY.single_qubit_rot_angles should return [0.0, phi, 0.0]."""
    phi = 0.4321
    op = RY(phi, wires=0)
    angles = op.single_qubit_rot_angles()
    assert isinstance(angles, list)
    assert len(angles) == 3
    assert angles[0] == 0.0
    assert angles[1] == phi
    assert angles[2] == 0.0

def test_ry_single_qubit_rot_angles_with_tensor_parameter_s35_2():
    """RY.single_qubit_rot_angles should pass through tensor parameters."""
    phi = qp.numpy.array(1.234)
    op = RY(phi, wires=1)
    angles = op.single_qubit_rot_angles()
    assert angles[0] == 0.0
    assert angles[2] == 0.0
    assert qp.math.allclose(angles[1], phi)

def test_ry_single_qubit_rot_angles_reconstructs_matrix_s35_3():
    """The returned angles should reconstruct the RY matrix via RZ-RY-RZ."""
    phi = 0.7
    op = RY(phi, wires=0)
    angles = op.single_qubit_rot_angles()
    reconstructed = qp.RZ(angles[0], wires=0) @ qp.RY(angles[1], wires=0) @ qp.RZ(angles[2], wires=0)
    assert qp.math.allclose(qp.matrix(reconstructed), qp.matrix(op), atol=1e-08)
