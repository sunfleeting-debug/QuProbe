# === Segment 0 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.non_parametric_ops import Hadamard
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot, RX, RY, RZ

def test_simplify_identity_s0_1():
    op = Rot(0, 0, 0, wires=0)
    res = op.simplify()
    assert isinstance(res, qp.Identity)
    assert res.wires == op.wires

def test_simplify_rx_s0_2():
    op = Rot(np.pi / 2, 0.1, 7 * np.pi / 2, wires=0)
    res = op.simplify()
    assert isinstance(res, RX)
    assert np.isclose(res.data[0], 0.1)
    assert res.wires == op.wires

def test_simplify_ry_s0_3():
    op = Rot(0, 0.2, 0, wires=0)
    res = op.simplify()
    assert isinstance(res, RY)
    assert np.isclose(res.data[0], 0.2)
    assert res.wires == op.wires

def test_simplify_rz_s0_4():
    op = Rot(0.3, 0, 0.4, wires=0)
    res = op.simplify()
    assert isinstance(res, RZ)
    assert np.isclose(res.data[0], (0.3 + 0.4) % (4 * np.pi))
    assert res.wires == op.wires

def test_simplify_hadamard_s0_5():
    op = Rot(np.pi, np.pi / 2, 0, wires=0)
    res = op.simplify()
    assert isinstance(res, Hadamard)
    assert res.wires == op.wires

def test_simplify_rot_s0_6():
    op = Rot(0.1, 0.2, 0.3, wires=0)
    res = op.simplify()
    assert isinstance(res, Rot)
    assert np.allclose(res.data, [0.1, 0.2, 0.3])
    assert res.wires == op.wires

# === Segment 1 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U3, PhaseShift, RX, RY

def test_u3_simplify_all_zero_returns_identity_s1_1():
    """Covers lines 1694-1701: p0=0, p1=0, p2=0 -> Identity."""
    op = U3(0.0, 0.0, 0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

def test_u3_simplify_phase_shift_s1_2():
    """Covers lines 1702-1703: p0=0, p1!=0, p2=0 -> PhaseShift."""
    op = U3(0.0, 0.5, 0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, PhaseShift)
    assert not isinstance(result, U3)
    assert result.wires == op.wires
    assert np.allclose(result.parameters[0], 0.5 % (2 * np.pi))

def test_u3_simplify_rx_s1_3():
    """Covers lines 1704-1709: p0!=0, p1=3*pi/2, p2=pi/2 -> RX."""
    p0 = 0.3
    p1 = 3 * np.pi / 2
    p2 = np.pi / 2
    op = U3(p0, p1, p2, wires=0)
    result = op.simplify()
    assert isinstance(result, RX)
    assert not isinstance(result, U3)
    assert result.wires == op.wires
    assert np.allclose(result.parameters[0], p0 % (4 * np.pi))

def test_u3_simplify_ry_s1_4():
    """Covers lines 1710-1711: p0!=0, p1=0, p2=0 -> RY."""
    op = U3(0.1, 0.0, 0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, RY)
    assert not isinstance(result, U3)
    assert result.wires == op.wires
    assert np.allclose(result.parameters[0], 0.1 % (4 * np.pi))

def test_u3_simplify_no_simplification_s1_5():
    """Covers line 1713: no simplification possible -> returns U3."""
    op = U3(0.3, 0.4, 0.5, wires=0)
    result = op.simplify()
    assert isinstance(result, U3)
    assert result.wires == op.wires
    assert np.allclose(result.parameters[0], 0.3 % (4 * np.pi))
    assert np.allclose(result.parameters[1], 0.4 % (2 * np.pi))
    assert np.allclose(result.parameters[2], 0.5 % (2 * np.pi))

# === Segment 2 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift

def test_phase_shift_compute_matrix_scalar_s2_1():
    """Test PhaseShift.compute_matrix with scalar phi (ndim == 0)."""
    phi = 0.5
    matrix = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, np.exp(1j * phi)]])
    assert np.allclose(matrix, expected)
    assert matrix.shape == (2, 2)

def test_phase_shift_compute_matrix_batched_s2_2():
    """Test PhaseShift.compute_matrix with batched phi (ndim > 0)."""
    phi = np.array([0.5, 1.0, 1.5])
    matrix = PhaseShift.compute_matrix(phi)
    assert matrix.shape == (3, 2, 2)
    for i, p in enumerate(phi):
        expected = np.array([[1, 0], [0, np.exp(1j * p)]])
        assert np.allclose(matrix[i], expected)

def test_phase_shift_compute_matrix_zero_s2_3():
    """Test PhaseShift.compute_matrix with phi = 0."""
    phi = 0.0
    matrix = PhaseShift.compute_matrix(phi)
    expected = np.eye(2, dtype=complex)
    assert np.allclose(matrix, expected)

def test_phase_shift_compute_matrix_pi_s2_4():
    """Test PhaseShift.compute_matrix with phi = pi."""
    phi = np.pi
    matrix = PhaseShift.compute_matrix(phi)
    expected = np.array([[1, 0], [0, -1]])
    assert np.allclose(matrix, expected)

def test_phase_shift_compute_matrix_2d_batch_s2_5():
    """Test PhaseShift.compute_matrix with 2D batched phi."""
    phi = np.array([[0.5, 1.0], [1.5, 2.0]])
    matrix = PhaseShift.compute_matrix(phi)
    assert matrix.shape == (4, 2, 2)
    phi_flat = phi.flatten()
    for i, p in enumerate(phi_flat):
        expected = np.array([[1, 0], [0, np.exp(1j * p)]])
        assert np.allclose(matrix[i], expected)

# === Segment 3 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift
from unittest.mock import patch

def test_phase_shift_compute_matrix_tensorflow_branch_s3_1(monkeypatch):
    """Test PhaseShift.compute_matrix TensorFlow branch by mocking interface detection."""

    def mock_get_interface(x):
        return 'tensorflow'
    monkeypatch.setattr(qp.math, 'get_interface', mock_get_interface)

    class MockTensor:

        def __init__(self, value):
            self.value = value

        def __mul__(self, other):
            return MockTensor(self.value * other)

        def __rmul__(self, other):
            return MockTensor(other * self.value)
    phi = MockTensor(0.5)

    def mock_exp(x):
        if isinstance(x, MockTensor):
            return MockTensor(np.exp(x.value))
        return np.exp(x)

    def mock_cast_like(x, dtype):
        return x

    def mock_ones_like(x):
        return MockTensor(1.0)

    def mock_zeros_like(x):
        return MockTensor(0.0)

    def mock_stack(arrays, axis):
        values = [arr.value if isinstance(arr, MockTensor) else arr for arr in arrays]
        return np.stack(values, axis=axis)

    def mock_stack_last(arrays):
        values = [arr.value if isinstance(arr, MockTensor) else arr for arr in arrays]
        return np.stack(values, axis=-1)
    monkeypatch.setattr(qp.math, 'exp', mock_exp)
    monkeypatch.setattr(qp.math, 'cast_like', mock_cast_like)
    monkeypatch.setattr(qp.math, 'ones_like', mock_ones_like)
    monkeypatch.setattr(qp.math, 'zeros_like', mock_zeros_like)
    monkeypatch.setattr(qp.math, 'stack', mock_stack)
    import pennylane.ops.qubit.parametric_ops_single_qubit as module
    monkeypatch.setattr(module, 'stack_last', mock_stack_last)
    result = PhaseShift.compute_matrix(phi)
    assert result is not None

# === Segment 4 ===
import pytest
import pennylane as qp
import numpy as np
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot

def test_rot_compute_matrix_numpy_s4_1():
    phi = np.array(0.1)
    theta = np.array(0.2)
    omega = np.array(0.3)
    matrix = Rot.compute_matrix(phi, theta, omega)
    assert isinstance(matrix, np.ndarray)
    assert matrix.shape == (2, 2)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]])
    assert np.allclose(matrix, expected)

def test_rot_compute_matrix_broadcasting_s4_2():
    phi = np.array([0.1, 0.2])
    theta = np.array(0.3)
    omega = np.array([0.4, 0.5])
    matrix = Rot.compute_matrix(phi, theta, omega)
    assert isinstance(matrix, np.ndarray)
    assert matrix.shape == (2, 2, 2)
    c = np.cos(theta / 2) * np.ones_like(phi) * np.ones_like(omega)
    s = np.sin(theta / 2) * np.ones_like(phi) * np.ones_like(omega)
    expected = np.stack([np.stack([np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], axis=-1), np.stack([np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c], axis=-1)], axis=-2)
    assert np.allclose(matrix, expected)

def test_rot_compute_matrix_interface_consistency_s4_3():
    matrix = Rot.compute_matrix(0.1, 0.2, 0.3)
    assert isinstance(matrix, np.ndarray)
    assert matrix.shape == (2, 2)
    torch = pytest.importorskip('torch')
    phi_t = torch.tensor(0.1)
    theta_t = torch.tensor(0.2)
    omega_t = torch.tensor(0.3)
    matrix_t = Rot.compute_matrix(phi_t, theta_t, omega_t)
    assert isinstance(matrix_t, torch.Tensor)
    assert matrix_t.shape == (2, 2)
    assert torch.allclose(matrix_t, matrix_t.type(torch.complex128))

# === Segment 5 ===
import pytest
import pennylane as qp
import numpy as np
from unittest.mock import patch
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot

def test_rot_compute_matrix_tensorflow_branch_s5_1():
    """
    Test the TensorFlow branch of Rot.compute_matrix.
    We mock qp.math.get_interface to return 'tensorflow' to force execution of lines 1063-1069.
    """
    phi = 0.1
    theta = 0.2
    omega = 0.3
    with patch('pennylane.math.get_interface', return_value='tensorflow'):
        with patch('pennylane.math.cast_like') as mock_cast_like, patch('pennylane.math.asarray') as mock_asarray:
            mock_asarray.side_effect = lambda x, like: x
            mock_cast_like.side_effect = lambda x, dtype: x
            matrix = Rot.compute_matrix(phi, theta, omega)
            assert mock_cast_like.call_count == 4
            assert mock_asarray.call_count == 4
            assert matrix is not None

def test_rot_compute_matrix_tensorflow_integration_s5_2():
    """
    Integration test for the TensorFlow branch if TensorFlow is available.
    """
    tf = pytest.importorskip('tensorflow')
    phi = tf.constant(0.1)
    theta = tf.constant(0.2)
    omega = tf.constant(0.3)
    matrix = Rot.compute_matrix(phi, theta, omega)
    assert isinstance(matrix, tf.Tensor)
    assert matrix.shape == (2, 2)
    assert matrix.dtype == tf.complex128

# === Segment 6 ===
import numpy as np
import pennylane as qml
from pennylane.ops.qubit.parametric_ops_single_qubit import U2, RX, RY

def test_u2_simplify_to_ry_s6_1():
    """Test U2 simplification to RY when phi=0 and delta=0."""
    gate = U2(0.0, 0.0, wires=0)
    result = gate.simplify()
    assert isinstance(result, RY)
    assert np.allclose(result.parameters[0], np.pi / 2)
    assert result.wires == qml.wires.Wires(0)

def test_u2_simplify_to_rx_pi_over_2_s6_2():
    """Test U2 simplification to RX(π/2) when phi=3π/2 and delta=π/2."""
    phi = 3 * np.pi / 2
    delta = np.pi / 2
    gate = U2(phi, delta, wires=1)
    result = gate.simplify()
    assert isinstance(result, RX)
    assert np.allclose(result.parameters[0], np.pi / 2)
    assert result.wires == qml.wires.Wires(1)

def test_u2_simplify_to_rx_3pi_over_2_s6_3():
    """Test U2 simplification to RX(3π/2) when phi=π/2 and delta=3π/2."""
    phi = np.pi / 2
    delta = 3 * np.pi / 2
    gate = U2(phi, delta, wires=2)
    result = gate.simplify()
    assert isinstance(result, RX)
    assert np.allclose(result.parameters[0], 3 * np.pi / 2)
    assert result.wires == qml.wires.Wires(2)

def test_u2_simplify_no_simplification_s6_4():
    """Test U2 simplification when no simplification is possible."""
    phi = np.pi / 4
    delta = np.pi / 3
    gate = U2(phi, delta, wires=0)
    result = gate.simplify()
    assert isinstance(result, U2)
    expected_phi = phi % (2 * np.pi)
    expected_delta = delta % (2 * np.pi)
    assert np.allclose(result.parameters[0], expected_phi)
    assert np.allclose(result.parameters[1], expected_delta)
    assert result.wires == qml.wires.Wires(0)

def test_u2_simplify_with_modular_arithmetic_s6_5():
    """Test U2 simplification with parameters that need modular arithmetic."""
    gate = U2(2 * np.pi, 0.0, wires=0)
    result = gate.simplify()
    assert isinstance(result, RY)
    assert np.allclose(result.parameters[0], np.pi / 2)
    gate2 = U2(-2 * np.pi, 0.0, wires=0)
    result2 = gate2.simplify()
    assert isinstance(result2, RY)
    assert np.allclose(result2.parameters[0], np.pi / 2)

def test_u2_simplify_partial_match_s6_6():
    """Test U2 simplification when only one parameter matches."""
    gate = U2(np.pi / 4, 0.0, wires=0)
    result = gate.simplify()
    assert isinstance(result, U2)
    assert np.allclose(result.parameters[0], np.pi / 4)
    assert np.allclose(result.parameters[1], 0.0)
    gate2 = U2(0.0, np.pi / 4, wires=0)
    result2 = gate2.simplify()
    assert isinstance(result2, U2)
    assert np.allclose(result2.parameters[0], 0.0)
    assert np.allclose(result2.parameters[1], np.pi / 4)

# === Segment 7 ===
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U3
from pennylane.typing import TensorLike
import autograd.numpy as anp

def test_u3_compute_matrix_numpy_s7_1():
    theta = anp.array(0.1)
    phi = anp.array(0.2)
    delta = anp.array(0.3)
    matrix = U3.compute_matrix(theta, phi, delta)
    assert isinstance(matrix, anp.ndarray)
    assert matrix.shape == (2, 2)
    c = anp.cos(theta / 2)
    s = anp.sin(theta / 2)
    expected = anp.array([[c, -s * anp.exp(1j * delta)], [s * anp.exp(1j * phi), c * anp.exp(1j * (phi + delta))]])
    assert anp.allclose(matrix, expected)

def test_u3_compute_matrix_mixed_interfaces_s7_2():
    theta = 0.1
    phi = anp.array(0.2)
    delta = anp.array(0.3)
    matrix = U3.compute_matrix(theta, phi, delta)
    assert isinstance(matrix, anp.ndarray)
    assert matrix.shape == (2, 2)
    c = anp.cos(anp.array(theta) / 2)
    s = anp.sin(anp.array(theta) / 2)
    expected = anp.array([[c, -s * anp.exp(1j * delta)], [s * anp.exp(1j * phi), c * anp.exp(1j * (phi + delta))]])
    assert anp.allclose(matrix, expected)

def test_u3_compute_matrix_broadcasting_s7_3():
    theta = anp.array([0.1, 0.2])
    phi = anp.array(0.2)
    delta = anp.array(0.3)
    matrix = U3.compute_matrix(theta, phi, delta)
    assert isinstance(matrix, anp.ndarray)
    assert matrix.shape == (2, 2, 2)
    c = anp.cos(theta / 2)
    s = anp.sin(theta / 2)
    one = anp.ones_like(phi) * anp.ones_like(delta)
    c_broadcast = c * one
    s_broadcast = s * one
    mat = [[c_broadcast, -s_broadcast * anp.exp(1j * delta)], [s_broadcast * anp.exp(1j * phi), c_broadcast * anp.exp(1j * (phi + delta))]]

    def stack_last(row):
        return anp.stack(row, axis=-1)
    expected = anp.stack([stack_last(row) for row in mat], axis=-2)
    assert anp.allclose(matrix, expected)

# === Segment 8 ===
import numpy as np
import pennylane as qp
import pytest

def test_u1_compute_matrix_non_tensorflow_scalar_s8_1():
    """Test the non-TensorFlow branch with scalar input (lines 1291-1297)."""
    phi = 0.5
    result = qp.U1.compute_matrix(phi)
    assert result.shape == (2, 2)
    assert result[0, 1] == 0
    assert result[1, 0] == 0
    expected_diag = [1.0, np.exp(1j * phi)]
    assert np.allclose(result[0, 0], expected_diag[0])
    assert np.allclose(result[1, 1], expected_diag[1])

def test_u1_compute_matrix_non_tensorflow_array_s8_2():
    """Test the non-TensorFlow branch with array input (lines 1291-1293, 1299-1300)."""
    phi = np.array([0.5, 1.0, 1.5])
    result = qp.U1.compute_matrix(phi)
    assert result.shape == (3, 2, 2)
    for i in range(3):
        assert result[i, 0, 1] == 0
        assert result[i, 1, 0] == 0
        expected_diag = [1.0, np.exp(1j * phi[i])]
        assert np.allclose(result[i, 0, 0], expected_diag[0])
        assert np.allclose(result[i, 1, 1], expected_diag[1])

def test_u1_compute_matrix_zero_angle_s8_3():
    """Test U1.compute_matrix with zero angle."""
    phi = 0.0
    result = qp.U1.compute_matrix(phi)
    expected = np.eye(2, dtype=complex)
    assert np.allclose(result, expected)

def test_u1_compute_matrix_pi_angle_s8_4():
    """Test U1.compute_matrix with pi angle."""
    phi = np.pi
    result = qp.U1.compute_matrix(phi)
    expected = np.array([[1, 0], [0, -1]], dtype=complex)
    assert np.allclose(result, expected)

def test_u1_compute_matrix_negative_angle_s8_5():
    """Test U1.compute_matrix with negative angle."""
    phi = -0.7
    result = qp.U1.compute_matrix(phi)
    assert result.shape == (2, 2)
    assert result[0, 1] == 0
    assert result[1, 0] == 0
    expected_diag = [1.0, np.exp(1j * phi)]
    assert np.allclose(result[0, 0], expected_diag[0])
    assert np.allclose(result[1, 1], expected_diag[1])

def test_u1_compute_matrix_large_angle_s8_6():
    """Test U1.compute_matrix with large angle."""
    phi = 10.0
    result = qp.U1.compute_matrix(phi)
    assert result.shape == (2, 2)
    assert result[0, 1] == 0
    assert result[1, 0] == 0
    expected_diag = [1.0, np.exp(1j * phi)]
    assert np.allclose(result[0, 0], expected_diag[0])
    assert np.allclose(result[1, 1], expected_diag[1])

def test_u1_compute_matrix_single_element_array_s8_7():
    """Test U1.compute_matrix with single element array."""
    phi = np.array([0.5])
    result = qp.U1.compute_matrix(phi)
    assert result.shape == (1, 2, 2)
    assert result[0, 0, 1] == 0
    assert result[0, 1, 0] == 0
    expected_diag = [1.0, np.exp(1j * phi[0])]
    assert np.allclose(result[0, 0, 0], expected_diag[0])
    assert np.allclose(result[0, 1, 1], expected_diag[1])

# === Segment 9 ===
import pennylane as qp
import pytest
import numpy as np

def test_rz_compute_eigvals_tensorflow_s9_1(monkeypatch):
    monkeypatch.setattr(qp.math, 'get_interface', lambda x: 'tensorflow')
    called = {'exp': False, 'cast_like': False, 'conj': False, 'stack': False}

    def mock_exp(x):
        called['exp'] = True
        return x

    def mock_cast_like(x, y):
        called['cast_like'] = True
        return x

    def mock_conj(x):
        called['conj'] = True
        return x

    def mock_stack(tensors, axis=-1):
        called['stack'] = True
        return tensors
    monkeypatch.setattr(qp.math, 'exp', mock_exp)
    monkeypatch.setattr(qp.math, 'cast_like', mock_cast_like)
    monkeypatch.setattr(qp.math, 'conj', mock_conj)
    monkeypatch.setattr(qp.math, 'stack', mock_stack)
    from pennylane.ops.qubit.parametric_ops_single_qubit import RZ
    theta = 0.5
    result = RZ.compute_eigvals(theta)
    assert called['exp']
    assert called['cast_like']
    assert called['conj']
    assert called['stack']
    assert isinstance(result, list)
    assert len(result) == 2

def test_rz_compute_eigvals_standard_s9_2():
    theta = 0.5
    result = qp.RZ.compute_eigvals(theta)
    assert qp.math.allclose(result, qp.math.exp(qp.math.array([-0.5j, 0.5j]) * theta))
    theta_arr = qp.math.array([0.1, 0.2])
    result_arr = qp.RZ.compute_eigvals(theta_arr)
    assert result_arr.shape == (2, 2)
    expected = qp.math.exp(qp.math.outer(theta_arr, qp.math.array([-0.5j, 0.5j])))
    assert qp.math.allclose(result_arr, expected)

# === Segment 10 ===
import numpy as np
import pytest
import pennylane as qp

def test_phase_shift_compute_eigvals_scalar_s10_1():
    """Test compute_eigvals with a scalar phi (ndim == 0), covering lines 875-877, 880."""
    phi = 0.5
    eigvals = qp.PhaseShift.compute_eigvals(phi)
    expected = np.exp(np.array([0, 1j]) * phi)
    assert len(eigvals) == 2
    np.testing.assert_allclose(eigvals[0], expected[0], atol=1e-10)
    np.testing.assert_allclose(eigvals[1], expected[1], atol=1e-10)

def test_phase_shift_compute_eigvals_array_s10_2():
    """Test compute_eigvals with an array phi (ndim > 0), covering lines 875, 879, 880."""
    phi = np.array([0.5, 1.0])
    eigvals = qp.PhaseShift.compute_eigvals(phi)
    assert eigvals.shape == (2, 2)
    for i, p in enumerate(phi):
        expected = np.exp(np.array([0, 1j]) * p)
        np.testing.assert_allclose(eigvals[i], expected, atol=1e-10)

def test_phase_shift_compute_eigvals_torch_scalar_s10_3():
    """Test compute_eigvals with a torch scalar tensor."""
    torch = pytest.importorskip('torch')
    phi = torch.tensor(0.5)
    eigvals = qp.PhaseShift.compute_eigvals(phi)
    expected = torch.exp(torch.tensor([0, 1j]) * phi)
    assert eigvals.shape == (2,)
    torch.testing.assert_close(eigvals, expected, atol=1e-06, rtol=1e-06)

def test_phase_shift_compute_eigvals_torch_array_s10_4():
    """Test compute_eigvals with a torch array tensor."""
    torch = pytest.importorskip('torch')
    phi = torch.tensor([0.5, 1.0])
    eigvals = qp.PhaseShift.compute_eigvals(phi)
    assert eigvals.shape == (2, 2)
    for i, p in enumerate(phi):
        expected = torch.exp(torch.tensor([0, 1j]) * p)
        torch.testing.assert_close(eigvals[i], expected, atol=1e-06, rtol=1e-06)

def test_phase_shift_compute_eigvals_jax_scalar_s10_5():
    """Test compute_eigvals with a jax scalar."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    phi = jnp.array(0.5)
    eigvals = qp.PhaseShift.compute_eigvals(phi)
    expected = jnp.exp(jnp.array([0, 1j]) * phi)
    np.testing.assert_allclose(np.array(eigvals), np.array(expected), atol=1e-06)

def test_phase_shift_compute_eigvals_jax_array_s10_6():
    """Test compute_eigvals with a jax array."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    phi = jnp.array([0.5, 1.0])
    eigvals = qp.PhaseShift.compute_eigvals(phi)
    assert eigvals.shape == (2, 2)
    for i, p in enumerate(phi):
        expected = jnp.exp(jnp.array([0, 1j]) * p)
        np.testing.assert_allclose(np.array(eigvals[i]), np.array(expected), atol=1e-06)

# === Segment 11 ===
import pytest
import pennylane as qp
from unittest.mock import patch, MagicMock
import numpy as np

def test_rx_compute_matrix_tensorflow_interface_s11_1(monkeypatch):
    """Test that lines 137-141 are executed when interface is 'tensorflow'."""
    theta = 0.5
    monkeypatch.setattr(qp.math, 'get_interface', lambda x: 'tensorflow')

    def mock_cast_like(tensor, like):
        return np.array(tensor, dtype=complex)
    monkeypatch.setattr(qp.math, 'cast_like', mock_cast_like)
    result = qp.RX.compute_matrix(theta)
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]])
    result_np = np.array(result, dtype=complex)
    assert result_np.shape == (2, 2)
    assert np.allclose(result_np, expected, atol=1e-07)
    assert np.iscomplexobj(result_np)

# === Segment 12 ===
import numpy as np
import pennylane as qp
import pytest
from pennylane.ops.qubit.parametric_ops_single_qubit import U2

def test_u2_compute_matrix_numpy_s12_1():
    """Test U2.compute_matrix with numpy interface."""
    phi = np.array(0.5)
    delta = np.array(0.3)
    result = U2.compute_matrix(phi, delta)
    assert result.shape == (2, 2)
    identity = np.eye(2)
    result_conj_transpose = np.conj(result.T)
    product = result_conj_transpose @ result
    assert np.allclose(product, identity, atol=1e-10)
    expected_00 = 1 / np.sqrt(2)
    expected_01 = -np.exp(1j * delta) / np.sqrt(2)
    expected_10 = np.exp(1j * phi) / np.sqrt(2)
    expected_11 = np.exp(1j * (phi + delta)) / np.sqrt(2)
    assert np.allclose(result[0, 0], expected_00)
    assert np.allclose(result[0, 1], expected_01)
    assert np.allclose(result[1, 0], expected_10)
    assert np.allclose(result[1, 1], expected_11)

def test_u2_compute_matrix_torch_s12_2():
    """Test U2.compute_matrix with PyTorch interface."""
    torch = pytest.importorskip('torch')
    phi = torch.tensor(0.5)
    delta = torch.tensor(0.3)
    result = U2.compute_matrix(phi, delta)
    assert result.shape == (2, 2)
    identity = torch.eye(2)
    result_conj_transpose = torch.conj(result.T)
    product = result_conj_transpose @ result
    assert torch.allclose(product, identity, atol=1e-10)
    expected_00 = 1 / np.sqrt(2)
    expected_01 = -torch.exp(1j * delta) / np.sqrt(2)
    expected_10 = torch.exp(1j * phi) / np.sqrt(2)
    expected_11 = torch.exp(1j * (phi + delta)) / np.sqrt(2)
    assert torch.allclose(result[0, 0], expected_00)
    assert torch.allclose(result[0, 1], expected_01)
    assert torch.allclose(result[1, 0], expected_10)
    assert torch.allclose(result[1, 1], expected_11)

def test_u2_compute_matrix_tensorflow_s12_3(monkeypatch):
    """Test U2.compute_matrix with TensorFlow interface to cover the TF branch."""
    tf = pytest.importorskip('tensorflow')
    phi = tf.constant(0.5)
    delta = tf.constant(0.3)
    result = U2.compute_matrix(phi, delta)
    assert result.shape == (2, 2)
    identity = tf.eye(2)
    result_conj_transpose = tf.conj(tf.transpose(result))
    product = result_conj_transpose @ result
    assert np.allclose(product.numpy(), np.eye(2), atol=1e-10)
    expected_00 = 1 / np.sqrt(2)
    expected_01 = -np.exp(1j * 0.3) / np.sqrt(2)
    expected_10 = np.exp(1j * 0.5) / np.sqrt(2)
    expected_11 = np.exp(1j * (0.5 + 0.3)) / np.sqrt(2)
    assert np.allclose(result[0, 0].numpy(), expected_00)
    assert np.allclose(result[0, 1].numpy(), expected_01)
    assert np.allclose(result[1, 0].numpy(), expected_10)
    assert np.allclose(result[1, 1].numpy(), expected_11)

def test_u2_compute_matrix_autograd_s12_4():
    """Test U2.compute_matrix with Autograd interface."""
    autograd = pytest.importorskip('autograd')
    phi = autograd.numpy.array(0.5)
    delta = autograd.numpy.array(0.3)
    result = U2.compute_matrix(phi, delta)
    assert result.shape == (2, 2)
    identity = np.eye(2)
    result_conj_transpose = np.conj(result.T)
    product = result_conj_transpose @ result
    assert np.allclose(product, identity, atol=1e-10)
    expected_00 = 1 / np.sqrt(2)
    expected_01 = -np.exp(1j * 0.3) / np.sqrt(2)
    expected_10 = np.exp(1j * 0.5) / np.sqrt(2)
    expected_11 = np.exp(1j * (0.5 + 0.3)) / np.sqrt(2)
    assert np.allclose(result[0, 0], expected_00)
    assert np.allclose(result[0, 1], expected_01)
    assert np.allclose(result[1, 0], expected_10)
    assert np.allclose(result[1, 1], expected_11)

def test_u2_compute_matrix_jax_s12_5():
    """Test U2.compute_matrix with JAX interface."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    phi = jnp.array(0.5)
    delta = jnp.array(0.3)
    result = U2.compute_matrix(phi, delta)
    assert result.shape == (2, 2)
    identity = jnp.eye(2)
    result_conj_transpose = jnp.conj(result.T)
    product = result_conj_transpose @ result
    assert jnp.allclose(product, identity, atol=1e-10)
    expected_00 = 1 / np.sqrt(2)
    expected_01 = -jnp.exp(1j * delta) / np.sqrt(2)
    expected_10 = jnp.exp(1j * phi) / np.sqrt(2)
    expected_11 = jnp.exp(1j * (phi + delta)) / np.sqrt(2)
    assert jnp.allclose(result[0, 0], expected_00)
    assert jnp.allclose(result[0, 1], expected_01)
    assert jnp.allclose(result[1, 0], expected_10)
    assert jnp.allclose(result[1, 1], expected_11)

# === Segment 13 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_simplify_with_zero_angle_s13_1():
    """Test RX.simplify() when theta is 0 (should return Identity)."""
    op = RX(0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

def test_rx_simplify_with_non_zero_angle_s13_2():
    """Test RX.simplify() when theta is not 0 or multiple of 2*pi."""
    theta = np.pi
    op = RX(theta, wires=2)
    result = op.simplify()
    assert isinstance(result, RX)
    assert result.wires == op.wires
    expected_theta = theta % (4 * np.pi)
    assert np.isclose(result.data[0], expected_theta)

def test_rx_simplify_with_large_angle_s13_3():
    """Test RX.simplify() with angle larger than 4*pi to test modulo operation."""
    theta = 5 * np.pi
    op = RX(theta, wires=3)
    result = op.simplify()
    assert isinstance(result, RX)
    assert result.wires == op.wires
    expected_theta = theta % (4 * np.pi)
    assert np.isclose(result.data[0], expected_theta)

def test_rx_simplify_with_negative_angle_s13_4():
    """Test RX.simplify() with negative angle."""
    theta = -np.pi
    op = RX(theta, wires=0)
    result = op.simplify()
    assert isinstance(result, RX)
    assert result.wires == op.wires
    expected_theta = theta % (4 * np.pi)
    assert np.isclose(result.data[0], expected_theta)

def test_rx_simplify_with_4pi_s13_5():
    """Test RX.simplify() when theta is exactly 4*pi (should return Identity)."""
    op = RX(4 * np.pi, wires=1)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

# === Segment 14 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RY

def test_ry_simplify_with_zero_theta_s14_1():
    """Test RY.simplify() when theta is 0 (should return Identity)."""
    op = RY(0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

def test_ry_simplify_with_theta_multiple_of_4pi_s14_2():
    """Test RY.simplify() when theta is a multiple of 4π (should return Identity)."""
    op = RY(4 * np.pi, wires=1)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

def test_ry_simplify_with_theta_close_to_zero_s14_3():
    """Test RY.simplify() when theta is very close to 0 (should return Identity)."""
    op = RY(1e-12, wires=2)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

def test_ry_simplify_with_non_zero_theta_s14_4():
    """Test RY.simplify() when theta is not close to 0 (should return RY)."""
    op = RY(np.pi / 2, wires=0)
    result = op.simplify()
    assert isinstance(result, RY)
    assert not isinstance(result, qp.Identity)
    assert result.wires == op.wires
    assert np.isclose(result.data[0], np.pi / 2)

def test_ry_simplify_with_theta_greater_than_4pi_s14_5():
    """Test RY.simplify() when theta is greater than 4π."""
    op = RY(5 * np.pi, wires=1)
    result = op.simplify()
    assert isinstance(result, RY)
    assert not isinstance(result, qp.Identity)
    assert result.wires == op.wires
    assert np.isclose(result.data[0], np.pi)

def test_ry_simplify_with_negative_theta_s14_6():
    """Test RY.simplify() with negative theta."""
    op = RY(-np.pi / 2, wires=2)
    result = op.simplify()
    assert isinstance(result, RY)
    assert not isinstance(result, qp.Identity)
    assert result.wires == op.wires
    expected_theta = -np.pi / 2 % (4 * np.pi)
    assert np.isclose(result.data[0], expected_theta)

def test_ry_simplify_preserves_wires_s14_7():
    """Test that RY.simplify() preserves the wire specification."""
    op = RY(np.pi / 3, wires=5)
    result = op.simplify()
    assert result.wires == op.wires
    assert isinstance(result.wires, qp.wires.Wires)

# === Segment 15 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RZ

def test_rz_simplify_theta_zero_s15_1():
    """Test RZ.simplify when theta is equivalent to 0 (modulo 4π)."""
    rz_op = RZ(0.0, wires=0)
    result = rz_op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == rz_op.wires

def test_rz_simplify_theta_multiple_of_4pi_s15_2():
    """Test RZ.simplify when theta is a multiple of 4π."""
    rz_op = RZ(4 * np.pi, wires=1)
    result = rz_op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == rz_op.wires

def test_rz_simplify_theta_negative_multiple_of_4pi_s15_3():
    """Test RZ.simplify when theta is a negative multiple of 4π."""
    rz_op = RZ(-4 * np.pi, wires=2)
    result = rz_op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == rz_op.wires

def test_rz_simplify_theta_not_zero_s15_4():
    """Test RZ.simplify when theta is not equivalent to 0."""
    rz_op = RZ(np.pi, wires=0)
    result = rz_op.simplify()
    assert isinstance(result, RZ)
    assert result.wires == rz_op.wires
    expected_theta = np.pi % (4 * np.pi)
    assert np.allclose(result.data[0], expected_theta)

def test_rz_simplify_theta_large_value_s15_5():
    """Test RZ.simplify with a large theta value."""
    theta = 5 * np.pi
    rz_op = RZ(theta, wires=3)
    result = rz_op.simplify()
    assert isinstance(result, RZ)
    assert result.wires == rz_op.wires
    expected_theta = theta % (4 * np.pi)
    assert np.allclose(result.data[0], expected_theta)

def test_rz_simplify_theta_small_nonzero_s15_6():
    """Test RZ.simplify with a small non-zero theta."""
    theta = 0.1
    rz_op = RZ(theta, wires=0)
    result = rz_op.simplify()
    assert isinstance(result, RZ)
    assert result.wires == rz_op.wires
    assert np.allclose(result.data[0], theta)

def test_rz_simplify_preserves_wires_s15_7():
    """Test that RZ.simplify preserves the wire information."""
    wire = 5
    rz_op = RZ(np.pi, wires=wire)
    result = rz_op.simplify()
    assert result.wires == qp.wires.Wires(wire)

# === Segment 16 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import PhaseShift

def test_phase_shift_simplify_zero_phase_s16_1():
    """Test that PhaseShift.simplify() returns Identity when phase is 0"""
    op = PhaseShift(0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

def test_phase_shift_simplify_multiple_of_2pi_s16_2():
    """Test that PhaseShift.simplify() returns Identity when phase is multiple of 2π"""
    op = PhaseShift(2 * np.pi, wires=1)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires
    op2 = PhaseShift(-2 * np.pi, wires=2)
    result2 = op2.simplify()
    assert isinstance(result2, qp.Identity)
    assert result2.wires == op2.wires

def test_phase_shift_simplify_non_zero_phase_s16_3():
    """Test that PhaseShift.simplify() returns PhaseShift when phase is not close to 0"""
    op = PhaseShift(np.pi / 2, wires=0)
    result = op.simplify()
    assert isinstance(result, PhaseShift)
    assert result.wires == op.wires
    assert result.data[0] == np.pi / 2
    op2 = PhaseShift(np.pi, wires=1)
    result2 = op2.simplify()
    assert isinstance(result2, PhaseShift)
    assert result2.wires == op2.wires
    assert result2.data[0] == np.pi

def test_phase_shift_simplify_normalization_s16_4():
    """Test that PhaseShift.simplify() normalizes phase to [0, 2π)"""
    op = PhaseShift(3 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, PhaseShift)
    assert result.wires == op.wires
    assert np.isclose(result.data[0], np.pi)
    op2 = PhaseShift(5 * np.pi / 2, wires=1)
    result2 = op2.simplify()
    assert isinstance(result2, PhaseShift)
    assert result2.wires == op2.wires
    assert np.isclose(result2.data[0], np.pi / 2)

# === Segment 17 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U1

def test_u1_simplify_phi_zero_s17_1():
    """Test that U1.simplify() returns Identity when phi is close to 0."""
    op = U1(0.0, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

def test_u1_simplify_phi_nonzero_s17_2():
    """Test that U1.simplify() returns a new U1 when phi is not close to 0."""
    op = U1(1.5, wires=0)
    result = op.simplify()
    assert isinstance(result, U1)
    assert result.wires == op.wires
    expected_phi = 1.5 % (2 * np.pi)
    assert np.isclose(result.data[0], expected_phi)

def test_u1_simplify_phi_two_pi_s17_3():
    """Test that U1.simplify() returns Identity when phi is 2*pi (reduces to 0)."""
    op = U1(2 * np.pi, wires=0)
    result = op.simplify()
    assert isinstance(result, qp.Identity)
    assert result.wires == op.wires

def test_u1_simplify_phi_negative_s17_4():
    """Test that U1.simplify() handles negative phi correctly."""
    op = U1(-1.0, wires=0)
    result = op.simplify()
    assert isinstance(result, U1)
    expected_phi = -1.0 % (2 * np.pi)
    assert np.isclose(result.data[0], expected_phi)

def test_u1_simplify_phi_large_s17_5():
    """Test that U1.simplify() handles large phi values correctly."""
    op = U1(7.5, wires=0)
    result = op.simplify()
    assert isinstance(result, U1)
    expected_phi = 7.5 % (2 * np.pi)
    assert np.isclose(result.data[0], expected_phi)

# === Segment 18 ===
import numpy as np
import pennylane as qp

def test_u2_adjoint_s18_1():
    """Test that U2.adjoint() correctly computes the adjoint gate."""
    phi = 0.5
    delta = 0.3
    wires = qp.wires.Wires([0])
    u2 = qp.ops.qubit.parametric_ops_single_qubit.U2(phi, delta, wires=wires)
    adj = u2.adjoint()
    assert isinstance(adj, qp.ops.qubit.parametric_ops_single_qubit.U2)
    assert adj.wires == wires
    expected_new_delta = qp.math.mod(np.pi - phi, 2 * np.pi)
    expected_new_phi = qp.math.mod(np.pi - delta, 2 * np.pi)
    adj_phi, adj_delta = adj.parameters
    assert np.isclose(adj_phi, expected_new_phi)
    assert np.isclose(adj_delta, expected_new_delta)
    mat = u2.matrix()
    adj_mat = adj.matrix()
    product = adj_mat @ mat
    identity = np.eye(2, dtype=complex)
    assert np.allclose(product, identity, atol=1e-10)

# === Segment 19 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import U3

def test_u3_adjoint_s19_1(monkeypatch):
    u3_op = U3(1.0, 2.0, 3.0, wires=0)
    adjoint_op = u3_op.adjoint()
    assert isinstance(adjoint_op, qp.ops.qubit.parametric_ops_single_qubit.U3)
    assert adjoint_op.wires == u3_op.wires
    theta, phi, delta = u3_op.parameters
    expected_new_delta = qp.math.mod(np.pi - phi, 2 * np.pi)
    expected_new_phi = qp.math.mod(np.pi - delta, 2 * np.pi)
    assert np.isclose(adjoint_op.parameters[0], theta)
    assert np.isclose(adjoint_op.parameters[1], expected_new_phi)
    assert np.isclose(adjoint_op.parameters[2], expected_new_delta)

# === Segment 20 ===
import numpy as np
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX

def test_rx_single_qubit_rot_angles_s20_1():
    theta = 0.5
    wires = 0
    op = RX(theta, wires=wires)
    angles = op.single_qubit_rot_angles()
    expected_pi_half = np.pi / 2
    expected_angles = [expected_pi_half, theta, -expected_pi_half]
    assert len(angles) == 3
    assert np.isclose(angles[0], expected_angles[0])
    assert np.isclose(angles[1], expected_angles[1])
    assert np.isclose(angles[2], expected_angles[2])

def test_rx_single_qubit_rot_angles_array_s20_2():
    theta = np.array([0.1])
    wires = 0
    op = RX(theta, wires=wires)
    angles = op.single_qubit_rot_angles()
    expected_pi_half = np.pi / 2
    expected_angles = [expected_pi_half, theta, -expected_pi_half]
    assert len(angles) == 3
    assert np.allclose(angles[0], expected_angles[0])
    assert np.allclose(angles[1], expected_angles[1])
    assert np.allclose(angles[2], expected_angles[2])

# === Segment 21 ===
import pennylane as qml
from pennylane.ops.qubit.parametric_ops_single_qubit import Rot

def test_rot_adjoint_s21_1():
    """Test that Rot.adjoint() correctly returns the adjoint operation."""
    phi, theta, omega = (0.5, 1.2, 0.8)
    rot = Rot(phi, theta, omega, wires=0)
    adjoint_rot = rot.adjoint()
    expected_phi, expected_theta, expected_omega = (-omega, -theta, -phi)
    assert isinstance(adjoint_rot, Rot)
    adjoint_params = adjoint_rot.parameters
    assert len(adjoint_params) == 3
    assert abs(adjoint_params[0] - expected_phi) < 1e-10
    assert abs(adjoint_params[1] - expected_theta) < 1e-10
    assert abs(adjoint_params[2] - expected_omega) < 1e-10
    assert adjoint_rot.wires == rot.wires
    adjoint_of_adjoint = adjoint_rot.adjoint()
    original_params = rot.parameters
    adjoint_of_adjoint_params = adjoint_of_adjoint.parameters
    assert len(adjoint_of_adjoint_params) == 3
    assert abs(adjoint_of_adjoint_params[0] - original_params[0]) < 1e-10
    assert abs(adjoint_of_adjoint_params[1] - original_params[1]) < 1e-10
    assert abs(adjoint_of_adjoint_params[2] - original_params[2]) < 1e-10
