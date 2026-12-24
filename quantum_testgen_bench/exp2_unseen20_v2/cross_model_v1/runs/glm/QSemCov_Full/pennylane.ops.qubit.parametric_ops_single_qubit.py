# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp

def _rot_reference(phi, theta, omega):
    """Independent reference matrix for Rot(phi, theta, omega)."""
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _u3_reference(theta, phi, delta):
    """Independent reference matrix for U3(theta, phi, delta)."""
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c, -np.exp(-1j * delta) * s], [np.exp(1j * phi) * s, np.exp(1j * (phi + delta)) * c]], dtype=complex)

def test_rot_compute_matrix_matches_reference_and_is_unitary_s0_1():
    phi, theta, omega = (0.37, -1.12, 2.41)
    actual = qp.Rot.compute_matrix(phi, theta, omega)
    expected = _rot_reference(phi, theta, omega)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(qp.Rot.compute_matrix(phi, theta, omega).shape, (2, 2))

def test_rot_compute_matrix_preserves_qubit_action_s0_2():
    state = np.array([1.0, -1j], dtype=complex) / np.sqrt(2)
    phi, theta, omega = (0.4, 0.9, -0.2)
    actual = qp.Rot.compute_matrix(phi, theta, omega) @ state
    expected = _rot_reference(phi, theta, omega) @ state
    np.testing.assert_allclose(actual, expected, atol=1e-12)

def test_rot_compute_matrix_tensorflow_branch_s0_3(monkeypatch):
    """Exercise the interface-specific casting path without requiring TensorFlow."""
    monkeypatch.setattr(qp.math, 'get_interface', lambda *args, **kwargs: 'tensorflow')
    monkeypatch.setattr(qp.math, 'asarray', lambda value, like=None: np.asarray(value))
    monkeypatch.setattr(qp.math, 'cast_like', lambda value, like: np.asarray(value))
    phi, theta, omega = (0.2, 0.7, -0.5)
    actual = qp.Rot.compute_matrix(phi, theta, omega)
    expected = _rot_reference(phi, theta, omega)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)

def test_u3_simplify_to_identity_s0_4():
    result = qp.U3(0.0, 0.0, 0.0, wires=1).simplify()
    assert isinstance(result, qp.Identity)
    np.testing.assert_allclose(qp.matrix(result), np.eye(2), atol=1e-12)

def test_u3_simplify_to_phase_shift_s0_5():
    phase = 0.73
    result = qp.U3(0.0, phase, 0.0, wires=2).simplify()
    assert isinstance(result, qp.PhaseShift)
    np.testing.assert_allclose(result.data[0], phase)
    np.testing.assert_allclose(qp.matrix(result), qp.matrix(qp.U3(0.0, phase, 0.0, wires=2)), atol=1e-12)

def test_u3_simplify_to_rx_for_special_azimuthal_angles_s0_6():
    theta = 0.44
    result = qp.U3(theta, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(result, qp.RX)
    np.testing.assert_allclose(result.data[0], theta)
    np.testing.assert_allclose(qp.matrix(result), qp.matrix(qp.U3(theta, 3 * np.pi / 2, np.pi / 2, wires=0)), atol=1e-12)

def test_u3_simplify_returns_normalized_u3_for_generic_parameters_s0_7():
    result = qp.U3(4 * np.pi + 0.31, 2 * np.pi + 0.47, 2 * np.pi - 0.19, wires=4).simplify()
    assert isinstance(result, qp.U3)
    np.testing.assert_allclose(result.data[0], 0.31, atol=1e-12)
    np.testing.assert_allclose(result.data[1], 0.47, atol=1e-12)
    np.testing.assert_allclose(result.data[2], (2 * np.pi - 0.19) % (2 * np.pi), atol=1e-12)
    np.testing.assert_allclose(qp.matrix(result), qp.matrix(qp.U3(0.31, 0.47, (2 * np.pi - 0.19) % (2 * np.pi), wires=4)), atol=1e-12)

def test_u3_simplify_generic_case_is_not_selected_for_near_special_values_s0_8():
    theta = 0.31
    result = qp.U3(theta, 3 * np.pi / 2 + 0.01, np.pi / 2, wires=5).simplify()
    assert isinstance(result, qp.U3)
    np.testing.assert_allclose(result.data[0], theta, atol=1e-12)
    np.testing.assert_allclose(result.data[1], (3 * np.pi / 2 + 0.01) % (2 * np.pi), atol=1e-12)
    np.testing.assert_allclose(result.data[2], np.pi / 2, atol=1e-12)

# === Segment 1 ===
import numpy as np
import pennylane as qp

def _rot_reference_s1(phi, theta, omega):
    """Independent reference matrix for Rot(phi, theta, omega)."""
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _u3_reference_s1(theta, phi, delta):
    """Independent reference matrix for U3(theta, phi, delta)."""
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c, -np.exp(1j * delta) * s], [np.exp(1j * phi) * s, np.exp(1j * (phi + delta)) * c]], dtype=complex)

def test_rot_compute_matrix_matches_reference_and_is_unitary_s1_1():
    phi, theta, omega = (0.37, -1.12, 2.41)
    actual = qp.Rot.compute_matrix(phi, theta, omega)
    expected = _rot_reference_s1(phi, theta, omega)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2), atol=1e-12)

def test_rot_compute_matrix_preserves_qubit_action_s1_2():
    state = np.array([1.0, -1j], dtype=complex) / np.sqrt(2)
    phi, theta, omega = (0.4, 0.9, -0.2)
    actual = qp.Rot.compute_matrix(phi, theta, omega) @ state
    expected = _rot_reference_s1(phi, theta, omega) @ state
    np.testing.assert_allclose(actual, expected, atol=1e-12)

def test_rot_compute_matrix_tensorflow_branch_s1_3(monkeypatch):
    """Exercise the interface-specific casting path without requiring TensorFlow."""
    monkeypatch.setattr(qp.math, 'get_interface', lambda *args, **kwargs: 'tensorflow')
    monkeypatch.setattr(qp.math, 'asarray', lambda value, like=None: np.asarray(value))
    monkeypatch.setattr(qp.math, 'cast_like', lambda value, like: np.asarray(value))
    phi, theta, omega = (0.2, 0.7, -0.5)
    actual = qp.Rot.compute_matrix(phi, theta, omega)
    expected = _rot_reference_s1(phi, theta, omega)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)

def test_u3_compute_matrix_matches_reference_and_is_unitary_s1_4():
    theta, phi, delta = (0.83, -1.04, 2.17)
    actual = qp.U3.compute_matrix(theta, phi, delta)
    expected = _u3_reference_s1(theta, phi, delta)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2), atol=1e-12)

def test_u3_compute_matrix_preserves_qubit_action_s1_5():
    state = np.array([0.6, -0.8j], dtype=complex)
    theta, phi, delta = (0.31, 1.22, -0.74)
    actual = qp.U3.compute_matrix(theta, phi, delta) @ state
    expected = _u3_reference_s1(theta, phi, delta) @ state
    np.testing.assert_allclose(actual, expected, atol=1e-12)

def test_u3_compute_matrix_tensorflow_branch_s1_6(monkeypatch):
    """Exercise the interface-specific casting path without requiring TensorFlow."""
    monkeypatch.setattr(qp.math, 'get_interface', lambda *args, **kwargs: 'tensorflow')
    monkeypatch.setattr(qp.math, 'asarray', lambda value, like=None: np.asarray(value))
    monkeypatch.setattr(qp.math, 'cast_like', lambda value, like: np.asarray(value))
    theta, phi, delta = (-0.6, 1.1, 0.3)
    actual = qp.U3.compute_matrix(theta, phi, delta)
    expected = _u3_reference_s1(theta, phi, delta)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)

def test_u3_simplify_to_identity_s1_7():
    result = qp.U3(0.0, 0.0, 0.0, wires=1).simplify()
    assert isinstance(result, qp.Identity)
    np.testing.assert_allclose(qp.matrix(result), np.eye(2), atol=1e-12)

def test_u3_simplify_to_phase_shift_s1_8():
    phase = 0.73
    result = qp.U3(0.0, phase, 0.0, wires=2).simplify()
    assert isinstance(result, qp.PhaseShift)
    np.testing.assert_allclose(result.data[0], phase)
    np.testing.assert_allclose(qp.matrix(result), np.diag([1.0, np.exp(1j * phase)]), atol=1e-12)

def test_u3_simplify_to_rx_for_special_azimuthal_angles_s1_9():
    theta = 0.44
    result = qp.U3(theta, 3 * np.pi / 2, np.pi / 2, wires=0).simplify()
    assert isinstance(result, qp.RX)
    np.testing.assert_allclose(result.data[0], theta)
    np.testing.assert_allclose(qp.matrix(result), qp.matrix(qp.RX(theta, wires=0)), atol=1e-12)

def test_u3_simplify_returns_normalized_u3_for_generic_parameters_s1_10():
    result = qp.U3(4 * np.pi + 0.31, 2 * np.pi + 0.47, 2 * np.pi - 0.19, wires=4).simplify()
    assert isinstance(result, qp.U3)
    np.testing.assert_allclose(result.data[0], 0.31, atol=1e-12)
    np.testing.assert_allclose(result.data[1], 0.47, atol=1e-12)
    np.testing.assert_allclose(result.data[2], (2 * np.pi - 0.19) % (2 * np.pi), atol=1e-12)

def test_u3_simplify_generic_case_is_not_selected_for_near_special_values_s1_11():
    theta = 0.31
    result = qp.U3(theta, 3 * np.pi / 2 + 0.01, np.pi / 2, wires=5).simplify()
    assert isinstance(result, qp.U3)
    np.testing.assert_allclose(result.data[0], theta, atol=1e-12)
    np.testing.assert_allclose(result.data[1], (3 * np.pi / 2 + 0.01) % (2 * np.pi), atol=1e-12)
    np.testing.assert_allclose(result.data[2], np.pi / 2, atol=1e-12)

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qp

def _rot_reference_s2(phi, theta, omega):
    """Independent reference matrix for Rot(phi, theta, omega)."""
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _assert_equivalent_up_to_global_phase(actual, expected):
    """Assert that two 2x2 unitaries agree up to a global phase."""
    actual = np.asarray(actual, dtype=complex)
    expected = np.asarray(expected, dtype=complex)
    overlap = np.trace(actual.conj().T @ expected)
    np.testing.assert_allclose(abs(overlap), 2.0, atol=1e-08)

def test_rot_simplify_all_zero_angles_to_identity_s2_1():
    op = qp.Rot(0.0, 0.0, 0.0, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires.tolist() == [1]
    np.testing.assert_allclose(simplified.matrix(), np.eye(2), atol=1e-08)

def test_rot_simplify_special_x_rotation_s2_2():
    phi = 0.37
    op = qp.Rot(np.pi / 2, phi, 7 * np.pi / 2, wires='a')
    simplified = op.simplify()
    assert isinstance(simplified, qp.RX)
    assert simplified.wires.tolist() == ['a']
    np.testing.assert_allclose(simplified.data, [phi], atol=1e-08)
    _assert_equivalent_up_to_global_phase(simplified.matrix(), qp.RX.compute_matrix(phi))

def test_rot_simplify_zero_middle_angle_to_z_rotation_s2_3():
    op = qp.Rot(0.3, 0.0, 0.4, wires=2)
    simplified = op.simplify()
    assert isinstance(simplified, qp.RZ)
    assert simplified.wires.tolist() == [2]
    np.testing.assert_allclose(simplified.data, [0.7], atol=1e-08)
    _assert_equivalent_up_to_global_phase(simplified.matrix(), qp.RZ.compute_matrix(0.7))

def test_rot_simplify_hadamard_pattern_s2_4():
    op = qp.Rot(np.pi, np.pi / 2, 0.0, wires='h')
    simplified = op.simplify()
    assert isinstance(simplified, qp.Hadamard)
    assert simplified.wires.tolist() == ['h']
    np.testing.assert_allclose(simplified.matrix(), qp.matrix(qp.Hadamard(0)), atol=1e-08)

def test_rot_simplify_falls_back_to_normalized_rot_s2_5():
    angles = (0.2, 0.3, 0.4)
    op = qp.Rot(*angles, wires=3)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Rot)
    assert simplified.wires.tolist() == [3]
    np.testing.assert_allclose(simplified.data, np.asarray(angles) % (4 * np.pi), atol=1e-08)
    _assert_equivalent_up_to_global_phase(simplified.matrix(), _rot_reference_s2(*angles))

def test_rz_compute_matrix_scalar_matches_diagonal_reference_s2_6():
    theta = 0.73
    expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    actual = qp.RZ.compute_matrix(theta)
    assert actual.shape == (2, 2)
    np.testing.assert_allclose(actual, expected, atol=1e-08)

def test_rz_compute_matrix_batched_angles_s2_7():
    angles = np.array([-0.4, 0.0, 0.85])
    expected = np.stack([np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)]) for theta in angles])
    actual = qp.RZ.compute_matrix(angles)
    assert actual.shape == (3, 2, 2)
    np.testing.assert_allclose(actual, expected, atol=1e-08)

def test_rz_compute_matrix_tensorflow_branch_s2_8(monkeypatch):
    """Exercise the special TensorFlow-compatible construction without requiring TF."""
    original_get_interface = qp.math.get_interface
    call_count = 0

    def get_interface_with_tensorflow_first(*args):
        nonlocal call_count
        if call_count == 0:
            call_count += 1
            return 'tensorflow'
        return original_get_interface(*args)
    monkeypatch.setattr(qp.math, 'get_interface', get_interface_with_tensorflow_first)
    theta = 0.61
    actual = qp.RZ.compute_matrix(theta)
    expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    assert call_count == 1
    assert np.asarray(actual).shape == (2, 2)
    np.testing.assert_allclose(actual, expected, atol=1e-08)

def test_u1_compute_matrix_scalar_matches_diagonal_reference_s2_9():
    phi = -0.57
    expected = np.diag([1.0, np.exp(1j * phi)])
    actual = qp.U1.compute_matrix(phi)
    assert actual.shape == (2, 2)
    np.testing.assert_allclose(actual, expected, atol=1e-08)

def test_u1_compute_matrix_batched_angles_s2_10():
    angles = np.array([-0.3, 0.0, 0.9])
    expected = np.stack([np.diag([1.0, np.exp(1j * phi)]) for phi in angles])
    actual = qp.U1.compute_matrix(angles)
    assert actual.shape == (3, 2, 2)
    np.testing.assert_allclose(actual, expected, atol=1e-08)

def test_u1_compute_matrix_tensorflow_branch_s2_11(monkeypatch):
    """Exercise the TensorFlow-compatible phase construction without requiring TF."""
    original_get_interface = qp.math.get_interface
    call_count = 0

    def get_interface_with_tensorflow_first(*args):
        nonlocal call_count
        if call_count == 0:
            call_count += 1
            return 'tensorflow'
        return original_get_interface(*args)
    monkeypatch.setattr(qp.math, 'get_interface', get_interface_with_tensorflow_first)
    phi = 0.49
    actual = qp.U1.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * phi)])
    assert call_count == 1
    assert np.asarray(actual).shape == (2, 2)
    np.testing.assert_allclose(actual, expected, atol=1e-08)

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qp

def _rot_reference_s3(phi, theta, omega):
    """Independent reference matrix for Rot(phi, theta, omega)."""
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)

def _assert_equivalent_up_to_global_phase_s3(actual, expected):
    """Assert that two 2x2 unitaries agree up to a global phase."""
    actual = np.asarray(actual, dtype=complex)
    expected = np.asarray(expected, dtype=complex)
    overlap = np.trace(actual.conj().T @ expected)
    np.testing.assert_allclose(abs(overlap), 2.0, atol=1e-08)

def test_rot_simplify_all_zero_angles_to_identity_s3_1():
    op = qp.Rot(0.0, 0.0, 0.0, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires.tolist() == [1]
    np.testing.assert_allclose(simplified.matrix(), np.eye(2), atol=1e-08)

def test_rot_simplify_special_x_rotation_s3_2():
    phi = 0.37
    op = qp.Rot(np.pi / 2, phi, 7 * np.pi / 2, wires='a')
    simplified = op.simplify()
    assert isinstance(simplified, qp.RX)
    assert simplified.wires.tolist() == ['a']
    expected_phi = phi % (4 * np.pi)
    np.testing.assert_allclose(simplified.data, [expected_phi], atol=1e-08)
    _assert_equivalent_up_to_global_phase_s3(simplified.matrix(), qp.RX.compute_matrix(expected_phi))

def test_rot_simplify_zero_outer_angles_to_y_rotation_s3_3():
    phi = -0.41
    op = qp.Rot(0.0, phi, 0.0, wires=0)
    simplified = op.simplify()
    assert isinstance(simplified, qp.RY)
    assert simplified.wires.tolist() == [0]
    expected_phi = phi % (4 * np.pi)
    np.testing.assert_allclose(simplified.data, [expected_phi], atol=1e-08)
    _assert_equivalent_up_to_global_phase_s3(simplified.matrix(), qp.RY.compute_matrix(expected_phi))

def test_rot_simplify_zero_middle_angle_to_z_rotation_s3_4():
    op = qp.Rot(0.3, 0.0, 0.4, wires=2)
    simplified = op.simplify()
    assert isinstance(simplified, qp.RZ)
    assert simplified.wires.tolist() == [2]
    expected_phi = (0.3 + 0.4) % (4 * np.pi)
    np.testing.assert_allclose(simplified.data, [expected_phi], atol=1e-08)
    _assert_equivalent_up_to_global_phase_s3(simplified.matrix(), qp.RZ.compute_matrix(expected_phi))

def test_rot_simplify_hadamard_pattern_s3_5():
    op = qp.Rot(np.pi, np.pi / 2, 0.0, wires='h')
    simplified = op.simplify()
    assert isinstance(simplified, qp.Hadamard)
    assert simplified.wires.tolist() == ['h']
    np.testing.assert_allclose(simplified.matrix(), qp.matrix(qp.Hadamard(0)), atol=1e-08)

def test_rot_simplify_falls_back_to_normalized_rot_s3_6():
    angles = (0.2, 0.3, 0.4)
    op = qp.Rot(*angles, wires=3)
    simplified = op.simplify()
    assert isinstance(simplified, qp.Rot)
    assert simplified.wires.tolist() == [3]
    np.testing.assert_allclose(simplified.data, np.asarray(angles) % (4 * np.pi), atol=1e-08)
    _assert_equivalent_up_to_global_phase_s3(simplified.matrix(), _rot_reference_s3(*angles))

def test_rz_compute_matrix_scalar_matches_diagonal_reference_s3_7():
    theta = 0.73
    expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    actual = qp.RZ.compute_matrix(theta)
    assert actual.shape == (2, 2)
    np.testing.assert_allclose(actual, expected, atol=1e-08)

def test_rz_compute_matrix_batched_angles_s3_8():
    angles = np.array([-0.4, 0.0, 0.85])
    expected = np.stack([np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)]) for theta in angles])
    actual = qp.RZ.compute_matrix(angles)
    assert actual.shape == (3, 2, 2)
    np.testing.assert_allclose(actual, expected, atol=1e-08)

def test_rz_compute_matrix_tensorflow_branch_s3_9(monkeypatch):
    """Exercise the TensorFlow-compatible construction without requiring TF."""
    original_get_interface = qp.math.get_interface
    call_count = 0

    def get_interface_with_tensorflow_first(*args):
        nonlocal call_count
        if call_count == 0:
            call_count += 1
            return 'tensorflow'
        return original_get_interface(*args)
    monkeypatch.setattr(qp.math, 'get_interface', get_interface_with_tensorflow_first)
    theta = 0.61
    actual = qp.RZ.compute_matrix(theta)
    expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    assert call_count == 1
    assert np.asarray(actual).shape == (2, 2)
    np.testing.assert_allclose(actual, expected, atol=1e-08)

def test_u1_compute_matrix_scalar_matches_diagonal_reference_s3_10():
    phi = -0.57
    expected = np.diag([1.0, np.exp(1j * phi)])
    actual = qp.U1.compute_matrix(phi)
    assert actual.shape == (2, 2)
    np.testing.assert_allclose(actual, expected, atol=1e-08)

def test_u1_compute_matrix_batched_angles_s3_11():
    angles = np.array([-0.3, 0.0, 0.9])
    expected = np.stack([np.diag([1.0, np.exp(1j * phi)]) for phi in angles])
    actual = qp.U1.compute_matrix(angles)
    assert actual.shape == (3, 2, 2)
    np.testing.assert_allclose(actual, expected, atol=1e-08)

def test_u1_compute_matrix_tensorflow_branch_s3_12(monkeypatch):
    """Exercise the TensorFlow-compatible phase construction without requiring TF."""
    original_get_interface = qp.math.get_interface
    call_count = 0

    def get_interface_with_tensorflow_first(*args):
        nonlocal call_count
        if call_count == 0:
            call_count += 1
            return 'tensorflow'
        return original_get_interface(*args)
    monkeypatch.setattr(qp.math, 'get_interface', get_interface_with_tensorflow_first)
    phi = 0.49
    actual = qp.U1.compute_matrix(phi)
    expected = np.diag([1.0, np.exp(1j * phi)])
    assert call_count == 1
    assert np.asarray(actual).shape == (2, 2)
    np.testing.assert_allclose(actual, expected, atol=1e-08)

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qp
import pennylane.ops.qubit.parametric_ops_single_qubit as parametric_ops_single_qubit

def test_u2_simplify_replaces_zero_parameters_with_ry_s4_1():
    op = qp.U2(phi=0.0, delta=0.0, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, qp.RY)
    assert simplified.wires.tolist() == [1]
    assert simplified.data == pytest.approx([np.pi / 2])
    theta = simplified.data[0]
    expected = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    assert np.allclose(simplified.matrix(), expected)

def test_u2_simplify_modulo_reduces_parameters_and_preserves_matrix_s4_2():
    phi = 2 * np.pi + 0.37
    delta = -np.pi / 2
    op = qp.U2(phi=phi, delta=delta, wires=0)
    simplified = op.simplify()
    expected_phi = phi % (2 * np.pi)
    expected_delta = delta % (2 * np.pi)
    assert isinstance(simplified, qp.U2)
    assert simplified.wires.tolist() == [0]
    assert simplified.data == pytest.approx([expected_phi, expected_delta])
    assert np.allclose(simplified.matrix(), qp.U2(expected_phi, expected_delta, wires=0).matrix(), atol=1e-12)

def test_rz_compute_eigvals_for_scalar_angle_s4_3():
    theta = 0.73
    eigvals = np.asarray(qp.RZ.compute_eigvals(theta))
    expected = np.exp(np.array([-0.5j * theta, 0.5j * theta]))
    assert eigvals.shape == (2,)
    assert np.allclose(eigvals, expected, atol=1e-12)
    op_eigvals = np.asarray(qp.RZ(theta, wires=0).eigvals())
    assert np.allclose(op_eigvals, expected, atol=1e-12)

def test_rz_compute_eigvals_for_batched_angles_s4_4():
    angles = np.array([0.0, 0.25, -0.8, 1.2])
    eigvals = np.asarray(qp.RZ.compute_eigvals(angles))
    expected = np.exp(angles[:, np.newaxis] * np.array([-0.5j, 0.5j])[np.newaxis, :])
    assert eigvals.shape == (4, 2)
    assert np.allclose(eigvals, expected, atol=1e-12)

def test_phase_shift_compute_eigvals_for_scalar_angle_s4_5():
    phi = -0.83
    eigvals = np.asarray(qp.PhaseShift.compute_eigvals(phi))
    expected = np.array([1.0, np.exp(1j * phi)])
    assert eigvals.shape == (2,)
    assert np.allclose(eigvals, expected, atol=1e-12)
    op_eigvals = np.asarray(qp.PhaseShift(phi, wires=0).eigvals())
    assert np.allclose(op_eigvals, expected, atol=1e-12)

def test_phase_shift_compute_eigvals_for_batched_angles_s4_6():
    phases = np.array([0.0, 0.3, -1.1, 2.0])
    eigvals = np.asarray(qp.PhaseShift.compute_eigvals(phases))
    expected = np.exp(phases[:, np.newaxis] * np.array([0.0, 1j])[np.newaxis, :])
    assert eigvals.shape == (4, 2)
    assert np.allclose(eigvals, expected, atol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qp
import pennylane.ops.qubit.parametric_ops_single_qubit as parametric_ops_single_qubit

def test_u2_simplify_replaces_zero_parameters_with_ry_s5_1():
    op = qp.U2(phi=0.0, delta=0.0, wires=1)
    simplified = op.simplify()
    assert isinstance(simplified, qp.RY)
    assert simplified.wires.tolist() == [1]
    assert simplified.data == pytest.approx([np.pi / 2])
    theta = simplified.data[0]
    expected = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    assert np.allclose(simplified.matrix(), expected, atol=1e-12)

def test_u2_simplify_replaces_special_parameters_with_rx_pi_over_two_s5_2():
    op = qp.U2(phi=3 * np.pi / 2, delta=np.pi / 2, wires='a')
    simplified = op.simplify()
    assert isinstance(simplified, qp.RX)
    assert simplified.wires.tolist() == ['a']
    assert simplified.data == pytest.approx([np.pi / 2])
    theta = simplified.data[0]
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    assert np.allclose(simplified.matrix(), expected, atol=1e-12)

def test_u2_simplify_replaces_special_parameters_with_rx_three_pi_over_two_s5_3():
    op = qp.U2(phi=np.pi / 2, delta=3 * np.pi / 2, wires=[2])
    simplified = op.simplify()
    assert isinstance(simplified, qp.RX)
    assert simplified.wires.tolist() == [2]
    assert simplified.data == pytest.approx([3 * np.pi / 2])
    theta = simplified.data[0]
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    assert np.allclose(simplified.matrix(), expected, atol=1e-12)

def test_u2_simplify_modulo_reduces_parameters_and_preserves_matrix_s5_4():
    phi = 2 * np.pi + 0.37
    delta = -np.pi / 2
    op = qp.U2(phi=phi, delta=delta, wires=0)
    simplified = op.simplify()
    expected_phi = phi % (2 * np.pi)
    expected_delta = delta % (2 * np.pi)
    assert isinstance(simplified, qp.U2)
    assert simplified.wires.tolist() == [0]
    assert simplified.data == pytest.approx([expected_phi, expected_delta])
    assert np.allclose(simplified.matrix(), qp.U2(expected_phi, expected_delta, wires=0).matrix(), atol=1e-12)

def test_rz_compute_eigvals_for_scalar_angle_s5_5():
    theta = 0.73
    eigvals = np.asarray(qp.RZ.compute_eigvals(theta))
    expected = np.exp(np.array([-0.5j * theta, 0.5j * theta]))
    assert eigvals.shape == (2,)
    assert np.allclose(eigvals, expected, atol=1e-12)
    op_eigvals = np.asarray(qp.RZ(theta, wires=0).eigvals())
    assert np.allclose(op_eigvals, expected, atol=1e-12)

def test_rz_compute_eigvals_for_batched_angles_s5_6():
    angles = np.array([0.0, 0.25, -0.8, 1.2])
    eigvals = np.asarray(qp.RZ.compute_eigvals(angles))
    expected = np.exp(angles[:, np.newaxis] * np.array([-0.5j, 0.5j])[np.newaxis, :])
    assert eigvals.shape == (4, 2)
    assert np.allclose(eigvals, expected, atol=1e-12)

def test_phase_shift_compute_eigvals_for_scalar_angle_s5_7():
    phi = -0.83
    eigvals = np.asarray(qp.PhaseShift.compute_eigvals(phi))
    expected = np.array([1.0, np.exp(1j * phi)])
    assert eigvals.shape == (2,)
    assert np.allclose(eigvals, expected, atol=1e-12)
    op_eigvals = np.asarray(qp.PhaseShift(phi, wires=0).eigvals())
    assert np.allclose(op_eigvals, expected, atol=1e-12)

def test_phase_shift_compute_eigvals_for_batched_angles_s5_8():
    phases = np.array([0.0, 0.3, -1.1, 2.0])
    eigvals = np.asarray(qp.PhaseShift.compute_eigvals(phases))
    expected = np.exp(phases[:, np.newaxis] * np.array([0.0, 1j])[np.newaxis, :])
    assert eigvals.shape == (4, 2)
    assert np.allclose(eigvals, expected, atol=1e-12)

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qp

def test_rx_simplify_replaces_four_pi_multiple_with_identity_s6_1():
    """RX angles that are multiples of 4*pi simplify to the identity."""
    simplified = qp.RX(4.0 * np.pi, wires=1).simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == qp.wires.Wires([1])
    np.testing.assert_allclose(simplified.matrix(), np.eye(2), atol=1e-12)

def test_rx_simplify_preserves_nontrivial_angle_s6_2():
    """RX simplification reduces the angle modulo 4*pi without changing the rotation."""
    angle = 4.0 * np.pi + 0.31
    op = qp.RX(angle, wires='a')
    simplified = op.simplify()
    assert isinstance(simplified, qp.RX)
    assert simplified.wires == qp.wires.Wires(['a'])
    np.testing.assert_allclose(simplified.data[0], 0.31, atol=1e-12)
    np.testing.assert_allclose(simplified.matrix(), qp.RX(0.31, wires='a').matrix(), atol=1e-12)

def test_ry_simplify_replaces_four_pi_multiple_with_identity_s6_3():
    """RY angles that are multiples of 4*pi simplify to the identity."""
    simplified = qp.RY(-4.0 * np.pi, wires=2).simplify()
    assert isinstance(simplified, qp.Identity)
    assert simplified.wires == qp.wires.Wires([2])
    np.testing.assert_allclose(simplified.matrix(), np.eye(2), atol=1e-12)

def test_ry_simplify_preserves_nontrivial_angle_s6_4():
    """RY simplification reduces the angle modulo 4*pi without changing the rotation."""
    angle = 4.0 * np.pi + 0.47
    op = qp.RY(angle, wires=3)
    simplified = op.simplify()
    assert isinstance(simplified, qp.RY)
    assert simplified.wires == qp.wires.Wires([3])
    np.testing.assert_allclose(simplified.data[0], 0.47, atol=1e-12)
    np.testing.assert_allclose(simplified.matrix(), qp.RY(0.47, wires=3).matrix(), atol=1e-12)

# === Segment 7 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit import parametric_ops_single_qubit as mod

def _matrix(op):
    return np.asarray(qp.matrix(op), dtype=complex)

def test_qsc_r1_rx_and_ry_compute_matrix_with_nonreal_fractional_parameters_s7_1():
    theta = np.complex128(0.37 + 0.21j)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected_rx = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    expected_ry = np.array([[c, -s], [s, c]], dtype=complex)
    actual_rx = np.asarray(mod.RX.compute_matrix(theta), dtype=complex)
    actual_ry = np.asarray(mod.RY.compute_matrix(theta), dtype=complex)
    np.testing.assert_allclose(actual_rx, expected_rx, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual_ry, expected_ry, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(actual_rx.imag)) > 0.1
    assert np.max(np.abs(actual_ry.imag)) > 0.1
    assert np.max(np.abs(actual_rx.imag - expected_rx.imag)) < 1e-07
    assert np.max(np.abs(actual_ry.imag - expected_ry.imag)) < 1e-07

def test_qsc_r1_rz_dense_sparse_and_eigenvalues_with_complex_parameter_s7_2():
    theta = np.complex128(0.61 - 0.27j)
    expected_phase_minus = np.exp(-0.5j * theta)
    expected_phase_plus = np.exp(0.5j * theta)
    expected = np.array([[expected_phase_minus, 0.0], [0.0, expected_phase_plus]], dtype=complex)
    dense = np.asarray(mod.RZ.compute_matrix(theta), dtype=complex)
    sparse = mod.RZ.compute_sparse_matrix(theta).toarray()
    eigvals = np.asarray(mod.RZ.compute_eigvals(theta), dtype=complex)
    np.testing.assert_allclose(dense, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sparse, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(eigvals, np.array([expected_phase_minus, expected_phase_plus]), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(dense.imag)) > 0.1
    assert np.max(np.abs(sparse.imag)) > 0.1
    assert abs(eigvals[0] - eigvals[1]) > 0.1

def test_qsc_r1_ry_to_rx_clifford_uses_conjugate_phase_basis_s7_3(monkeypatch):
    phi = np.complex128(0.29 + 0.17j)
    captured = []
    original_change = mod.qp.change_op_basis

    def spy_change(old_op, new_op, new_op_basis=None):
        captured.append((old_op, new_op, new_op_basis))
        return original_change(old_op, new_op, new_op_basis)
    monkeypatch.setattr(mod.qp, 'change_op_basis', spy_change)
    mod._ry_to_rx_cliff(phi, wires=3)
    assert len(captured) == 1
    old_op, rx_op, basis_op = captured[0]
    expected_s = np.diag([1.0, 1j]).astype(complex)
    expected_rx = np.array([[np.cos(phi / 2), -1j * np.sin(phi / 2)], [-1j * np.sin(phi / 2), np.cos(phi / 2)]], dtype=complex)
    np.testing.assert_allclose(_matrix(old_op), expected_s.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_matrix(rx_op), expected_rx, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_matrix(basis_op), expected_s, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(expected_rx.imag)) > 0.1

def test_qsc_r1_ry_to_rz_clifford_uses_adjoint_s_and_exact_clifford_products_s7_4(monkeypatch):
    phi = np.complex128(-0.41 + 0.23j)
    captured = []
    adjoint_outputs = []
    original_change = mod.qp.change_op_basis
    original_adjoint = mod.qp.adjoint

    def spy_adjoint(op):
        result = original_adjoint(op)
        adjoint_outputs.append(result)
        return result

    def spy_change(old_op, new_op, new_op_basis=None):
        captured.append((old_op, new_op, new_op_basis))
        return original_change(old_op, new_op, new_op_basis)
    monkeypatch.setattr(mod.qp, 'adjoint', spy_adjoint)
    monkeypatch.setattr(mod.qp, 'change_op_basis', spy_change)
    mod._ry_to_rz_cliff(phi, wires=4)
    assert len(adjoint_outputs) == 1
    assert len(captured) == 1
    old_op, rz_op, basis_op = captured[0]
    h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2.0)
    s = np.diag([1.0, 1j]).astype(complex)
    expected_rz = np.diag([np.exp(-0.5j * phi), np.exp(0.5j * phi)])
    np.testing.assert_allclose(_matrix(adjoint_outputs[0]), s.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_matrix(rz_op), expected_rz, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_matrix(old_op), h @ s.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_matrix(basis_op), s @ h, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(expected_rz.imag)) > 0.1

def test_qsc_r1_phase_shift_u1_and_rz_phase_semantics_s7_5():
    phi = np.complex128(0.73 - 0.29j)
    expected_phase = np.exp(1j * phi)
    phase_matrix = np.asarray(mod.PhaseShift.compute_matrix(phi), dtype=complex)
    u1_matrix = np.asarray(mod.U1.compute_matrix(phi), dtype=complex)
    expected = np.diag([1.0, expected_phase]).astype(complex)
    np.testing.assert_allclose(phase_matrix, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u1_matrix, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.asarray(mod.PhaseShift.compute_eigvals(phi), dtype=complex), np.array([1.0, expected_phase]), rtol=1e-06, atol=1e-07)
    assert abs(expected_phase.imag) > 0.1

# === Segment 8 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit import parametric_ops_single_qubit as mod

def _matrix_s8(op):
    return np.asarray(qp.matrix(op), dtype=complex)

def test_qsc_r1_controlled_rx_multicontrol_branch_executes_both_hadamards_s8_1(monkeypatch):
    theta = np.complex128(0.47 - 0.31j)
    calls = []
    original_h = mod.qp.H
    original_rz = mod.qp.RZ
    original_mcx = mod.qp.MultiControlledX

    def spy_h(*args, **kwargs):
        calls.append(('H', args, kwargs))
        return original_h(*args, **kwargs)

    def spy_rz(*args, **kwargs):
        calls.append(('RZ', args, kwargs))
        return original_rz(*args, **kwargs)

    def spy_mcx(*args, **kwargs):
        calls.append(('MCX', args, kwargs))
        return original_mcx(*args, **kwargs)
    monkeypatch.setattr(mod.qp, 'H', spy_h)
    monkeypatch.setattr(mod.qp, 'RZ', spy_rz)
    monkeypatch.setattr(mod.qp, 'MultiControlledX', spy_mcx)
    mod._controlled_rx_decomp(theta, wires=[0, 1, 2], control_wires=[0, 1], work_wires=[], work_wire_type='zeroed')
    h_calls = [call for call in calls if call[0] == 'H']
    rz_calls = [call for call in calls if call[0] == 'RZ']
    mcx_calls = [call for call in calls if call[0] == 'MCX']
    assert len(h_calls) == 2
    assert len(rz_calls) == 2
    assert len(mcx_calls) == 2
    for call in h_calls:
        assert call[1] == ()
        assert call[2] == {'wires': 2}
    np.testing.assert_allclose(rz_calls[0][1][0], theta / 2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rz_calls[1][1][0], -theta / 2, rtol=1e-12, atol=1e-12)
    assert rz_calls[0][2]['wires'] == 2
    assert rz_calls[1][2]['wires'] == 2
    for call in mcx_calls:
        assert call[2]['wires'] == [0, 1, 2]
        assert call[2]['work_wires'] == []
        assert call[2]['work_wire_type'] == 'zeroed'
    assert np.abs(theta.imag) > 0.1

def test_qsc_r1_rotation_and_euler_gate_matrices_match_first_principles_s8_2():
    phi, theta, omega = (0.37 + 0.11j, 0.83 - 0.19j, -0.52 + 0.23j)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected_rot = np.array([[np.exp(-0.5j * (phi + omega)) * c, -np.exp(0.5j * (phi - omega)) * s], [np.exp(-0.5j * (phi - omega)) * s, np.exp(0.5j * (phi + omega)) * c]], dtype=complex)
    phi_u2, delta_u2 = (0.41 + 0.13j, -0.67 + 0.29j)
    expected_u2 = np.array([[1.0, -np.exp(1j * delta_u2)], [np.exp(1j * phi_u2), np.exp(1j * (phi_u2 + delta_u2))]], dtype=complex) / np.sqrt(2.0)
    theta_u3, phi_u3, delta_u3 = (0.79 - 0.17j, 0.33 + 0.21j, -0.58 + 0.27j)
    c_u3 = np.cos(theta_u3 / 2)
    s_u3 = np.sin(theta_u3 / 2)
    expected_u3 = np.array([[c_u3, -s_u3 * np.exp(1j * delta_u3)], [s_u3 * np.exp(1j * phi_u3), c_u3 * np.exp(1j * (phi_u3 + delta_u3))]], dtype=complex)
    actual_rot = np.asarray(mod.Rot.compute_matrix(phi, theta, omega), dtype=complex)
    actual_u2 = np.asarray(mod.U2.compute_matrix(phi_u2, delta_u2), dtype=complex)
    actual_u3 = np.asarray(mod.U3.compute_matrix(theta_u3, phi_u3, delta_u3), dtype=complex)
    np.testing.assert_allclose(actual_rot, expected_rot, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual_u2, expected_u2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual_u3, expected_u3, rtol=1e-06, atol=1e-07)
    assert actual_rot.shape == (2, 2)
    assert actual_u2.shape == (2, 2)
    assert actual_u3.shape == (2, 2)
    assert np.all(np.isfinite(actual_rot))
    assert np.all(np.isfinite(actual_u2))
    assert np.all(np.isfinite(actual_u3))
    assert np.max(np.abs(actual_rot.imag)) > 0.1
    assert np.max(np.abs(actual_u2.imag)) > 0.1
    assert np.max(np.abs(actual_u3.imag)) > 0.1

def test_qsc_r1_simplification_branches_preserve_exact_gate_action_s8_3():
    assert isinstance(qp.RX(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(qp.RY(0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(qp.RZ(4 * np.pi, wires=0).simplify(), qp.Identity)
    assert isinstance(qp.PhaseShift(2 * np.pi, wires=0).simplify(), qp.Identity)
    ry_2pi = qp.RY(2 * np.pi, wires=0).simplify()
    assert isinstance(ry_2pi, qp.RY)
    np.testing.assert_allclose(_matrix_s8(ry_2pi), _matrix_s8(qp.RY(2 * np.pi, wires=0)), rtol=1e-06, atol=1e-07)
    rx = qp.RX(0.73 + 4 * np.pi, wires=0).simplify()
    ry = qp.RY(-0.41 + 4 * np.pi, wires=1).simplify()
    rz = qp.RZ(0.83 + 4 * np.pi, wires=2).simplify()
    phase = qp.PhaseShift(0.67 + 2 * np.pi, wires=3).simplify()
    np.testing.assert_allclose(_matrix_s8(rx), _matrix_s8(qp.RX(0.73, wires=0)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_matrix_s8(ry), _matrix_s8(qp.RY(-0.41, wires=1)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_matrix_s8(rz), _matrix_s8(qp.RZ(0.83, wires=2)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_matrix_s8(phase), _matrix_s8(qp.PhaseShift(0.67, wires=3)), rtol=1e-06, atol=1e-07)
    assert isinstance(qp.Rot(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(qp.Rot(np.pi / 2, 0.73, 7 * np.pi / 2, wires=0).simplify(), mod.RX)
    assert isinstance(qp.Rot(0.0, 0.73, 0.0, wires=0).simplify(), mod.RY)
    assert isinstance(qp.Rot(0.31, 0.0, 0.47, wires=0).simplify(), mod.RZ)
    assert isinstance(qp.Rot(np.pi, np.pi / 2, 0.0, wires=0).simplify(), qp.Hadamard)
    assert isinstance(qp.U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(qp.U3(0.0, 0.41, 0.0, wires=0).simplify(), mod.PhaseShift)
    assert isinstance(qp.U3(0.73, 0.0, 0.0, wires=0).simplify(), mod.RY)

# === Segment 9 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit import parametric_ops_single_qubit as parametric_ops

def test_qsc_r2_rx_sparse_and_dense_match_for_complex_parameter_s9_1():
    theta = np.array(0.37 + 0.73j)
    expected = np.array([[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    sparse = qp.RX.compute_sparse_matrix(theta)
    dense = np.asarray(qp.RX.compute_matrix(theta))
    assert sparse.format == 'csr'
    np.testing.assert_allclose(sparse.toarray(), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(dense, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(dense, sparse.toarray(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_rz_eigenvalue_paths_agree_for_real_parameter_s9_2():
    theta = 0.37
    matrix = np.asarray(qp.RZ.compute_matrix(theta))
    eigenvalues = np.asarray(qp.RZ.compute_eigvals(theta))
    expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(matrix, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(eigenvalues, np.diag(expected), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.sort_complex(eigenvalues), np.sort_complex(np.linalg.eigvals(matrix)), rtol=1e-06, atol=1e-07)

def test_qsc_r2_rz_tensorflow_eigenvalue_branch_handles_complex_parameter_s9_3(monkeypatch):
    theta = np.array(0.37 + 0.73j)
    original_get_interface = qp.math.get_interface

    def selective_get_interface(*args):
        if len(args) == 1 and args[0] is theta:
            return 'tensorflow'
        return original_get_interface(*args)
    monkeypatch.setattr(qp.math, 'get_interface', selective_get_interface)
    eigenvalues = np.asarray(qp.RZ.compute_eigvals(theta))
    phase = np.exp(-0.5j * theta)
    np.testing.assert_allclose(eigenvalues[0], phase, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(eigenvalues[1], np.conj(phase), rtol=1e-06, atol=1e-07)
    assert not np.isclose(eigenvalues[1], np.exp(0.5j * theta))

def test_qsc_r2_rz_to_ry_cliff_uses_both_basis_changes_s9_4(monkeypatch):
    captured = {}

    def capture_change_op_basis(basis_change, operation, post_select, *args, **kwargs):
        captured['basis_change'] = basis_change
        captured['operation'] = operation
        captured['post_select'] = post_select
    monkeypatch.setattr(parametric_ops.qp, 'change_op_basis', capture_change_op_basis)
    theta = np.array(0.37 + 0.73j)
    parametric_ops._rz_to_ry_cliff(theta, wires=[1])
    assert set(captured) == {'basis_change', 'operation', 'post_select'}
    assert isinstance(captured['operation'], qp.RY)
    np.testing.assert_allclose(np.asarray(captured['operation'].parameters[0]), theta, rtol=1e-06, atol=1e-07)
    s_matrix = np.asarray(qp.matrix(qp.S(1)))
    h_matrix = np.asarray(qp.matrix(qp.Hadamard(1)))
    s_dagger = s_matrix.conj().T
    np.testing.assert_allclose(np.asarray(qp.matrix(captured['basis_change'])), s_matrix @ h_matrix, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.asarray(qp.matrix(captured['post_select'])), h_matrix @ s_dagger, rtol=1e-06, atol=1e-07)
