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
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace

def _matrix(op):
    """Return a NumPy matrix for a PennyLane operator."""
    return np.asarray(qp.matrix(op))

def _assert_same_unitary(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(actual.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rz_matrix_eigenvalues_sparse_adjoint_and_controlled_s7_1():
    theta = 0.73
    expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    op = RZ(theta, wires=0)
    _assert_same_unitary(_matrix(op), expected)
    np.testing.assert_allclose(np.asarray(RZ.compute_eigvals(theta)), np.diag(expected), rtol=1e-06, atol=1e-07)
    sparse = RZ.compute_sparse_matrix(theta, format='csr')
    np.testing.assert_allclose(sparse.toarray(), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_matrix(op.adjoint()), expected.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(op.adjoint().data[0], -theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_matrix(op._controlled(1)), _matrix(qp.CRZ(theta, wires=[1, 0])), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(op.single_qubit_rot_angles(), [theta, 0.0, 0.0])

def test_qsc_noobs_r1_generators_are_correct_signed_pauli_operators_s7_2():
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    projector = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(_matrix(RX(0.73, wires=0).generator()), -0.5 * x, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_matrix(RY(0.73, wires=0).generator()), -0.5 * y, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_matrix(RZ(0.73, wires=0).generator()), -0.5 * z, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_matrix(PhaseShift(0.73, wires=0).generator()), projector, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_matrix(U1(0.73, wires=0).generator()), projector, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gates_preserve_a_complex_state_and_round_trip_s7_3():
    rng = np.random.default_rng(42)
    psi = rng.normal(size=2) + 1j * rng.normal(size=2)
    psi /= np.linalg.norm(psi)
    operations = [RX(0.73, wires=0), RY(0.37, wires=0), RZ(1.17, wires=0), PhaseShift(0.37, wires=0), Rot(0.37, 0.73, 1.17, wires=0), U1(0.73, wires=0), U2(0.37, 0.73, wires=0), U3(0.73, 0.37, 1.17, wires=0)]
    for op in operations:
        unitary = _matrix(op)
        evolved = unitary @ psi
        np.testing.assert_allclose(np.linalg.norm(evolved), 1.0, rtol=1e-06, atol=1e-07)
        recovered = unitary.conj().T @ evolved
        np.testing.assert_allclose(recovered, psi, rtol=1e-06, atol=1e-07)
        inverse = _matrix(op.adjoint())
        np.testing.assert_allclose(inverse @ unitary, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_can_replace_distinguishes_exact_and_nonmatching_values_s7_4():
    assert _can_replace(0.0, 0.0)
    assert _can_replace(0.73, 0.73)
    assert not _can_replace(0.73, 0.74)
    assert not _can_replace(np.nan, np.nan)
    assert not _can_replace(np.array([1.0, 2.0]), np.array([1.0, 3.0]))

# === Segment 8 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.ops.qubit.parametric_ops_single_qubit import RX, RY, RZ, PhaseShift, Rot, U1, U2, U3, _can_replace

def _matrix_s8(op):
    """Return a NumPy matrix for a PennyLane operator."""
    return np.asarray(qp.matrix(op))

def _decomposition_matrix(decomposition):
    """Return the matrix of a decomposition interpreted as a quantum script."""
    return np.asarray(qp.matrix(qp.tape.QuantumScript(decomposition)))

def _assert_same_unitary_s8(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(actual.shape[0]), rtol=1e-06, atol=1e-07)

def _assert_equivalent_unitaries(actual, expected):
    """Compare circuits up to a physically irrelevant global phase."""
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    d = expected.shape[0]
    np.testing.assert_allclose(np.abs(np.trace(expected.conj().T @ actual)) / d, 1.0, rtol=1e-06, atol=1e-07)
    paulis = (np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex))
    for p in paulis:
        for q in paulis:
            actual_transfer = np.real(np.trace(expected.conj().T @ p @ actual @ q)) / d
            expected_transfer = np.real(np.trace(expected.conj().T @ p @ expected @ q)) / d
            np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_rx_matrix_sparse_adjoint_pow_and_controlled_s8_1():
    theta = 0.73
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    op = RX(theta, wires=1)
    _assert_same_unitary_s8(_matrix_s8(op), expected)
    sparse = RX.compute_sparse_matrix(theta, format='csr')
    np.testing.assert_allclose(sparse.toarray(), expected, rtol=1e-06, atol=1e-07)
    adjoint = op.adjoint()
    np.testing.assert_allclose(_matrix_s8(adjoint), expected.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(adjoint.data[0], -theta, rtol=1e-06, atol=1e-07)
    powered = op.pow(0.37)[0]
    powered_angle = 0.37 * theta
    powered_expected = np.array([[np.cos(powered_angle / 2), -1j * np.sin(powered_angle / 2)], [-1j * np.sin(powered_angle / 2), np.cos(powered_angle / 2)]], dtype=complex)
    _assert_same_unitary_s8(_matrix_s8(powered), powered_expected)
    controlled = op._controlled(0)
    np.testing.assert_allclose(_matrix_s8(controlled), _matrix_s8(qp.CRX(theta, wires=[0, 1])), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(op.single_qubit_rot_angles(), [np.pi / 2, theta, -np.pi / 2])

def test_qsc_noobs_r1_ry_matrix_sparse_adjoint_pow_and_controlled_s8_2():
    theta = 0.37
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s], [s, c]], dtype=complex)
    op = RY(theta, wires=2)
    _assert_same_unitary_s8(_matrix_s8(op), expected)
    sparse = RY.compute_sparse_matrix(theta, format='csc')
    np.testing.assert_allclose(sparse.toarray(), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_matrix_s8(op.adjoint()), expected.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(op.adjoint().data[0], -theta, rtol=1e-06, atol=1e-07)
    powered = op.pow(1.5)[0]
    powered_angle = 1.5 * theta
    powered_expected = np.array([[np.cos(powered_angle / 2), -np.sin(powered_angle / 2)], [np.sin(powered_angle / 2), np.cos(powered_angle / 2)]], dtype=complex)
    _assert_same_unitary_s8(_matrix_s8(powered), powered_expected)
    np.testing.assert_allclose(_matrix_s8(op._controlled(0)), _matrix_s8(qp.CRY(theta, wires=[0, 2])), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(op.single_qubit_rot_angles(), [0.0, theta, 0.0])

def test_qsc_noobs_r1_phase_shift_and_u1_matrix_eigenvalues_and_decompositions_s8_3():
    phi = 0.73
    expected = np.diag([1.0, np.exp(1j * phi)])
    for op in (PhaseShift(phi, wires=0), U1(phi, wires=0)):
        _assert_same_unitary_s8(_matrix_s8(op), expected)
    np.testing.assert_allclose(np.asarray(PhaseShift.compute_eigvals(phi)), np.diag(expected), rtol=1e-06, atol=1e-07)
    phase_decomposition = PhaseShift.compute_decomposition(phi, wires=0)
    assert len(phase_decomposition) == 2
    phase_matrix = _decomposition_matrix(phase_decomposition)
    _assert_equivalent_unitaries(phase_matrix, expected)
    u1_decomposition = U1.compute_decomposition(phi, wires=0)
    assert len(u1_decomposition) == 1
    np.testing.assert_allclose(_matrix_s8(u1_decomposition[0]), expected, rtol=1e-06, atol=1e-07)
    op = PhaseShift(phi, wires=0)
    np.testing.assert_allclose(_matrix_s8(op.adjoint()), expected.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(op.adjoint().data[0], -phi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_matrix_s8(op._controlled(1)), _matrix_s8(qp.ControlledPhaseShift(phi, wires=[1, 0])), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u2_matrix_adjoint_decomposition_and_special_simplifications_s8_4():
    phi, delta = (0.37, 0.73)
    expected = np.array([[1.0, -np.exp(1j * delta)], [np.exp(1j * phi), np.exp(1j * (phi + delta))]], dtype=complex) / np.sqrt(2)
    op = U2(phi, delta, wires=0)
    _assert_same_unitary_s8(_matrix_s8(op), expected)
    adjoint = op.adjoint()
    np.testing.assert_allclose(_matrix_s8(adjoint), expected.conj().T, rtol=1e-06, atol=1e-07)
    decomposition = U2.compute_decomposition(phi, delta, wires=0)
    assert len(decomposition) == 3
    decomposition_matrix = _decomposition_matrix(decomposition)
    _assert_equivalent_unitaries(decomposition_matrix, expected)
    assert isinstance(U2(0.0, 0.0, wires=0).simplify(), RY)
    assert isinstance(U2(3 * np.pi / 2, np.pi / 2, wires=0).simplify(), RX)
    assert isinstance(U2(np.pi / 2, 3 * np.pi / 2, wires=0).simplify(), RX)
    np.testing.assert_allclose(_matrix_s8(U2(0.0, 0.0, wires=0).simplify()), _matrix_s8(RY(np.pi / 2, wires=0)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_u3_matrix_adjoint_decomposition_and_special_simplifications_s8_5():
    theta, phi, delta = (0.73, 0.37, 1.17)
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    expected = np.array([[c, -s * np.exp(1j * delta)], [s * np.exp(1j * phi), c * np.exp(1j * (phi + delta))]], dtype=complex)
    op = U3(theta, phi, delta, wires=0)
    _assert_same_unitary_s8(_matrix_s8(op), expected)
    adjoint = op.adjoint()
    np.testing.assert_allclose(_matrix_s8(adjoint), expected.conj().T, rtol=1e-06, atol=1e-07)
    decomposition = U3.compute_decomposition(theta, phi, delta, wires=0)
    assert len(decomposition) == 3
    decomposition_matrix = _decomposition_matrix(decomposition)
    _assert_equivalent_unitaries(decomposition_matrix, expected)
    assert isinstance(U3(0.0, 0.0, 0.0, wires=0).simplify(), qp.Identity)
    assert isinstance(U3(0.0, 0.37, 0.0, wires=0).simplify(), PhaseShift)
    assert isinstance(U3(0.73, 0.0, 0.0, wires=0).simplify(), RY)
    assert isinstance(U3(0.73, 3 * np.pi / 2, np.pi / 2, wires=0).simplify(), RX)
