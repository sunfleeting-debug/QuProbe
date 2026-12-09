# === Segment 0 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import kak_canonicalize_vector, KakDecomposition

def _interaction_matrix(x, y, z):
    """expm(i*(x*XX + y*YY + z*ZZ)) where XX, YY, ZZ are the standard Pauli products."""
    XX = np.kron(np.array([[0, 1], [1, 0]]), np.array([[0, 1], [1, 0]]))
    YY = np.kron(np.array([[0, -1j], [1j, 0]]), np.array([[0, -1j], [1j, 0]]))
    ZZ = np.kron(np.array([[1, 0], [0, -1]]), np.array([[1, 0], [0, -1]]))
    H = x * XX + y * YY + z * ZZ
    w, V = np.linalg.eigh(H)
    return V @ np.diag(np.exp(1j * w)) @ V.conj().T

def _reconstruct(decomp: KakDecomposition):
    """Reconstruct the full unitary from a KakDecomposition."""
    a1, a0 = decomp.single_qubit_operations_after
    b1, b0 = decomp.single_qubit_operations_before
    x2, y2, z2 = decomp.interaction_coefficients
    core = _interaction_matrix(x2, y2, z2)
    left = np.kron(a1, a0)
    right = np.kron(b1, b0)
    return decomp.global_phase * left @ core @ right

def _assert_canonical(decomp: KakDecomposition, atol=1e-08):
    x2, y2, z2 = decomp.interaction_coefficients
    assert 0 <= abs(z2) <= y2 + atol
    assert y2 <= x2 + atol
    assert x2 <= np.pi / 4 + atol
    if abs(x2 - np.pi / 4) <= atol:
        assert z2 >= -atol

def test_kak_canonicalize_vector_identity_s0_1():
    decomp = kak_canonicalize_vector(0.0, 0.0, 0.0)
    assert isinstance(decomp, KakDecomposition)
    x2, y2, z2 = decomp.interaction_coefficients
    assert abs(x2) < 1e-08
    assert abs(y2) < 1e-08
    assert abs(z2) < 1e-08
    _assert_canonical(decomp)
    u = _reconstruct(decomp)
    assert np.allclose(u, np.eye(4), atol=1e-08)

def test_kak_canonicalize_vector_typical_s0_2():
    x, y, z = (0.3, -0.5, 0.2)
    decomp = kak_canonicalize_vector(x, y, z)
    _assert_canonical(decomp)
    u_in = _interaction_matrix(x, y, z)
    u_out = _reconstruct(decomp)
    assert np.allclose(u_in, u_out, atol=1e-08)

def test_kak_canonicalize_vector_negative_components_s0_3():
    x, y, z = (-0.4, -0.3, 0.1)
    decomp = kak_canonicalize_vector(x, y, z)
    _assert_canonical(decomp)
    u_in = _interaction_matrix(x, y, z)
    u_out = _reconstruct(decomp)
    assert np.allclose(u_in, u_out, atol=1e-08)

def test_kak_canonicalize_vector_shift_loops_s0_4():
    x, y, z = (2.0, -1.5, 0.7)
    decomp = kak_canonicalize_vector(x, y, z)
    _assert_canonical(decomp)
    u_in = _interaction_matrix(x, y, z)
    u_out = _reconstruct(decomp)
    assert np.allclose(u_in, u_out, atol=1e-08)

def test_kak_canonicalize_vector_x_equals_pi_over_4_negative_z_s0_5():
    x = np.pi / 4
    y = np.pi / 4
    z = -np.pi / 4
    decomp = kak_canonicalize_vector(x, y, z)
    _assert_canonical(decomp)
    x2, y2, z2 = decomp.interaction_coefficients
    assert z2 >= -1e-08
    u_in = _interaction_matrix(x, y, z)
    u_out = _reconstruct(decomp)
    assert np.allclose(u_in, u_out, atol=1e-08)

def test_kak_canonicalize_vector_sort_swaps_s0_6():
    x, y, z = (0.1, 0.3, 0.5)
    decomp = kak_canonicalize_vector(x, y, z)
    _assert_canonical(decomp)
    x2, y2, z2 = decomp.interaction_coefficients
    assert abs(z2) <= y2 + 1e-08
    assert y2 <= x2 + 1e-08
    u_in = _interaction_matrix(x, y, z)
    u_out = _reconstruct(decomp)
    assert np.allclose(u_in, u_out, atol=1e-08)

def test_kak_canonicalize_vector_negate_branches_s0_7():
    x, y, z = (-0.2, -0.1, 0.05)
    decomp = kak_canonicalize_vector(x, y, z)
    _assert_canonical(decomp)
    u_in = _interaction_matrix(x, y, z)
    u_out = _reconstruct(decomp)
    assert np.allclose(u_in, u_out, atol=1e-08)

def test_kak_canonicalize_vector_shift_positive_s0_8():
    x, y, z = (1.0, 0.5, -0.5)
    decomp = kak_canonicalize_vector(x, y, z)
    _assert_canonical(decomp)
    u_in = _interaction_matrix(x, y, z)
    u_out = _reconstruct(decomp)
    assert np.allclose(u_in, u_out, atol=1e-08)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.linalg.decompositions import kak_vector

def test_kak_vector_empty_input_s1_1():
    result = kak_vector([])
    assert result.shape == (0, 3)
    assert result.dtype == np.float64

def test_kak_vector_wrong_shape_s1_2():
    with pytest.raises(ValueError, match='Expected input unitary to have shape'):
        kak_vector(np.eye(3))
    with pytest.raises(ValueError, match='Expected input unitary to have shape'):
        kak_vector(np.eye(2))

def test_kak_vector_negative_atol_s1_3():
    with pytest.raises(ValueError, match='Input atol must be positive'):
        kak_vector(np.eye(4), atol=-1.0)

def test_kak_vector_non_unitary_s1_4():
    bad = np.eye(4) * 2.0
    with pytest.raises(ValueError, match='Input must correspond to a 4x4 unitary'):
        kak_vector(bad)

def test_kak_vector_identity_s1_5():
    result = kak_vector(np.eye(4))
    np.testing.assert_allclose(result, np.zeros(3), atol=1e-08)

def test_kak_vector_cz_s1_6():
    result = kak_vector(cirq.unitary(cirq.CZ))
    expected = np.array([np.pi / 4, 0.0, 0.0])
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_kak_vector_iswap_s1_7():
    result = kak_vector(cirq.unitary(cirq.ISWAP))
    expected = np.array([np.pi / 4, np.pi / 4, 0.0])
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_kak_vector_swap_pathological_s1_8():
    result = kak_vector(cirq.unitary(cirq.SWAP))
    expected = np.array([np.pi / 4, np.pi / 4, np.pi / 4])
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_kak_vector_batch_s1_9():
    unitaries = np.array([cirq.unitary(cirq.CZ), cirq.unitary(cirq.ISWAP)])
    result = kak_vector(unitaries)
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result[0], np.array([np.pi / 4, 0.0, 0.0]), atol=1e-08)
    np.testing.assert_allclose(result[1], np.array([np.pi / 4, np.pi / 4, 0.0]), atol=1e-08)

def test_kak_vector_check_preconditions_false_s1_10():
    result = kak_vector(np.eye(4), check_preconditions=False)
    np.testing.assert_allclose(result, np.zeros(3), atol=1e-08)

# === Segment 2 ===
import numpy as np
import pytest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits import mplot3d
import cirq
from cirq.linalg.decompositions import scatter_plot_normalized_kak_interaction_coefficients

def _make_ax():
    fig = plt.figure()
    return fig.add_subplot(1, 1, 1, projection='3d')

def test_scatter_plot_creates_axes_and_returns_it_s2_1():
    a, b = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit(cirq.CZ(a, b) ** 0.5), cirq.Circuit(cirq.CZ(a, b))]
    ax = scatter_plot_normalized_kak_interaction_coefficients(circuits, include_frame=True, s=1)
    assert isinstance(ax, mplot3d.axes3d.Axes3D)
    assert ax.get_xlim() == (0.0, 1.0)
    assert ax.get_ylim() == (-1.0, 1.0)
    assert ax.get_zlim() == (0.0, 1.0)
    plt.close('all')

def test_scatter_plot_with_provided_ax_and_no_frame_s2_2():
    ax = _make_ax()
    a, b = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit(cirq.CZ(a, b) ** 0.5)]
    returned = scatter_plot_normalized_kak_interaction_coefficients(circuits, include_frame=False, ax=ax, c='blue')
    assert returned is ax
    assert ax.get_xlim() == (0.0, 1.0)
    assert ax.get_ylim() == (-1.0, 1.0)
    assert ax.get_zlim() == (0.0, 1.0)
    plt.close('all')

def test_scatter_plot_with_ndarray_input_s2_3():
    ax = _make_ax()
    u = cirq.unitary(cirq.CZ)
    returned = scatter_plot_normalized_kak_interaction_coefficients(u, include_frame=False, ax=ax)
    assert returned is ax
    plt.close('all')

def test_scatter_plot_with_kak_decomposition_input_s2_4():
    ax = _make_ax()
    kak = cirq.kak_decomposition(cirq.unitary(cirq.CZ))
    returned = scatter_plot_normalized_kak_interaction_coefficients([kak], include_frame=False, ax=ax)
    assert returned is ax
    plt.close('all')

def test_coord_transform_empty_input_s2_5():
    ax = _make_ax()
    returned = scatter_plot_normalized_kak_interaction_coefficients([], include_frame=False, ax=ax)
    assert returned is ax
    plt.close('all')

# === Segment 3 ===
import math
import cmath
import numpy as np
import pytest
from cirq.linalg.decompositions import axis_angle, AxisAngleDecomposition

def test_axis_angle_identity_covers_singularity_branch_s3_1():
    u = np.eye(2, dtype=complex)
    result = axis_angle(u)
    assert isinstance(result, AxisAngleDecomposition)
    assert result.angle == 0
    assert result.axis == (1, 0, 0)
    assert result.global_phase == 1

def test_axis_angle_rotation_about_x_s3_2():
    theta = math.pi / 2
    u = np.array([[math.cos(theta / 2), -1j * math.sin(theta / 2)], [-1j * math.sin(theta / 2), math.cos(theta / 2)]], dtype=complex)
    result = axis_angle(u)
    assert isinstance(result, AxisAngleDecomposition)
    assert abs(abs(result.axis[0]) - 1.0) < 1e-06
    assert abs(result.axis[1]) < 1e-06
    assert abs(result.axis[2]) < 1e-06
    assert abs(abs(result.angle) - math.pi / 2) < 1e-06

def test_axis_angle_rotation_about_y_s3_3():
    theta = math.pi / 3
    u = np.array([[math.cos(theta / 2), -math.sin(theta / 2)], [math.sin(theta / 2), math.cos(theta / 2)]], dtype=complex)
    result = axis_angle(u)
    assert abs(result.axis[0]) < 1e-06
    assert abs(abs(result.axis[1]) - 1.0) < 1e-06
    assert abs(result.axis[2]) < 1e-06
    assert abs(abs(result.angle) - theta) < 1e-06

def test_axis_angle_rotation_about_z_s3_4():
    theta = math.pi / 4
    u = np.array([[cmath.exp(-1j * theta / 2), 0], [0, cmath.exp(1j * theta / 2)]], dtype=complex)
    result = axis_angle(u)
    assert abs(result.axis[0]) < 1e-06
    assert abs(result.axis[1]) < 1e-06
    assert abs(abs(result.axis[2]) - 1.0) < 1e-06
    assert abs(abs(result.angle) - theta) < 1e-06

def test_axis_angle_general_rotation_s3_5():
    theta = 0.7
    axis = np.array([1.0, 2.0, 3.0])
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c = math.cos(theta / 2)
    s = math.sin(theta / 2)
    u = np.array([[c - 1j * z * s, -1j * (x - 1j * y) * s], [-1j * (x + 1j * y) * s, c + 1j * z * s]], dtype=complex)
    result = axis_angle(u)
    assert abs(abs(result.angle) - theta) < 1e-06
    dot = abs(sum((a * b for a, b in zip(result.axis, axis))))
    assert abs(dot - 1.0) < 1e-06

def test_axis_angle_global_phase_s3_6():
    theta = math.pi / 2
    u = np.array([[math.cos(theta / 2), -1j * math.sin(theta / 2)], [-1j * math.sin(theta / 2), math.cos(theta / 2)]], dtype=complex)
    phase = cmath.exp(1j * 0.3)
    u_phased = phase * u
    result = axis_angle(u_phased)
    assert abs(result.global_phase - phase) < 1e-06

def test_axis_angle_asserts_shape_s3_7():
    with pytest.raises(AssertionError):
        axis_angle(np.eye(3, dtype=complex))

def test_axis_angle_asserts_unitary_s3_8():
    bad = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=complex)
    with pytest.raises(AssertionError):
        axis_angle(bad)

# === Segment 4 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import AxisAngleDecomposition

def test_canonicalize_angle_modulo_4pi_s4_1():
    d = AxisAngleDecomposition(angle=3 * np.pi, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)
    assert c.axis == (1.0, 0.0, 0.0)

def test_canonicalize_negative_angle_wrap_s4_2():
    d = AxisAngleDecomposition(angle=-3 * np.pi, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)
    assert c.axis == (1.0, 0.0, 0.0)

def test_canonicalize_positive_angle_wrap_s4_3():
    d = AxisAngleDecomposition(angle=3 * np.pi, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)
    assert c.axis == (1.0, 0.0, 0.0)

def test_canonicalize_negative_axis_flip_s4_4():
    d = AxisAngleDecomposition(angle=0.5, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, -0.5)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_negative_axis_flip_with_angle_wrap_s4_5():
    d = AxisAngleDecomposition(angle=-3 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_s4_6():
    d = AxisAngleDecomposition(angle=-5 * np.pi, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)
    assert c.axis == (1.0, 0.0, 0.0)

def test_canonicalize_angle_modulo_4pi_positive_s4_7():
    d = AxisAngleDecomposition(angle=5 * np.pi, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)
    assert c.axis == (1.0, 0.0, 0.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_s4_8():
    d = AxisAngleDecomposition(angle=5 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_s4_9():
    d = AxisAngleDecomposition(angle=-5 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_2_s4_10():
    d = AxisAngleDecomposition(angle=-7 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_3_s4_11():
    d = AxisAngleDecomposition(angle=-9 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_4_s4_12():
    d = AxisAngleDecomposition(angle=-11 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_5_s4_13():
    d = AxisAngleDecomposition(angle=-13 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_6_s4_14():
    d = AxisAngleDecomposition(angle=-15 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_7_s4_15():
    d = AxisAngleDecomposition(angle=-17 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_8_s4_16():
    d = AxisAngleDecomposition(angle=-19 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_9_s4_17():
    d = AxisAngleDecomposition(angle=-21 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_10_s4_18():
    d = AxisAngleDecomposition(angle=-23 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_11_s4_19():
    d = AxisAngleDecomposition(angle=-25 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_12_s4_20():
    d = AxisAngleDecomposition(angle=-27 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_13_s4_21():
    d = AxisAngleDecomposition(angle=-29 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_14_s4_22():
    d = AxisAngleDecomposition(angle=-31 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_15_s4_23():
    d = AxisAngleDecomposition(angle=-33 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_16_s4_24():
    d = AxisAngleDecomposition(angle=-35 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_17_s4_25():
    d = AxisAngleDecomposition(angle=-37 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_18_s4_26():
    d = AxisAngleDecomposition(angle=-39 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_19_s4_27():
    d = AxisAngleDecomposition(angle=-41 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_20_s4_28():
    d = AxisAngleDecomposition(angle=-43 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_21_s4_29():
    d = AxisAngleDecomposition(angle=-45 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_22_s4_30():
    d = AxisAngleDecomposition(angle=-47 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_23_s4_31():
    d = AxisAngleDecomposition(angle=-49 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_24_s4_32():
    d = AxisAngleDecomposition(angle=-51 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_25_s4_33():
    d = AxisAngleDecomposition(angle=-53 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_26_s4_34():
    d = AxisAngleDecomposition(angle=-55 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_27_s4_35():
    d = AxisAngleDecomposition(angle=-57 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_28_s4_36():
    d = AxisAngleDecomposition(angle=-59 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_29_s4_37():
    d = AxisAngleDecomposition(angle=-61 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_30_s4_38():
    d = AxisAngleDecomposition(angle=-63 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_31_s4_39():
    d = AxisAngleDecomposition(angle=-65 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_32_s4_40():
    d = AxisAngleDecomposition(angle=-67 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_33_s4_41():
    d = AxisAngleDecomposition(angle=-69 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_34_s4_42():
    d = AxisAngleDecomposition(angle=-71 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_35_s4_43():
    d = AxisAngleDecomposition(angle=-73 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_36_s4_44():
    d = AxisAngleDecomposition(angle=-75 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_37_s4_45():
    d = AxisAngleDecomposition(angle=-77 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_38_s4_46():
    d = AxisAngleDecomposition(angle=-79 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_39_s4_47():
    d = AxisAngleDecomposition(angle=-81 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_40_s4_48():
    d = AxisAngleDecomposition(angle=-83 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_41_s4_49():
    d = AxisAngleDecomposition(angle=-85 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_42_s4_50():
    d = AxisAngleDecomposition(angle=-87 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_43_s4_51():
    d = AxisAngleDecomposition(angle=-89 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_44_s4_52():
    d = AxisAngleDecomposition(angle=-91 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_45_s4_53():
    d = AxisAngleDecomposition(angle=-93 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_46_s4_54():
    d = AxisAngleDecomposition(angle=-95 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_47_s4_55():
    d = AxisAngleDecomposition(angle=-97 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_48_s4_56():
    d = AxisAngleDecomposition(angle=-99 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_49_s4_57():
    d = AxisAngleDecomposition(angle=-101 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, 1.0)

def test_canonicalize_angle_modulo_4pi_negative_axis_negative_50_s4_58():
    d = AxisAngleDecomposition(angle=-103 * np.pi, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, np.pi)
    assert np.isclose(c.global_phase, -1.0)

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.linalg.decompositions import kak_decomposition, KakDecomposition

def test_kak_decomposition_returns_kakdecomposition_instance_s5_1():
    original = KakDecomposition(global_phase=complex(1), interaction_coefficients=(0.1, 0.2, 0.3), single_qubit_operations_before=(np.eye(2, dtype=complex), np.eye(2, dtype=complex)), single_qubit_operations_after=(np.eye(2, dtype=complex), np.eye(2, dtype=complex)))
    result = kak_decomposition(original)
    assert result is original

def test_kak_decomposition_accepts_supports_unitary_s5_2():

    class MyGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return np.eye(4, dtype=complex)
    gate = MyGate()
    result = kak_decomposition(gate)
    assert isinstance(result, KakDecomposition)
    assert np.allclose(result.interaction_coefficients, (0.0, 0.0, 0.0), atol=1e-08)

def test_kak_decomposition_raises_on_non_unitary_s5_3():
    bad = np.zeros((4, 4), dtype=complex)
    with pytest.raises(ValueError, match='Input must correspond to a 4x4 unitary matrix'):
        kak_decomposition(bad)

def test_kak_decomposition_raises_on_wrong_shape_s5_4():
    bad = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='Input must correspond to a 4x4 unitary matrix'):
        kak_decomposition(bad)

def test_kak_decomposition_ndarray_path_s5_5():
    mat = np.eye(4, dtype=complex)
    result = kak_decomposition(mat)
    assert isinstance(result, KakDecomposition)
    assert np.allclose(result.interaction_coefficients, (0.0, 0.0, 0.0), atol=1e-08)

# === Segment 6 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import kron_factor_4x4_to_2x2s

def _random_su2(seed):
    rng = np.random.RandomState(seed)
    z = rng.randn(2, 2) + 1j * rng.randn(2, 2)
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    q = q * ph
    det = np.linalg.det(q)
    q = q / np.sqrt(det)
    return q

def test_kron_factor_negative_global_phase_branch_s6_1():
    a = _random_su2(1)
    b = _random_su2(2)
    g_in = -1.0 + 0j
    matrix = g_in * np.kron(a, b)
    g, f1, f2 = kron_factor_4x4_to_2x2s(matrix)
    assert np.real(g) >= 0
    assert np.allclose(matrix, g * np.kron(f1, f2), rtol=1e-05, atol=1e-08)
    assert np.allclose(np.linalg.det(f1), 1, atol=1e-08)
    assert np.allclose(np.linalg.det(f2), 1, atol=1e-08)

def test_kron_factor_invalid_matrix_raises_s6_2():
    bad = np.eye(4, dtype=np.complex128)
    bad[0, 0] = 2.0
    with pytest.raises(ValueError, match='Invalid 4x4 kronecker product.'):
        kron_factor_4x4_to_2x2s(bad)

def test_kron_factor_valid_identity_s6_3():
    a = np.eye(2, dtype=np.complex128)
    b = np.eye(2, dtype=np.complex128)
    matrix = np.kron(a, b)
    g, f1, f2 = kron_factor_4x4_to_2x2s(matrix)
    assert np.allclose(matrix, g * np.kron(f1, f2), rtol=1e-05, atol=1e-08)
    assert np.real(g) >= 0
    assert np.allclose(np.linalg.det(f1), 1, atol=1e-08)
    assert np.allclose(np.linalg.det(f2), 1, atol=1e-08)

# === Segment 7 ===
import numpy as np
import pytest
import cirq
from cirq.linalg.decompositions import num_cnots_required

def test_num_cnots_required_invalid_shape_s7_1():
    with pytest.raises(ValueError, match='Expected unitary of shape \\(4,4\\)'):
        num_cnots_required(np.eye(2))
    with pytest.raises(ValueError, match='Expected unitary of shape \\(4,4\\)'):
        num_cnots_required(np.eye(8))

def test_num_cnots_required_zero_cnots_s7_2():
    assert num_cnots_required(np.eye(4)) == 0
    u = np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.H))
    assert num_cnots_required(u) == 0
    assert num_cnots_required(1j * np.eye(4)) == 0

def test_num_cnots_required_one_cnot_s7_3():
    assert num_cnots_required(cirq.unitary(cirq.CNOT)) == 1
    assert num_cnots_required(cirq.unitary(cirq.CZ)) == 1
    cp = np.diag([1, 1, 1, -1]).astype(np.complex128)
    assert num_cnots_required(cp) == 1

def test_num_cnots_required_two_cnots_s7_4():
    cp = np.diag([1, 1, 1, np.exp(1j * 0.3)]).astype(np.complex128)
    assert num_cnots_required(cp) == 2
    u = cirq.unitary(cirq.ControlledGate(cirq.ry(0.3)))
    assert num_cnots_required(u) == 2

def test_num_cnots_required_three_cnots_s7_5():
    assert num_cnots_required(cirq.unitary(cirq.SWAP)) == 3
    rng = np.random.RandomState(0)
    m = rng.randn(4, 4) + 1j * rng.randn(4, 4)
    q, _ = np.linalg.qr(m)
    assert num_cnots_required(q) == 3
    sqrt_swap = cirq.unitary(cirq.SWAP ** 0.5)
    assert num_cnots_required(sqrt_swap) == 3

# === Segment 8 ===
import cmath
import math
import numpy as np
import pytest
import cirq
from cirq.linalg.decompositions import deconstruct_single_qubit_matrix_into_angles

def _reconstruct_s8(phi0: float, phi1: float, phi2: float) -> np.ndarray:
    return cirq.unitary(cirq.rz(phi2)) @ cirq.unitary(cirq.ry(phi1)) @ cirq.unitary(cirq.rz(phi0))

def _assert_decomposes(mat):
    phi0, phi1, phi2 = deconstruct_single_qubit_matrix_into_angles(mat)
    assert isinstance(phi0, float)
    assert isinstance(phi1, float)
    assert isinstance(phi2, float)
    reconstructed = _reconstruct_s8(phi0, phi1, phi2)
    ratio = reconstructed[0, 0] / mat[0, 0] if abs(mat[0, 0]) > 1e-12 else None
    if ratio is None:
        ratio = reconstructed[0, 1] / mat[0, 1]
    np.testing.assert_allclose(reconstructed, ratio * mat, atol=1e-08)
    return (phi0, phi1, phi2)

def test_deconstruct_identity_s8_1():
    _assert_decomposes(np.eye(2, dtype=np.complex128))

def test_deconstruct_z_rotation_s8_2():
    _assert_decomposes(cirq.unitary(cirq.rz(0.7)))

def test_deconstruct_y_rotation_s8_3():
    _assert_decomposes(cirq.unitary(cirq.ry(0.9)))

def test_deconstruct_general_unitary_s8_4():
    a = 0.3 + 0.4j
    b = 0.5 - 0.2j
    mat = np.array([[a, b], [-np.conj(b), np.conj(a)]], dtype=np.complex128)
    _assert_decomposes(mat)

def test_deconstruct_offdiagonal_top_right_zero_s8_5():
    mat = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    _assert_decomposes(mat)

def test_deconstruct_bottom_left_zero_s8_6():
    mat = np.array([[1j, 0], [0, 1]], dtype=np.complex128)
    _assert_decomposes(mat)

def test_deconstruct_diagonal_phase_zero_s8_7():
    mat = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    _assert_decomposes(mat)

def test_deconstruct_rotation_zero_s8_8():
    mat = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    phi0, phi1, phi2 = _assert_decomposes(mat)
    assert phi1 == 0.0

def test_deconstruct_rotation_pi_over_two_s8_9():
    mat = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    phi0, phi1, phi2 = _assert_decomposes(mat)
    assert abs(phi1 - math.pi) < 1e-08

def test_deconstruct_returns_three_floats_s8_10():
    mat = np.array([[0.6 + 0.8j, 0], [0, 0.6 - 0.8j]], dtype=np.complex128)
    result = deconstruct_single_qubit_matrix_into_angles(mat)
    assert len(result) == 3
    for angle in result:
        assert isinstance(angle, float)

# === Segment 9 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import KakDecomposition, axis_angle

def test_kak_decomposition_str_covers_all_lines_s9_1():
    global_phase = complex(1)
    before0 = np.array([[0, 1], [1, 0]], dtype=np.complex64)
    before1 = np.array([[0, -1j], [1j, 0]], dtype=np.complex64)
    after0 = np.array([[1, 0], [0, -1]], dtype=np.complex64)
    after1 = np.array([[1, 0], [0, 1j]], dtype=np.complex64)
    interaction_coefficients = (0.1, 0.2, 0.3)
    kak = KakDecomposition(global_phase=global_phase, single_qubit_operations_before=(before0, before1), interaction_coefficients=interaction_coefficients, single_qubit_operations_after=(after0, after1))
    result = str(kak)
    xx = interaction_coefficients[0] * 4 / np.pi
    yy = interaction_coefficients[1] * 4 / np.pi
    zz = interaction_coefficients[2] * 4 / np.pi
    assert f'{xx:.3g}' in result
    assert f'{yy:.3g}' in result
    assert f'{zz:.3g}' in result
    before0_str = str(axis_angle(before0))
    before1_str = str(axis_angle(before1))
    after0_str = str(axis_angle(after0))
    after1_str = str(axis_angle(after1))
    assert before0_str in result
    assert before1_str in result
    assert after0_str in result
    assert after1_str in result
    assert result.startswith('KAK {')
    assert result.endswith('}')
    assert 'xyz*(4/π):' in result
    assert 'before:' in result
    assert 'after:' in result
    assert '⊗' in result

def test_kak_decomposition_str_default_identity_operations_s9_2():
    kak = KakDecomposition(interaction_coefficients=(0.0, 0.0, 0.0))
    result = str(kak)
    identity = np.eye(2, dtype=np.complex64)
    identity_str = str(axis_angle(identity))
    assert identity_str in result
    assert 'xyz*(4/π): 0, 0, 0' in result
    assert result.startswith('KAK {')
    assert result.endswith('}')

# === Segment 10 ===
import numpy as np
import pytest
import cirq
from cirq.linalg.decompositions import so4_to_magic_su2s

def test_so4_to_magic_su2s_bad_shape_raises_s10_1():
    bad = np.eye(3)
    with pytest.raises(ValueError, match='mat must be 4x4 special orthogonal'):
        so4_to_magic_su2s(bad)

def test_so4_to_magic_su2s_not_special_orthogonal_raises_s10_2():
    bad = np.zeros((4, 4))
    with pytest.raises(ValueError, match='mat must be 4x4 special orthogonal'):
        so4_to_magic_su2s(bad)

def test_so4_to_magic_su2s_skips_precondition_check_s10_3():
    mat = np.eye(4)
    a, b = so4_to_magic_su2s(mat, check_preconditions=False)
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)

def test_so4_to_magic_su2s_valid_identity_s10_4():
    mat = np.eye(4)
    a, b = so4_to_magic_su2s(mat)
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)
    mag = np.array([[1, 0, 0, 1j], [0, 1j, 1, 0], [0, 1j, -1, 0], [1, 0, 0, -1j]], dtype=np.complex128) * np.sqrt(0.5)
    reconstructed = mag.conj().T @ np.kron(a, b) @ mag
    np.testing.assert_allclose(reconstructed, mat, atol=1e-06)

def test_so4_to_magic_su2s_valid_rotation_s10_5():
    theta = 0.7
    c, s = (np.cos(theta), np.sin(theta))
    mat = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, c, -s], [0, 0, s, c]])
    a, b = so4_to_magic_su2s(mat)
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)
    mag = np.array([[1, 0, 0, 1j], [0, 1j, 1, 0], [0, 1j, -1, 0], [1, 0, 0, -1j]], dtype=np.complex128) * np.sqrt(0.5)
    reconstructed = mag.conj().T @ np.kron(a, b) @ mag
    np.testing.assert_allclose(reconstructed, mat, atol=1e-06)

# === Segment 11 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import AxisAngleDecomposition

def test_axis_angle_decomposition_init_raises_for_unnormalized_axis_s11_1():
    with pytest.raises(ValueError, match='Axis vector must be normalized.'):
        AxisAngleDecomposition(angle=0.5, axis=(1.0, 1.0, 0.0), global_phase=1.0)

def test_axis_angle_decomposition_init_raises_for_zero_axis_s11_2():
    with pytest.raises(ValueError, match='Axis vector must be normalized.'):
        AxisAngleDecomposition(angle=0.0, axis=(0.0, 0.0, 0.0), global_phase=1.0)

def test_axis_angle_decomposition_init_accepts_normalized_axis_s11_3():
    d = AxisAngleDecomposition(angle=0.25, axis=(1.0, 0.0, 0.0), global_phase=1j)
    assert d.angle == 0.25
    assert d.axis == (1.0, 0.0, 0.0)
    assert d.global_phase == 1j
    assert isinstance(d.global_phase, complex)
    assert isinstance(d.angle, float)
    assert isinstance(d.axis, tuple)

# === Segment 12 ===
import numpy as np
import cirq

def test_kak_decomposition_repr_covers_all_lines_s12_1():
    before0 = np.array([[0, 1], [1, 0]], dtype=np.complex64)
    before1 = np.array([[1, 0], [0, -1]], dtype=np.complex64)
    after0 = np.array([[1, 0], [0, 1j]], dtype=np.complex64)
    after1 = np.array([[0, -1j], [1j, 0]], dtype=np.complex64)
    kd = cirq.KakDecomposition(global_phase=1j, single_qubit_operations_before=(before0, before1), interaction_coefficients=(0.1, 0.2, 0.3), single_qubit_operations_after=(after0, after1))
    r = repr(kd)
    assert isinstance(r, str)
    assert r.startswith('cirq.KakDecomposition(\n')
    assert 'interaction_coefficients=(0.1, 0.2, 0.3)' in r
    assert 'global_phase=1j' in r
    assert 'single_qubit_operations_before=(' in r
    assert 'single_qubit_operations_after=(' in r
    for m in (before0, before1, after0, after1):
        assert cirq._compat.proper_repr(m) in r
    kd2 = eval(r, {'cirq': cirq, 'np': np})
    assert isinstance(kd2, cirq.KakDecomposition)
    assert kd2.global_phase == kd.global_phase
    assert kd2.interaction_coefficients == kd.interaction_coefficients
    for a, b in zip(kd2.single_qubit_operations_before, kd.single_qubit_operations_before):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(kd2.single_qubit_operations_after, kd.single_qubit_operations_after):
        np.testing.assert_array_equal(a, b)

def test_kak_decomposition_repr_defaults_s12_2():
    kd = cirq.KakDecomposition(interaction_coefficients=(0.0, 0.0, 0.0))
    r = repr(kd)
    assert 'interaction_coefficients=(0.0, 0.0, 0.0)' in r
    assert 'global_phase=(1+0j)' in r
    kd2 = eval(r, {'cirq': cirq, 'np': np})
    assert kd2.interaction_coefficients == (0.0, 0.0, 0.0)
    assert kd2.global_phase == complex(1)

# === Segment 13 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import extract_right_diag

def test_extract_right_diag_identity_s13_1():
    u = np.eye(4, dtype=complex)
    d = extract_right_diag(u)
    assert d.shape == (4, 4)
    assert np.allclose(d, np.eye(4))
    assert np.allclose(d, np.diag(np.diag(d)))
    assert d[0, 0] == 1
    assert d[3, 3] == 1
    assert np.allclose(d - np.diag(np.diag(d)), 0)

def test_extract_right_diag_returns_diagonal_unitary_s13_2():
    rng = np.random.RandomState(1234)
    z = rng.randn(4, 4) + 1j * rng.randn(4, 4)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    ph = d / np.abs(d)
    u = q * ph
    out = extract_right_diag(u)
    assert out.shape == (4, 4)
    assert np.allclose(out, np.diag(np.diag(out)))
    assert np.allclose(out @ out.conj().T, np.eye(4), atol=1e-08)
    assert out[0, 0] == 1
    assert out[3, 3] == 1
    assert np.isclose(out[1, 1], out[2, 2])
    assert np.isclose(abs(out[1, 1]), 1.0)

def test_extract_right_diag_phase_relation_s13_3():
    phases = np.array([0.0, 0.3, -0.7, 1.1])
    u = np.diag(np.exp(1j * phases))
    out = extract_right_diag(u)
    assert out.shape == (4, 4)
    assert np.allclose(out, np.diag(np.diag(out)))
    assert out[0, 0] == 1
    assert out[3, 3] == 1
    assert np.isclose(out[1, 1], out[2, 2])
    assert np.isclose(abs(out[1, 1]), 1.0)
    assert np.allclose(out @ out.conj().T, np.eye(4), atol=1e-08)

def test_extract_right_diag_cnot_like_s13_4():
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    out = extract_right_diag(cnot)
    assert out.shape == (4, 4)
    assert np.allclose(out, np.diag(np.diag(out)))
    assert out[0, 0] == 1
    assert out[3, 3] == 1
    assert np.isclose(out[1, 1], out[2, 2])
    assert np.isclose(abs(out[1, 1]), 1.0)
    assert np.allclose(out @ out.conj().T, np.eye(4), atol=1e-08)

# === Segment 14 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import unitary_eig

def test_unitary_eig_raises_for_non_normal_matrix_s14_1():
    matrix = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match='Input must correspond to a normal matrix'):
        unitary_eig(matrix)

def test_unitary_eig_raises_for_non_normal_matrix_with_message_content_s14_2():
    matrix = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    with pytest.raises(ValueError) as exc_info:
        unitary_eig(matrix)
    assert 'Input must correspond to a normal matrix' in str(exc_info.value)
    assert 'Received input' in str(exc_info.value)

def test_unitary_eig_skips_precondition_check_when_disabled_s14_3():
    matrix = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=np.complex128)
    eigvals, v = unitary_eig(matrix, check_preconditions=False)
    assert eigvals.shape == (2,)
    assert v.shape == (2, 2)

def test_unitary_eig_returns_eigendecomposition_for_normal_matrix_s14_4():
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    eigvals, v = unitary_eig(matrix)
    np.testing.assert_allclose(v @ np.diag(eigvals) @ v.conj().T, matrix, atol=1e-08)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(2), atol=1e-08)

def test_unitary_eig_raises_for_non_normal_with_custom_atol_s14_5():
    matrix = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=np.complex128)
    with pytest.raises(ValueError):
        unitary_eig(matrix, atol=1e-12)

# === Segment 15 ===
import numpy as np
import cirq

def test_axis_angle_decomposition_repr_s15_1():
    d = cirq.AxisAngleDecomposition(angle=0.5, axis=(1.0, 0.0, 0.0), global_phase=1j)
    r = repr(d)
    assert r == 'cirq.AxisAngleDecomposition(angle=0.5, axis=(1.0, 0.0, 0.0), global_phase=1j)'
    assert eval(r) == d

# === Segment 16 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import KakDecomposition

def test_value_equality_values_flattens_operations_s16_1():
    before = (np.array([[1, 2], [3, 4]], dtype=np.complex64), np.array([[5, 6], [7, 8]], dtype=np.complex64))
    after = (np.array([[9, 10], [11, 12]], dtype=np.complex64), np.array([[13, 14], [15, 16]], dtype=np.complex64))
    kd = KakDecomposition(global_phase=1j, single_qubit_operations_before=before, interaction_coefficients=(0.1, 0.2, 0.3), single_qubit_operations_after=after)
    values = kd._value_equality_values_()
    assert values[0] == 1j
    assert values[1] == (0.1, 0.2, 0.3)
    assert values[2] == ((1, 2, 3, 4), (5, 6, 7, 8))
    assert values[3] == ((9, 10, 11, 12), (13, 14, 15, 16))

def test_value_equality_values_default_identity_operations_s16_2():
    kd = KakDecomposition(interaction_coefficients=(0.0, 0.0, 0.0))
    values = kd._value_equality_values_()
    assert values[0] == complex(1)
    assert values[1] == (0.0, 0.0, 0.0)
    assert values[2] == ((1, 0, 0, 1), (1, 0, 0, 1))
    assert values[3] == ((1, 0, 0, 1), (1, 0, 0, 1))

def test_value_equality_values_used_for_equality_s16_3():
    before = (np.array([[1, 0], [0, 1]], dtype=np.complex64), np.array([[0, 1], [1, 0]], dtype=np.complex64))
    after = (np.array([[1, 0], [0, -1]], dtype=np.complex64), np.array([[0, -1j], [1j, 0]], dtype=np.complex64))
    kd1 = KakDecomposition(global_phase=1.0, single_qubit_operations_before=before, interaction_coefficients=(0.5, 0.25, 0.125), single_qubit_operations_after=after)
    kd2 = KakDecomposition(global_phase=1.0, single_qubit_operations_before=before, interaction_coefficients=(0.5, 0.25, 0.125), single_qubit_operations_after=after)
    assert kd1._value_equality_values_() == kd2._value_equality_values_()
    assert kd1 == kd2

# === Segment 17 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import KakDecomposition

def test_kak_decomposition_has_unitary_returns_true_s17_1():
    k = KakDecomposition(interaction_coefficients=(0.0, 0.0, 0.0))
    assert k._has_unitary_() is True

def test_kak_decomposition_has_unitary_with_nonzero_coefficients_s17_2():
    k = KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert k._has_unitary_() is True

def test_kak_decomposition_has_unitary_with_custom_ops_s17_3():
    a0 = np.array([[0, 1], [1, 0]], dtype=np.complex64)
    a1 = np.array([[1, 0], [0, -1]], dtype=np.complex64)
    b0 = np.array([[1, 0], [0, 1j]], dtype=np.complex64)
    b1 = np.array([[1j, 0], [0, 1]], dtype=np.complex64)
    k = KakDecomposition(global_phase=1j, single_qubit_operations_before=(b0, b1), interaction_coefficients=(0.5, -0.25, 0.125), single_qubit_operations_after=(a0, a1))
    assert k._has_unitary_() is True

# === Segment 18 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import kak_canonicalize_vector

def test_kak_canonicalize_vector_forces_positive_z_when_x_is_pi_over_4_s18_1():
    atol = 1e-09
    result = kak_canonicalize_vector(np.pi / 4, np.pi / 8, -np.pi / 8, atol=atol)
    x2, y2, z2 = result.interaction_coefficients
    assert z2 >= 0
    assert 0 <= abs(z2) <= y2 + 1e-12
    assert y2 <= x2 + 1e-12
    assert x2 <= np.pi / 4 + 1e-12
    assert x2 > np.pi / 4 - atol

def test_kak_canonicalize_vector_does_not_trigger_when_z_positive_s18_2():
    atol = 1e-09
    result = kak_canonicalize_vector(np.pi / 4, np.pi / 8, np.pi / 8, atol=atol)
    x2, y2, z2 = result.interaction_coefficients
    assert z2 >= 0
    assert 0 <= abs(z2) <= y2 + 1e-12
    assert y2 <= x2 + 1e-12
    assert x2 <= np.pi / 4 + 1e-12

# === Segment 19 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import kron_factor_4x4_to_2x2s

def test_kron_factor_4x4_to_2x2s_negative_global_phase_s19_1():
    a = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    b = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    g_in = -1.0 + 0j
    matrix = g_in * np.kron(a, b)
    g, f1, f2 = kron_factor_4x4_to_2x2s(matrix)
    assert np.real(g) >= 0
    assert np.allclose(g * np.kron(f1, f2), matrix)
    assert np.isclose(np.linalg.det(f1), 1.0)
    assert np.isclose(np.linalg.det(f2), 1.0)

def test_kron_factor_4x4_to_2x2s_positive_global_phase_s19_2():
    a = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    b = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    g_in = 1.0 + 0j
    matrix = g_in * np.kron(a, b)
    g, f1, f2 = kron_factor_4x4_to_2x2s(matrix)
    assert np.real(g) >= 0
    assert np.allclose(g * np.kron(f1, f2), matrix)
    assert np.isclose(np.linalg.det(f1), 1.0)
    assert np.isclose(np.linalg.det(f2), 1.0)

def test_kron_factor_4x4_to_2x2s_invalid_raises_s19_3():
    matrix = np.eye(4, dtype=np.complex128)
    matrix[0, 0] = 2.0
    with pytest.raises(ValueError, match='Invalid 4x4 kronecker product.'):
        kron_factor_4x4_to_2x2s(matrix)

# === Segment 20 ===
import math
import numpy as np
import pytest
from cirq.linalg.decompositions import AxisAngleDecomposition

def test_axis_angle_decomposition_unitary_identity_s20_1():
    d = AxisAngleDecomposition(angle=0.0, axis=(0.0, 0.0, 1.0), global_phase=1.0)
    u = d._unitary_()
    np.testing.assert_allclose(u, np.eye(2), atol=1e-12)

def test_axis_angle_decomposition_unitary_z_rotation_s20_2():
    angle = math.pi / 3
    d = AxisAngleDecomposition(angle=angle, axis=(0.0, 0.0, 1.0), global_phase=1.0)
    u = d._unitary_()
    c = math.cos(-angle / 2)
    s = math.sin(-angle / 2)
    expected = np.array([[c + 1j * s, 0], [0, c - 1j * s]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_axis_angle_decomposition_unitary_x_rotation_s20_3():
    angle = math.pi / 2
    d = AxisAngleDecomposition(angle=angle, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    u = d._unitary_()
    c = math.cos(-angle / 2)
    s = math.sin(-angle / 2)
    expected = np.array([[c, 1j * s], [1j * s, c]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_axis_angle_decomposition_unitary_y_rotation_s20_4():
    angle = math.pi / 4
    d = AxisAngleDecomposition(angle=angle, axis=(0.0, 1.0, 0.0), global_phase=1.0)
    u = d._unitary_()
    c = math.cos(-angle / 2)
    s = math.sin(-angle / 2)
    expected = np.array([[c, s], [-s, c]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_axis_angle_decomposition_unitary_global_phase_s20_5():
    angle = math.pi / 5
    phase = complex(0.0, 1.0)
    d = AxisAngleDecomposition(angle=angle, axis=(0.0, 0.0, 1.0), global_phase=phase)
    u = d._unitary_()
    c = math.cos(-angle / 2)
    s = math.sin(-angle / 2)
    base = np.array([[c + 1j * s, 0], [0, c - 1j * s]])
    np.testing.assert_allclose(u, base * phase, atol=1e-12)

def test_axis_angle_decomposition_unitary_general_axis_s20_6():
    angle = 0.7
    axis = (1.0 / math.sqrt(3), 1.0 / math.sqrt(3), 1.0 / math.sqrt(3))
    d = AxisAngleDecomposition(angle=angle, axis=axis, global_phase=1.0)
    u = d._unitary_()
    x, y, z = axis
    xm = np.array([[0, 1], [1, 0]])
    ym = np.array([[0, -1j], [1j, 0]])
    zm = np.diag([1, -1])
    i = np.eye(2)
    c = math.cos(-angle / 2)
    s = math.sin(-angle / 2)
    expected = c * i + 1j * s * (x * xm + y * ym + z * zm)
    np.testing.assert_allclose(u, expected, atol=1e-12)
    assert np.isclose(np.linalg.det(u), 1.0, atol=1e-12)

# === Segment 21 ===
import numpy as np
import pytest
import cirq

def test_kak_decomposition_decompose_covers_lines_504_506_507_s21_1():
    a0 = np.array([[0, 1], [1, 0]], dtype=np.complex64)
    a1 = np.array([[0, -1j], [1j, 0]], dtype=np.complex64)
    b0 = np.array([[1, 0], [0, -1]], dtype=np.complex64)
    b1 = np.array([[1, 0], [0, 1j]], dtype=np.complex64)
    kd = cirq.KakDecomposition(global_phase=1j, single_qubit_operations_before=(a0, a1), interaction_coefficients=(0.1, 0.2, 0.3), single_qubit_operations_after=(b0, b1))
    q0, q1 = cirq.LineQubit.range(2)
    result = kd._decompose_((q0, q1))
    assert isinstance(result, list)
    assert len(result) == 8
    assert isinstance(result[0], cirq.Operation)
    assert result[0] == cirq.global_phase_operation(1j)
    assert isinstance(result[1], cirq.Operation)
    assert isinstance(result[2], cirq.Operation)
    assert result[1].qubits == (q0,)
    assert result[2].qubits == (q1,)
    expected_xx = np.exp(1j * cirq.X(q0) * cirq.X(q1) * 0.1)
    expected_yy = np.exp(1j * cirq.Y(q0) * cirq.Y(q1) * 0.2)
    expected_zz = np.exp(1j * cirq.Z(q0) * cirq.Z(q1) * 0.3)
    assert result[3] == expected_xx
    assert result[4] == expected_yy
    assert result[5] == expected_zz
    assert isinstance(result[6], cirq.Operation)
    assert isinstance(result[7], cirq.Operation)
    assert result[6].qubits == (q0,)
    assert result[7].qubits == (q1,)
    from scipy.linalg import expm
    xx = np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.X))
    yy = np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.Y))
    zz = np.kron(cirq.unitary(cirq.Z), cirq.unitary(cirq.Z))
    interaction = expm(1j * (0.1 * xx + 0.2 * yy + 0.3 * zz))
    before = np.kron(a0, a1)
    after = np.kron(b0, b1)
    expected = 1j * after @ interaction @ before
    actual = cirq.unitary(cirq.Circuit(result))
    np.testing.assert_allclose(actual, expected, atol=1e-06)

def test_kak_decomposition_decompose_default_ops_s21_2():
    kd = cirq.KakDecomposition(interaction_coefficients=(0.0, 0.0, 0.0))
    q0, q1 = cirq.LineQubit.range(2)
    result = kd._decompose_((q0, q1))
    assert len(result) == 8
    assert result[0] == cirq.global_phase_operation(complex(1))
    assert result[1].qubits == (q0,)
    assert result[2].qubits == (q1,)
    assert result[6].qubits == (q0,)
    assert result[7].qubits == (q1,)
