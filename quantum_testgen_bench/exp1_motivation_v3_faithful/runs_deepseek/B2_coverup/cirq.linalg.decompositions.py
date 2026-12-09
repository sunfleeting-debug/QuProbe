# === Segment 0 ===
import numpy as np
import pytest
from scipy.linalg import expm
import cirq
from cirq.linalg import decompositions

def _kak_unitary(x, y, z):
    """Builds exp(i(x XX + y YY + z ZZ)) as a 4x4 unitary."""
    xx = np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.X))
    yy = np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.Y))
    zz = np.kron(cirq.unitary(cirq.Z), cirq.unitary(cirq.Z))
    return expm(1j * (x * xx + y * yy + z * zz))

def _reconstruct(kak):
    """Reconstructs the implied unitary from a KakDecomposition."""
    before = np.kron(cirq.unitary(kak.single_qubit_operations_before[0]), cirq.unitary(kak.single_qubit_operations_before[1]))
    after = np.kron(cirq.unitary(kak.single_qubit_operations_after[0]), cirq.unitary(kak.single_qubit_operations_after[1]))
    x, y, z = kak.interaction_coefficients
    xx = np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.X))
    yy = np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.Y))
    zz = np.kron(cirq.unitary(cirq.Z), cirq.unitary(cirq.Z))
    interaction = expm(1j * (x * xx + y * yy + z * zz))
    return kak.global_phase * after @ interaction @ before

def test_kak_canonicalize_vector_basic_s0_1():
    kak = decompositions.kak_canonicalize_vector(0.1, 0.2, 0.3)
    x, y, z = kak.interaction_coefficients
    assert 0 <= abs(z) <= y + 1e-09
    assert y <= x + 1e-09
    assert x <= np.pi / 4 + 1e-09
    if abs(x - np.pi / 4) < 1e-09:
        assert z >= -1e-09
    np.testing.assert_allclose(_reconstruct(kak), _kak_unitary(0.1, 0.2, 0.3), atol=1e-06)

def test_kak_canonicalize_vector_negative_components_s0_2():
    kak = decompositions.kak_canonicalize_vector(-0.3, -0.2, -0.1)
    x, y, z = kak.interaction_coefficients
    assert 0 <= abs(z) <= y + 1e-09
    assert y <= x + 1e-09
    np.testing.assert_allclose(_reconstruct(kak), _kak_unitary(-0.3, -0.2, -0.1), atol=1e-06)

def test_kak_canonicalize_vector_requires_swaps_s0_3():
    kak = decompositions.kak_canonicalize_vector(0.1, 0.7, 0.4)
    x, y, z = kak.interaction_coefficients
    assert 0 <= abs(z) <= y + 1e-09
    assert y <= x + 1e-09
    np.testing.assert_allclose(_reconstruct(kak), _kak_unitary(0.1, 0.7, 0.4), atol=1e-06)

def test_kak_canonicalize_vector_requires_canonical_shift_s0_4():
    kak = decompositions.kak_canonicalize_vector(2.0, -1.5, 3.0)
    x, y, z = kak.interaction_coefficients
    assert 0 <= abs(z) <= y + 1e-09
    assert y <= x + 1e-09
    assert x <= np.pi / 4 + 1e-09
    np.testing.assert_allclose(_reconstruct(kak), _kak_unitary(2.0, -1.5, 3.0), atol=1e-06)

def test_kak_canonicalize_vector_x_equals_pi_over_4_forces_positive_z_s0_5():
    kak = decompositions.kak_canonicalize_vector(np.pi / 4, 0.0, -0.1)
    x, y, z = kak.interaction_coefficients
    assert abs(x - np.pi / 4) < 1e-06
    assert z >= -1e-09
    np.testing.assert_allclose(_reconstruct(kak), _kak_unitary(np.pi / 4, 0.0, -0.1), atol=1e-06)

def test_kak_canonicalize_vector_shift_positive_and_negative_s0_6():
    kak = decompositions.kak_canonicalize_vector(np.pi / 2 + 0.1, 0.0, 0.0)
    x, y, z = kak.interaction_coefficients
    assert x <= np.pi / 4 + 1e-09
    np.testing.assert_allclose(_reconstruct(kak), _kak_unitary(np.pi / 2 + 0.1, 0.0, 0.0), atol=1e-06)

def test_kak_canonicalize_vector_negative_shift_s0_7():
    kak = decompositions.kak_canonicalize_vector(-np.pi / 2 - 0.1, 0.0, 0.0)
    x, y, z = kak.interaction_coefficients
    assert x <= np.pi / 4 + 1e-09
    np.testing.assert_allclose(_reconstruct(kak), _kak_unitary(-np.pi / 2 - 0.1, 0.0, 0.0), atol=1e-06)

def test_kak_canonicalize_vector_atol_parameter_s0_8():
    kak = decompositions.kak_canonicalize_vector(np.pi / 4, 0.0, -0.1, atol=0.001)
    x, y, z = kak.interaction_coefficients
    assert z >= -1e-09
    np.testing.assert_allclose(_reconstruct(kak), _kak_unitary(np.pi / 4, 0.0, -0.1), atol=1e-06)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.linalg.decompositions import kak_vector

def test_kak_vector_empty_input_s1_1():
    result = kak_vector(np.zeros((0, 4, 4), dtype=np.complex128))
    assert result.shape == (0, 3)
    assert result.dtype == np.float64

def test_kak_vector_bad_shape_s1_2():
    with pytest.raises(ValueError, match='Expected input unitary to have shape'):
        kak_vector(np.eye(3))
    with pytest.raises(ValueError, match='Expected input unitary to have shape'):
        kak_vector(np.eye(4)[np.newaxis, :, :, np.newaxis])

def test_kak_vector_negative_atol_s1_3():
    with pytest.raises(ValueError, match='Input atol must be positive'):
        kak_vector(np.eye(4), atol=-1.0)

def test_kak_vector_non_unitary_raises_s1_4():
    bad = np.eye(4) * 2.0
    with pytest.raises(ValueError, match='Input must correspond to a 4x4 unitary'):
        kak_vector(bad)

def test_kak_vector_skips_precondition_check_s1_5():
    bad = np.eye(4) * 2.0
    result = kak_vector(bad, check_preconditions=False)
    assert result.shape == (3,)

def test_kak_vector_identity_s1_6():
    result = kak_vector(np.eye(4))
    np.testing.assert_allclose(result, np.zeros(3), atol=1e-08)

def test_kak_vector_swap_pathological_case_s1_7():
    result = kak_vector(cirq.unitary(cirq.SWAP))
    np.testing.assert_allclose(result, np.array([np.pi / 4, np.pi / 4, np.pi / 4]), atol=1e-06)

def test_kak_vector_broadcast_batch_s1_8():
    unitaries = np.array([cirq.unitary(cirq.CZ), cirq.unitary(cirq.ISWAP)])
    result = kak_vector(unitaries)
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result * 4 / np.pi, np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]), atol=1e-06)

def test_kak_vector_phase_correction_u4_s1_9():
    u = np.exp(1j * 0.7) * cirq.unitary(cirq.CNOT)
    result = kak_vector(u)
    assert result.shape == (3,)
    np.testing.assert_allclose(result, kak_vector(cirq.unitary(cirq.CNOT)), atol=1e-06)

def test_kak_vector_n_shifted_branches_s1_10():
    two_qubit_gates = [cirq.CNOT, cirq.CZ, cirq.SWAP, cirq.ISWAP, cirq.XX, cirq.YY, cirq.ZZ, cirq.ISWAP ** 0.5, cirq.CZ ** 0.25]
    for gate in two_qubit_gates:
        u = cirq.unitary(gate)
        assert u.shape == (4, 4)
        result = kak_vector(u)
        assert result.shape == (3,)
        assert np.all(np.isfinite(result))

# === Segment 2 ===
import numpy as np
import pytest
import cirq
import cirq.linalg.decompositions as decompositions

@pytest.fixture(autouse=True)
def _use_agg_backend():
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    yield
    plt.close('all')

def test_scatter_plot_creates_new_axes_and_shows_s2_1(monkeypatch):
    shown = []
    monkeypatch.setattr('matplotlib.figure.Figure.show', lambda self, *a, **k: shown.append(self))
    a, b = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit(cirq.CZ(a, b) ** 0.5)]
    ax = decompositions.scatter_plot_normalized_kak_interaction_coefficients(circuits)
    assert ax is not None
    assert len(shown) == 1
    assert ax.get_xlim() == (0.0, 1.0)
    assert ax.get_ylim() == (-1.0, 1.0)
    assert ax.get_zlim() == (0.0, 1.0)

def test_scatter_plot_with_existing_ax_no_show_s2_2(monkeypatch):
    import matplotlib.pyplot as plt
    shown = []
    monkeypatch.setattr('matplotlib.figure.Figure.show', lambda self, *a, **k: shown.append(self))
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    a, b = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit(cirq.CZ(a, b) ** 0.5)]
    result = decompositions.scatter_plot_normalized_kak_interaction_coefficients(circuits, ax=ax)
    assert result is ax
    assert shown == []

def test_scatter_plot_include_frame_false_s2_3(monkeypatch):
    import matplotlib.pyplot as plt
    monkeypatch.setattr('matplotlib.figure.Figure.show', lambda self, *a, **k: None)
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    a, b = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit(cirq.CZ(a, b) ** 0.5)]
    result = decompositions.scatter_plot_normalized_kak_interaction_coefficients(circuits, include_frame=False, ax=ax)
    assert result is ax

def test_scatter_plot_with_ndarray_input_s2_4(monkeypatch):
    import matplotlib.pyplot as plt
    monkeypatch.setattr('matplotlib.figure.Figure.show', lambda self, *a, **k: None)
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    a, b = cirq.LineQubit.range(2)
    unitary = cirq.unitary(cirq.CZ(a, b))
    result = decompositions.scatter_plot_normalized_kak_interaction_coefficients(unitary, ax=ax)
    assert result is ax

def test_scatter_plot_with_kak_decomposition_input_s2_5(monkeypatch):
    import matplotlib.pyplot as plt
    monkeypatch.setattr('matplotlib.figure.Figure.show', lambda self, *a, **k: None)
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    a, b = cirq.LineQubit.range(2)
    kak = cirq.kak_decomposition(cirq.unitary(cirq.CZ(a, b)))
    result = decompositions.scatter_plot_normalized_kak_interaction_coefficients([kak], ax=ax)
    assert result is ax

def test_scatter_plot_empty_interactions_s2_6(monkeypatch):
    import matplotlib.pyplot as plt
    monkeypatch.setattr('matplotlib.figure.Figure.show', lambda self, *a, **k: None)
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    result = decompositions.scatter_plot_normalized_kak_interaction_coefficients([], include_frame=False, ax=ax)
    assert result is ax

# === Segment 3 ===
import numpy as np
import pytest
import cirq

def test_canonicalize_negative_axis_and_angle_wrap_s3_1():
    axis = np.array([1.0, 1.0, -3.0])
    axis = axis / np.linalg.norm(axis)
    d = cirq.AxisAngleDecomposition(axis=tuple(axis), angle=3 * np.pi, global_phase=0.5)
    c = d.canonicalize()
    assert c.axis[0] + c.axis[1] + c.axis[2] >= 0
    assert -np.pi < c.angle <= np.pi
    np.testing.assert_allclose(cirq.unitary(d), cirq.unitary(c), atol=1e-06)

def test_canonicalize_angle_less_than_negative_pi_s3_2():
    d = cirq.AxisAngleDecomposition(axis=(0, 0, 1), angle=-3 * np.pi, global_phase=0.25)
    c = d.canonicalize()
    assert -np.pi < c.angle <= np.pi
    np.testing.assert_allclose(cirq.unitary(d), cirq.unitary(c), atol=1e-06)

def test_canonicalize_large_angle_modulo_s3_3():
    d = cirq.AxisAngleDecomposition(axis=(0, 0, 1), angle=9 * np.pi, global_phase=0.0)
    c = d.canonicalize()
    assert -np.pi < c.angle <= np.pi
    np.testing.assert_allclose(cirq.unitary(d), cirq.unitary(c), atol=1e-06)

def test_canonicalize_global_phase_flips_s3_4():
    d = cirq.AxisAngleDecomposition(axis=(0, 0, 1), angle=3 * np.pi, global_phase=1.0)
    c = d.canonicalize()
    assert c.global_phase != d.global_phase
    np.testing.assert_allclose(cirq.unitary(d), cirq.unitary(c), atol=1e-06)

def test_canonicalize_invalid_atol_s3_5():
    d = cirq.AxisAngleDecomposition(axis=(0, 0, 1), angle=0.0, global_phase=0.0)
    with pytest.raises(AssertionError):
        d.canonicalize(atol=-1.0)
    with pytest.raises(AssertionError):
        d.canonicalize(atol=np.pi)

# === Segment 4 ===
import numpy as np
import pytest
import cirq

def test_canonicalize_negative_axis_and_angle_wrap_s4_1():
    axis = np.array([1.0, 1.0, -3.0])
    axis = axis / np.linalg.norm(axis)
    d = cirq.AxisAngleDecomposition(axis=tuple(axis), angle=3 * np.pi, global_phase=0.5)
    c = d.canonicalize()
    assert c.axis[0] + c.axis[1] + c.axis[2] >= 0
    assert -np.pi < c.angle <= np.pi
    np.testing.assert_allclose(cirq.unitary(d), cirq.unitary(c), atol=1e-06)

def test_canonicalize_angle_less_than_negative_pi_s4_2():
    d = cirq.AxisAngleDecomposition(axis=(0, 0, 1), angle=-3 * np.pi, global_phase=0.25)
    c = d.canonicalize()
    assert -np.pi < c.angle <= np.pi
    np.testing.assert_allclose(cirq.unitary(d), cirq.unitary(c), atol=1e-06)

def test_canonicalize_large_angle_modulo_s4_3():
    d = cirq.AxisAngleDecomposition(axis=(0, 0, 1), angle=9 * np.pi, global_phase=0.0)
    c = d.canonicalize()
    assert -np.pi < c.angle <= np.pi
    np.testing.assert_allclose(cirq.unitary(d), cirq.unitary(c), atol=1e-06)

def test_canonicalize_global_phase_flips_s4_4():
    d = cirq.AxisAngleDecomposition(axis=(0, 0, 1), angle=3 * np.pi, global_phase=1.0)
    c = d.canonicalize()
    assert c.global_phase != d.global_phase
    np.testing.assert_allclose(cirq.unitary(d), cirq.unitary(c), atol=1e-06)

def test_canonicalize_invalid_atol_s4_5():
    d = cirq.AxisAngleDecomposition(axis=(0, 0, 1), angle=0.0, global_phase=0.0)
    with pytest.raises(AssertionError):
        d.canonicalize(atol=-1.0)
    with pytest.raises(AssertionError):
        d.canonicalize(atol=np.pi)

def test_canonicalize_angle_just_below_negative_pi_s4_6():
    d = cirq.AxisAngleDecomposition(axis=(0, 0, 1), angle=-np.pi - 0.5, global_phase=0.0)
    c = d.canonicalize()
    assert -np.pi < c.angle <= np.pi
    np.testing.assert_allclose(cirq.unitary(d), cirq.unitary(c), atol=1e-06)

def test_canonicalize_angle_just_above_pi_no_modulo_s4_7():
    d = cirq.AxisAngleDecomposition(axis=(0, 0, 1), angle=np.pi + 0.5, global_phase=0.0)
    c = d.canonicalize()
    assert -np.pi < c.angle <= np.pi
    np.testing.assert_allclose(cirq.unitary(d), cirq.unitary(c), atol=1e-06)

# === Segment 5 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import kron_factor_4x4_to_2x2s

def test_kron_factor_negative_global_phase_s5_1():
    a = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
    b = np.array([[1, -1j], [-1j, 1]], dtype=np.complex128) / np.sqrt(2)
    matrix = -np.kron(a, b)
    g, f1, f2 = kron_factor_4x4_to_2x2s(matrix)
    assert np.real(g) >= 0
    assert np.allclose(matrix, g * np.kron(f1, f2), rtol=1e-05, atol=1e-08)
    assert np.isclose(np.linalg.det(f1), 1, atol=1e-06)
    assert np.isclose(np.linalg.det(f2), 1, atol=1e-06)

def test_kron_factor_negative_global_phase_imaginary_s5_2():
    a = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    b = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    matrix = -1j * np.kron(a, b)
    g, f1, f2 = kron_factor_4x4_to_2x2s(matrix)
    assert np.real(g) >= 0
    assert np.allclose(matrix, g * np.kron(f1, f2), rtol=1e-05, atol=1e-08)

def test_kron_factor_invalid_matrix_raises_s5_3():
    matrix = np.zeros((4, 4), dtype=np.complex128)
    matrix[0, 0] = 1
    matrix[1, 2] = 1
    with pytest.raises(ValueError, match='Invalid 4x4 kronecker product.'):
        kron_factor_4x4_to_2x2s(matrix)

def test_kron_factor_invalid_random_matrix_raises_s5_4():
    rng = np.random.RandomState(1234)
    matrix = rng.randn(4, 4) + 1j * rng.randn(4, 4)
    with pytest.raises(ValueError, match='Invalid 4x4 kronecker product.'):
        kron_factor_4x4_to_2x2s(matrix)

# === Segment 6 ===
import math
import numpy as np
import pytest
import cirq
from cirq.linalg.decompositions import axis_angle, AxisAngleDecomposition

def _rotation_unitary(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c = math.cos(angle / 2)
    s = math.sin(angle / 2)
    return c * np.eye(2, dtype=complex) - 1j * s * np.array([[z, x - 1j * y], [x + 1j * y, -z]], dtype=complex)

def test_axis_angle_identity_hits_singularity_s6_1():
    u = np.eye(2, dtype=complex)
    result = axis_angle(u)
    assert isinstance(result, AxisAngleDecomposition)
    assert result.angle == 0
    assert result.axis == (1, 0, 0)
    assert np.isclose(abs(result.global_phase), 1)

def test_axis_angle_negative_identity_hits_singularity_s6_2():
    u = -np.eye(2, dtype=complex)
    result = axis_angle(u)
    assert result.angle == 0
    assert result.axis == (1, 0, 0)

def test_axis_angle_general_rotation_s6_3():
    axis = np.array([1.0, 2.0, 3.0])
    axis /= np.linalg.norm(axis)
    angle = 0.7
    u = _rotation_unitary(axis, angle)
    result = axis_angle(u)
    assert np.isclose(abs(result.angle), angle, atol=1e-06)
    assert np.allclose(np.abs(result.axis), np.abs(axis), atol=1e-06)

def test_axis_angle_roundtrip_matches_unitary_s6_4():
    axis = np.array([0.0, 1.0, 0.0])
    angle = 1.1
    u = _rotation_unitary(axis, angle)
    result = axis_angle(u)
    reconstructed = result.global_phase * (math.cos(result.angle / 2) * np.eye(2) - 1j * math.sin(result.angle / 2) * np.array([[result.axis[2], result.axis[0] - 1j * result.axis[1]], [result.axis[0] + 1j * result.axis[1], -result.axis[2]]]))
    assert np.allclose(reconstructed, u, atol=1e-06)

def test_axis_angle_non_unitary_raises_s6_5():
    bad = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=complex)
    with pytest.raises(AssertionError):
        axis_angle(bad)

def test_axis_angle_bad_shape_raises_s6_6():
    bad = np.eye(3, dtype=complex)
    with pytest.raises(AssertionError):
        axis_angle(bad)

# === Segment 7 ===
import numpy as np
import pytest
import cirq
from cirq.linalg.decompositions import kak_decomposition

def test_kak_decomposition_returns_same_kak_decomposition_instance_s7_1():
    """Line 816: passing a KakDecomposition returns it unchanged."""
    original = cirq.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3), global_phase=0.5, single_qubit_operations_before=(np.eye(2), np.eye(2)), single_qubit_operations_after=(np.eye(2), np.eye(2)))
    result = kak_decomposition(original)
    assert result is original

def test_kak_decomposition_accepts_supports_unitary_object_s7_2():
    """Line 820: non-ndarray input goes through protocols.unitary."""
    gate = cirq.CNOT
    result = kak_decomposition(gate)
    assert isinstance(result, cirq.KakDecomposition)
    np.testing.assert_allclose(cirq.unitary(result), cirq.unitary(gate), atol=1e-06)

def test_kak_decomposition_accepts_operation_s7_3():
    """Line 820: an Operation (SupportsUnitary) also goes through protocols.unitary."""
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CNOT(q0, q1)
    result = kak_decomposition(op)
    assert isinstance(result, cirq.KakDecomposition)
    np.testing.assert_allclose(cirq.unitary(result), cirq.unitary(op), atol=1e-06)

def test_kak_decomposition_raises_on_non_unitary_matrix_s7_4():
    """Line 824: a non-unitary 4x4 matrix raises ValueError."""
    bad = np.zeros((4, 4), dtype=np.complex128)
    with pytest.raises(ValueError, match='Input must correspond to a 4x4 unitary matrix'):
        kak_decomposition(bad)

def test_kak_decomposition_raises_on_wrong_shape_s7_5():
    """Line 824: a matrix with the wrong shape raises ValueError."""
    bad = np.eye(3, dtype=np.complex128)
    with pytest.raises(ValueError, match='Input must correspond to a 4x4 unitary matrix'):
        kak_decomposition(bad)

def test_kak_decomposition_skips_precondition_check_s7_6():
    """When check_preconditions is False, a non-unitary matrix is not rejected early."""
    bad = np.zeros((4, 4), dtype=np.complex128)
    try:
        kak_decomposition(bad, check_preconditions=False)
    except ValueError as e:
        assert 'Input must correspond to a 4x4 unitary matrix' not in str(e)
    except ArithmeticError:
        pass

# === Segment 8 ===
import numpy as np
import pytest
import cirq

def test_so4_to_magic_su2s_raises_on_bad_shape_s8_1():
    mat = np.eye(3)
    with pytest.raises(ValueError, match='mat must be 4x4 special orthogonal.'):
        cirq.linalg.decompositions.so4_to_magic_su2s(mat)

def test_so4_to_magic_su2s_raises_on_non_special_orthogonal_s8_2():
    mat = np.eye(4)
    mat[0, 0] = 2.0
    with pytest.raises(ValueError, match='mat must be 4x4 special orthogonal.'):
        cirq.linalg.decompositions.so4_to_magic_su2s(mat)

def test_so4_to_magic_su2s_skips_preconditions_s8_3():
    mat = np.eye(4)
    a, b = cirq.linalg.decompositions.so4_to_magic_su2s(mat, check_preconditions=False)
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)

# === Segment 9 ===
import cmath
import math
import numpy as np
import pytest
import cirq

def _zyz_matrix(phi0, phi1, phi2):
    """Builds Z^phi2 Y^phi1 Z^phi0 (matrices applied right to left)."""
    z0 = np.diag([1, np.exp(1j * phi0)])
    y = np.array([[np.cos(phi1 / 2), -np.sin(phi1 / 2)], [np.sin(phi1 / 2), np.cos(phi1 / 2)]])
    z2 = np.diag([1, np.exp(1j * phi2)])
    return z2 @ y @ z0

def _assert_reconstructs(mat):
    """Asserts the decomposition reproduces mat up to global phase."""
    phi0, phi1, phi2 = cirq.linalg.deconstruct_single_qubit_matrix_into_angles(mat)
    reconstructed = _zyz_matrix(phi0, phi1, phi2)
    ratio = reconstructed[0, 0] / mat[0, 0] if abs(mat[0, 0]) > 1e-08 else None
    if ratio is None:
        ratio = reconstructed[0, 1] / mat[0, 1]
    np.testing.assert_allclose(reconstructed, ratio * mat, atol=1e-08)

def test_deconstruct_identity_s9_1():
    mat = np.eye(2, dtype=complex)
    phi0, phi1, phi2 = cirq.linalg.deconstruct_single_qubit_matrix_into_angles(mat)
    assert isinstance(phi0, float)
    assert isinstance(phi1, float)
    assert isinstance(phi2, float)
    _assert_reconstructs(mat)

def test_deconstruct_pauli_z_s9_2():
    mat = np.diag([1, -1]).astype(complex)
    _assert_reconstructs(mat)

def test_deconstruct_pauli_x_s9_3():
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    _assert_reconstructs(mat)

def test_deconstruct_pauli_y_s9_4():
    mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    _assert_reconstructs(mat)

def test_deconstruct_hadamard_s9_5():
    mat = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
    _assert_reconstructs(mat)

def test_deconstruct_general_unitary_s9_6():
    mat = np.array([[0.6 + 0.2j, 0.3 - 0.5j], [-0.4 + 0.1j, 0.7 + 0.3j]], dtype=complex)
    q, _ = np.linalg.qr(mat)
    _assert_reconstructs(q)

def test_deconstruct_returns_expected_angles_for_known_rotation_s9_7():
    phi1 = math.pi / 2
    mat = _zyz_matrix(0.0, phi1, 0.0)
    phi0, phi1_out, phi2 = cirq.linalg.deconstruct_single_qubit_matrix_into_angles(mat)
    assert abs(abs(phi1_out) - phi1) < 1e-08
    _assert_reconstructs(mat)

def test_deconstruct_offdiagonal_zero_phase_s9_8():
    mat = np.array([[1j, 0], [0, 1]], dtype=complex)
    _assert_reconstructs(mat)

def test_deconstruct_bottom_left_zero_s9_9():
    mat = np.array([[1, 0], [0, 1j]], dtype=complex)
    _assert_reconstructs(mat)

# === Segment 10 ===
import numpy as np
import pytest
import cirq
from cirq.linalg.decompositions import KakDecomposition, axis_angle

def test_kak_decomposition_str_s10_1():
    before0 = cirq.unitary(cirq.X)
    before1 = cirq.unitary(cirq.Y)
    after0 = cirq.unitary(cirq.Z)
    after1 = cirq.unitary(cirq.H)
    kak = KakDecomposition(global_phase=1j, single_qubit_operations_before=(before0, before1), interaction_coefficients=(0.25, -0.5, 0.75), single_qubit_operations_after=(after0, after1))
    result = str(kak)
    xx = 0.25 * 4 / np.pi
    yy = -0.5 * 4 / np.pi
    zz = 0.75 * 4 / np.pi
    assert f'{xx:.3g}, {yy:.3g}, {zz:.3g}' in result
    assert f'({axis_angle(before0)})' in result
    assert f'({axis_angle(before1)})' in result
    assert f'({axis_angle(after0)})' in result
    assert f'({axis_angle(after1)})' in result
    assert result.startswith('KAK {')
    assert result.endswith('}')

def test_kak_decomposition_str_default_identity_s10_2():
    kak = KakDecomposition(interaction_coefficients=(0, 0, 0))
    result = str(kak)
    assert 'xyz*(4/π): 0, 0, 0' in result
    identity_aa = axis_angle(np.eye(2, dtype=np.complex64))
    assert f'({identity_aa})' in result
    assert result.startswith('KAK {')
    assert result.endswith('}')

# === Segment 11 ===
import numpy as np
import pytest
import cirq

def test_axis_angle_decomposition_unnormalized_axis_raises_s11_1():
    with pytest.raises(ValueError, match='Axis vector must be normalized.'):
        cirq.AxisAngleDecomposition(angle=0.5, axis=(1.0, 1.0, 0.0), global_phase=1.0)

def test_axis_angle_decomposition_normalized_axis_ok_s11_2():
    decomp = cirq.AxisAngleDecomposition(angle=0.5, axis=(0.0, 0.0, 1.0), global_phase=1.0)
    assert np.isclose(np.linalg.norm(decomp.axis, 2), 1, atol=1e-08)
    assert decomp.angle == 0.5
    assert decomp.global_phase == 1.0

# === Segment 12 ===
import numpy as np
import pytest
import cirq

def test_unitary_eig_raises_for_non_normal_matrix_s12_1():
    non_normal = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=np.complex128)
    assert not cirq.is_normal(non_normal)
    with pytest.raises(ValueError, match='Input must correspond to a normal matrix'):
        cirq.unitary_eig(non_normal, check_preconditions=True)

def test_unitary_eig_skips_check_when_preconditions_disabled_s12_2():
    non_normal = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=np.complex128)
    eigvals, V = cirq.unitary_eig(non_normal, check_preconditions=False)
    assert eigvals.shape == (2,)
    assert V.shape == (2, 2)

def test_unitary_eig_returns_eigendecomposition_for_normal_matrix_s12_3():
    normal = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.complex128)
    eigvals, V = cirq.unitary_eig(normal, check_preconditions=True)
    np.testing.assert_allclose(sorted(eigvals.real), [1.0, 3.0], atol=1e-08)
    np.testing.assert_allclose(eigvals.imag, [0.0, 0.0], atol=1e-08)
    np.testing.assert_allclose(V @ V.conj().T, np.eye(2), atol=1e-08)
    reconstructed = V @ np.diag(eigvals) @ V.conj().T
    np.testing.assert_allclose(reconstructed, normal, atol=1e-08)

# === Segment 13 ===
import numpy as np
import cirq

def test_kak_decomposition_repr_executes_missing_lines_s13_1():
    before0 = np.array([[0, 1], [1, 0]], dtype=np.complex64)
    before1 = np.array([[1, 0], [0, -1]], dtype=np.complex64)
    after0 = np.array([[1, 0], [0, 1j]], dtype=np.complex64)
    after1 = np.array([[0, -1j], [1j, 0]], dtype=np.complex64)
    kak = cirq.KakDecomposition(global_phase=0.5j, single_qubit_operations_before=(before0, before1), interaction_coefficients=(0.1, 0.2, 0.3), single_qubit_operations_after=(after0, after1))
    result = repr(kak)
    assert isinstance(result, str)
    assert result.startswith('cirq.KakDecomposition(')
    assert 'interaction_coefficients=(0.1, 0.2, 0.3)' in result
    assert 'global_phase=0.5j' in result
    assert 'single_qubit_operations_before=(' in result
    assert 'single_qubit_operations_after=(' in result
    restored = eval(result, {'cirq': cirq, 'np': np})
    assert restored == kak
    assert np.allclose(restored.single_qubit_operations_before[0], before0)
    assert np.allclose(restored.single_qubit_operations_before[1], before1)
    assert np.allclose(restored.single_qubit_operations_after[0], after0)
    assert np.allclose(restored.single_qubit_operations_after[1], after1)
    assert restored.global_phase == 0.5j
    assert restored.interaction_coefficients == (0.1, 0.2, 0.3)

def test_kak_decomposition_repr_default_operations_s13_2():
    kak = cirq.KakDecomposition(interaction_coefficients=(0.0, 0.0, 0.0))
    result = repr(kak)
    assert isinstance(result, str)
    assert 'cirq.KakDecomposition(' in result
    restored = eval(result, {'cirq': cirq, 'np': np})
    assert restored == kak

# === Segment 14 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions, transformations

def test_extract_right_diag_swap_s14_1():
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)
    d = decompositions.extract_right_diag(swap)
    assert d.shape == (4, 4)
    assert np.allclose(d, np.diag(np.diagonal(d)))
    assert np.allclose(d @ d.conj().T, np.eye(4))
    diag = np.diagonal(d)
    assert np.isclose(diag[0], 1)
    assert np.isclose(diag[3], 1)
    assert np.isclose(diag[1], diag[2])
    assert np.isclose(np.abs(diag[1]), 1)

def test_extract_right_diag_identity_s14_2():
    d = decompositions.extract_right_diag(np.eye(4, dtype=np.complex128))
    assert np.allclose(d, np.diag(np.diagonal(d)))
    assert np.allclose(d @ d.conj().T, np.eye(4))
    diag = np.diagonal(d)
    assert np.isclose(diag[0], 1)
    assert np.isclose(diag[3], 1)
    assert np.isclose(diag[1], diag[2])

def test_extract_right_diag_cnot_s14_3():
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)
    d = decompositions.extract_right_diag(cnot)
    assert np.allclose(d, np.diag(np.diagonal(d)))
    assert np.allclose(d @ d.conj().T, np.eye(4))
    diag = np.diagonal(d)
    assert np.isclose(diag[0], 1)
    assert np.isclose(diag[3], 1)
    assert np.isclose(diag[1], diag[2])

def test_extract_right_diag_random_special_unitary_s14_4():
    rng = np.random.default_rng(1234)
    a = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q, r = np.linalg.qr(a)
    d_phase = np.diagonal(r)
    d_phase = d_phase / np.abs(d_phase)
    u = q * d_phase
    u = u / np.linalg.det(u) ** 0.25
    d = decompositions.extract_right_diag(u)
    assert np.allclose(d, np.diag(np.diagonal(d)))
    assert np.allclose(d @ d.conj().T, np.eye(4))
    diag = np.diagonal(d)
    assert np.isclose(diag[0], 1)
    assert np.isclose(diag[3], 1)
    assert np.isclose(diag[1], diag[2])
    assert np.isclose(np.abs(diag[1]), 1)

# === Segment 15 ===
import numpy as np
import pytest
import cirq

def test_axis_angle_decomposition_repr_s15_1():
    decomp = cirq.AxisAngleDecomposition(angle=0.5, axis=(0.0, 0.0, 1.0), global_phase=1j)
    result = repr(decomp)
    assert result == f'cirq.AxisAngleDecomposition(angle={decomp.angle!r}, axis={decomp.axis!r}, global_phase={decomp.global_phase!r})'
    reconstructed = eval(result, {'cirq': cirq})
    assert reconstructed == decomp
    assert reconstructed.angle == decomp.angle
    assert reconstructed.axis == decomp.axis
    assert reconstructed.global_phase == decomp.global_phase

def test_axis_angle_decomposition_repr_unnormalized_axis_raises_s15_2():
    with pytest.raises(ValueError, match='Axis vector must be normalized'):
        cirq.AxisAngleDecomposition(angle=0.5, axis=(0.0, 0.0, 2.0), global_phase=1.0)

# === Segment 16 ===
import numpy as np
import pytest
import cirq

def test_kak_decomposition_decompose_executes_lines_s16_1():
    """Executes KakDecomposition._decompose_ (lines 504-507)."""
    a = cirq.LineQubit(0)
    b = cirq.LineQubit(1)
    before = (np.array([[0, 1], [1, 0]], dtype=np.complex64), np.array([[1, 0], [0, 1j]], dtype=np.complex64))
    after = (np.array([[1, 0], [0, -1]], dtype=np.complex64), np.array([[1, 1], [1, -1]], dtype=np.complex64) / np.sqrt(2))
    interaction_coefficients = (0.1, 0.2, 0.3)
    global_phase = np.exp(1j * 0.5)
    kak = cirq.linalg.decompositions.KakDecomposition(global_phase=global_phase, single_qubit_operations_before=before, interaction_coefficients=interaction_coefficients, single_qubit_operations_after=after)
    ops = kak._decompose_((a, b))
    assert len(ops) == 8
    assert isinstance(ops[0], cirq.Operation)
    assert isinstance(ops[0].gate, cirq.GlobalPhaseGate)
    assert np.isclose(ops[0].gate.coefficient, global_phase)
    assert isinstance(ops[1], cirq.Operation)
    assert isinstance(ops[1].gate, cirq.MatrixGate)
    assert ops[1].qubits == (a,)
    assert np.allclose(cirq.unitary(ops[1]), before[0])
    assert isinstance(ops[2], cirq.Operation)
    assert isinstance(ops[2].gate, cirq.MatrixGate)
    assert ops[2].qubits == (b,)
    assert np.allclose(cirq.unitary(ops[2]), before[1])
    assert isinstance(ops[6], cirq.Operation)
    assert isinstance(ops[6].gate, cirq.MatrixGate)
    assert ops[6].qubits == (a,)
    assert np.allclose(cirq.unitary(ops[6]), after[0])
    assert isinstance(ops[7], cirq.Operation)
    assert isinstance(ops[7].gate, cirq.MatrixGate)
    assert ops[7].qubits == (b,)
    assert np.allclose(cirq.unitary(ops[7]), after[1])
    for op in ops[3:6]:
        assert op.qubits == (a, b)
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(cirq.unitary(circuit), cirq.unitary(kak), atol=1e-05)

def test_kak_decomposition_decompose_defaults_s16_2():
    """Executes _decompose_ with default single-qubit operations (identity)."""
    a = cirq.LineQubit(0)
    b = cirq.LineQubit(1)
    kak = cirq.linalg.decompositions.KakDecomposition(interaction_coefficients=(0.0, 0.0, 0.0))
    ops = kak._decompose_((a, b))
    assert len(ops) == 8
    for op in ops[3:6]:
        assert np.allclose(cirq.unitary(op), np.eye(4), atol=1e-06)
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(cirq.unitary(circuit), np.eye(4), atol=1e-06)

# === Segment 17 ===
import numpy as np
import pytest
import cirq
from cirq.linalg.decompositions import KakDecomposition

def test_kak_decomposition_has_unitary_s17_1():
    decomp = KakDecomposition(global_phase=1.0, single_qubit_operations_before=(np.eye(2, dtype=np.complex64), np.eye(2, dtype=np.complex64)), interaction_coefficients=(0.1, 0.2, 0.3), single_qubit_operations_after=(np.eye(2, dtype=np.complex64), np.eye(2, dtype=np.complex64)))
    assert decomp._has_unitary_() is True
    assert cirq.has_unitary(decomp) is True
    u = cirq.unitary(decomp)
    assert u.shape == (4, 4)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(4), atol=1e-06)

def test_kak_decomposition_has_unitary_from_kak_decomposition_s17_2():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CNOT(q0, q1)
    decomp = cirq.kak_decomposition(op)
    assert isinstance(decomp, KakDecomposition)
    assert decomp._has_unitary_() is True
    assert cirq.has_unitary(decomp) is True

# === Segment 18 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions

def test_num_cnots_required_invalid_shape_s18_1():
    with pytest.raises(ValueError, match='Expected unitary of shape'):
        decompositions.num_cnots_required(np.eye(2))
    with pytest.raises(ValueError, match='Expected unitary of shape'):
        decompositions.num_cnots_required(np.eye(8))

def test_num_cnots_required_zero_s18_2():
    h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    u = np.kron(h, h)
    assert decompositions.num_cnots_required(u) == 0
    assert decompositions.num_cnots_required(np.eye(4, dtype=complex)) == 0

def test_num_cnots_required_one_s18_3():
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    assert decompositions.num_cnots_required(cnot) == 1

def test_num_cnots_required_two_s18_4():
    cphase = np.diag([1, 1, 1, 1j]).astype(complex)
    assert decompositions.num_cnots_required(cphase) == 2

def test_num_cnots_required_three_s18_5():
    rng = np.random.RandomState(1234)
    m = rng.randn(4, 4) + 1j * rng.randn(4, 4)
    q, r = np.linalg.qr(m)
    d = np.diag(r)
    ph = d / np.abs(d)
    u = q * ph
    assert decompositions.num_cnots_required(u) == 3

# === Segment 19 ===
import numpy as np
import pytest
import cirq

def test_kron_factor_4x4_to_2x2s_negative_global_phase_s19_1():
    a = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    b = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    g = -1.0 + 0j
    matrix = g * np.kron(a, b)
    factor, f1, f2 = cirq.linalg.decompositions.kron_factor_4x4_to_2x2s(matrix)
    assert np.allclose(matrix, factor * np.kron(f1, f2))
    assert np.real(factor) >= 0
    assert np.allclose(np.linalg.det(f1), 1)
    assert np.allclose(np.linalg.det(f2), 1)

def test_kron_factor_4x4_to_2x2s_negative_phase_identity_like_s19_2():
    a = np.eye(2, dtype=np.complex128)
    b = np.array([[0, 1j], [1j, 0]], dtype=np.complex128)
    g = -2.0 + 0j
    matrix = g * np.kron(a, b)
    factor, f1, f2 = cirq.linalg.decompositions.kron_factor_4x4_to_2x2s(matrix)
    assert np.allclose(matrix, factor * np.kron(f1, f2))
    assert np.real(factor) >= 0
    assert np.allclose(np.linalg.det(f1), 1)
    assert np.allclose(np.linalg.det(f2), 1)

# === Segment 20 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions

def test_kak_canonicalize_vector_x_quarter_pi_negative_z_s20_1():
    triggered = False
    for x in np.linspace(0, np.pi, 41):
        for y in np.linspace(0, np.pi, 41):
            for z in np.linspace(-np.pi, np.pi, 41):
                result = decompositions.kak_canonicalize_vector(x, y, z)
                x2, y2, z2 = result.interaction_coefficients
                assert 0 <= abs(z2) <= y2 + 1e-09
                assert y2 <= x2 + 1e-09
                assert x2 <= np.pi / 4 + 1e-09
                if x2 > np.pi / 4 - 1e-09:
                    assert z2 >= -1e-09
                if abs(x2 - np.pi / 4) < 1e-09:
                    triggered = True
    assert triggered

def test_kak_canonicalize_vector_branch_directly_s20_2(monkeypatch):
    result = decompositions.kak_canonicalize_vector(np.pi / 4, 0, -np.pi / 4)
    x2, y2, z2 = result.interaction_coefficients
    assert abs(x2 - np.pi / 4) < 1e-09
    assert z2 >= -1e-09
    assert 0 <= abs(z2) <= y2 + 1e-09
    assert y2 <= x2 + 1e-09

def test_kak_canonicalize_vector_roundtrip_equivalence_s20_3():
    for x in np.linspace(-np.pi, np.pi, 17):
        for y in np.linspace(-np.pi, np.pi, 17):
            for z in np.linspace(-np.pi, np.pi, 17):
                result = decompositions.kak_canonicalize_vector(x, y, z)
                x2, y2, z2 = result.interaction_coefficients
                assert 0 <= abs(z2) <= y2 + 1e-09
                assert y2 <= x2 + 1e-09
                assert x2 <= np.pi / 4 + 1e-09
                if x2 > np.pi / 4 - 1e-09:
                    assert z2 >= -1e-09

# === Segment 21 ===
import numpy as np
import pytest
from cirq.linalg import decompositions

def test_so4_to_magic_su2s_valid_matrix_with_preconditions_s21_1():
    mat = np.eye(4)
    a, b = decompositions.so4_to_magic_su2s(mat, check_preconditions=True)
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)
    assert np.allclose(np.linalg.det(a), 1, atol=1e-08)
    assert np.allclose(np.linalg.det(b), 1, atol=1e-08)
    assert np.allclose(a @ a.conj().T, np.eye(2), atol=1e-08)
    assert np.allclose(b @ b.conj().T, np.eye(2), atol=1e-08)
    magic = decompositions.MAGIC
    magic_conj_t = decompositions.MAGIC_CONJ_T
    reconstructed = magic.conj().T @ np.kron(a, b) @ magic
    assert np.allclose(reconstructed, mat, atol=1e-08)

def test_so4_to_magic_su2s_valid_rotation_with_preconditions_s21_2():
    theta = 0.3
    mat = np.array([[np.cos(theta), -np.sin(theta), 0, 0], [np.sin(theta), np.cos(theta), 0, 0], [0, 0, np.cos(theta), -np.sin(theta)], [0, 0, np.sin(theta), np.cos(theta)]])
    a, b = decompositions.so4_to_magic_su2s(mat, check_preconditions=True)
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)
    assert np.allclose(np.linalg.det(a), 1, atol=1e-08)
    assert np.allclose(np.linalg.det(b), 1, atol=1e-08)
    magic = decompositions.MAGIC
    reconstructed = magic.conj().T @ np.kron(a, b) @ magic
    assert np.allclose(reconstructed, mat, atol=1e-08)

def test_so4_to_magic_su2s_invalid_matrix_raises_s21_3():
    mat = np.zeros((4, 4))
    with pytest.raises(ValueError, match='special orthogonal'):
        decompositions.so4_to_magic_su2s(mat, check_preconditions=True)
