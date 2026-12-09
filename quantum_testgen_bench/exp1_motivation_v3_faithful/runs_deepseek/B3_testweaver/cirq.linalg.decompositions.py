# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.linalg.decompositions import kak_canonicalize_vector, KakDecomposition
from cirq.linalg import combinators

def _interaction_matrix(x, y, z):
    """exp(i*(x*XX + y*YY + z*ZZ)) as a 4x4 matrix."""
    xx = np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.X))
    yy = np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.Y))
    zz = np.kron(cirq.unitary(cirq.Z), cirq.unitary(cirq.Z))
    return cirq.unitary(cirq.MatrixGate(_expm_herm(1j * (x * xx + y * yy + z * zz))))

def _expm_herm(m):
    vals, vecs = np.linalg.eig(m)
    return vecs @ np.diag(np.exp(vals)) @ np.linalg.inv(vecs)

def _decomp_matrix(d: KakDecomposition):
    a0, a1 = d.single_qubit_operations_after
    b0, b1 = d.single_qubit_operations_before
    x, y, z = d.interaction_coefficients
    xx = np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.X))
    yy = np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.Y))
    zz = np.kron(cirq.unitary(cirq.Z), cirq.unitary(cirq.Z))
    inter = _expm_herm(1j * (x * xx + y * yy + z * zz))
    left = np.kron(cirq.unitary(a1), cirq.unitary(a0))
    right = np.kron(cirq.unitary(b1), cirq.unitary(b0))
    return d.global_phase * left @ inter @ right

def _assert_canonical(d: KakDecomposition, atol=1e-06):
    x, y, z = d.interaction_coefficients
    assert abs(z) <= y + atol
    assert y <= x + atol
    assert x <= np.pi / 4 + atol
    if abs(x - np.pi / 4) < atol:
        assert z >= -atol

@pytest.mark.parametrize('x,y,z', [(0.0, 0.0, 0.0), (0.1, 0.2, 0.3), (0.5, 0.4, 0.3), (np.pi / 4, np.pi / 4, np.pi / 4), (-0.3, 0.2, -0.1), (1.0, -0.5, 0.25), (np.pi / 2, 0.0, 0.0), (0.0, np.pi / 2, 0.0), (0.0, 0.0, np.pi / 2), (2.0, 1.0, 0.5), (-2.0, -1.0, -0.5)])
def test_kak_canonicalize_vector_canonical_form_s0_1(x, y, z):
    d = kak_canonicalize_vector(x, y, z)
    _assert_canonical(d)

@pytest.mark.parametrize('x,y,z', [(0.0, 0.0, 0.0), (0.1, 0.2, 0.3), (0.5, 0.4, 0.3), (np.pi / 4, np.pi / 4, np.pi / 4), (-0.3, 0.2, -0.1), (1.0, -0.5, 0.25), (np.pi / 2, 0.0, 0.0), (0.0, np.pi / 2, 0.0), (0.0, 0.0, np.pi / 2), (2.0, 1.0, 0.5), (-2.0, -1.0, -0.5)])
def test_kak_canonicalize_vector_preserves_unitary_s0_2(x, y, z):
    d = kak_canonicalize_vector(x, y, z)
    expected = _interaction_matrix(x, y, z)
    actual = _decomp_matrix(d)
    np.testing.assert_allclose(actual, expected, atol=1e-06)

def test_kak_canonicalize_vector_returns_kak_decomposition_s0_3():
    d = kak_canonicalize_vector(0.1, 0.2, 0.3)
    assert isinstance(d, KakDecomposition)
    assert len(d.single_qubit_operations_after) == 2
    assert len(d.single_qubit_operations_before) == 2
    assert len(d.interaction_coefficients) == 3

def test_kak_canonicalize_vector_x_equals_pi_over_4_forces_z_nonnegative_s0_4():
    d = kak_canonicalize_vector(np.pi / 4, 0.0, -0.1)
    x, y, z = d.interaction_coefficients
    if abs(x - np.pi / 4) < 1e-06:
        assert z >= -1e-06

def test_kak_canonicalize_vector_atol_parameter_s0_5():
    d = kak_canonicalize_vector(np.pi / 4, 0.0, -0.1, atol=0.001)
    _assert_canonical(d, atol=0.001)

def test_kak_canonicalize_vector_ordering_s0_6():
    for x, y, z in [(0.3, 0.2, 0.1), (0.1, 0.3, 0.2), (0.2, 0.1, 0.3)]:
        d = kak_canonicalize_vector(x, y, z)
        cx, cy, cz = d.interaction_coefficients
        assert abs(cz) <= cy + 1e-06
        assert cy <= cx + 1e-06

def test_kak_canonicalize_vector_global_phase_is_unit_magnitude_s0_7():
    d = kak_canonicalize_vector(0.1, 0.2, 0.3)
    assert abs(abs(d.global_phase) - 1.0) < 1e-06

# === Segment 1 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import kak_vector

def test_kak_vector_identity_s1_1():
    result = kak_vector(np.eye(4))
    np.testing.assert_allclose(result, np.zeros(3), atol=1e-08)

def test_kak_vector_cz_s1_2():
    cz = np.diag([1, 1, 1, -1]).astype(np.complex128)
    result = kak_vector(cz)
    np.testing.assert_allclose(result * 4 / np.pi, [1, 0, 0], atol=1e-06)

def test_kak_vector_iswap_s1_3():
    iswap = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)
    result = kak_vector(iswap)
    np.testing.assert_allclose(result * 4 / np.pi, [1, 1, 0], atol=1e-06)

def test_kak_vector_batch_s1_4():
    cz = np.diag([1, 1, 1, -1]).astype(np.complex128)
    iswap = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)
    unitaries = np.stack([cz, iswap])
    result = kak_vector(unitaries)
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result * 4 / np.pi, [[1, 0, 0], [1, 1, 0]], atol=1e-06)

def test_kak_vector_empty_s1_5():
    result = kak_vector(np.zeros((0, 4, 4), dtype=np.complex128))
    assert result.shape == (0, 3)

def test_kak_vector_invalid_shape_s1_6():
    with pytest.raises(ValueError, match='Expected input unitary'):
        kak_vector(np.eye(3))

def test_kak_vector_negative_atol_s1_7():
    with pytest.raises(ValueError, match='atol must be positive'):
        kak_vector(np.eye(4), atol=-1.0)

def test_kak_vector_non_unitary_s1_8():
    with pytest.raises(ValueError, match='unitary'):
        kak_vector(np.ones((4, 4), dtype=np.complex128))

def test_kak_vector_skip_preconditions_s1_9():
    result = kak_vector(np.eye(4) * 2, check_preconditions=False)
    assert result.shape == (3,)

def test_kak_vector_ordering_s1_10():
    rng = np.random.default_rng(1234)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, _ = np.linalg.qr(a)
    result = kak_vector(q)
    kx, ky, kz = result
    assert 0 <= abs(kz) <= ky + 1e-08
    assert ky <= kx + 1e-08
    assert kx <= np.pi / 4 + 1e-08
    if abs(kx - np.pi / 4) < 1e-08:
        assert kz >= -1e-08

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from cirq.linalg.decompositions import scatter_plot_normalized_kak_interaction_coefficients
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits import mplot3d

def test_scatter_plot_returns_axes3d_s2_1():
    a, b = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit(cirq.CZ(a, b) ** 0.5)]
    ax = scatter_plot_normalized_kak_interaction_coefficients(circuits)
    assert isinstance(ax, mplot3d.axes3d.Axes3D)
    plt.close('all')

def test_scatter_plot_with_provided_ax_s2_2():
    a, b = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit(cirq.CZ(a, b) ** 0.5)]
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    result = scatter_plot_normalized_kak_interaction_coefficients(circuits, ax=ax)
    assert result is ax
    plt.close('all')

def test_scatter_plot_include_frame_false_s2_3():
    a, b = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit(cirq.CZ(a, b) ** 0.5)]
    ax = scatter_plot_normalized_kak_interaction_coefficients(circuits, include_frame=False)
    assert isinstance(ax, mplot3d.axes3d.Axes3D)
    plt.close('all')

def test_scatter_plot_with_unitary_matrices_s2_4():
    a, b = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CZ)
    ax = scatter_plot_normalized_kak_interaction_coefficients([u])
    assert isinstance(ax, mplot3d.axes3d.Axes3D)
    plt.close('all')

def test_scatter_plot_with_kak_decomposition_s2_5():
    a, b = cirq.LineQubit.range(2)
    kak = cirq.kak_decomposition(cirq.unitary(cirq.CZ))
    ax = scatter_plot_normalized_kak_interaction_coefficients([kak])
    assert isinstance(ax, mplot3d.axes3d.Axes3D)
    plt.close('all')

def test_scatter_plot_with_gates_s2_6():
    a, b = cirq.LineQubit.range(2)
    ax = scatter_plot_normalized_kak_interaction_coefficients([cirq.CZ, cirq.ISWAP])
    assert isinstance(ax, mplot3d.axes3d.Axes3D)
    plt.close('all')

def test_scatter_plot_empty_interactions_s2_7():
    ax = scatter_plot_normalized_kak_interaction_coefficients([])
    assert isinstance(ax, mplot3d.axes3d.Axes3D)
    plt.close('all')

def test_scatter_plot_kwargs_forwarded_s2_8():
    a, b = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit(cirq.CZ(a, b) ** 0.5)]
    ax = scatter_plot_normalized_kak_interaction_coefficients(circuits, c='blue', s=2, label='test')
    assert isinstance(ax, mplot3d.axes3d.Axes3D)
    plt.close('all')

def test_scatter_plot_multiple_points_s2_9():
    a, b = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit(cirq.CZ(a, b) ** 0.5), cirq.Circuit(cirq.ISWAP(a, b)), cirq.Circuit(cirq.SWAP(a, b))]
    ax = scatter_plot_normalized_kak_interaction_coefficients(circuits)
    assert isinstance(ax, mplot3d.axes3d.Axes3D)
    plt.close('all')

# === Segment 3 ===
import math
import numpy as np
import pytest
import cirq
from cirq.linalg.decompositions import axis_angle, AxisAngleDecomposition
from cirq.linalg import predicates

def _unitary_from_axis_angle(axis, angle, global_phase=1.0):
    """Build a 2x2 unitary from axis-angle representation."""
    axis = np.asarray(axis, dtype=float)
    n = np.linalg.norm(axis)
    if n > 1e-12:
        axis = axis / n
    x, y, z = axis
    c = math.cos(angle / 2)
    s = math.sin(angle / 2)
    u = np.array([[c - 1j * z * s, -1j * (x - 1j * y) * s], [-1j * (x + 1j * y) * s, c + 1j * z * s]])
    return global_phase * u

def _assert_equivalent(u, decomp, atol=1e-06):
    """Check that decomp reconstructs u up to global phase."""
    reconstructed = _unitary_from_axis_angle(decomp.axis, decomp.angle, decomp.global_phase)
    assert cirq.allclose_up_to_global_phase(u, reconstructed, atol=atol)

def test_axis_angle_identity_s3_1():
    u = np.eye(2, dtype=complex)
    result = axis_angle(u)
    assert isinstance(result, AxisAngleDecomposition)
    assert abs(result.angle) < 1e-06
    _assert_equivalent(u, result)

def test_axis_angle_x_rotation_s3_2():
    angle = math.pi / 3
    u = _unitary_from_axis_angle((1, 0, 0), angle)
    result = axis_angle(u)
    _assert_equivalent(u, result)
    assert abs(abs(result.axis[0]) - 1) < 1e-06

def test_axis_angle_y_rotation_s3_3():
    angle = math.pi / 4
    u = _unitary_from_axis_angle((0, 1, 0), angle)
    result = axis_angle(u)
    _assert_equivalent(u, result)
    assert abs(abs(result.axis[1]) - 1) < 1e-06

def test_axis_angle_z_rotation_s3_4():
    angle = math.pi / 2
    u = _unitary_from_axis_angle((0, 0, 1), angle)
    result = axis_angle(u)
    _assert_equivalent(u, result)
    assert abs(abs(result.axis[2]) - 1) < 1e-06

def test_axis_angle_arbitrary_axis_s3_5():
    axis = (1.0, 2.0, 3.0)
    angle = 1.234
    u = _unitary_from_axis_angle(axis, angle)
    result = axis_angle(u)
    _assert_equivalent(u, result)

def test_axis_angle_with_global_phase_s3_6():
    axis = (1.0, -1.0, 0.5)
    angle = 0.7
    phase = np.exp(1j * 0.9)
    u = _unitary_from_axis_angle(axis, angle, global_phase=phase)
    result = axis_angle(u)
    _assert_equivalent(u, result)

def test_axis_angle_returns_axis_angle_decomposition_s3_7():
    u = _unitary_from_axis_angle((1, 1, 1), 0.5)
    result = axis_angle(u)
    assert isinstance(result, AxisAngleDecomposition)
    assert len(result.axis) == 3
    assert isinstance(result.angle, float)
    assert isinstance(result.global_phase, complex)

def test_axis_angle_axis_is_normalized_s3_8():
    u = _unitary_from_axis_angle((1, 2, 3), 1.0)
    result = axis_angle(u)
    n = math.sqrt(sum((c * c for c in result.axis)))
    assert abs(n - 1.0) < 1e-06

def test_axis_angle_angle_in_range_s3_9():
    u = _unitary_from_axis_angle((1, 0, 1), 2.5)
    result = axis_angle(u)
    assert -1e-06 <= result.angle <= math.pi + 1e-06

def test_axis_angle_global_phase_unit_modulus_s3_10():
    u = _unitary_from_axis_angle((0.5, 0.5, 0.5), 1.1)
    result = axis_angle(u)
    assert abs(abs(result.global_phase) - 1.0) < 1e-06

def test_axis_angle_2pi_rotation_s3_11():
    u = _unitary_from_axis_angle((1, 0, 0), 2 * math.pi)
    result = axis_angle(u)
    _assert_equivalent(u, result)

def test_axis_angle_pi_rotation_s3_12():
    u = _unitary_from_axis_angle((0, 0, 1), math.pi)
    result = axis_angle(u)
    _assert_equivalent(u, result)

def test_axis_angle_asserts_shape_s3_13():
    with pytest.raises(AssertionError):
        axis_angle(np.eye(3, dtype=complex))

def test_axis_angle_asserts_unitary_s3_14():
    bad = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=complex)
    with pytest.raises(AssertionError):
        axis_angle(bad)

def test_axis_angle_known_pauli_x_s3_15():
    u = np.array([[0, 1], [1, 0]], dtype=complex)
    result = axis_angle(u)
    _assert_equivalent(u, result)
    assert abs(abs(result.axis[0]) - 1) < 1e-06
    assert abs(abs(result.angle) - math.pi) < 1e-06

def test_axis_angle_known_pauli_y_s3_16():
    u = np.array([[0, -1j], [1j, 0]], dtype=complex)
    result = axis_angle(u)
    _assert_equivalent(u, result)
    assert abs(abs(result.axis[1]) - 1) < 1e-06

def test_axis_angle_known_pauli_z_s3_17():
    u = np.array([[1, 0], [0, -1]], dtype=complex)
    result = axis_angle(u)
    _assert_equivalent(u, result)
    assert abs(abs(result.axis[2]) - 1) < 1e-06

def test_axis_angle_small_angle_singularity_s3_18():
    u = _unitary_from_axis_angle((1, 1, 1), 1e-10)
    result = axis_angle(u)
    assert abs(result.angle) < 1e-06
    assert result.axis == (1, 0, 0)

def test_axis_angle_roundtrip_multiple_s3_19():
    rng = np.random.default_rng(12345)
    for _ in range(20):
        axis = rng.normal(size=3)
        if np.linalg.norm(axis) < 1e-06:
            continue
        angle = rng.uniform(0, 2 * math.pi)
        phase = np.exp(1j * rng.uniform(0, 2 * math.pi))
        u = _unitary_from_axis_angle(axis, angle, global_phase=phase)
        result = axis_angle(u)
        _assert_equivalent(u, result, atol=1e-05)

# === Segment 4 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import kron_factor_4x4_to_2x2s

def _random_unitary_2x2(rng):
    """Generate a random 2x2 unitary matrix."""
    z = (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph

def test_kron_factor_4x4_to_2x2s_identity_s4_1():
    matrix = np.eye(4, dtype=np.complex128)
    g, f1, f2 = kron_factor_4x4_to_2x2s(matrix)
    assert np.isclose(abs(g), 1.0)
    assert np.allclose(g * np.kron(f1, f2), matrix)
    assert np.isclose(np.linalg.det(f1), 1.0)
    assert np.isclose(np.linalg.det(f2), 1.0)

def test_kron_factor_4x4_to_2x2s_known_product_s4_2():
    a = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    b = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    matrix = np.kron(a, b)
    g, f1, f2 = kron_factor_4x4_to_2x2s(matrix)
    assert np.allclose(g * np.kron(f1, f2), matrix)
    assert np.isclose(np.linalg.det(f1), 1.0)
    assert np.isclose(np.linalg.det(f2), 1.0)

def test_kron_factor_4x4_to_2x2s_random_unitaries_s4_3():
    rng = np.random.default_rng(1234)
    for _ in range(10):
        a = _random_unitary_2x2(rng)
        b = _random_unitary_2x2(rng)
        matrix = np.kron(a, b)
        g, f1, f2 = kron_factor_4x4_to_2x2s(matrix)
        assert np.allclose(g * np.kron(f1, f2), matrix, rtol=1e-05, atol=1e-08)
        assert np.isclose(np.linalg.det(f1), 1.0, atol=1e-06)
        assert np.isclose(np.linalg.det(f2), 1.0, atol=1e-06)

def test_kron_factor_4x4_to_2x2s_global_phase_s4_4():
    a = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    b = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    phase = np.exp(1j * 0.7)
    matrix = phase * np.kron(a, b)
    g, f1, f2 = kron_factor_4x4_to_2x2s(matrix)
    assert np.allclose(g * np.kron(f1, f2), matrix)
    assert np.isclose(np.linalg.det(f1), 1.0)
    assert np.isclose(np.linalg.det(f2), 1.0)

def test_kron_factor_4x4_to_2x2s_invalid_matrix_raises_s4_5():
    matrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1j]], dtype=np.complex128)
    with pytest.raises(ValueError):
        kron_factor_4x4_to_2x2s(matrix)

def test_kron_factor_4x4_to_2x2s_returns_unit_determinant_factors_s4_6():
    rng = np.random.default_rng(42)
    a = _random_unitary_2x2(rng)
    b = _random_unitary_2x2(rng)
    matrix = np.kron(a, b)
    g, f1, f2 = kron_factor_4x4_to_2x2s(matrix)
    assert f1.shape == (2, 2)
    assert f2.shape == (2, 2)
    assert np.isclose(np.linalg.det(f1), 1.0, atol=1e-06)
    assert np.isclose(np.linalg.det(f2), 1.0, atol=1e-06)
    assert np.isclose(abs(g), 1.0, atol=1e-06)

# === Segment 5 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import num_cnots_required

def test_num_cnots_required_identity_s5_1():
    u = np.eye(4, dtype=complex)
    assert num_cnots_required(u) == 0

def test_num_cnots_required_negative_identity_s5_2():
    u = -np.eye(4, dtype=complex)
    assert num_cnots_required(u) == 0

def test_num_cnots_required_cnot_s5_3():
    u = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    assert num_cnots_required(u) == 1

def test_num_cnots_required_cz_s5_4():
    u = np.diag([1, 1, 1, -1]).astype(complex)
    assert num_cnots_required(u) == 1

def test_num_cnots_required_swap_s5_5():
    u = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    assert num_cnots_required(u) == 3

def test_num_cnots_required_iswap_s5_6():
    u = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=complex)
    assert num_cnots_required(u) == 2

def test_num_cnots_required_generic_s5_7():
    rng = np.random.RandomState(0)
    a = rng.randn(4, 4) + 1j * rng.randn(4, 4)
    q, _ = np.linalg.qr(a)
    assert num_cnots_required(q) == 3

def test_num_cnots_required_invalid_shape_s5_8():
    with pytest.raises(ValueError):
        num_cnots_required(np.eye(2, dtype=complex))
    with pytest.raises(ValueError):
        num_cnots_required(np.eye(8, dtype=complex))

def test_num_cnots_required_atol_s5_9():
    u = np.eye(4, dtype=complex)
    u[0, 0] += 1e-06
    assert num_cnots_required(u, atol=0.001) == 0

# === Segment 6 ===
import cmath
import math
import numpy as np
import pytest
from cirq.linalg.decompositions import deconstruct_single_qubit_matrix_into_angles

def _z(angle: float) -> np.ndarray:
    return np.array([[cmath.exp(-1j * angle / 2), 0], [0, cmath.exp(1j * angle / 2)]])

def _y(angle: float) -> np.ndarray:
    c = math.cos(angle / 2)
    s = math.sin(angle / 2)
    return np.array([[c, -s], [s, c]])

def _reconstruct(phi0: float, phi1: float, phi2: float) -> np.ndarray:
    return _z(phi2) @ _y(phi1) @ _z(phi0)

def _assert_unitaries_equal_up_to_global_phase(a: np.ndarray, b: np.ndarray, atol: float=1e-08) -> None:
    idx = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    if abs(b[idx]) < 1e-12:
        np.testing.assert_allclose(a, b, atol=atol)
        return
    phase = a[idx] / b[idx]
    np.testing.assert_allclose(a, phase * b, atol=atol)

def test_identity_s6_1():
    mat = np.eye(2, dtype=complex)
    phi0, phi1, phi2 = deconstruct_single_qubit_matrix_into_angles(mat)
    _assert_unitaries_equal_up_to_global_phase(mat, _reconstruct(phi0, phi1, phi2))

def test_pauli_z_s6_2():
    mat = np.array([[1, 0], [0, -1]], dtype=complex)
    phi0, phi1, phi2 = deconstruct_single_qubit_matrix_into_angles(mat)
    _assert_unitaries_equal_up_to_global_phase(mat, _reconstruct(phi0, phi1, phi2))

def test_pauli_y_s6_3():
    mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    phi0, phi1, phi2 = deconstruct_single_qubit_matrix_into_angles(mat)
    _assert_unitaries_equal_up_to_global_phase(mat, _reconstruct(phi0, phi1, phi2))

def test_pauli_x_s6_4():
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    phi0, phi1, phi2 = deconstruct_single_qubit_matrix_into_angles(mat)
    _assert_unitaries_equal_up_to_global_phase(mat, _reconstruct(phi0, phi1, phi2))

def test_hadamard_s6_5():
    mat = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
    phi0, phi1, phi2 = deconstruct_single_qubit_matrix_into_angles(mat)
    _assert_unitaries_equal_up_to_global_phase(mat, _reconstruct(phi0, phi1, phi2))

def test_arbitrary_unitary_s6_6():
    theta = 0.7
    phi = 1.3
    lam = 2.1
    c = math.cos(theta / 2)
    s = math.sin(theta / 2)
    mat = np.array([[c, -cmath.exp(1j * lam) * s], [cmath.exp(1j * phi) * s, cmath.exp(1j * (phi + lam)) * c]], dtype=complex)
    phi0, phi1, phi2 = deconstruct_single_qubit_matrix_into_angles(mat)
    _assert_unitaries_equal_up_to_global_phase(mat, _reconstruct(phi0, phi1, phi2))

def test_rotation_around_y_s6_7():
    angle = 0.9
    mat = _y(angle)
    phi0, phi1, phi2 = deconstruct_single_qubit_matrix_into_angles(mat)
    _assert_unitaries_equal_up_to_global_phase(mat, _reconstruct(phi0, phi1, phi2))

def test_rotation_around_z_s6_8():
    angle = 1.1
    mat = _z(angle)
    phi0, phi1, phi2 = deconstruct_single_qubit_matrix_into_angles(mat)
    _assert_unitaries_equal_up_to_global_phase(mat, _reconstruct(phi0, phi1, phi2))

def test_global_phase_invariance_s6_9():
    mat = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
    phased = cmath.exp(1j * 0.4) * mat
    phi0, phi1, phi2 = deconstruct_single_qubit_matrix_into_angles(phased)
    _assert_unitaries_equal_up_to_global_phase(mat, _reconstruct(phi0, phi1, phi2))

def test_returns_three_floats_s6_10():
    mat = np.eye(2, dtype=complex)
    result = deconstruct_single_qubit_matrix_into_angles(mat)
    assert isinstance(result, tuple)
    assert len(result) == 3
    for v in result:
        assert isinstance(v, float)

def test_rotation_angle_range_s6_11():
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    _, phi1, _ = deconstruct_single_qubit_matrix_into_angles(mat)
    assert 0.0 <= phi1 <= math.pi + 1e-09

def test_roundtrip_random_unitaries_s6_12():
    rng = np.random.default_rng(1234)
    for _ in range(20):
        z = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
        q, r = np.linalg.qr(z)
        d = np.diagonal(r)
        ph = d / np.abs(d)
        q = q * ph
        phi0, phi1, phi2 = deconstruct_single_qubit_matrix_into_angles(q)
        _assert_unitaries_equal_up_to_global_phase(q, _reconstruct(phi0, phi1, phi2))

# === Segment 7 ===
import numpy as np
import pytest
import cirq
from cirq.linalg.decompositions import KakDecomposition
from cirq import value

def _make_kak(interaction_coefficients, before, after):
    return KakDecomposition(interaction_coefficients=interaction_coefficients, single_qubit_operations_before=before, single_qubit_operations_after=after)

def _unitary(gate):
    return cirq.unitary(gate)

def test_kak_decomposition_str_basic_s7_1():
    before = (_unitary(cirq.I), _unitary(cirq.I))
    after = (_unitary(cirq.I), _unitary(cirq.I))
    kak = _make_kak((0.0, 0.0, 0.0), before, after)
    s = str(kak)
    assert s.startswith('KAK {')
    assert s.endswith('}')
    assert 'xyz*(4/π): 0, 0, 0' in s
    assert 'before:' in s
    assert 'after:' in s

def test_kak_decomposition_str_interaction_coefficients_s7_2():
    coeffs = (np.pi / 4, np.pi / 2, np.pi)
    kak = _make_kak(coeffs, (_unitary(cirq.I), _unitary(cirq.I)), (_unitary(cirq.I), _unitary(cirq.I)))
    s = str(kak)
    assert 'xyz*(4/π): 1, 2, 4' in s

def test_kak_decomposition_str_formatting_3g_s7_3():
    coeffs = (0.0001234, 0.0, 0.0)
    kak = _make_kak(coeffs, (_unitary(cirq.I), _unitary(cirq.I)), (_unitary(cirq.I), _unitary(cirq.I)))
    s = str(kak)
    expected = f'{0.0001234 * 4 / np.pi:.3g}'
    assert f'xyz*(4/π): {expected}, 0, 0' in s

def test_kak_decomposition_str_contains_axis_angles_s7_4():
    before = (_unitary(cirq.X), _unitary(cirq.Y))
    after = (_unitary(cirq.Z), _unitary(cirq.H))
    kak = _make_kak((0.1, 0.2, 0.3), before, after)
    s = str(kak)
    for gate in before + after:
        aa = cirq.axis_angle(gate)
        assert str(aa) in s

def test_kak_decomposition_str_multiline_structure_s7_5():
    kak = _make_kak((0.0, 0.0, 0.0), (_unitary(cirq.I), _unitary(cirq.I)), (_unitary(cirq.I), _unitary(cirq.I)))
    lines = str(kak).split('\n')
    assert lines[0] == 'KAK {'
    assert lines[-1] == '}'
    assert lines[1].startswith('    xyz*(4/π):')
    assert lines[2].startswith('    before:')
    assert lines[3].startswith('    after:')

def test_kak_decomposition_str_tensor_product_symbol_s7_6():
    kak = _make_kak((0.0, 0.0, 0.0), (_unitary(cirq.I), _unitary(cirq.I)), (_unitary(cirq.I), _unitary(cirq.I)))
    s = str(kak)
    assert '⊗' in s
    assert s.count('⊗') == 2

# === Segment 8 ===
import cirq
from cirq.linalg.decompositions import KakDecomposition
import numpy as np

def test_kak_decomposition_repr_basic_s8_1():
    before = (cirq.I, cirq.X)
    after = (cirq.Y, cirq.Z)
    coeffs = (0.1, 0.2, 0.3)
    phase = 0.5
    kak = KakDecomposition(interaction_coefficients=coeffs, single_qubit_operations_before=before, single_qubit_operations_after=after, global_phase=phase)
    repr_str = repr(kak)
    assert repr_str.startswith('cirq.KakDecomposition(\n')
    assert 'interaction_coefficients=(0.1, 0.2, 0.3)' in repr_str
    assert 'single_qubit_operations_before=(' in repr_str
    assert 'single_qubit_operations_after=(' in repr_str
    assert 'global_phase=0.5' in repr_str
    assert 'cirq.I' in repr_str
    assert 'cirq.X' in repr_str
    assert 'cirq.Y' in repr_str
    assert 'cirq.Z' in repr_str
    evaluated = eval(repr_str, {'cirq': cirq})
    assert isinstance(evaluated, KakDecomposition)
    assert evaluated.interaction_coefficients == coeffs
    assert evaluated.single_qubit_operations_before == before
    assert evaluated.single_qubit_operations_after == after
    assert evaluated.global_phase == phase

def test_kak_decomposition_repr_with_numpy_arrays_s8_2():
    before = (np.array([[1, 0], [0, 1]]), np.array([[0, 1], [1, 0]]))
    after = (np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]]))
    coeffs = (0.0, 0.0, 0.0)
    phase = 0.0
    kak = KakDecomposition(interaction_coefficients=coeffs, single_qubit_operations_before=before, single_qubit_operations_after=after, global_phase=phase)
    repr_str = repr(kak)
    assert 'array' in repr_str
    assert 'interaction_coefficients=(0.0, 0.0, 0.0)' in repr_str
    assert 'global_phase=0.0' in repr_str
    evaluated = eval(repr_str, {'cirq': cirq, 'np': np, 'numpy': np})
    assert isinstance(evaluated, KakDecomposition)
    assert evaluated.interaction_coefficients == coeffs
    assert np.allclose(evaluated.single_qubit_operations_before[0], before[0])
    assert np.allclose(evaluated.single_qubit_operations_before[1], before[1])
    assert np.allclose(evaluated.single_qubit_operations_after[0], after[0])
    assert np.allclose(evaluated.single_qubit_operations_after[1], after[1])
    assert evaluated.global_phase == phase

def test_kak_decomposition_repr_with_complex_phase_s8_3():
    before = (cirq.I, cirq.I)
    after = (cirq.I, cirq.I)
    coeffs = (0.5, 0.5, 0.5)
    phase = 1j
    kak = KakDecomposition(interaction_coefficients=coeffs, single_qubit_operations_before=before, single_qubit_operations_after=after, global_phase=phase)
    repr_str = repr(kak)
    assert 'global_phase=1j' in repr_str
    assert 'interaction_coefficients=(0.5, 0.5, 0.5)' in repr_str
    evaluated = eval(repr_str, {'cirq': cirq})
    assert evaluated.global_phase == phase
    assert evaluated.interaction_coefficients == coeffs

# === Segment 9 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import extract_right_diag

def _random_unitary(n: int, rng: np.random.Generator) -> np.ndarray:
    m = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(m)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph

def test_extract_right_diag_returns_diagonal_unitary_s9_1():
    rng = np.random.default_rng(1234)
    u = _random_unitary(4, rng)
    d = extract_right_diag(u)
    assert d.shape == (4, 4)
    off = d - np.diag(np.diagonal(d))
    assert np.allclose(off, 0)
    assert np.allclose(d @ d.conj().T, np.eye(4), atol=1e-08)
    assert np.isclose(d[0, 0], 1)
    assert np.isclose(d[3, 3], 1)
    assert np.isclose(d[1, 1], d[2, 2])

def test_extract_right_diag_identity_s9_2():
    u = np.eye(4, dtype=complex)
    d = extract_right_diag(u)
    assert np.allclose(d, np.eye(4))

def test_extract_right_diag_diagonal_input_s9_3():
    phases = np.array([1, 1j, -1, -1j], dtype=complex)
    u = np.diag(phases)
    d = extract_right_diag(u)
    assert d.shape == (4, 4)
    assert np.allclose(d @ d.conj().T, np.eye(4), atol=1e-08)
    assert np.isclose(d[0, 0], 1)
    assert np.isclose(d[3, 3], 1)

def test_extract_right_diag_phase_is_unit_modulus_s9_4():
    rng = np.random.default_rng(42)
    u = _random_unitary(4, rng)
    d = extract_right_diag(u)
    f = d[1, 1]
    assert np.isclose(np.abs(f), 1.0, atol=1e-08)

def test_extract_right_diag_does_not_mutate_input_s9_5():
    rng = np.random.default_rng(7)
    u = _random_unitary(4, rng)
    u_copy = u.copy()
    extract_right_diag(u)
    assert np.allclose(u, u_copy)

# === Segment 10 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import unitary_eig

def test_unitary_eig_hermitian_s10_1():
    m = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.complex128)
    eigvals, v = unitary_eig(m)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(2), atol=1e-08)
    reconstructed = v @ np.diag(eigvals) @ v.conj().T
    np.testing.assert_allclose(reconstructed, m, atol=1e-08)
    np.testing.assert_allclose(eigvals.imag, 0.0, atol=1e-08)

def test_unitary_eig_unitary_s10_2():
    theta = 0.3
    m = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.complex128)
    eigvals, v = unitary_eig(m)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(2), atol=1e-08)
    reconstructed = v @ np.diag(eigvals) @ v.conj().T
    np.testing.assert_allclose(reconstructed, m, atol=1e-08)
    np.testing.assert_allclose(np.abs(eigvals), 1.0, atol=1e-08)

def test_unitary_eig_normal_non_unitary_s10_3():
    m = np.diag([1.0, 2.0, 3.0]).astype(np.complex128)
    eigvals, v = unitary_eig(m)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(3), atol=1e-08)
    reconstructed = v @ np.diag(eigvals) @ v.conj().T
    np.testing.assert_allclose(reconstructed, m, atol=1e-08)
    np.testing.assert_allclose(sorted(eigvals.real), [1.0, 2.0, 3.0], atol=1e-08)

def test_unitary_eig_non_normal_raises_s10_4():
    m = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match='normal'):
        unitary_eig(m)

def test_unitary_eig_non_normal_no_check_s10_5():
    m = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    eigvals, v = unitary_eig(m, check_preconditions=False)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(2), atol=1e-08)
    assert eigvals.shape == (2,)

def test_unitary_eig_identity_s10_6():
    m = np.eye(4, dtype=np.complex128)
    eigvals, v = unitary_eig(m)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(4), atol=1e-08)
    np.testing.assert_allclose(eigvals, np.ones(4), atol=1e-08)

def test_unitary_eig_degenerate_eigenvalues_s10_7():
    m = 2.0 * np.eye(3, dtype=np.complex128)
    eigvals, v = unitary_eig(m)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(3), atol=1e-08)
    np.testing.assert_allclose(eigvals, 2.0 * np.ones(3), atol=1e-08)

def test_unitary_eig_1x1_s10_8():
    m = np.array([[3.0 + 4j]], dtype=np.complex128)
    eigvals, v = unitary_eig(m)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(1), atol=1e-08)
    np.testing.assert_allclose(eigvals, [3.0 + 4j], atol=1e-08)

def test_unitary_eig_atol_parameter_s10_9():
    m = np.diag([1.0, 2.0]).astype(np.complex128)
    eigvals, v = unitary_eig(m, atol=1e-08)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(2), atol=1e-08)
    reconstructed = v @ np.diag(eigvals) @ v.conj().T
    np.testing.assert_allclose(reconstructed, m, atol=1e-08)

# === Segment 11 ===
import numpy as np
import pytest
import cirq
from cirq.linalg.decompositions import KakDecomposition

def _make_kak_s11(global_phase=0.0, interaction_coefficients=(0.1, 0.2, 0.3), before=None, after=None):
    if before is None:
        before = (cirq.unitary(cirq.I), cirq.unitary(cirq.I))
    if after is None:
        after = (cirq.unitary(cirq.I), cirq.unitary(cirq.I))
    return KakDecomposition(global_phase=global_phase, single_qubit_operations_before=before, interaction_coefficients=interaction_coefficients, single_qubit_operations_after=after)

def test_value_equality_values_structure_s11_1():
    kak = _make_kak_s11()
    values = kak._value_equality_values_()
    assert isinstance(values, tuple)
    assert len(values) == 4
    global_phase, coeffs, before, after = values
    assert global_phase == 0.0
    assert coeffs == (0.1, 0.2, 0.3)
    assert isinstance(before, tuple)
    assert isinstance(after, tuple)
    for op in before:
        assert isinstance(op, tuple)
        for entry in op:
            assert isinstance(entry, float)
    for op in after:
        assert isinstance(op, tuple)
        for entry in op:
            assert isinstance(entry, float)

def test_value_equality_values_equal_for_equal_decompositions_s11_2():
    a = _make_kak_s11()
    b = _make_kak_s11()
    assert a._value_equality_values_() == b._value_equality_values_()
    assert a == b

def test_value_equality_values_differ_on_global_phase_s11_3():
    a = _make_kak_s11(global_phase=0.0)
    b = _make_kak_s11(global_phase=0.5)
    assert a._value_equality_values_() != b._value_equality_values_()
    assert a != b

def test_value_equality_values_differ_on_interaction_coefficients_s11_4():
    a = _make_kak_s11(interaction_coefficients=(0.1, 0.2, 0.3))
    b = _make_kak_s11(interaction_coefficients=(0.1, 0.2, 0.4))
    assert a._value_equality_values_() != b._value_equality_values_()
    assert a != b

def test_value_equality_values_differ_on_before_operations_s11_5():
    x = cirq.unitary(cirq.X)
    a = _make_kak_s11(before=(cirq.unitary(cirq.I), cirq.unitary(cirq.I)))
    b = _make_kak_s11(before=(x, cirq.unitary(cirq.I)))
    assert a._value_equality_values_() != b._value_equality_values_()
    assert a != b

def test_value_equality_values_differ_on_after_operations_s11_6():
    x = cirq.unitary(cirq.X)
    a = _make_kak_s11(after=(cirq.unitary(cirq.I), cirq.unitary(cirq.I)))
    b = _make_kak_s11(after=(x, cirq.unitary(cirq.I)))
    assert a._value_equality_values_() != b._value_equality_values_()
    assert a != b

def test_value_equality_values_flattening_is_consistent_s11_7():
    m1 = np.array(cirq.unitary(cirq.H), dtype=np.complex128)
    m2 = np.array(cirq.unitary(cirq.H), dtype=np.complex128)
    a = _make_kak_s11(before=(m1, m1), after=(m1, m1))
    b = _make_kak_s11(before=(m2, m2), after=(m2, m2))
    assert a._value_equality_values_() == b._value_equality_values_()
    assert a == b

def test_value_equality_values_hashable_s11_8():
    kak = _make_kak_s11()
    values = kak._value_equality_values_()
    assert hash(values) == hash(kak._value_equality_values_())
    assert hash(kak) == hash(_make_kak_s11())

# === Segment 12 ===
import pytest
import cirq
from cirq.linalg.decompositions import KakDecomposition

def test_kak_decomposition_has_unitary_returns_true_s12_1():
    """KakDecomposition._has_unitary_ should always return True."""
    decomp = KakDecomposition(global_phase=0.0, single_qubit_operations_before=(cirq.I, cirq.I), interaction_coefficients=(0.0, 0.0, 0.0), single_qubit_operations_after=(cirq.I, cirq.I))
    assert decomp._has_unitary_() is True

def test_kak_decomposition_has_unitary_is_bool_s12_2():
    """The return value must be a bool, not just truthy."""
    decomp = KakDecomposition(global_phase=0.0, single_qubit_operations_before=(cirq.I, cirq.I), interaction_coefficients=(0.0, 0.0, 0.0), single_qubit_operations_after=(cirq.I, cirq.I))
    result = decomp._has_unitary_()
    assert isinstance(result, bool)
    assert result is True

def test_kak_decomposition_has_unitary_with_nonzero_values_s12_3():
    """Non-trivial parameters should still yield True."""
    decomp = KakDecomposition(global_phase=0.5, single_qubit_operations_before=(cirq.X, cirq.Y), interaction_coefficients=(0.1, 0.2, 0.3), single_qubit_operations_after=(cirq.Z, cirq.H))
    assert decomp._has_unitary_() is True

def test_kak_decomposition_has_unitary_consistent_across_calls_s12_4():
    """Repeated calls should consistently return True."""
    decomp = KakDecomposition(global_phase=0.0, single_qubit_operations_before=(cirq.I, cirq.I), interaction_coefficients=(0.0, 0.0, 0.0), single_qubit_operations_after=(cirq.I, cirq.I))
    for _ in range(5):
        assert decomp._has_unitary_() is True

def test_kak_decomposition_has_unitary_via_protocol_s12_5():
    """cirq.has_unitary should also report True for a KakDecomposition."""
    decomp = KakDecomposition(global_phase=0.0, single_qubit_operations_before=(cirq.I, cirq.I), interaction_coefficients=(0.0, 0.0, 0.0), single_qubit_operations_after=(cirq.I, cirq.I))
    assert cirq.has_unitary(decomp) is True

# === Segment 13 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import so4_to_magic_su2s

def test_so4_to_magic_su2s_precondition_check_s13_1():
    """Exercise the precondition check at line 236 of so4_to_magic_su2s.

    Line 236 is:
        if mat.shape != (4, 4) or not predicates.is_special_orthogonal(mat, atol=atol, rtol=rtol):

    It is only reached when ``check_preconditions`` is True (the default).
    Existing tests either pass ``check_preconditions=False`` (as kak_decomposition
    does internally) or never call this function, so the line is never executed.
    """
    mat = np.eye(4)
    a, b = so4_to_magic_su2s(mat)
    assert isinstance(a, np.ndarray)
    assert isinstance(b, np.ndarray)
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)
    with pytest.raises(ValueError):
        so4_to_magic_su2s(np.eye(3))
    with pytest.raises(ValueError):
        so4_to_magic_su2s(np.zeros((4, 4)))
    a2, b2 = so4_to_magic_su2s(mat, check_preconditions=False)
    assert a2.shape == (2, 2)
    assert b2.shape == (2, 2)

# === Segment 14 ===
import pytest
from cirq.linalg.decompositions import AxisAngleDecomposition

def test_axis_angle_decomposition_init_raises_for_non_normalized_axis_s14_1():
    with pytest.raises(ValueError, match='Axis vector must be normalized.'):
        AxisAngleDecomposition(angle=0.5, axis=(1.0, 1.0, 0.0), global_phase=1.0)
    with pytest.raises(ValueError, match='Axis vector must be normalized.'):
        AxisAngleDecomposition(angle=0.0, axis=(0.0, 0.0, 0.0), global_phase=1.0)

# === Segment 15 ===
import numpy as np
from cirq.linalg.decompositions import AxisAngleDecomposition

def test_canonicalize_angle_modulo_4pi_s15_1():
    """Test that canonicalize reduces angles >= 2π modulo 4π."""
    decomp = AxisAngleDecomposition(angle=5 * np.pi, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    result = decomp.canonicalize()
    assert isinstance(result, AxisAngleDecomposition)
    assert np.isclose(abs(result.angle), np.pi, atol=1e-08)
    decomp2 = AxisAngleDecomposition(angle=9 * np.pi, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    result2 = decomp2.canonicalize()
    assert isinstance(result2, AxisAngleDecomposition)
    assert np.isclose(abs(result2.angle), np.pi, atol=1e-08)

# === Segment 16 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import AxisAngleDecomposition

def test_canonicalize_reduces_angle_greater_than_pi_s16_1():
    """Test that canonicalize executes the `angle -= np.pi * 2` branch.

    To reach line 300 (`angle -= np.pi * 2`), we need:
      1. x + y + z >= 0 (so the axis is not negated, which would flip the angle)
      2. abs(angle) < 2*pi (so the modulo branch is skipped)
      3. angle > pi + atol (so the second while loop body executes)
    """
    angle = 4.0
    axis = (1.0, 0.0, 0.0)
    global_phase = 1.0
    decomp = AxisAngleDecomposition(angle=angle, axis=axis, global_phase=global_phase)
    result = decomp.canonicalize()
    expected_angle = angle - 2 * np.pi
    expected_phase = -global_phase
    assert np.isclose(result.angle, expected_angle)
    assert np.allclose(result.axis, axis)
    assert np.isclose(result.global_phase, expected_phase)
    assert -np.pi < result.angle <= np.pi

def test_canonicalize_reduces_angle_greater_than_pi_with_negative_axis_sum_s16_2():
    """Same branch, but with a negative axis sum so the axis is flipped first.

    With axis sum < 0, the code negates the axis and the angle before the
    while loops.  We pick angle = -4.0 so that after negation it becomes
    +4.0, which then triggers the `angle -= np.pi * 2` branch.
    """
    angle = -4.0
    axis = (-1.0, 0.0, 0.0)
    global_phase = 1.0
    decomp = AxisAngleDecomposition(angle=angle, axis=axis, global_phase=global_phase)
    result = decomp.canonicalize()
    expected_angle = 4.0 - 2 * np.pi
    expected_axis = (1.0, 0.0, 0.0)
    expected_phase = -global_phase
    assert np.isclose(result.angle, expected_angle)
    assert np.allclose(result.axis, expected_axis)
    assert np.isclose(result.global_phase, expected_phase)
    assert -np.pi < result.angle <= np.pi

# === Segment 17 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import AxisAngleDecomposition

def test_axis_angle_decomposition_value_equality_values_s17_1():
    decomp = AxisAngleDecomposition(angle=0.5, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    values = decomp._value_equality_values_()
    assert values is not None
    decomp2 = AxisAngleDecomposition(angle=0.5, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    assert decomp == decomp2
    decomp3 = AxisAngleDecomposition(angle=0.7, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    assert decomp != decomp3

# === Segment 18 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import AxisAngleDecomposition

def test_axis_angle_decomposition_unitary_s18_1():
    """Test that AxisAngleDecomposition._unitary_ returns the correct rotation matrix.

    This test exercises line 310 (`x, y, z = self.axis`) by constructing
    AxisAngleDecomposition instances and invoking their `_unitary_` method.
    """
    decomp = AxisAngleDecomposition(angle=np.pi / 2, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    u = decomp._unitary_()
    expected = np.array([[1 / np.sqrt(2), -1j / np.sqrt(2)], [-1j / np.sqrt(2), 1 / np.sqrt(2)]])
    np.testing.assert_allclose(u, expected, atol=1e-08)
    decomp = AxisAngleDecomposition(angle=np.pi, axis=(0.0, 0.0, 1.0), global_phase=1j)
    u = decomp._unitary_()
    expected = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(u, expected, atol=1e-08)
    axis = (1 / np.sqrt(2), 1 / np.sqrt(2), 0.0)
    decomp = AxisAngleDecomposition(angle=np.pi / 2, axis=axis, global_phase=1.0)
    u = decomp._unitary_()
    X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]])
    expected = 1 / np.sqrt(2) * np.eye(2) - 1j * 0.5 * (X + Y)
    np.testing.assert_allclose(u, expected, atol=1e-08)
    decomp = AxisAngleDecomposition(angle=0.0, axis=(0.0, 0.0, 1.0), global_phase=1j)
    u = decomp._unitary_()
    np.testing.assert_allclose(u, 1j * np.eye(2), atol=1e-08)

# === Segment 19 ===
import importlib
import typing
import cirq
from cirq.linalg import decompositions

def test_type_checking_branch_imports_cirq_s19_1():
    """Execute line 39 (`import cirq`) inside `if TYPE_CHECKING:`.

    At runtime `typing.TYPE_CHECKING` is `False`, so the branch is normally
    skipped.  By temporarily patching `typing.TYPE_CHECKING` to `True` and
    reloading the `cirq.linalg.decompositions` module, the `if TYPE_CHECKING:`
    guard evaluates truthy and the `import cirq` statement on line 39 runs.
    """
    original = typing.TYPE_CHECKING
    try:
        typing.TYPE_CHECKING = True
        importlib.reload(decompositions)
    finally:
        typing.TYPE_CHECKING = original
        importlib.reload(decompositions)

# === Segment 20 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import AxisAngleDecomposition

def test_axis_angle_decomposition_repr_s20_1():
    d = AxisAngleDecomposition(angle=0.5, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    r = repr(d)
    assert r == 'cirq.AxisAngleDecomposition(angle=0.5, axis=(1.0, 0.0, 0.0), global_phase=(1+0j))'

def test_axis_angle_decomposition_repr_complex_phase_s20_2():
    d = AxisAngleDecomposition(angle=np.pi / 4, axis=(0.0, 1.0, 0.0), global_phase=1j)
    r = repr(d)
    assert r == 'cirq.AxisAngleDecomposition(angle=0.7853981633974483, axis=(0.0, 1.0, 0.0), global_phase=1j)'

# === Segment 21 ===
import numpy as np
import cirq
from cirq.linalg.decompositions import scatter_plot_normalized_kak_interaction_coefficients
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits import mplot3d

def test_scatter_plot_with_single_unitary_array_s21_1():
    u = cirq.unitary(cirq.CZ)
    assert isinstance(u, np.ndarray)
    ax = scatter_plot_normalized_kak_interaction_coefficients(u)
    assert isinstance(ax, mplot3d.axes3d.Axes3D)
    plt.close('all')

# === Segment 22 ===
import numpy as np
import pytest
import cirq
from cirq.linalg.decompositions import kak_canonicalize_vector, KakDecomposition

def _expm_herm_s22(m):
    vals, vecs = np.linalg.eig(m)
    return vecs @ np.diag(np.exp(vals)) @ np.linalg.inv(vecs)

def _decomp_matrix_s22(d: KakDecomposition):
    a0, a1 = d.single_qubit_operations_after
    b0, b1 = d.single_qubit_operations_before
    x, y, z = d.interaction_coefficients
    xx = np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.X))
    yy = np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.Y))
    zz = np.kron(cirq.unitary(cirq.Z), cirq.unitary(cirq.Z))
    inter = _expm_herm_s22(1j * (x * xx + y * yy + z * zz))
    left = np.kron(cirq.unitary(a1), cirq.unitary(a0))
    right = np.kron(cirq.unitary(b1), cirq.unitary(b0))
    return d.global_phase * left @ inter @ right

def _interaction_matrix_s22(x, y, z):
    xx = np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.X))
    yy = np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.Y))
    zz = np.kron(cirq.unitary(cirq.Z), cirq.unitary(cirq.Z))
    return cirq.unitary(cirq.MatrixGate(_expm_herm_s22(1j * (x * xx + y * yy + z * zz))))

def _assert_canonical_s22(d: KakDecomposition, atol=1e-06):
    x, y, z = d.interaction_coefficients
    assert abs(z) <= y + atol
    assert y <= x + atol
    assert x <= np.pi / 4 + atol
    if abs(x - np.pi / 4) < atol:
        assert z >= -atol

def test_kak_canonicalize_vector_shift_0_neg1_s22_1():
    """Test that triggers line 753: shift(0, -1)."""
    x, y, z = (np.pi / 4, np.pi / 4, -0.1)
    d = kak_canonicalize_vector(x, y, z)
    _assert_canonical_s22(d)
    expected = _interaction_matrix_s22(x, y, z)
    actual = _decomp_matrix_s22(d)
    np.testing.assert_allclose(actual, expected, atol=1e-06)

# === Segment 23 ===
import numpy as np
import pytest
from cirq.linalg.decompositions import kak_decomposition

def test_kak_decomposition_raises_for_non_4x4_matrix_s23_1():
    """Line 824: passing a non-4x4 ndarray triggers the ValueError."""
    mat = np.eye(2)
    with pytest.raises(ValueError, match='Input must correspond to a 4x4 unitary matrix'):
        kak_decomposition(mat)
