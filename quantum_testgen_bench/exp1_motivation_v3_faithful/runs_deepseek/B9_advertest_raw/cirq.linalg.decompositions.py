# === Segment 0 ===
import math
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_identity_s0_1():
    z, y, x = decompositions.deconstruct_single_qubit_matrix_into_angles(np.eye(2))
    assert np.isclose(z, 0, atol=1e-08)
    assert np.isclose(y, 0, atol=1e-08)
    assert np.isclose(x, 0, atol=1e-08)

def test_deconstruct_single_qubit_matrix_into_angles_returns_floats_s0_2():
    mat = cirq.testing.random_unitary(2, random_state=1234)
    z, y, x = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    assert isinstance(z, float)
    assert isinstance(y, float)
    assert isinstance(x, float)

def test_deconstruct_single_qubit_matrix_into_angles_roundtrip_s0_3():
    mat = cirq.testing.random_unitary(2, random_state=1234)
    z, y, x = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    reconstructed = decompositions._phase_matrix(x) @ decompositions._rotation_matrix(y / 2) @ decompositions._phase_matrix(z)
    assert np.allclose(mat, reconstructed, atol=1e-06)

def test_unitary_eig_identity_s0_4():
    vals, vecs = decompositions.unitary_eig(np.eye(2))
    assert np.allclose(np.sort(np.real(vals)), [1, 1])
    assert np.allclose(vecs @ np.diag(vals) @ vecs.conj().T, np.eye(2))

def test_unitary_eig_non_normal_raises_s0_5():
    mat = np.array([[1.0, 1.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match='normal'):
        decompositions.unitary_eig(mat)

def test_unitary_eig_skip_preconditions_s0_6():
    mat = np.array([[1.0, 1.0], [0.0, 1.0]])
    vals, vecs = decompositions.unitary_eig(mat, check_preconditions=False)
    assert vals.shape == (2,)

def test_map_eigenvalues_identity_s0_7():
    out = decompositions.map_eigenvalues(np.eye(2), lambda v: v * 2)
    assert np.allclose(out, 2 * np.eye(2))

def test_map_eigenvalues_pauli_z_s0_8():
    z = np.diag([1, -1]).astype(complex)
    out = decompositions.map_eigenvalues(z, lambda v: v ** 2)
    assert np.allclose(out, np.eye(2))

def test_kron_factor_4x4_to_2x2s_identity_s0_9():
    g, a, b = decompositions.kron_factor_4x4_to_2x2s(np.eye(4))
    assert np.isclose(abs(g), 1)
    assert np.allclose(np.kron(a, b) * g, np.eye(4))

def test_kron_factor_4x4_to_2x2s_known_s0_10():
    a = np.array([[0, 1], [1, 0]], dtype=complex)
    b = np.array([[1, 0], [0, -1]], dtype=complex)
    mat = np.kron(a, b)
    g, a2, b2 = decompositions.kron_factor_4x4_to_2x2s(mat)
    assert np.allclose(g * np.kron(a2, b2), mat)

def test_kron_factor_4x4_to_2x2s_invalid_s0_11():
    mat = np.eye(4)
    mat[0, 0] = 2
    with pytest.raises(ValueError, match='Invalid 4x4 kronecker product'):
        decompositions.kron_factor_4x4_to_2x2s(mat)

def test_so4_to_magic_su2s_identity_s0_12():
    a, b = decompositions.so4_to_magic_su2s(np.eye(4))
    assert np.allclose(np.kron(a, b), np.eye(4))

def test_so4_to_magic_su2s_invalid_shape_s0_13():
    with pytest.raises(ValueError, match='4x4 special orthogonal'):
        decompositions.so4_to_magic_su2s(np.eye(3))

def test_so4_to_magic_su2s_invalid_not_so_s0_14():
    with pytest.raises(ValueError, match='4x4 special orthogonal'):
        decompositions.so4_to_magic_su2s(2 * np.eye(4))

def test_axis_angle_decomposition_init_not_normalized_s0_15():
    with pytest.raises(ValueError, match='normalized'):
        decompositions.AxisAngleDecomposition(angle=0.5, axis=(1, 1, 0), global_phase=1)

def test_axis_angle_decomposition_unitary_identity_s0_16():
    d = decompositions.AxisAngleDecomposition(angle=0, axis=(1, 0, 0), global_phase=1)
    assert np.allclose(cirq.unitary(d), np.eye(2))

def test_axis_angle_decomposition_canonicalize_s0_17():
    d = decompositions.AxisAngleDecomposition(angle=3 * np.pi, axis=(1, 0, 0), global_phase=1)
    c = d.canonicalize()
    assert -np.pi <= c.angle <= np.pi

def test_axis_angle_decomposition_value_equality_s0_18():
    d1 = decompositions.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1)
    d2 = decompositions.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1)
    assert d1 == d2

def test_axis_angle_decomposition_str_s0_19():
    d = decompositions.AxisAngleDecomposition(angle=np.pi, axis=(1, 0, 0), global_phase=1)
    s = str(d)
    assert 'π' in s

def test_axis_angle_decomposition_repr_s0_20():
    d = decompositions.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1)
    r = repr(d)
    assert 'AxisAngleDecomposition' in r

def test_axis_angle_identity_s0_21():
    d = decompositions.axis_angle(np.eye(2))
    assert np.isclose(d.angle, 0, atol=1e-06)

def test_axis_angle_roundtrip_s0_22():
    mat = cirq.testing.random_unitary(2, random_state=42)
    d = decompositions.axis_angle(mat)
    assert np.allclose(cirq.unitary(d), mat, atol=1e-06)

def test_kak_decomposition_init_defaults_s0_23():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert k.global_phase == 1
    assert np.allclose(k.single_qubit_operations_before[0], np.eye(2))
    assert np.allclose(k.single_qubit_operations_after[1], np.eye(2))

def test_kak_decomposition_unitary_identity_s0_24():
    k = decompositions.KakDecomposition(interaction_coefficients=(0, 0, 0))
    assert np.allclose(cirq.unitary(k), np.eye(4))

def test_kak_decomposition_has_unitary_s0_25():
    k = decompositions.KakDecomposition(interaction_coefficients=(0, 0, 0))
    assert cirq.has_unitary(k)

def test_kak_decomposition_value_equality_s0_26():
    k1 = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    k2 = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert k1 == k2

def test_kak_decomposition_str_s0_27():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    s = str(k)
    assert 'KAK' in s

def test_kak_decomposition_repr_s0_28():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    r = repr(k)
    assert 'KakDecomposition' in r

def test_kak_decomposition_decompose_s0_29():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    q = cirq.LineQubit.range(2)
    ops = cirq.decompose(k.on(*q))
    assert len(ops) > 0

def test_kak_canonicalize_vector_identity_s0_30():
    k = decompositions.kak_canonicalize_vector(0, 0, 0)
    assert np.allclose(k.interaction_coefficients, (0, 0, 0))

def test_kak_canonicalize_vector_roundtrip_s0_31():
    k = decompositions.kak_canonicalize_vector(0.1, 0.2, 0.3)
    assert np.allclose(cirq.unitary(k), cirq.unitary(decompositions.kak_canonicalize_vector(0.1, 0.2, 0.3)))

def test_kak_decomposition_identity_s0_32():
    k = decompositions.kak_decomposition(np.eye(4))
    assert np.allclose(k.interaction_coefficients, (0, 0, 0))

def test_kak_decomposition_roundtrip_s0_33():
    mat = cirq.testing.random_unitary(4, random_state=123)
    k = decompositions.kak_decomposition(mat)
    assert np.allclose(cirq.unitary(k), mat, atol=1e-06)

def test_kak_decomposition_passthrough_s0_34():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert decompositions.kak_decomposition(k) is k

def test_kak_decomposition_invalid_shape_s0_35():
    with pytest.raises(ValueError, match='4x4 unitary'):
        decompositions.kak_decomposition(np.eye(3))

def test_kak_decomposition_invalid_not_unitary_s0_36():
    with pytest.raises(ValueError, match='4x4 unitary'):
        decompositions.kak_decomposition(2 * np.eye(4))

def test_kak_vector_empty_s0_37():
    out = decompositions.kak_vector(np.zeros((0, 4, 4), dtype=complex))
    assert out.shape == (0, 3)

def test_kak_vector_identity_s0_38():
    out = decompositions.kak_vector(np.eye(4))
    assert np.allclose(out, np.zeros(3))

def test_kak_vector_batch_s0_39():
    mats = np.array([np.eye(4), np.eye(4)])
    out = decompositions.kak_vector(mats)
    assert out.shape == (2, 3)

def test_kak_vector_invalid_shape_s0_40():
    with pytest.raises(ValueError, match='shape'):
        decompositions.kak_vector(np.eye(3))

def test_kak_vector_negative_atol_s0_41():
    with pytest.raises(ValueError, match='atol'):
        decompositions.kak_vector(np.eye(4), atol=-1)

def test_kak_vector_not_unitary_s0_42():
    with pytest.raises(ValueError, match='unitary'):
        decompositions.kak_vector(2 * np.eye(4))

def test_canonicalize_kak_vector_basic_s0_43():
    k = np.array([0.1, 0.2, 0.3])
    out = decompositions._canonicalize_kak_vector(k, atol=1e-08)
    assert out.shape == (3,)

def test_num_cnots_required_identity_s0_44():
    assert decompositions.num_cnots_required(np.eye(4)) == 0

def test_num_cnots_required_invalid_shape_s0_45():
    with pytest.raises(ValueError, match='shape'):
        decompositions.num_cnots_required(np.eye(3))

def test_num_cnots_required_cnot_s0_46():
    cnot = cirq.unitary(cirq.CNOT)
    assert decompositions.num_cnots_required(cnot) == 1

def test_num_cnots_required_swap_s0_47():
    swap = cirq.unitary(cirq.SWAP)
    assert decompositions.num_cnots_required(swap) == 3

def test_gamma_identity_s0_48():
    g = decompositions._gamma(np.eye(4))
    assert g.shape == (4, 4)

def test_extract_right_diag_identity_s0_49():
    d = decompositions.extract_right_diag(np.eye(4))
    assert np.allclose(d, np.eye(4))

def test_extract_right_diag_shape_s0_50():
    d = decompositions.extract_right_diag(np.eye(4))
    assert d.shape == (4, 4)
    assert np.isclose(d[0, 0], 1)
    assert np.isclose(d[3, 3], 1)

def test_scatter_plot_normalized_kak_interaction_coefficients_s0_51():
    import matplotlib
    matplotlib.use('Agg')
    ax = decompositions.scatter_plot_normalized_kak_interaction_coefficients([np.eye(4)])
    assert ax is not None

def test_scatter_plot_normalized_kak_interaction_coefficients_no_frame_s0_52():
    import matplotlib
    matplotlib.use('Agg')
    ax = decompositions.scatter_plot_normalized_kak_interaction_coefficients([np.eye(4)], include_frame=False)
    assert ax is not None

def test_scatter_plot_normalized_kak_interaction_coefficients_empty_s0_53():
    import matplotlib
    matplotlib.use('Agg')
    ax = decompositions.scatter_plot_normalized_kak_interaction_coefficients([])
    assert ax is not None

# === Segment 1 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_magic_matrix_is_unitary_and_normalized_s1_1():
    magic = decompositions.MAGIC
    conj_t = decompositions.MAGIC_CONJ_T
    product = magic @ conj_t
    assert np.allclose(product, np.eye(4), atol=1e-08)

# === Segment 2 ===
import numpy as np
from cirq.linalg import decompositions

def test_rotation_matrix_off_diagonal_signs_s2_1():
    angle = 0.7
    c, s = (np.cos(angle), np.sin(angle))
    expected = np.array([[c, -s], [s, c]])
    result = decompositions._rotation_matrix(angle)
    assert np.allclose(result, expected, atol=1e-12)
    assert np.isclose(result[0, 1], -s, atol=1e-12)
    assert result[0, 1] < 0

# === Segment 3 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_roundtrip_s3_1():
    mat = cirq.unitary(cirq.H)
    z, y, x = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    rz1 = cirq.unitary(cirq.rz(z))
    ry = cirq.unitary(cirq.ry(y))
    rz2 = cirq.unitary(cirq.rz(x))
    reconstructed = rz1 @ ry @ rz2
    overlap = np.trace(reconstructed.conj().T @ mat) / 2
    assert np.isclose(abs(overlap), 1.0, atol=1e-06)

# === Segment 4 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_rotation_angle_s4_1():
    theta = 0.9
    mat = cirq.unitary(cirq.ry(theta))
    z, y, x = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    rz1 = cirq.unitary(cirq.rz(z))
    ry = cirq.unitary(cirq.ry(y))
    rz2 = cirq.unitary(cirq.rz(x))
    reconstructed = rz1 @ ry @ rz2
    overlap = np.trace(reconstructed.conj().T @ mat) / 2
    assert np.isclose(abs(overlap), 1.0, atol=1e-06)
    y_mod = (y + np.pi) % (2 * np.pi) - np.pi
    theta_mod = (theta + np.pi) % (2 * np.pi) - np.pi
    assert np.isclose(abs(y_mod), abs(theta_mod), atol=1e-06)

# === Segment 5 ===
import numpy as np
from cirq.linalg import decompositions

def test_unitary_eig_returns_complex_schur_form_s5_1():
    diag = np.array([1, 1j, -1, -1j], dtype=np.complex128)
    matrix = np.diag(diag)
    vals, vecs = decompositions.unitary_eig(matrix)
    expected = np.sort_complex(diag)
    got = np.sort_complex(vals)
    assert np.allclose(got, expected, atol=1e-08)
    assert np.allclose(matrix @ vecs, vecs @ np.diag(vals), atol=1e-08)

# === Segment 6 ===
import numpy as np
from cirq.linalg.decompositions import AxisAngleDecomposition

def test_canonicalize_angle_exactly_at_negative_pi_boundary_s6_1():
    atol = 0.0
    angle = -np.pi + atol
    axis = (1.0, 0.0, 0.0)
    global_phase = 1.0 + 0j
    decomp = AxisAngleDecomposition(angle=angle, axis=axis, global_phase=global_phase)
    canon = decomp.canonicalize(atol=atol)
    assert np.isclose(canon.angle, np.pi, atol=1e-12)
    assert np.isclose(canon.global_phase, -1.0 + 0j, atol=1e-12)

# === Segment 7 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_axis_angle_decomposition_unitary_uses_negative_half_angle_s7_1():
    angle = 0.7
    axis = (1.0, 0.0, 0.0)
    global_phase = 1.0 + 0j
    decomp = decompositions.AxisAngleDecomposition(angle=angle, axis=axis, global_phase=global_phase)
    u = cirq.unitary(decomp)
    c = np.cos(angle / 2)
    s = np.sin(angle / 2)
    expected = global_phase * np.array([[c, -1j * s], [-1j * s, c]])
    assert np.allclose(u, expected, atol=1e-08)

# === Segment 8 ===
import numpy as np
import cirq
from scipy.linalg import expm

def test_kak_decomposition_unitary_with_nonzero_interaction_s8_1():
    xx = 0.3
    yy = 0.0
    zz = 0.0
    decomp = cirq.KakDecomposition(interaction_coefficients=(xx, yy, zz), single_qubit_operations_before=(np.eye(2, dtype=np.complex128), np.eye(2, dtype=np.complex128)), single_qubit_operations_after=(np.eye(2, dtype=np.complex128), np.eye(2, dtype=np.complex128)), global_phase=1.0)
    actual = cirq.unitary(decomp)
    x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    xx_angle = xx * 4 / np.pi
    yy_angle = yy * 4 / np.pi
    zz_angle = zz * 4 / np.pi
    h = xx_angle / 2 * np.kron(x, x) + yy_angle / 2 * np.kron(y, y) + zz_angle / 2 * np.kron(z, z)
    expected = expm(1j * h)
    assert np.allclose(actual, expected, atol=1e-08), f'Unitary mismatch: max diff = {np.max(np.abs(actual - expected))}'

# === Segment 9 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_right_phase_sign_s9_1():
    theta = 0.9
    mat = cirq.unitary(cirq.ry(theta))
    z, y, x = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    rz1 = cirq.unitary(cirq.rz(z))
    ry = cirq.unitary(cirq.ry(y))
    rz2 = cirq.unitary(cirq.rz(x))
    reconstructed = rz1 @ ry @ rz2
    overlap = np.trace(reconstructed.conj().T @ mat) / 2
    assert np.isclose(abs(overlap), 1.0, atol=1e-06)
    expected_right_phase = np.angle(mat[0, 1] * np.conj(mat[0, 0])) + np.pi
    assert np.isclose(z, expected_right_phase, atol=1e-08)
    mutant_right_phase = np.angle(mat[0, 1] * np.conj(mat[0, 0])) - np.pi
    assert not np.isclose(z, mutant_right_phase, atol=1e-08)

# === Segment 10 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_right_phase_exact_value_s10_1():
    theta = 0.7
    phi = 0.3
    lam = 0.9
    mat = cirq.unitary(cirq.rz(phi)) @ cirq.unitary(cirq.ry(theta)) @ cirq.unitary(cirq.rz(lam))
    z, y, x = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    expected_right_phase = np.angle(mat[0, 1] * np.conj(mat[0, 0])) + np.pi
    reconstructed = cirq.unitary(cirq.rz(z)) @ cirq.unitary(cirq.ry(y)) @ cirq.unitary(cirq.rz(x))
    overlap = np.trace(reconstructed.conj().T @ mat) / 2
    assert np.isclose(abs(overlap), 1.0, atol=1e-06)
    assert np.isclose(z, expected_right_phase, atol=1e-08), f'z={z} expected {expected_right_phase}'
    mutant_right_phase = np.angle(mat[0, 1] * np.conj(mat[0, 0])) + np.pi / 2
    assert not np.isclose(z, mutant_right_phase, atol=1e-08)

# === Segment 11 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_right_phase_plus_pi_s11_1():
    theta = 0.7
    phi = 0.3
    lam = 0.9
    mat = cirq.unitary(cirq.rz(phi)) @ cirq.unitary(cirq.ry(theta)) @ cirq.unitary(cirq.rz(lam))
    z, y, x = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    expected_right_phase = np.angle(mat[0, 1] * np.conj(mat[0, 0])) + np.pi
    reconstructed = cirq.unitary(cirq.rz(z)) @ cirq.unitary(cirq.ry(y)) @ cirq.unitary(cirq.rz(x))
    overlap = np.trace(reconstructed.conj().T @ mat) / 2
    assert np.isclose(abs(overlap), 1.0, atol=1e-06)
    assert np.isclose(z, expected_right_phase, atol=1e-08), f'z={z} expected {expected_right_phase}'
    mutant_right_phase = np.angle(mat[0, 1] * np.conj(mat[0, 0]))
    assert not np.isclose(z, mutant_right_phase, atol=1e-08)

# === Segment 12 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_unitary_eig_returns_complex_schur_for_nonreal_eigenvalues_s12_1():
    eigvals = np.array([1.0, 1j, -1.0, -1j])
    matrix = np.diag(eigvals)
    vals, vecs = decompositions.unitary_eig(matrix)
    assert np.allclose(np.sort_complex(vals), np.sort_complex(eigvals), atol=1e-08), f'vals={vals} expected {eigvals}'
    reconstructed = vecs @ np.diag(vals) @ np.conj(vecs.T)
    assert np.allclose(reconstructed, matrix, atol=1e-08), 'Eigendecomposition does not reconstruct the original matrix.'
    assert not np.allclose(np.imag(vals), 0.0, atol=1e-08), f'Eigenvalues should have nonzero imaginary parts, got {vals}'

# === Segment 13 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_unitary_eig_calls_schur_without_sort_kwarg_s13_1(monkeypatch):
    import scipy.linalg as sla
    recorded = {}
    original_schur = sla.schur

    def spy_schur(a, output='real', lwork=None, overwrite_a=False, overwrite_b=False, check_finite=True, sort=None):
        recorded['output'] = output
        recorded['sort'] = sort
        recorded['sort_passed'] = 'sort' in recorded
        return original_schur(a, output=output, lwork=lwork, overwrite_a=overwrite_a, overwrite_b=overwrite_b, check_finite=check_finite)
    call_kwargs = {}

    def spy_schur2(a, **kwargs):
        call_kwargs.update(kwargs)
        return original_schur(a, **kwargs)
    monkeypatch.setattr(sla, 'schur', spy_schur2)
    matrix = np.diag([1.0, 1j, -1.0, -1j])
    decompositions.unitary_eig(matrix)
    assert 'sort' not in call_kwargs, f'schur was called with unexpected kwargs: {call_kwargs}'
    assert call_kwargs.get('output') == 'complex'

# === Segment 14 ===
import numpy as np
import pytest
from cirq.linalg import decompositions

def test_axis_angle_decomposition_rejects_slightly_unnormalized_axis_s14_1():
    axis = (1.0, 0.0, 1e-05)
    norm = np.linalg.norm(axis, 2)
    assert abs(norm - 1.0) > 1e-08
    assert abs(norm - 1.0) < 0.0001
    with pytest.raises(ValueError, match='Axis vector must be normalized'):
        decompositions.AxisAngleDecomposition(angle=0.5, axis=axis, global_phase=1.0)

# === Segment 15 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_axis_angle_decomposition_unitary_uses_negative_half_angle_s15_1():
    angle = np.pi / 2
    axis = (0.0, 0.0, 1.0)
    decomp = decompositions.AxisAngleDecomposition(angle=angle, axis=axis, global_phase=1.0)
    u = cirq.unitary(decomp)
    expected = np.array([[np.exp(-1j * np.pi / 4), 0.0], [0.0, np.exp(1j * np.pi / 4)]])
    assert np.allclose(u, expected, atol=1e-08), f'Unitary mismatch: got\n{u}\nexpected\n{expected}'
    inverse_expected = np.conj(expected.T)
    assert not np.allclose(u, inverse_expected, atol=1e-08), 'Unitary equals the inverse rotation, indicating the sign of the half-angle in the sine term was flipped.'

# === Segment 16 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_kak_decomposition_interaction_coefficients_scaling_s16_1():
    xx_gate = cirq.XXPowGate(exponent=0.5)
    u = cirq.unitary(xx_gate)
    result = decompositions.kak_decomposition(u)
    coeffs = result.interaction_coefficients
    assert len(coeffs) == 3
    assert np.isclose(abs(coeffs[0]), np.pi / 4, atol=1e-06), f'Expected first interaction coefficient magnitude pi/4, got {coeffs[0]}'
    assert not np.isclose(abs(coeffs[0]), np.pi / 8, atol=1e-06), "First interaction coefficient matches the mutant's halved value."

# === Segment 17 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_kak_decomposition_interaction_coefficients_scaling_mutant_s17_1():
    xx_gate = cirq.XXPowGate(exponent=0.5)
    u = cirq.unitary(xx_gate)
    result = decompositions.kak_decomposition(u)
    coeffs = result.interaction_coefficients
    assert len(coeffs) == 3
    assert np.isclose(abs(coeffs[0]), np.pi / 4, atol=1e-06), f'Expected first interaction coefficient magnitude pi/4, got {coeffs[0]}'
    assert not np.isclose(abs(coeffs[0]), np.pi ** 3 / 2, atol=1e-06), "First interaction coefficient matches the mutant's scaled value."

# === Segment 18 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_kak_decomposition_interaction_coefficients_scaling_exact_s18_1():
    xx_gate = cirq.XXPowGate(exponent=0.5)
    u = cirq.unitary(xx_gate)
    result = decompositions.kak_decomposition(u)
    coeffs = result.interaction_coefficients
    assert len(coeffs) == 3
    assert np.isclose(abs(coeffs[0]), np.pi / 4, atol=1e-06), f'Expected first interaction coefficient magnitude pi/4, got {coeffs[0]}'
    assert not np.isclose(abs(coeffs[0]), np.pi / 8, atol=1e-06), "First interaction coefficient matches the mutant's halved value pi/8."

# === Segment 19 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_rotation_sign_s19_1():
    theta = np.pi / 3
    u = cirq.unitary(cirq.ry(theta))
    assert not np.isclose(u[0, 1], 0)
    z_angle, y_angle, x_angle = decompositions.deconstruct_single_qubit_matrix_into_angles(u)
    rz1 = cirq.unitary(cirq.rz(z_angle))
    ry = cirq.unitary(cirq.ry(y_angle))
    rz2 = cirq.unitary(cirq.rz(x_angle))
    reconstructed = rz1 @ ry @ rz2
    overlap = np.trace(reconstructed.conj().T @ u) / 2
    assert np.isclose(abs(overlap), 1.0, atol=1e-06), f'Reconstruction from deconstruct_single_qubit_matrix_into_angles does not match original unitary. Overlap magnitude = {abs(overlap)}. Angles: z={z_angle}, y={y_angle}, x={x_angle}'

# === Segment 20 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_right_phase_sign_s20_1():
    u = cirq.unitary(cirq.ry(np.pi / 2))
    right_phase, rotation, bottom_phase = decompositions.deconstruct_single_qubit_matrix_into_angles(u)
    expected = np.pi + np.pi
    assert np.isclose(right_phase, expected, atol=1e-06), f'Expected right_phase = {expected}, got {right_phase}. The mutant flips the sign of the added pi.'
    assert not np.isclose(right_phase, 0.0, atol=1e-06), "right_phase matches the mutant's value 0."

# === Segment 21 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_rotation_scale_s21_1():
    theta = np.pi / 3
    u = cirq.unitary(cirq.ry(theta))
    z_angle, y_angle, x_angle = decompositions.deconstruct_single_qubit_matrix_into_angles(u)
    assert np.isclose(abs(y_angle), theta, atol=1e-06), f'Expected |y_angle| = {theta}, got {y_angle}. The mutant drops the factor of 2 in the rotation angle.'
    assert not np.isclose(abs(y_angle), theta / 2, atol=1e-06), f"y_angle matches the mutant's value {theta / 2}."

# === Segment 22 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_axis_angle_canonicalize_boundary_angle_s22_1():
    d = decompositions.AxisAngleDecomposition(angle=-np.pi / 4, axis=(0.0, 0.0, 1.0), global_phase=1.0)
    c = d.canonicalize(atol=0)
    assert np.isclose(c.angle, 7 * np.pi / 4, atol=1e-06), f'Expected canonicalized angle 7*pi/4, got {c.angle}. The mutant fails to shift the boundary angle -pi/4.'
    assert np.isclose(c.global_phase, -1.0, atol=1e-06), f'Expected canonicalized global_phase -1, got {c.global_phase}.'
    assert not np.isclose(c.angle, -np.pi / 4, atol=1e-06), "Canonicalized angle matches the mutant's unshifted value -pi/4."

# === Segment 23 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_axis_angle_canonicalize_axis_component_boundary_s23_1():
    raw = np.array([0.5, -0.9, 0.5])
    axis = tuple(raw / np.linalg.norm(raw))
    d = decompositions.AxisAngleDecomposition(angle=0.0, axis=axis, global_phase=1.0)
    c = d.canonicalize(atol=0)
    assert c.axis[1] > 0, f'Expected axis[1] > 0, got {c.axis[1]}'

# === Segment 24 ===
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_unitary_eig_returns_correct_eigenvectors_s24_1():
    theta = 0.7
    mat = np.array([[np.cos(theta), -np.sin(theta), 0, 0], [np.sin(theta), np.cos(theta), 0, 0], [0, 0, np.exp(1j * 0.3), 0], [0, 0, 0, np.exp(-1j * 0.5)]], dtype=np.complex128)
    vals, vecs = decompositions.unitary_eig(mat, check_preconditions=True)
    for i in range(vecs.shape[1]):
        v = vecs[:, i]
        val = vals[i]
        assert np.allclose(mat @ v, val * v, atol=1e-06), f'Column {i} of returned vecs is not an eigenvector of mat. The mutant returns V.T instead of V.'
    vecs_t = vecs.T
    any_fail = False
    for i in range(vecs_t.shape[1]):
        v = vecs_t[:, i]
        val = vals[i]
        if not np.allclose(mat @ v, val * v, atol=1e-06):
            any_fail = True
            break
    assert any_fail, 'Expected the transpose of the returned vecs to fail the eigenvector equation, but it did not; test cannot distinguish the mutant.'

# === Segment 25 ===
import numpy as np
from cirq.linalg import decompositions

def test_unitary_eig_returns_unconjugated_eigenvectors_s25_1():
    rng = np.random.default_rng(12345)
    A = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    Q, _ = np.linalg.qr(A)
    U = Q
    vals, vecs = decompositions.unitary_eig(U, check_preconditions=True)
    assert not np.allclose(vecs, np.conj(vecs)), 'Test setup error: eigenvectors are real, cannot distinguish mutant.'
    for i in range(vecs.shape[1]):
        v = vecs[:, i]
        val = vals[i]
        assert np.allclose(U @ v, val * v, atol=1e-06), f'Column {i} of returned vecs is not an eigenvector of U. The mutant returns conj(V) instead of V.'
    conj_vecs = np.conj(vecs)
    any_fail = False
    for i in range(conj_vecs.shape[1]):
        v = conj_vecs[:, i]
        val = vals[i]
        if not np.allclose(U @ v, val * v, atol=1e-06):
            any_fail = True
            break
    assert any_fail, 'Expected conj(vecs) to fail the eigenvector equation, but it did not; test cannot distinguish the mutant.'

# === Segment 26 ===
import numpy as np
from cirq.linalg import decompositions

def test_map_eigenvalues_preserves_complex_eigenvalues_s26_1():
    mat = np.diag([1j, -1j, np.exp(1j * 0.7), np.exp(-1j * 1.3)]).astype(np.complex128)
    result = decompositions.map_eigenvalues(mat, lambda x: x)
    assert np.allclose(result, mat, atol=1e-06), f'map_eigenvalues with identity did not reconstruct the matrix. Got:\n{result}\nExpected:\n{mat}'
    assert not np.allclose(result, np.real(mat), atol=1e-06), 'Result matches the real part of the matrix; imaginary parts were dropped.'

# === Segment 27 ===
import numpy as np
from cirq.linalg import decompositions

def test_map_eigenvalues_identity_reconstructs_matrix_s27_1():
    mat = np.array([[1, 2j, 0], [-2j, 1, 0], [0, 0, -1]], dtype=np.complex128)
    result = decompositions.map_eigenvalues(mat, lambda x: x)
    assert np.allclose(result, mat, atol=1e-06), f'map_eigenvalues with identity did not reconstruct the matrix. Got:\n{result}\nExpected:\n{mat}'
    assert not np.allclose(result, np.ones_like(mat), atol=1e-06), 'Result is all ones; the mutant replaced the accumulation with ones.'

# === Segment 28 ===
import cmath
import math
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_phase_offset_s28_1():
    theta = 0.3
    mat = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.complex128)
    right_phase, rotation, bottom_phase = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    z1 = np.diag([1, np.exp(1j * right_phase)])
    y = np.array([[np.cos(rotation / 2), -np.sin(rotation / 2)], [np.sin(rotation / 2), np.cos(rotation / 2)]])
    z2 = np.diag([1, np.exp(1j * bottom_phase)])
    reconstructed = z1 @ y @ z2
    assert np.allclose(reconstructed, mat, atol=1e-06), f'Reconstructed unitary from decomposition does not match original.\nright_phase={right_phase}, rotation={rotation}, bottom_phase={bottom_phase}\nreconstructed=\n{reconstructed}\nmat=\n{mat}'
    expected_right_phase = cmath.phase(mat[0, 1] * np.conj(mat[0, 0])) + math.pi
    assert np.isclose(right_phase, expected_right_phase, atol=1e-06), f'right_phase={right_phase} does not match expected {expected_right_phase}'

# === Segment 29 ===
import numpy as np
import pytest
from cirq.linalg import decompositions

def test_axis_angle_decomposition_rejects_slightly_unnormalized_axis_s29_1():
    axis = (1.0 + 5e-05, 0.0, 0.0)
    norm = np.linalg.norm(axis, 2)
    assert abs(norm - 1) > 1e-08, 'Test setup error: axis must be outside original tolerance.'
    assert abs(norm - 1) < 0.0001, 'Test setup error: axis must be inside mutant tolerance.'
    with pytest.raises(ValueError, match='Axis vector must be normalized'):
        decompositions.AxisAngleDecomposition(angle=0.5, axis=axis, global_phase=1.0)

# === Segment 30 ===
import numpy as np
import pytest
from cirq.linalg import decompositions

def test_axis_angle_decomposition_rejects_axis_just_outside_tight_tolerance_s30_1():
    axis = (1.0 + 5e-10, 0.0, 0.0)
    norm = np.linalg.norm(axis, 2)
    assert abs(norm - 1) < 1e-08, 'Test setup error: axis must be inside original tolerance.'
    assert abs(norm - 1) > 1e-10, 'Test setup error: axis must be outside mutant tolerance.'
    decomp = decompositions.AxisAngleDecomposition(angle=0.5, axis=axis, global_phase=1.0)
    assert decomp.axis == axis
    assert decomp.angle == 0.5
    assert decomp.global_phase == 1.0

# === Segment 31 ===
import numpy as np
import pytest
from cirq.linalg import decompositions

def test_axis_angle_decomposition_rejects_axis_outside_loose_tolerance_s31_1():
    axis = (1.0 + 0.005, 0.0, 0.0)
    norm = np.linalg.norm(axis, 2)
    assert abs(norm - 1) > 1e-08, 'Test setup error: axis must be outside original tolerance.'
    assert abs(norm - 1) < 0.01, 'Test setup error: axis must be inside mutant tolerance.'
    with pytest.raises(ValueError, match='Axis vector must be normalized'):
        decompositions.AxisAngleDecomposition(angle=0.5, axis=axis, global_phase=1.0)

# === Segment 32 ===
import numpy as np
from cirq.linalg import decompositions

def test_axis_angle_decomposition_unitary_uses_negative_half_angle_s32_1():
    angle = np.pi / 2
    axis = (0.0, 0.0, 1.0)
    decomp = decompositions.AxisAngleDecomposition(angle=angle, axis=axis, global_phase=1.0)
    u = decomp._unitary_()
    expected = np.array([[np.cos(angle / 2) - 1j * np.sin(angle / 2), 0], [0, np.cos(angle / 2) + 1j * np.sin(angle / 2)]])
    assert np.allclose(u, expected, atol=1e-08), f'Unitary does not match expected rotation.\ngot=\n{u}\nexpected=\n{expected}'

# === Segment 33 ===
import numpy as np
from cirq.linalg import decompositions

def test_kak_decomposition_interaction_coefficients_scale_s33_1():
    from cirq.linalg.decompositions import kak_decomposition, KakDecomposition
    xx = np.array([[0, 1], [1, 0]])
    u = np.kron(xx, xx)
    theta = np.pi / 4
    u = np.cos(theta) * np.eye(4) + 1j * np.sin(theta) * np.kron(xx, xx)
    kak = kak_decomposition(u)
    reconstructed = kak._unitary_()
    assert np.allclose(reconstructed, u, atol=1e-06), f'KAK reconstruction failed.\ngot=\n{reconstructed}\nexpected=\n{u}'

# === Segment 34 ===
import numpy as np
from cirq.linalg import decompositions

def test_kak_decomposition_unitary_interaction_coefficient_scaling_s34_1():
    from cirq.linalg.decompositions import KakDecomposition
    coeff = np.pi / 4
    kak = KakDecomposition(global_phase=0.0, single_qubit_operations_before=(np.eye(2, dtype=complex), np.eye(2, dtype=complex)), interaction_coefficients=(coeff, 0.0, 0.0), single_qubit_operations_after=(np.eye(2, dtype=complex), np.eye(2, dtype=complex)))
    u = kak._unitary_()
    xx = np.array([[0, 1], [1, 0]])
    expected = np.cos(1.0) * np.eye(4) + 1j * np.sin(1.0) * np.kron(xx, xx)
    assert np.allclose(u, expected, atol=1e-08), f'KAK unitary does not match expected value.\ngot=\n{u}\nexpected=\n{expected}'

# === Segment 35 ===
import numpy as np
from cirq.linalg.decompositions import KakDecomposition

def test_kak_decomposition_unitary_interaction_coefficient_scaling_mutant_s35_1():
    coeff = np.pi / 4
    kak = KakDecomposition(global_phase=0.0, single_qubit_operations_before=(np.eye(2, dtype=complex), np.eye(2, dtype=complex)), interaction_coefficients=(coeff, 0.0, 0.0), single_qubit_operations_after=(np.eye(2, dtype=complex), np.eye(2, dtype=complex)))
    u = kak._unitary_()
    xx = np.array([[0, 1], [1, 0]])
    expected = np.cos(1.0) * np.eye(4) + 1j * np.sin(1.0) * np.kron(xx, xx)
    assert np.allclose(u, expected, atol=1e-08), f'KAK unitary does not match expected value.\ngot=\n{u}\nexpected=\n{expected}'

# === Segment 36 ===
import numpy as np
from cirq.linalg.decompositions import KakDecomposition

def test_kak_unitary_interaction_coefficient_scaling_kills_mutant_s36_1():
    coeff = np.pi / 4
    kak = KakDecomposition(global_phase=0.0, single_qubit_operations_before=(np.eye(2, dtype=complex), np.eye(2, dtype=complex)), interaction_coefficients=(coeff, 0.0, 0.0), single_qubit_operations_after=(np.eye(2, dtype=complex), np.eye(2, dtype=complex)))
    u = kak._unitary_()
    x = np.array([[0, 1], [1, 0]])
    expected = np.cos(1.0) * np.eye(4) + 1j * np.sin(1.0) * np.kron(x, x)
    assert np.allclose(u, expected, atol=1e-08), f'KAK unitary does not match expected value.\ngot=\n{u}\nexpected=\n{expected}'

# === Segment 37 ===
import numpy as np
from cirq.linalg.decompositions import KakDecomposition

def test_kak_unitary_interaction_coefficient_scaling_kills_mutant_s37_1():
    coeff = np.pi / 4
    kak = KakDecomposition(global_phase=0.0, single_qubit_operations_before=(np.eye(2, dtype=complex), np.eye(2, dtype=complex)), interaction_coefficients=(coeff, 0.0, 0.0), single_qubit_operations_after=(np.eye(2, dtype=complex), np.eye(2, dtype=complex)))
    u = kak._unitary_()
    x = np.array([[0, 1], [1, 0]])
    expected = np.cos(1.0) * np.eye(4) + 1j * np.sin(1.0) * np.kron(x, x)
    assert np.allclose(u, expected, atol=1e-08), f'KAK unitary does not match expected value.\ngot=\n{u}\nexpected=\n{expected}'

# === Segment 38 ===
import numpy as np
import cmath
import math
from cirq.linalg.decompositions import deconstruct_single_qubit_matrix_into_angles

def test_deconstruct_single_qubit_matrix_into_angles_kills_rotation_mutant_s38_1():
    theta = 0.7
    phi = 0.3
    lam = 1.1
    rz1 = np.diag([np.exp(-1j * phi / 2), np.exp(1j * phi / 2)])
    ry = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
    rz2 = np.diag([np.exp(-1j * lam / 2), np.exp(1j * lam / 2)])
    mat = rz1 @ ry @ rz2
    right_angle, y_angle, bottom_angle = deconstruct_single_qubit_matrix_into_angles(mat)

    def z(angle):
        return np.diag([1, np.exp(1j * angle)])

    def y(angle):
        c, s = (np.cos(angle), np.sin(angle))
        return np.array([[c, -s], [s, c]])
    reconstructed = z(bottom_angle) @ y(y_angle / 2) @ z(right_angle)
    ratio = None
    for i in range(2):
        for j in range(2):
            if abs(mat[i, j]) > 1e-09:
                ratio = reconstructed[i, j] / mat[i, j]
                break
        if ratio is not None:
            break
    assert np.allclose(reconstructed, ratio * mat, atol=1e-08), f'Reconstruction failed.\nmat=\n{mat}\nreconstructed=\n{reconstructed}'

# === Segment 39 ===
import numpy as np
from cirq.linalg.decompositions import deconstruct_single_qubit_matrix_into_angles

def test_deconstruct_pure_y_rotation_returns_zero_z_phases_s39_1():
    theta = 1.0
    c, s = (np.cos(theta), np.sin(theta))
    mat = np.array([[c, -s], [s, c]], dtype=complex)
    right_phase, y_angle, bottom_phase = deconstruct_single_qubit_matrix_into_angles(mat)
    assert np.isclose(y_angle, 2 * theta, atol=1e-08)
    assert np.isclose(bottom_phase % (2 * np.pi), 0, atol=1e-08)
    assert np.isclose(right_phase % (2 * np.pi), 0, atol=1e-08), f'right_phase={right_phase} should be 0 mod 2*pi for a pure Ry rotation'

# === Segment 40 ===
import numpy as np
import cmath
import math
from cirq.linalg.decompositions import deconstruct_single_qubit_matrix_into_angles

def test_deconstruct_single_qubit_matrix_into_angles_right_phase_sign_s40_1():
    theta = 0.6
    phi = 0.4
    lam = 0.9
    rz1 = np.diag([np.exp(-1j * phi / 2), np.exp(1j * phi / 2)])
    ry = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
    rz2 = np.diag([np.exp(-1j * lam / 2), np.exp(1j * lam / 2)])
    mat = rz1 @ ry @ rz2
    right_phase, y_angle, bottom_angle = deconstruct_single_qubit_matrix_into_angles(mat)

    def z(angle):
        return np.diag([1, np.exp(1j * angle)])

    def y(angle):
        c, s = (np.cos(angle), np.sin(angle))
        return np.array([[c, -s], [s, c]])
    reconstructed = z(bottom_angle) @ y(y_angle / 2) @ z(right_phase)
    ratio = None
    for i in range(2):
        for j in range(2):
            if abs(mat[i, j]) > 1e-09:
                ratio = reconstructed[i, j] / mat[i, j]
                break
        if ratio is not None:
            break
    assert np.allclose(reconstructed, ratio * mat, atol=1e-08), f'Reconstruction failed.\nmat=\n{mat}\nreconstructed=\n{reconstructed}'
    expected_right_phase = cmath.phase(mat[0, 1] * np.conj(mat[0, 0])) + math.pi
    assert np.isclose(right_phase, expected_right_phase, atol=1e-08), f'right_phase={right_phase} expected={expected_right_phase}'

# === Segment 41 ===
import numpy as np
import cmath
import math
from cirq.linalg.decompositions import deconstruct_single_qubit_matrix_into_angles

def test_deconstruct_single_qubit_matrix_into_angles_right_phase_plus_pi_s41_1():
    theta = 0.6
    phi = 0.4
    lam = 0.9
    rz1 = np.diag([np.exp(-1j * phi / 2), np.exp(1j * phi / 2)])
    ry = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
    rz2 = np.diag([np.exp(-1j * lam / 2), np.exp(1j * lam / 2)])
    mat = rz1 @ ry @ rz2
    right_phase, y_angle, bottom_angle = deconstruct_single_qubit_matrix_into_angles(mat)

    def z(angle):
        return np.diag([1, np.exp(1j * angle)])

    def y(angle):
        c, s = (np.cos(angle), np.sin(angle))
        return np.array([[c, -s], [s, c]])
    reconstructed = z(bottom_angle) @ y(y_angle / 2) @ z(right_phase)
    ratio = None
    for i in range(2):
        for j in range(2):
            if abs(mat[i, j]) > 1e-09:
                ratio = reconstructed[i, j] / mat[i, j]
                break
        if ratio is not None:
            break
    assert np.allclose(reconstructed, ratio * mat, atol=1e-08), f'Reconstruction failed.\nmat=\n{mat}\nreconstructed=\n{reconstructed}'
    expected_right_phase = cmath.phase(mat[0, 1] * np.conj(mat[0, 0])) + math.pi
    assert np.isclose(right_phase, expected_right_phase, atol=1e-08), f'right_phase={right_phase} expected={expected_right_phase}'

# === Segment 42 ===
import numpy as np
import cmath
import math
from cirq.linalg.decompositions import deconstruct_single_qubit_matrix_into_angles

def test_deconstruct_single_qubit_matrix_into_angles_right_phase_uses_conj_s42_1():
    theta = 0.7
    phi = 0.3
    lam = 1.1
    rz1 = np.diag([np.exp(-1j * phi / 2), np.exp(1j * phi / 2)])
    ry = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
    rz2 = np.diag([np.exp(-1j * lam / 2), np.exp(1j * lam / 2)])
    mat = rz1 @ ry @ rz2
    assert abs(mat[0, 0].imag) > 1e-06
    right_phase, _, _ = deconstruct_single_qubit_matrix_into_angles(mat)
    expected_right_phase = cmath.phase(mat[0, 1] * np.conj(mat[0, 0])) + math.pi
    mutant_right_phase = cmath.phase(mat[0, 1] * mat[0, 0]) + math.pi
    assert not np.isclose(expected_right_phase, mutant_right_phase, atol=1e-06)
    assert np.isclose(right_phase, expected_right_phase, atol=1e-08), f'right_phase={right_phase} expected={expected_right_phase} mutant={mutant_right_phase}'

# === Segment 43 ===
import numpy as np
import cmath
import math
from cirq.linalg.decompositions import deconstruct_single_qubit_matrix_into_angles

def test_deconstruct_single_qubit_matrix_into_angles_rotation_angle_s43_1():
    theta = 0.9
    phi = 0.5
    lam = 1.3
    rz1 = np.diag([np.exp(-1j * phi / 2), np.exp(1j * phi / 2)])
    ry = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
    rz2 = np.diag([np.exp(-1j * lam / 2), np.exp(1j * lam / 2)])
    mat = rz1 @ ry @ rz2
    right_phase, y_angle, bottom_angle = deconstruct_single_qubit_matrix_into_angles(mat)
    assert abs(y_angle) > 0.001

    def z(angle):
        return np.diag([1, np.exp(1j * angle)])

    def y(angle):
        c, s = (np.cos(angle), np.sin(angle))
        return np.array([[c, -s], [s, c]])
    reconstructed = z(bottom_angle) @ y(y_angle / 2) @ z(right_phase)
    ratio = None
    for i in range(2):
        for j in range(2):
            if abs(mat[i, j]) > 1e-09:
                ratio = reconstructed[i, j] / mat[i, j]
                break
        if ratio is not None:
            break
    assert np.allclose(reconstructed, ratio * mat, atol=1e-08), f'Reconstruction failed.\nmat=\n{mat}\nreconstructed=\n{reconstructed}'
    expected_rotation = math.atan2(abs(mat[1, 0]), abs(mat[0, 0]))
    assert np.isclose(y_angle, expected_rotation * 2, atol=1e-08), f'y_angle={y_angle} expected={expected_rotation * 2} mutant={expected_rotation}'

# === Segment 44 ===
import numpy as np
import cmath
import math
from cirq.linalg.decompositions import deconstruct_single_qubit_matrix_into_angles

def test_deconstruct_single_qubit_matrix_into_angles_diagonal_phase_sign_s44_1():
    theta = 0.7
    phi = 0.4
    lam = 1.1
    rz1 = np.diag([np.exp(-1j * phi / 2), np.exp(1j * phi / 2)])
    ry = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
    rz2 = np.diag([np.exp(-1j * lam / 2), np.exp(1j * lam / 2)])
    mat = rz1 @ ry @ rz2
    right_phase, y_angle, bottom_angle = deconstruct_single_qubit_matrix_into_angles(mat)

    def z(angle):
        return np.diag([1, np.exp(1j * angle)])

    def y(angle):
        c, s = (np.cos(angle), np.sin(angle))
        return np.array([[c, -s], [s, c]])
    reconstructed = z(bottom_angle) @ y(y_angle / 2) @ z(right_phase)
    ratio = None
    for i in range(2):
        for j in range(2):
            if abs(mat[i, j]) > 1e-09:
                ratio = reconstructed[i, j] / mat[i, j]
                break
        if ratio is not None:
            break
    assert np.allclose(reconstructed, ratio * mat, atol=1e-08), f'Reconstruction failed.\nmat=\n{mat}\nreconstructed=\n{reconstructed}'
    expected_right_phase = cmath.phase(mat[0, 1] * np.conj(mat[0, 0])) + math.pi
    right_phase_internal = cmath.phase(mat[0, 1] * np.conj(mat[0, 0])) + math.pi
    m = np.dot(mat, np.diag([1, np.exp(-1j * right_phase_internal)]))
    bottom_phase_internal = cmath.phase(m[1, 0] * np.conj(m[0, 0]))
    m = np.dot(np.diag([1, np.exp(-1j * bottom_phase_internal)]), m)
    rotation_internal = math.atan2(abs(m[1, 0]), abs(m[0, 0]))
    c, s = (np.cos(rotation_internal), np.sin(rotation_internal))
    rot = np.array([[c, -s], [s, c]])
    m = np.dot(rot, m)
    diagonal_phase = cmath.phase(m[1, 1] * np.conj(m[0, 0]))
    assert abs(diagonal_phase) > 0.001, f'Test input does not distinguish mutant: diagonal_phase={diagonal_phase}'
    assert np.isclose(right_phase, expected_right_phase, atol=1e-08), f'right_phase={right_phase} expected={expected_right_phase} mutant={expected_right_phase - 2 * diagonal_phase}'

# === Segment 45 ===
import numpy as np
import cmath
import math
from cirq.linalg.decompositions import deconstruct_single_qubit_matrix_into_angles

def test_deconstruct_single_qubit_matrix_into_angles_bottom_phase_sign_s45_1():
    theta = 0.9
    phi = 0.6
    lam = 1.3
    rz1 = np.diag([np.exp(-1j * phi / 2), np.exp(1j * phi / 2)])
    ry = np.array([[np.cos(theta / 2), -np.sin(theta / 2)], [np.sin(theta / 2), np.cos(theta / 2)]])
    rz2 = np.diag([np.exp(-1j * lam / 2), np.exp(1j * lam / 2)])
    mat = rz1 @ ry @ rz2
    right_phase, y_angle, bottom_angle = deconstruct_single_qubit_matrix_into_angles(mat)
    right_phase_internal = cmath.phase(mat[0, 1] * np.conj(mat[0, 0])) + math.pi
    m = np.dot(mat, np.diag([1, np.exp(-1j * right_phase_internal)]))
    expected_bottom_phase = cmath.phase(m[1, 0] * np.conj(m[0, 0]))
    assert abs(expected_bottom_phase) > 0.001, f'Test input does not distinguish mutant: bottom_phase={expected_bottom_phase}'
    assert np.isclose(bottom_angle, expected_bottom_phase, atol=1e-08), f'bottom_angle={bottom_angle} expected={expected_bottom_phase} mutant={-expected_bottom_phase}'

# === Segment 46 ===
import numpy as np
from cirq.linalg.decompositions import unitary_eig

def test_unitary_eig_returns_eigenvectors_as_columns_s46_1():
    rng = np.random.RandomState(1234)
    a = rng.randn(3, 3) + 1j * rng.randn(3, 3)
    q, _ = np.linalg.qr(a)
    phases = np.exp(1j * rng.uniform(0, 2 * np.pi, size=3))
    matrix = q @ np.diag(phases) @ q.conj().T
    vals, vecs = unitary_eig(matrix)
    assert not np.allclose(vecs, vecs.T, atol=1e-06), 'Test input does not distinguish mutant: vecs is symmetric.'
    reconstructed = vecs @ np.diag(vals) @ vecs.conj().T
    assert np.allclose(reconstructed, matrix, atol=1e-08), f'Eigenvector reconstruction failed.\nmatrix=\n{matrix}\nreconstructed=\n{reconstructed}\nvecs=\n{vecs}'
    for i in range(vecs.shape[1]):
        v = vecs[:, i]
        assert np.allclose(matrix @ v, vals[i] * v, atol=1e-08), f'Column {i} of vecs is not an eigenvector of matrix.'

# === Segment 47 ===
import numpy as np
from cirq.linalg.decompositions import unitary_eig

def test_unitary_eig_returns_unconjugated_schur_vectors_s47_1():
    matrix = np.array([[0, 1], [1j, 0]], dtype=np.complex128)
    vals, vecs = unitary_eig(matrix)
    assert not np.allclose(vecs, np.conj(vecs), atol=1e-08), 'Test input does not distinguish mutant: vecs is real.'
    for i in range(vecs.shape[1]):
        v = vecs[:, i]
        assert np.allclose(matrix @ v, vals[i] * v, atol=1e-08), f'Column {i} of vecs is not an eigenvector of matrix.\nmatrix @ v = {matrix @ v}\nvals[i] * v = {vals[i] * v}\nvecs = {vecs}'

# === Segment 48 ===
import numpy as np
from cirq.linalg.decompositions import map_eigenvalues

def test_map_eigenvalues_preserves_complex_eigenvalue_phase_s48_1():
    phases = np.array([1j, -1j, np.exp(1j * 0.7), np.exp(-1j * 1.3)])
    matrix = np.diag(phases)
    result = map_eigenvalues(matrix, lambda z: z)
    assert np.allclose(result, matrix, atol=1e-08), f'map_eigenvalues with identity func should return the original matrix.\nmatrix=\n{matrix}\nresult=\n{result}'
    assert np.max(np.abs(np.imag(phases))) > 0.001, 'Test input does not distinguish mutant: eigenvalues are real.'

# === Segment 49 ===
import numpy as np
from cirq.linalg.decompositions import map_eigenvalues

def test_map_eigenvalues_zero_func_returns_zero_matrix_s49_1():
    matrix = np.diag([1j, -1j, np.exp(1j * 0.7), np.exp(-1j * 1.3)])
    result = map_eigenvalues(matrix, lambda z: 0)
    assert np.allclose(result, np.zeros_like(matrix), atol=1e-08), f'map_eigenvalues with zero func should return the zero matrix.\nresult=\n{result}'
    assert not np.allclose(result, np.ones_like(matrix), atol=1e-08), 'Result equals all-ones; mutant accumulator detected.'
