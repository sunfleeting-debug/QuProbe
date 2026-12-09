# === Segment 0 ===
import math
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_identity_s0_1():
    mat = np.eye(2, dtype=np.complex128)
    right_phase, rotation, bottom_phase = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    assert isinstance(right_phase, float)
    assert isinstance(rotation, float)
    assert isinstance(bottom_phase, float)
    assert np.isclose(rotation, 0, atol=1e-08)

def test_unitary_eig_returns_eigenvalues_and_vectors_s0_2():
    mat = cirq.unitary(cirq.H)
    vals, vecs = decompositions.unitary_eig(mat)
    assert vals.shape == (2,)
    assert vecs.shape == (2, 2)
    assert np.allclose(vecs.conj().T @ vecs, np.eye(2), atol=1e-06)
    reconstructed = vecs @ np.diag(vals) @ vecs.conj().T
    assert np.allclose(reconstructed, mat, atol=1e-06)

def test_unitary_eig_rejects_non_normal_s0_3():
    mat = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match='normal'):
        decompositions.unitary_eig(mat)

def test_unitary_eig_skips_precondition_check_s0_4():
    mat = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.complex128)
    vals, vecs = decompositions.unitary_eig(mat, check_preconditions=False)
    assert vals.shape == (2,)
    assert vecs.shape == (2, 2)

def test_map_eigenvalues_identity_function_s0_5():
    mat = cirq.unitary(cirq.H)
    result = decompositions.map_eigenvalues(mat, lambda v: v)
    assert np.allclose(result, mat, atol=1e-06)

def test_map_eigenvalues_square_function_s0_6():
    mat = cirq.unitary(cirq.X)
    result = decompositions.map_eigenvalues(mat, lambda v: v * v)
    assert np.allclose(result, np.eye(2), atol=1e-06)

def test_kron_factor_4x4_to_2x2s_roundtrip_s0_7():
    a = cirq.unitary(cirq.H)
    b = cirq.unitary(cirq.X)
    mat = np.kron(a, b)
    g, f1, f2 = decompositions.kron_factor_4x4_to_2x2s(mat)
    assert np.isclose(abs(g), 1, atol=1e-06)
    assert np.allclose(g * np.kron(f1, f2), mat, atol=1e-06)

def test_kron_factor_4x4_to_2x2s_invalid_s0_8():
    mat = np.eye(4, dtype=np.complex128)
    mat[0, 0] = 2.0
    with pytest.raises(ValueError, match='Invalid 4x4 kronecker product'):
        decompositions.kron_factor_4x4_to_2x2s(mat)

def test_so4_to_magic_su2s_rejects_non_special_orthogonal_s0_9():
    mat = np.eye(4, dtype=np.complex128)
    mat[0, 0] = 2.0
    with pytest.raises(ValueError, match='special orthogonal'):
        decompositions.so4_to_magic_su2s(mat)

def test_axis_angle_decomposition_construction_and_unitary_s0_10():
    decomp = decompositions.AxisAngleDecomposition(angle=0.5, axis=(0.0, 0.0, 1.0), global_phase=1.0)
    assert decomp.angle == 0.5
    assert decomp.axis == (0.0, 0.0, 1.0)
    assert decomp.global_phase == 1.0
    u = cirq.unitary(decomp)
    assert u.shape == (2, 2)
    assert np.allclose(u.conj().T @ u, np.eye(2), atol=1e-06)

def test_axis_angle_decomposition_rejects_unnormalized_axis_s0_11():
    with pytest.raises(ValueError, match='normalized'):
        decompositions.AxisAngleDecomposition(angle=0.5, axis=(0.0, 0.0, 2.0), global_phase=1.0)

def test_axis_angle_decomposition_canonicalize_s0_12():
    decomp = decompositions.AxisAngleDecomposition(angle=3 * np.pi, axis=(0.0, 0.0, 1.0), global_phase=1.0)
    canon = decomp.canonicalize()
    assert isinstance(canon, decompositions.AxisAngleDecomposition)
    assert -np.pi <= canon.angle <= np.pi
    u1 = cirq.unitary(decomp)
    u2 = cirq.unitary(canon)
    assert np.allclose(u1, u2, atol=1e-06)

def test_axis_angle_decomposition_str_and_repr_s0_13():
    decomp = decompositions.AxisAngleDecomposition(angle=0.5, axis=(0.0, 0.0, 1.0), global_phase=1.0)
    s = str(decomp)
    assert 'π' in s
    r = repr(decomp)
    assert 'AxisAngleDecomposition' in r

def test_axis_angle_function_roundtrip_s0_14():
    mat = cirq.unitary(cirq.H)
    decomp = decompositions.axis_angle(mat)
    assert isinstance(decomp, decompositions.AxisAngleDecomposition)
    reconstructed = cirq.unitary(decomp)
    assert np.allclose(reconstructed, mat, atol=1e-06)

def test_axis_angle_function_identity_s0_15():
    mat = np.eye(2, dtype=np.complex128)
    decomp = decompositions.axis_angle(mat)
    assert np.isclose(decomp.angle, 0, atol=1e-06)

def test_kak_decomposition_construction_and_unitary_s0_16():
    decomp = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert decomp.interaction_coefficients == (0.1, 0.2, 0.3)
    assert decomp.global_phase == complex(1)
    u = cirq.unitary(decomp)
    assert u.shape == (4, 4)
    assert np.allclose(u.conj().T @ u, np.eye(4), atol=1e-06)

def test_kak_decomposition_str_and_repr_s0_17():
    decomp = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    s = str(decomp)
    assert 'KAK' in s
    r = repr(decomp)
    assert 'KakDecomposition' in r

def test_kak_decomposition_equality_s0_18():
    d1 = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    d2 = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert d1 == d2

def test_kak_canonicalize_vector_returns_kak_decomposition_s0_19():
    decomp = decompositions.kak_canonicalize_vector(0.1, 0.2, 0.3)
    assert isinstance(decomp, decompositions.KakDecomposition)
    x, y, z = decomp.interaction_coefficients
    assert abs(x) <= np.pi / 4 + 1e-06
    assert abs(y) <= np.pi / 4 + 1e-06
    assert abs(z) <= np.pi / 4 + 1e-06

def test_kak_canonicalize_vector_preserves_unitary_s0_20():
    x, y, z = (0.1, 0.2, 0.3)
    decomp = decompositions.kak_canonicalize_vector(x, y, z)
    original = decompositions.KakDecomposition(interaction_coefficients=(x, y, z))
    u_orig = cirq.unitary(original)
    u_canon = cirq.unitary(decomp)
    assert np.allclose(u_orig, u_canon, atol=1e-06)

def test_kak_decomposition_function_identity_s0_21():
    mat = np.eye(4, dtype=np.complex128)
    decomp = decompositions.kak_decomposition(mat)
    assert isinstance(decomp, decompositions.KakDecomposition)
    reconstructed = cirq.unitary(decomp)
    assert np.allclose(reconstructed, mat, atol=1e-06)

def test_kak_decomposition_function_cnot_s0_22():
    mat = cirq.unitary(cirq.CNOT)
    decomp = decompositions.kak_decomposition(mat)
    reconstructed = cirq.unitary(decomp)
    assert np.allclose(reconstructed, mat, atol=1e-06)

def test_kak_decomposition_function_passthrough_s0_23():
    decomp = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    result = decompositions.kak_decomposition(decomp)
    assert result is decomp

def test_kak_decomposition_function_rejects_non_unitary_s0_24():
    mat = np.eye(4, dtype=np.complex128)
    mat[0, 0] = 2.0
    with pytest.raises(ValueError, match='4x4 unitary'):
        decompositions.kak_decomposition(mat)

def test_kak_vector_identity_s0_25():
    mat = np.eye(4, dtype=np.complex128)
    vec = decompositions.kak_vector(mat)
    assert vec.shape == (3,)
    assert np.allclose(vec, np.zeros(3), atol=1e-06)

def test_kak_vector_cnot_s0_26():
    mat = cirq.unitary(cirq.CNOT)
    vec = decompositions.kak_vector(mat)
    assert vec.shape == (3,)
    assert np.allclose(np.sort(np.abs(vec))[::-1], [np.pi / 4, 0, 0], atol=1e-06)

def test_kak_vector_batch_s0_27():
    mats = np.array([np.eye(4, dtype=np.complex128), cirq.unitary(cirq.CNOT)])
    vecs = decompositions.kak_vector(mats)
    assert vecs.shape == (2, 3)

def test_kak_vector_empty_s0_28():
    vecs = decompositions.kak_vector(np.zeros((0, 4, 4), dtype=np.complex128))
    assert vecs.shape == (0, 3)

def test_kak_vector_rejects_bad_shape_s0_29():
    with pytest.raises(ValueError, match='shape'):
        decompositions.kak_vector(np.eye(3, dtype=np.complex128))

def test_kak_vector_rejects_negative_atol_s0_30():
    with pytest.raises(ValueError, match='atol'):
        decompositions.kak_vector(np.eye(4, dtype=np.complex128), atol=-1.0)

def test_kak_vector_rejects_non_unitary_s0_31():
    mat = np.eye(4, dtype=np.complex128)
    mat[0, 0] = 2.0
    with pytest.raises(ValueError, match='unitary'):
        decompositions.kak_vector(mat)

def test_num_cnots_required_identity_s0_32():
    assert decompositions.num_cnots_required(np.eye(4, dtype=np.complex128)) == 0

def test_num_cnots_required_cnot_s0_33():
    assert decompositions.num_cnots_required(cirq.unitary(cirq.CNOT)) == 1

def test_num_cnots_required_rejects_bad_shape_s0_34():
    with pytest.raises(ValueError, match='shape'):
        decompositions.num_cnots_required(np.eye(3, dtype=np.complex128))

def test_extract_right_diag_returns_diagonal_s0_35():
    mat = cirq.unitary(cirq.CNOT)
    diag = decompositions.extract_right_diag(mat)
    assert diag.shape == (4, 4)
    off_diag = diag - np.diag(np.diag(diag))
    assert np.allclose(off_diag, np.zeros_like(off_diag), atol=1e-06)
    assert np.allclose(np.abs(np.diag(diag)), np.ones(4), atol=1e-06)

def test_scatter_plot_normalized_kak_interaction_coefficients_returns_axes_s0_36():
    import matplotlib
    matplotlib.use('Agg')
    interactions = [cirq.unitary(cirq.CNOT), cirq.unitary(cirq.SWAP)]
    ax = decompositions.scatter_plot_normalized_kak_interaction_coefficients(interactions, include_frame=False)
    assert ax is not None
    assert ax.get_xlim() == (0.0, 1.0)
    assert ax.get_ylim() == (-1.0, 1.0)
    assert ax.get_zlim() == (0.0, 1.0)

# === Segment 1 ===
import math
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions, predicates

def test_deconstruct_single_qubit_matrix_into_angles_identity_s1_1():
    z, y, x = decompositions.deconstruct_single_qubit_matrix_into_angles(np.eye(2))
    assert np.isclose(z, 0, atol=1e-08)
    assert np.isclose(y, 0, atol=1e-08)
    assert np.isclose(x, 0, atol=1e-08)

def test_unitary_eig_rejects_non_normal_s1_2():
    m = np.array([[1.0, 2.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match='normal'):
        decompositions.unitary_eig(m)

def test_unitary_eig_skips_precondition_check_s1_3():
    m = np.array([[1.0, 2.0], [0.0, 1.0]])
    vals, vecs = decompositions.unitary_eig(m, check_preconditions=False)
    assert vals.shape == (2,)
    assert vecs.shape == (2, 2)

def test_unitary_eig_hermitian_s1_4():
    m = np.array([[2.0, 1.0], [1.0, 2.0]])
    vals, vecs = decompositions.unitary_eig(m)
    np.testing.assert_allclose(np.sort(vals.real), [1.0, 3.0], atol=1e-08)

def test_map_eigenvalues_identity_s1_5():
    m = np.eye(2)
    out = decompositions.map_eigenvalues(m, lambda v: v)
    np.testing.assert_allclose(out, m, atol=1e-08)

def test_map_eigenvalues_square_s1_6():
    m = np.diag([2.0, 3.0])
    out = decompositions.map_eigenvalues(m, lambda v: v * v)
    np.testing.assert_allclose(out, np.diag([4.0, 9.0]), atol=1e-08)

def test_kron_factor_4x4_to_2x2s_invalid_s1_7():
    m = np.eye(4)
    m[0, 0] = 2.0
    with pytest.raises(ValueError, match='Invalid 4x4 kronecker product'):
        decompositions.kron_factor_4x4_to_2x2s(m)

def test_kron_factor_4x4_to_2x2s_identity_s1_8():
    g, a, b = decompositions.kron_factor_4x4_to_2x2s(np.eye(4))
    assert np.isclose(abs(g), 1, atol=1e-08)
    np.testing.assert_allclose(np.kron(a, b) * g, np.eye(4), atol=1e-08)

def test_so4_to_magic_su2s_rejects_bad_shape_s1_9():
    with pytest.raises(ValueError, match='4x4 special orthogonal'):
        decompositions.so4_to_magic_su2s(np.eye(3))

def test_so4_to_magic_su2s_rejects_non_orthogonal_s1_10():
    m = np.eye(4)
    m[0, 0] = 2.0
    with pytest.raises(ValueError, match='4x4 special orthogonal'):
        decompositions.so4_to_magic_su2s(m)

def test_so4_to_magic_su2s_identity_s1_11():
    a, b = decompositions.so4_to_magic_su2s(np.eye(4))
    np.testing.assert_allclose(a @ a.conj().T, np.eye(2), atol=1e-08)
    np.testing.assert_allclose(b @ b.conj().T, np.eye(2), atol=1e-08)

def test_axis_angle_decomposition_rejects_unnormalized_axis_s1_12():
    with pytest.raises(ValueError, match='normalized'):
        decompositions.AxisAngleDecomposition(angle=0.5, axis=(1.0, 1.0, 0.0), global_phase=1.0)

def test_axis_angle_decomposition_canonicalize_negative_axis_s1_13():
    d = decompositions.AxisAngleDecomposition(angle=0.5, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis[0] > 0
    assert np.isclose(c.angle, -0.5, atol=1e-08)

def test_axis_angle_decomposition_canonicalize_large_angle_s1_14():
    d = decompositions.AxisAngleDecomposition(angle=10 * np.pi, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert -np.pi - 1e-08 <= c.angle <= np.pi + 1e-08

def test_axis_angle_decomposition_unitary_identity_s1_15():
    d = decompositions.AxisAngleDecomposition(angle=0.0, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    np.testing.assert_allclose(cirq.unitary(d), np.eye(2), atol=1e-08)

def test_axis_angle_decomposition_str_and_repr_s1_16():
    d = decompositions.AxisAngleDecomposition(angle=np.pi / 2, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    s = str(d)
    assert 'π' in s
    r = repr(d)
    assert 'AxisAngleDecomposition' in r

def test_axis_angle_identity_s1_17():
    d = decompositions.axis_angle(np.eye(2))
    assert np.isclose(d.angle, 0, atol=1e-08)
    assert np.isclose(abs(d.global_phase), 1, atol=1e-08)

def test_axis_angle_roundtrip_s1_18():
    rng = np.random.RandomState(42)
    for _ in range(5):
        u = cirq.testing.random_unitary(2, random_state=rng)
        d = decompositions.axis_angle(u)
        np.testing.assert_allclose(cirq.unitary(d), u, atol=1e-06)

def test_kak_decomposition_defaults_s1_19():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert k.global_phase == complex(1)
    np.testing.assert_allclose(k.single_qubit_operations_before[0], np.eye(2))
    np.testing.assert_allclose(k.single_qubit_operations_after[1], np.eye(2))

def test_kak_decomposition_unitary_identity_s1_20():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.0, 0.0, 0.0))
    np.testing.assert_allclose(cirq.unitary(k), np.eye(4), atol=1e-08)

def test_kak_decomposition_str_and_repr_s1_21():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert 'KAK' in str(k)
    assert 'KakDecomposition' in repr(k)

def test_kak_canonicalize_vector_identity_s1_22():
    k = decompositions.kak_canonicalize_vector(0.0, 0.0, 0.0)
    np.testing.assert_allclose(k.interaction_coefficients, (0.0, 0.0, 0.0), atol=1e-08)

def test_kak_canonicalize_vector_roundtrip_s1_23():
    rng = np.random.RandomState(7)
    for _ in range(5):
        x, y, z = rng.uniform(-np.pi, np.pi, size=3)
        k = decompositions.kak_canonicalize_vector(x, y, z)
        u = cirq.unitary(k)
        k2 = decompositions.kak_decomposition(u)
        np.testing.assert_allclose(k2.interaction_coefficients, k.interaction_coefficients, atol=1e-06)

def test_kak_decomposition_rejects_non_unitary_s1_24():
    m = np.eye(4)
    m[0, 0] = 2.0
    with pytest.raises(ValueError, match='4x4 unitary'):
        decompositions.kak_decomposition(m)

def test_kak_decomposition_rejects_bad_shape_s1_25():
    with pytest.raises(ValueError, match='4x4 unitary'):
        decompositions.kak_decomposition(np.eye(3))

def test_kak_decomposition_passthrough_s1_26():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert decompositions.kak_decomposition(k) is k

def test_kak_decomposition_skips_precondition_check_s1_27():
    m = np.eye(4)
    m[0, 0] = 2.0
    decompositions.kak_decomposition(m, check_preconditions=False)

def test_kak_vector_empty_s1_28():
    out = decompositions.kak_vector(np.zeros((0, 4, 4), dtype=np.complex128))
    assert out.shape == (0, 3)

def test_kak_vector_bad_shape_s1_29():
    with pytest.raises(ValueError, match='shape'):
        decompositions.kak_vector(np.eye(3))

def test_kak_vector_negative_atol_s1_30():
    with pytest.raises(ValueError, match='atol'):
        decompositions.kak_vector(np.eye(4), atol=-1.0)

def test_kak_vector_rejects_non_unitary_s1_31():
    m = np.eye(4)
    m[0, 0] = 2.0
    with pytest.raises(ValueError, match='unitary'):
        decompositions.kak_vector(m)

def test_kak_vector_identity_s1_32():
    out = decompositions.kak_vector(np.eye(4))
    np.testing.assert_allclose(out, np.zeros(3), atol=1e-08)

def test_kak_vector_batch_s1_33():
    batch = np.stack([np.eye(4), np.eye(4)])
    out = decompositions.kak_vector(batch)
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out, np.zeros((2, 3)), atol=1e-08)

def test_num_cnots_required_bad_shape_s1_34():
    with pytest.raises(ValueError, match='shape'):
        decompositions.num_cnots_required(np.eye(3))

def test_num_cnots_required_identity_s1_35():
    assert decompositions.num_cnots_required(np.eye(4)) == 0

def test_num_cnots_required_cnot_s1_36():
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)
    assert decompositions.num_cnots_required(cnot) == 1

def test_extract_right_diag_identity_s1_37():
    d = decompositions.extract_right_diag(np.eye(4))
    assert d.shape == (4, 4)
    np.testing.assert_allclose(np.diag(d)[0], 1, atol=1e-08)
    np.testing.assert_allclose(np.diag(d)[3], 1, atol=1e-08)

def test_extract_right_diag_is_diagonal_s1_38():
    rng = np.random.RandomState(99)
    u = cirq.testing.random_unitary(4, random_state=rng)
    d = decompositions.extract_right_diag(u)
    off_diag = d - np.diag(np.diag(d))
    np.testing.assert_allclose(off_diag, np.zeros_like(off_diag), atol=1e-08)

# === Segment 2 ===
import cirq
from cirq.linalg import decompositions

def test_import_cirq_line_39_s2_1():
    assert cirq is not None
    assert decompositions is not None
    assert hasattr(decompositions, 'unitary_eig')

# === Segment 3 ===
import math
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_identity_rotation_s3_1():
    mat = np.eye(2, dtype=np.complex128)
    right_phase, rotation, bottom_phase = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    assert isinstance(rotation, float)
    assert np.isclose(rotation, 0, atol=1e-08)

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions

def test_unitary_eig_returns_true_for_normal_matrix_s4_1():
    mat = cirq.unitary(cirq.H)
    vals, vecs = decompositions.unitary_eig(mat)
    assert vals.shape == (2,)
    assert vecs.shape == (2, 2)

def test_unitary_eig_returns_true_for_unitary_matrix_s4_2():
    mat = cirq.unitary(cirq.PhasedXPowGate(phase_exponent=0.25, exponent=0.3))
    vals, vecs = decompositions.unitary_eig(mat)
    assert vals.shape == (2,)
    assert vecs.shape == (2, 2)

def test_unitary_eig_returns_true_for_identity_s4_3():
    mat = np.eye(2, dtype=np.complex128)
    vals, vecs = decompositions.unitary_eig(mat)
    assert vals.shape == (2,)
    assert vecs.shape == (2, 2)

def test_unitary_eig_returns_false_for_non_normal_matrix_s4_4():
    mat = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match='normal'):
        decompositions.unitary_eig(mat)

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_identity_s5_1():
    mat = np.eye(2, dtype=np.complex128)
    right_phase, rotation, bottom_phase = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    assert isinstance(right_phase, float)
    assert isinstance(rotation, float)
    assert isinstance(bottom_phase, float)
    assert np.isclose(rotation, 0, atol=1e-08)

def test_unitary_eig_returns_eigenvalues_and_vectors_s5_2():
    mat = cirq.unitary(cirq.H)
    vals, vecs = decompositions.unitary_eig(mat)
    assert vals.shape == (2,)
    assert vecs.shape == (2, 2)
    assert np.allclose(vecs.conj().T @ vecs, np.eye(2), atol=1e-06)
    reconstructed = vecs @ np.diag(vals) @ vecs.conj().T
    assert np.allclose(reconstructed, mat, atol=1e-06)

def test_unitary_eig_rejects_non_normal_s5_3():
    mat = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match='normal'):
        decompositions.unitary_eig(mat)

def test_unitary_eig_skips_precondition_check_s5_4():
    mat = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.complex128)
    vals, vecs = decompositions.unitary_eig(mat, check_preconditions=False)
    assert vals.shape == (2,)
    assert vecs.shape == (2, 2)

def test_map_eigenvalues_identity_function_s5_5():
    mat = cirq.unitary(cirq.H)
    result = decompositions.map_eigenvalues(mat, lambda v: v)
    assert np.allclose(result, mat, atol=1e-06)

# === Segment 6 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions

def test_kak_decomposition_interactions_extracted_single_interaction_s6_1():
    mat = cirq.unitary(cirq.CZ)
    kak = decompositions.kak_decomposition(mat)
    reconstructed = cirq.unitary(kak)
    assert np.allclose(reconstructed, mat, atol=1e-06)
    assert len(kak.interaction_coefficients) == 3
    coeffs = np.sort(np.abs(np.asarray(kak.interaction_coefficients)))
    assert np.allclose(coeffs, [0.0, 0.0, np.pi / 4], atol=1e-06)

def test_kak_decomposition_interactions_extracted_identity_s6_2():
    mat = np.eye(4, dtype=np.complex128)
    kak = decompositions.kak_decomposition(mat)
    reconstructed = cirq.unitary(kak)
    assert np.allclose(reconstructed, mat, atol=1e-06)
    assert len(kak.interaction_coefficients) == 3
    assert np.allclose(np.asarray(kak.interaction_coefficients), 0, atol=1e-06)

# === Segment 7 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_shift_zero_minus_one_s7_1():
    mat = np.diag([1.0, -1.0]).astype(np.complex128)
    right_phase, rotation, bottom_phase = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    assert isinstance(right_phase, float)
    assert isinstance(rotation, float)
    assert isinstance(bottom_phase, float)
    z1 = decompositions._phase_matrix(right_phase)
    y = decompositions._rotation_matrix(rotation)
    z2 = decompositions._phase_matrix(bottom_phase)
    reconstructed = z1 @ y @ z2
    assert np.allclose(reconstructed, mat, atol=1e-06)

# === Segment 8 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_negate_branch_s8_1():
    mat = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    right_phase, rotation, bottom_phase = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    z1 = decompositions._phase_matrix(right_phase)
    y = decompositions._rotation_matrix(rotation)
    z2 = decompositions._phase_matrix(bottom_phase)
    reconstructed = z1 @ y @ z2
    assert np.allclose(reconstructed, mat, atol=1e-06)

# === Segment 9 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_identity_matrix_s9_1():
    mat = np.eye(2, dtype=np.complex128)
    right_phase, rotation, bottom_phase = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    assert np.isclose(rotation, 0, atol=1e-08)

# === Segment 10 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_identity_returns_two_s10_1():
    mat = np.eye(2, dtype=np.complex128)
    right_phase, rotation, bottom_phase = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    assert np.isclose(rotation, 0, atol=1e-08)
    assert np.isclose(right_phase, 0, atol=1e-08)
    assert np.isclose(bottom_phase, 0, atol=1e-08)

def test_deconstruct_single_qubit_matrix_into_angles_identity_scaled_s10_2():
    mat = np.exp(1j * 0.7) * np.eye(2, dtype=np.complex128)
    right_phase, rotation, bottom_phase = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    assert np.isclose(rotation, 0, atol=1e-08)
    z1 = decompositions._phase_matrix(right_phase)
    y = decompositions._rotation_matrix(rotation)
    z2 = decompositions._phase_matrix(bottom_phase)
    reconstructed = z1 @ y @ z2
    assert np.allclose(reconstructed, np.eye(2), atol=1e-06)

# === Segment 11 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_returns_three_s11_1():
    mat = cirq.unitary(cirq.PhasedXPowGate(phase_exponent=0.25, exponent=0.3))
    result = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    assert len(result) == 3
    identity_result = decompositions.deconstruct_single_qubit_matrix_into_angles(np.eye(2, dtype=np.complex128))
    assert len(identity_result) == 3
    for gate in [cirq.X, cirq.Y, cirq.Z, cirq.H, cirq.T]:
        angles = decompositions.deconstruct_single_qubit_matrix_into_angles(cirq.unitary(gate))
        assert len(angles) == 3
