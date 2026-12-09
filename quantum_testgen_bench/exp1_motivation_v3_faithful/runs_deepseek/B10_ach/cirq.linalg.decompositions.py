# === Segment 0 ===
import math
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions

def test_deconstruct_single_qubit_matrix_into_angles_identity_s0_1_s0_1_s0_1():
    z, y, x = decompositions.deconstruct_single_qubit_matrix_into_angles(np.eye(2))
    assert np.isclose(z, 0, atol=1e-08)
    assert np.isclose(y, 0, atol=1e-08)
    assert np.isclose(x, 0, atol=1e-08)

def test_unitary_eig_diagonal_s0_2_s0_2_s0_2():
    m = np.diag([1, 1j, -1, -1j])
    vals, vecs = decompositions.unitary_eig(m)
    assert np.allclose(np.sort_complex(vals), np.sort_complex(np.diag(m)))
    assert np.allclose(vecs @ np.diag(vals) @ vecs.conj().T, m, atol=1e-08)

def test_unitary_eig_hermitian_s0_3_s0_3_s0_3():
    m = np.array([[1, 1j], [-1j, 1]]) / np.sqrt(2)
    vals, vecs = decompositions.unitary_eig(m)
    assert np.allclose(vecs @ np.diag(vals) @ vecs.conj().T, m, atol=1e-08)

def test_unitary_eig_rejects_non_normal_s0_4_s0_4_s0_4():
    m = np.array([[1, 1], [0, 1]])
    with pytest.raises(ValueError, match='normal'):
        decompositions.unitary_eig(m)

def test_unitary_eig_skips_check_s0_5_s0_5_s0_5():
    m = np.array([[1, 1], [0, 1]])
    vals, vecs = decompositions.unitary_eig(m, check_preconditions=False)
    assert vals.shape == (2,)
    assert vecs.shape == (2, 2)

def test_map_eigenvalues_identity_s0_6_s0_6_s0_6():
    m = np.eye(2)
    out = decompositions.map_eigenvalues(m, lambda v: v)
    assert np.allclose(out, m, atol=1e-08)

def test_map_eigenvalues_square_s0_7_s0_7_s0_7():
    m = np.diag([1, 2, 3])
    out = decompositions.map_eigenvalues(m, lambda v: v * v)
    assert np.allclose(out, np.diag([1, 4, 9]), atol=1e-08)

def test_map_eigenvalues_hermitian_s0_8_s0_8_s0_8():
    m = np.array([[1, 1j], [-1j, 1]]) / np.sqrt(2)
    out = decompositions.map_eigenvalues(m, lambda v: v * v)
    assert np.allclose(out, m @ m, atol=1e-08)

def test_kron_factor_4x4_to_2x2s_identity_s0_9_s0_9_s0_9():
    g, a, b = decompositions.kron_factor_4x4_to_2x2s(np.eye(4))
    assert np.isclose(g, 1)
    assert np.allclose(np.kron(a, b), np.eye(4), atol=1e-08)

def test_kron_factor_4x4_to_2x2s_roundtrip_s0_10_s0_10_s0_10():
    a = cirq.testing.random_unitary(2, random_state=np.random.RandomState(1))
    b = cirq.testing.random_unitary(2, random_state=np.random.RandomState(2))
    m = np.kron(a, b)
    g, a2, b2 = decompositions.kron_factor_4x4_to_2x2s(m)
    assert np.allclose(g * np.kron(a2, b2), m, atol=1e-06)

def test_kron_factor_4x4_to_2x2s_invalid_s0_11_s0_11_s0_11():
    m = np.eye(4)
    m[0, 0] = 2
    with pytest.raises(ValueError, match='Invalid 4x4 kronecker product'):
        decompositions.kron_factor_4x4_to_2x2s(m)

def test_so4_to_magic_su2s_identity_s0_12_s0_12_s0_12():
    a, b = decompositions.so4_to_magic_su2s(np.eye(4))
    assert np.allclose(a, np.eye(2), atol=1e-06)
    assert np.allclose(b, np.eye(2), atol=1e-06)

def test_so4_to_magic_su2s_rejects_non_so4_s0_13_s0_13_s0_13():
    with pytest.raises(ValueError, match='special orthogonal'):
        decompositions.so4_to_magic_su2s(np.eye(3))

def test_axis_angle_decomposition_constructor_s0_14_s0_14_s0_14():
    d = decompositions.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1)
    assert d.angle == 0.5
    assert d.axis == (1, 0, 0)
    assert d.global_phase == 1

def test_axis_angle_decomposition_rejects_unnormalized_axis_s0_15_s0_15_s0_15():
    with pytest.raises(ValueError, match='normalized'):
        decompositions.AxisAngleDecomposition(angle=0.5, axis=(1, 1, 0), global_phase=1)

def test_axis_angle_decomposition_unitary_identity_s0_16_s0_16_s0_16():
    d = decompositions.AxisAngleDecomposition(angle=0, axis=(1, 0, 0), global_phase=1)
    assert np.allclose(d._unitary_(), np.eye(2), atol=1e-08)

def test_axis_angle_decomposition_unitary_rotation_s0_17_s0_17_s0_17():
    d = decompositions.AxisAngleDecomposition(angle=np.pi, axis=(0, 0, 1), global_phase=1)
    expected = np.diag([-1j, 1j])
    assert np.allclose(d._unitary_(), expected, atol=1e-08)

def test_axis_angle_decomposition_canonicalize_s0_18_s0_18_s0_18():
    d = decompositions.AxisAngleDecomposition(angle=3 * np.pi, axis=(1, 0, 0), global_phase=1)
    c = d.canonicalize()
    assert -np.pi <= c.angle <= np.pi

def test_axis_angle_decomposition_str_s0_19_s0_19_s0_19():
    d = decompositions.AxisAngleDecomposition(angle=np.pi, axis=(1, 0, 0), global_phase=1)
    s = str(d)
    assert 'π' in s
    assert 'X' in s

def test_axis_angle_decomposition_repr_s0_20_s0_20_s0_20():
    d = decompositions.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1)
    r = repr(d)
    assert 'AxisAngleDecomposition' in r
    assert 'angle=0.5' in r

def test_axis_angle_identity_s0_21_s0_21_s0_21():
    d = decompositions.axis_angle(np.eye(2))
    assert np.isclose(d.angle, 0, atol=1e-08)
    assert np.allclose(d._unitary_(), np.eye(2), atol=1e-08)

def test_axis_angle_roundtrip_s0_22_s0_22_s0_22():
    for seed in range(3):
        u = cirq.testing.random_unitary(2, random_state=np.random.RandomState(seed))
        d = decompositions.axis_angle(u)
        assert cirq.allclose_up_to_global_phase(d._unitary_(), u, atol=1e-06)

def test_kak_decomposition_constructor_defaults_s0_23_s0_23_s0_23():
    k = decompositions.KakDecomposition(interaction_coefficients=(0, 0, 0))
    assert k.global_phase == 1
    assert np.allclose(k.single_qubit_operations_before[0], np.eye(2))
    assert np.allclose(k.single_qubit_operations_after[1], np.eye(2))

def test_kak_decomposition_unitary_identity_s0_24_s0_24_s0_24():
    k = decompositions.KakDecomposition(interaction_coefficients=(0, 0, 0))
    assert np.allclose(k._unitary_(), np.eye(4), atol=1e-08)

def test_kak_decomposition_has_unitary_s0_25_s0_25_s0_25():
    k = decompositions.KakDecomposition(interaction_coefficients=(0, 0, 0))
    assert k._has_unitary_()

def test_kak_decomposition_str_s0_26_s0_26_s0_26():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    s = str(k)
    assert 'KAK' in s
    assert 'before' in s
    assert 'after' in s

def test_kak_decomposition_repr_s0_27_s0_27_s0_27():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    r = repr(k)
    assert 'KakDecomposition' in r
    assert 'interaction_coefficients' in r

def test_kak_canonicalize_vector_identity_s0_28_s0_28_s0_28():
    k = decompositions.kak_canonicalize_vector(0, 0, 0)
    assert np.allclose(k.interaction_coefficients, (0, 0, 0), atol=1e-08)

def test_kak_canonicalize_vector_orders_abs_s0_29_s0_29_s0_29():
    k = decompositions.kak_canonicalize_vector(0.1, 0.3, 0.2)
    x, y, z = k.interaction_coefficients
    assert abs(x) >= abs(y) >= abs(z) - 1e-08

def test_kak_canonicalize_vector_roundtrip_s0_30_s0_30_s0_30():
    k = decompositions.kak_canonicalize_vector(0.1, 0.2, 0.3)
    assert np.allclose(k._unitary_() @ k._unitary_().conj().T, np.eye(4), atol=1e-06)

def test_kak_decomposition_identity_s0_31_s0_31_s0_31():
    k = decompositions.kak_decomposition(np.eye(4))
    assert np.allclose(k.interaction_coefficients, (0, 0, 0), atol=1e-06)
    assert np.allclose(k._unitary_(), np.eye(4), atol=1e-06)

def test_kak_decomposition_roundtrip_s0_32_s0_32_s0_32():
    u = cirq.testing.random_unitary(4, random_state=np.random.RandomState(6))
    k = decompositions.kak_decomposition(u)
    assert cirq.allclose_up_to_global_phase(k._unitary_(), u, atol=1e-06)

def test_kak_decomposition_passthrough_s0_33_s0_33_s0_33():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert decompositions.kak_decomposition(k) is k

def test_kak_decomposition_rejects_non_unitary_s0_34_s0_34_s0_34():
    with pytest.raises(ValueError, match='4x4 unitary'):
        decompositions.kak_decomposition(np.eye(3))

def test_kak_vector_identity_s0_35_s0_35_s0_35():
    v = decompositions.kak_vector(np.eye(4))
    assert np.allclose(v, (0, 0, 0), atol=1e-06)

def test_kak_vector_batch_s0_36_s0_36_s0_36():
    us = np.array([np.eye(4), np.eye(4)])
    v = decompositions.kak_vector(us)
    assert v.shape == (2, 3)
    assert np.allclose(v, 0, atol=1e-06)

def test_kak_vector_empty_s0_37_s0_37_s0_37():
    v = decompositions.kak_vector(np.zeros((0, 4, 4)))
    assert v.shape == (0, 3)

def test_kak_vector_rejects_bad_shape_s0_38_s0_38_s0_38():
    with pytest.raises(ValueError, match='shape'):
        decompositions.kak_vector(np.eye(3))

def test_kak_vector_rejects_negative_atol_s0_39_s0_39_s0_39():
    with pytest.raises(ValueError, match='atol'):
        decompositions.kak_vector(np.eye(4), atol=-1)

def test_kak_vector_rejects_non_unitary_s0_40_s0_40_s0_40():
    with pytest.raises(ValueError, match='unitary'):
        decompositions.kak_vector(np.ones((4, 4)))

def test_kak_vector_roundtrip_s0_41_s0_41_s0_41():
    u = cirq.testing.random_unitary(4, random_state=np.random.RandomState(7))
    v = decompositions.kak_vector(u)
    assert v.shape == (3,)
    assert np.all(np.abs(v) <= np.pi / 4 + 1e-06)

def test_num_cnots_required_identity_s0_42_s0_42_s0_42():
    assert decompositions.num_cnots_required(np.eye(4)) == 0

def test_num_cnots_required_cnot_s0_43_s0_43_s0_43():
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)
    assert decompositions.num_cnots_required(cnot) == 1

def test_num_cnots_required_rejects_bad_shape_s0_44_s0_44_s0_44():
    with pytest.raises(ValueError, match='shape'):
        decompositions.num_cnots_required(np.eye(3))

def test_num_cnots_required_random_s0_45_s0_45_s0_45():
    u = cirq.testing.random_unitary(4, random_state=np.random.RandomState(8))
    n = decompositions.num_cnots_required(u)
    assert n in (0, 1, 2, 3)

def test_extract_right_diag_identity_s0_46_s0_46_s0_46():
    d = decompositions.extract_right_diag(np.eye(4))
    assert d.shape == (4, 4)
    assert np.allclose(np.diag(d)[0], 1)
    assert np.allclose(np.diag(d)[3], 1)

def test_extract_right_diag_is_diagonal_s0_47_s0_47_s0_47():
    u = cirq.testing.random_unitary(4, random_state=np.random.RandomState(9))
    d = decompositions.extract_right_diag(u)
    off_diag = d - np.diag(np.diag(d))
    assert np.allclose(off_diag, 0, atol=1e-08)

def test_scatter_plot_normalized_kak_interaction_coefficients_s0_48_s0_48_s0_48():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    result = decompositions.scatter_plot_normalized_kak_interaction_coefficients([np.eye(4)], ax=ax)
    assert result is ax
    assert ax.get_xlim() == (0, 1)
    assert ax.get_ylim() == (-1, 1)
    assert ax.get_zlim() == (0, 1)
    plt.close(fig)

def test_scatter_plot_normalized_kak_interaction_coefficients_no_frame_s0_49_s0_49_s0_49():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    result = decompositions.scatter_plot_normalized_kak_interaction_coefficients([np.eye(4)], include_frame=False, ax=ax)
    assert result is ax
    plt.close(fig)
import math
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions, predicates

def test_deconstruct_single_qubit_matrix_into_angles_identity_s1_1_s0_50_s0_50():
    z, y, x = decompositions.deconstruct_single_qubit_matrix_into_angles(np.eye(2))
    assert abs(z) < 1e-08
    assert abs(y) < 1e-08
    assert abs(x) < 1e-08

def test_deconstruct_single_qubit_matrix_into_angles_returns_finite_s1_2_s0_51_s0_51():
    for _ in range(5):
        mat = cirq.testing.random_unitary(2)
        z, y, x = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
        assert math.isfinite(z)
        assert math.isfinite(y)
        assert math.isfinite(x)
        assert 0 <= y <= np.pi + 1e-08

def test_deconstruct_single_qubit_matrix_into_angles_consistency_s1_3_s0_52_s0_52():
    for _ in range(5):
        mat = cirq.testing.random_unitary(2)
        z, y, x = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
        rz1 = np.diag([np.exp(-1j * x / 2), np.exp(1j * x / 2)])
        ry = np.array([[np.cos(y / 2), -np.sin(y / 2)], [np.sin(y / 2), np.cos(y / 2)]])
        rz2 = np.diag([np.exp(-1j * z / 2), np.exp(1j * z / 2)])
        reconstructed = rz1 @ ry @ rz2
        assert cirq.allclose_up_to_global_phase(mat, reconstructed)

def test_unitary_eig_rejects_non_normal_s1_4_s0_53_s0_53():
    mat = np.array([[1.0, 2.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match='normal'):
        decompositions.unitary_eig(mat)

def test_unitary_eig_skips_check_s1_5_s0_54_s0_54():
    mat = np.array([[1.0, 2.0], [0.0, 1.0]])
    vals, vecs = decompositions.unitary_eig(mat, check_preconditions=False)
    assert vals.shape == (2,)
    assert vecs.shape == (2, 2)

def test_unitary_eig_hermitian_s1_6_s0_55_s0_55():
    mat = np.array([[1.0, 0.0], [0.0, -1.0]])
    vals, vecs = decompositions.unitary_eig(mat)
    np.testing.assert_allclose(sorted(vals.real), [-1.0, 1.0], atol=1e-08)

def test_map_eigenvalues_identity_s1_7_s0_56_s0_56():
    mat = np.eye(2)
    out = decompositions.map_eigenvalues(mat, lambda v: v)
    np.testing.assert_allclose(out, mat, atol=1e-08)

def test_map_eigenvalues_square_s1_8_s0_57_s0_57():
    mat = np.diag([2.0, 3.0])
    out = decompositions.map_eigenvalues(mat, lambda v: v * v)
    np.testing.assert_allclose(out, np.diag([4.0, 9.0]), atol=1e-08)

def test_kron_factor_4x4_to_2x2s_identity_s1_9_s0_58_s0_58():
    g, a, b = decompositions.kron_factor_4x4_to_2x2s(np.eye(4))
    assert abs(abs(g) - 1) < 1e-08
    np.testing.assert_allclose(np.kron(a, b) * g, np.eye(4), atol=1e-08)

def test_kron_factor_4x4_to_2x2s_invalid_s1_10_s0_59_s0_59():
    mat = np.eye(4)
    mat[0, 0] = 2.0
    with pytest.raises(ValueError, match='Invalid 4x4 kronecker product'):
        decompositions.kron_factor_4x4_to_2x2s(mat)

def test_kron_factor_4x4_to_2x2s_roundtrip_s1_11_s0_60_s0_60():
    a = cirq.testing.random_unitary(2)
    b = cirq.testing.random_unitary(2)
    mat = np.kron(a, b)
    g, a2, b2 = decompositions.kron_factor_4x4_to_2x2s(mat)
    np.testing.assert_allclose(g * np.kron(a2, b2), mat, atol=1e-06)

def test_so4_to_magic_su2s_rejects_bad_shape_s1_12_s0_61_s0_61():
    with pytest.raises(ValueError, match='4x4 special orthogonal'):
        decompositions.so4_to_magic_su2s(np.eye(3))

def test_so4_to_magic_su2s_rejects_non_so_s1_13_s0_62_s0_62():
    with pytest.raises(ValueError, match='4x4 special orthogonal'):
        decompositions.so4_to_magic_su2s(np.eye(4) * 2)

def test_so4_to_magic_su2s_skips_check_s1_14_s0_63_s0_63():
    a, b = decompositions.so4_to_magic_su2s(np.eye(4), check_preconditions=False)
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)

def test_axis_angle_decomposition_rejects_unnormalized_axis_s1_15_s0_64_s0_64():
    with pytest.raises(ValueError, match='normalized'):
        decompositions.AxisAngleDecomposition(angle=0.5, axis=(1.0, 1.0, 0.0), global_phase=1.0)

def test_axis_angle_decomposition_canonicalize_negative_axis_s1_16_s0_65_s0_65():
    d = decompositions.AxisAngleDecomposition(angle=0.5, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis[0] > 0
    assert abs(c.angle + 0.5) < 1e-08

def test_axis_angle_decomposition_canonicalize_large_angle_s1_17_s0_66_s0_66():
    d = decompositions.AxisAngleDecomposition(angle=10 * np.pi, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert -np.pi - 1e-08 <= c.angle <= np.pi + 1e-08

def test_axis_angle_decomposition_unitary_roundtrip_s1_18_s0_67_s0_67():
    d = decompositions.AxisAngleDecomposition(angle=0.7, axis=(0.0, 1.0, 0.0), global_phase=np.exp(1j * 0.3))
    u = cirq.unitary(d)
    assert predicates.is_unitary(u)

def test_axis_angle_decomposition_str_and_repr_s1_19_s0_68_s0_68():
    d = decompositions.AxisAngleDecomposition(angle=0.5, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    s = str(d)
    assert 'π' in s
    r = repr(d)
    assert 'AxisAngleDecomposition' in r

def test_axis_angle_identity_s1_20_s0_69_s0_69():
    d = decompositions.axis_angle(np.eye(2))
    assert abs(d.angle) < 1e-08

def test_axis_angle_roundtrip_s1_21_s0_70_s0_70():
    for _ in range(5):
        u = cirq.testing.random_unitary(2)
        d = decompositions.axis_angle(u)
        np.testing.assert_allclose(cirq.unitary(d), u, atol=1e-06)

def test_kak_decomposition_defaults_s1_22_s0_71_s0_71():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert k.global_phase == 1
    assert k.single_qubit_operations_before[0].shape == (2, 2)
    assert k.single_qubit_operations_after[1].shape == (2, 2)

def test_kak_decomposition_unitary_and_str_s1_23_s0_72_s0_72():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    u = cirq.unitary(k)
    assert u.shape == (4, 4)
    assert predicates.is_unitary(u)
    s = str(k)
    assert 'KAK' in s
    r = repr(k)
    assert 'KakDecomposition' in r

def test_kak_decomposition_equality_s1_24_s0_73_s0_73():
    k1 = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    k2 = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert k1 == k2

def test_kak_canonicalize_vector_identity_s1_25_s0_74_s0_74():
    k = decompositions.kak_canonicalize_vector(0.0, 0.0, 0.0)
    np.testing.assert_allclose(k.interaction_coefficients, (0.0, 0.0, 0.0), atol=1e-08)

def test_kak_canonicalize_vector_ordering_s1_26_s0_75_s0_75():
    k = decompositions.kak_canonicalize_vector(0.1, 0.3, 0.2)
    x, y, z = k.interaction_coefficients
    assert abs(x) >= abs(y) >= abs(z) - 1e-08

def test_kak_canonicalize_vector_roundtrip_unitary_s1_27_s0_76_s0_76():
    k = decompositions.kak_canonicalize_vector(0.2, 0.3, 0.4)
    u = cirq.unitary(k)
    assert predicates.is_unitary(u)

def test_kak_decomposition_rejects_non_unitary_s1_28_s0_77_s0_77():
    with pytest.raises(ValueError, match='4x4 unitary'):
        decompositions.kak_decomposition(np.eye(4) * 2)

def test_kak_decomposition_rejects_bad_shape_s1_29_s0_78_s0_78():
    with pytest.raises(ValueError, match='4x4 unitary'):
        decompositions.kak_decomposition(np.eye(3))

def test_kak_decomposition_passthrough_s1_30_s0_79_s0_79():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert decompositions.kak_decomposition(k) is k

def test_kak_decomposition_roundtrip_s1_31_s0_80_s0_80():
    u = cirq.testing.random_unitary(4)
    k = decompositions.kak_decomposition(u)
    np.testing.assert_allclose(cirq.unitary(k), u, atol=1e-06)

def test_kak_decomposition_skips_check_s1_32_s0_81_s0_81():
    u = cirq.testing.random_unitary(4)
    k = decompositions.kak_decomposition(u, check_preconditions=False)
    assert k.interaction_coefficients is not None

def test_kak_vector_empty_s1_33_s0_82_s0_82():
    out = decompositions.kak_vector(np.zeros((0, 4, 4), dtype=np.complex128))
    assert out.shape == (0, 3)

def test_kak_vector_bad_shape_s1_34_s0_83_s0_83():
    with pytest.raises(ValueError, match='shape'):
        decompositions.kak_vector(np.eye(3))

def test_kak_vector_negative_atol_s1_35_s0_84_s0_84():
    with pytest.raises(ValueError, match='atol'):
        decompositions.kak_vector(np.eye(4), atol=-1.0)

def test_kak_vector_rejects_non_unitary_s1_36_s0_85_s0_85():
    with pytest.raises(ValueError, match='unitary'):
        decompositions.kak_vector(np.eye(4) * 2)

def test_kak_vector_identity_s1_37_s0_86_s0_86():
    out = decompositions.kak_vector(np.eye(4))
    np.testing.assert_allclose(out, np.zeros(3), atol=1e-08)

def test_kak_vector_batch_s1_38_s0_87_s0_87():
    u1 = cirq.testing.random_unitary(4)
    u2 = cirq.testing.random_unitary(4)
    batch = np.stack([u1, u2])
    out = decompositions.kak_vector(batch)
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out[0], decompositions.kak_vector(u1), atol=1e-08)

def test_kak_vector_skips_check_s1_39_s0_88_s0_88():
    out = decompositions.kak_vector(np.eye(4), check_preconditions=False)
    np.testing.assert_allclose(out, np.zeros(3), atol=1e-08)

def test_num_cnots_required_bad_shape_s1_40_s0_89_s0_89():
    with pytest.raises(ValueError, match='shape'):
        decompositions.num_cnots_required(np.eye(3))

def test_num_cnots_required_identity_s1_41_s0_90_s0_90():
    assert decompositions.num_cnots_required(np.eye(4)) == 0

def test_num_cnots_required_cnot_s1_42_s0_91_s0_91():
    cnot = cirq.unitary(cirq.CNOT)
    assert decompositions.num_cnots_required(cnot) == 1

def test_num_cnots_required_random_s1_43_s0_92_s0_92():
    u = cirq.testing.random_unitary(4)
    n = decompositions.num_cnots_required(u)
    assert n in (0, 1, 2, 3)

def test_extract_right_diag_identity_s1_44_s0_93_s0_93():
    d = decompositions.extract_right_diag(np.eye(4))
    assert d.shape == (4, 4)
    np.testing.assert_allclose(np.diag(d), np.ones(4), atol=1e-08)

def test_extract_right_diag_is_diagonal_s1_45_s0_94_s0_94():
    u = cirq.testing.random_unitary(4)
    d = decompositions.extract_right_diag(u)
    off_diag = d - np.diag(np.diag(d))
    np.testing.assert_allclose(off_diag, np.zeros_like(off_diag), atol=1e-08)

def test_scatter_plot_normalized_kak_interaction_coefficients_returns_ax_s1_46_s0_95_s0_95():
    import matplotlib
    matplotlib.use('Agg')
    u = cirq.testing.random_unitary(4)
    ax = decompositions.scatter_plot_normalized_kak_interaction_coefficients([u])
    assert ax is not None

def test_scatter_plot_normalized_kak_interaction_coefficients_no_frame_s1_47_s0_96_s0_96():
    import matplotlib
    matplotlib.use('Agg')
    u = cirq.testing.random_unitary(4)
    ax = decompositions.scatter_plot_normalized_kak_interaction_coefficients([u], include_frame=False)
    assert ax is not None

def test_scatter_plot_normalized_kak_interaction_coefficients_empty_s1_48_s0_97_s0_97():
    import matplotlib
    matplotlib.use('Agg')
    ax = decompositions.scatter_plot_normalized_kak_interaction_coefficients([])
    assert ax is not None
import numpy as np
import cirq
from cirq.linalg import decompositions

def test_kak_vector_scale_matches_known_cz_s1_1_s0_98():
    out = decompositions.kak_vector(cirq.unitary(cirq.CZ))
    np.testing.assert_allclose(out, np.array([np.pi / 4, 0.0, 0.0]), atol=1e-08)

def test_kak_vector_scale_matches_known_iswap_s1_2_s0_99():
    out = decompositions.kak_vector(cirq.unitary(cirq.ISWAP))
    np.testing.assert_allclose(out, np.array([np.pi / 4, np.pi / 4, 0.0]), atol=1e-08)

# === Segment 1 ===
import numpy as np
import cirq
from cirq.linalg.decompositions import AxisAngleDecomposition

def test_canonicalize_angle_at_negative_pi_plus_atol_boundary_s1_1():
    atol = 1e-08
    angle = -np.pi + atol
    original = AxisAngleDecomposition(axis=(1.0, 0.0, 0.0), angle=angle, global_phase=0.5)
    canonical = original.canonicalize(atol=atol)
    np.testing.assert_allclose(canonical.angle, np.pi + atol, atol=1e-12)
    np.testing.assert_allclose(canonical.global_phase, -0.5, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(canonical), cirq.unitary(original), atol=1e-08)
