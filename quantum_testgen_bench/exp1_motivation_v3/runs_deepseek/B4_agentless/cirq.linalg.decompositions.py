# === Segment 0 ===
import cmath
import math
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions

def _random_unitary_2x2(rng):
    z = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    return q * (d / np.abs(d))

def _random_unitary_4x4(rng):
    z = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    return q * (d / np.abs(d))

def _assert_equal_up_to_phase(a, b, atol=1e-06):
    """Assert a == phase * b for some unit-modulus phase."""
    assert a.shape == b.shape
    inner = np.sum(a.conj() * b)
    if abs(inner) < 1e-12:
        inner = np.sum(b.conj() * a)
        assert abs(inner) > 1e-12, 'matrices are not proportional'
        phase = inner / abs(inner)
        assert np.allclose(a, np.conj(phase) * b, atol=atol)
    else:
        phase = inner / abs(inner)
        assert np.allclose(a, phase * b, atol=atol)

def _reconstruct_zyz(right, rotation, bottom):
    """Reconstruct Z(right) . Y(rotation) . Z(bottom) using the convention
    matching `deconstruct_single_qubit_matrix_into_angles`."""
    z1 = np.diag([1.0, np.exp(1j * right)])
    c, s = (np.cos(rotation), np.sin(rotation))
    y = np.array([[c, -s], [s, c]])
    z2 = np.diag([1.0, np.exp(1j * bottom)])
    return z1 @ y @ z2

def test_deconstruct_identity_s0_1():
    right, rotation, bottom = decompositions.deconstruct_single_qubit_matrix_into_angles(np.eye(2))
    assert not np.isnan(right)
    assert not np.isnan(rotation)
    assert not np.isnan(bottom)
    recon = _reconstruct_zyz(right, rotation, bottom)
    _assert_equal_up_to_phase(recon, np.eye(2), atol=1e-06)

def test_deconstruct_zero_offdiagonal_no_nan_s0_2():
    mat = np.diag([1, np.exp(1j * 0.3)])
    right, rotation, bottom = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    assert not np.isnan(right)
    assert not np.isnan(rotation)
    assert not np.isnan(bottom)

def test_deconstruct_zero_diagonal_no_nan_s0_3():
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    right, rotation, bottom = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    assert not np.isnan(right)
    assert not np.isnan(rotation)
    assert not np.isnan(bottom)

def test_unitary_eig_non_normal_raises_s0_4():
    mat = np.array([[1, 2], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='normal'):
        decompositions.unitary_eig(mat, check_preconditions=True)

def test_unitary_eig_non_normal_no_check_s0_5():
    mat = np.array([[1, 2], [0, 1]], dtype=complex)
    vals, vecs = decompositions.unitary_eig(mat, check_preconditions=False)
    assert vals.shape == (2,)
    assert vecs.shape == (2, 2)

def test_unitary_eig_hermitian_s0_6():
    mat = np.array([[1, 1j], [-1j, 1]], dtype=complex)
    vals, vecs = decompositions.unitary_eig(mat)
    recon = vecs @ np.diag(vals) @ np.conj(vecs.T)
    assert np.allclose(recon, mat, atol=1e-08)
    assert np.allclose(vecs @ np.conj(vecs.T), np.eye(2), atol=1e-08)

def test_unitary_eig_normal_not_hermitian_s0_7():
    mat = np.diag([1, 1j]).astype(complex)
    vals, vecs = decompositions.unitary_eig(mat)
    recon = vecs @ np.diag(vals) @ np.conj(vecs.T)
    assert np.allclose(recon, mat, atol=1e-08)

def test_unitary_eig_atol_boundary_s0_8():
    mat = np.array([[1, 1e-10], [0, 1]], dtype=complex)
    vals, vecs = decompositions.unitary_eig(mat, atol=1e-06)
    assert vals.shape == (2,)

def test_map_eigenvalues_identity_s0_9():
    rng = np.random.default_rng(5)
    mat = _random_unitary_2x2(rng)
    out = decompositions.map_eigenvalues(mat, lambda v: v)
    assert np.allclose(out, mat, atol=1e-06)

def test_map_eigenvalues_exp_hermitian_is_unitary_s0_10():
    mat = np.array([[1, 1j], [-1j, 1]], dtype=complex)
    out = decompositions.map_eigenvalues(mat, lambda v: np.exp(1j * v))
    assert np.allclose(out @ np.conj(out.T), np.eye(2), atol=1e-06)

def test_map_eigenvalues_non_normal_raises_s0_11():
    mat = np.array([[1, 2], [0, 1]], dtype=complex)
    with pytest.raises(ValueError):
        decompositions.map_eigenvalues(mat, lambda v: v)

def test_kron_factor_roundtrip_s0_12():
    rng = np.random.default_rng(99)
    for _ in range(10):
        a = _random_unitary_2x2(rng)
        b = _random_unitary_2x2(rng)
        mat = np.kron(a, b)
        g, fa, fb = decompositions.kron_factor_4x4_to_2x2s(mat)
        assert np.allclose(mat, g * np.kron(fa, fb), atol=1e-06)
        assert abs(abs(g) - 1) < 1e-06

def test_kron_factor_invalid_s0_13():
    mat = np.eye(4, dtype=complex)
    mat[0, 0] = 1
    mat[0, 1] = 1
    with pytest.raises(ValueError, match='Invalid 4x4 kronecker product.'):
        decompositions.kron_factor_4x4_to_2x2s(mat)

def test_kron_factor_zero_matrix_s0_14():
    mat = np.zeros((4, 4), dtype=complex)
    with pytest.raises(ValueError, match='Invalid 4x4 kronecker product.'):
        decompositions.kron_factor_4x4_to_2x2s(mat)

def test_kron_factor_negative_real_g_s0_15():
    a = np.array([[0, 1], [1, 0]], dtype=complex)
    b = np.array([[0, 1], [1, 0]], dtype=complex)
    mat = np.kron(a, b)
    g, fa, fb = decompositions.kron_factor_4x4_to_2x2s(mat)
    assert np.real(g) >= 0
    assert np.allclose(mat, g * np.kron(fa, fb), atol=1e-06)

def test_so4_to_magic_su2s_roundtrip_s0_16():
    rng = np.random.default_rng(7)
    for _ in range(5):
        a = _random_unitary_2x2(rng)
        b = _random_unitary_2x2(rng)
        ab = np.kron(a, b)
        mat = decompositions.MAGIC_CONJ_T @ ab @ decompositions.MAGIC
        if not cirq.is_special_orthogonal(mat):
            continue
        ra, rb = decompositions.so4_to_magic_su2s(mat)
        recon = decompositions.MAGIC @ np.kron(ra, rb) @ decompositions.MAGIC_CONJ_T
        assert np.allclose(recon, mat, atol=1e-06)

def test_so4_to_magic_su2s_invalid_s0_17():
    with pytest.raises(ValueError):
        decompositions.so4_to_magic_su2s(np.eye(3))

def test_axis_angle_decomposition_normalization_error_s0_18():
    with pytest.raises(ValueError, match='normalized'):
        decompositions.AxisAngleDecomposition(angle=1.0, axis=(1, 1, 0), global_phase=1.0)

def test_axis_angle_decomposition_unitary_roundtrip_s0_19():
    rng = np.random.default_rng(11)
    for _ in range(10):
        mat = _random_unitary_2x2(rng)
        aa = decompositions.axis_angle(mat)
        assert np.allclose(cirq.unitary(aa), mat, atol=1e-06)

def test_axis_angle_identity_s0_20():
    aa = decompositions.axis_angle(np.eye(2))
    assert aa.angle == 0
    assert np.allclose(cirq.unitary(aa), np.eye(2), atol=1e-06)

def test_axis_angle_canonicalize_s0_21():
    aa = decompositions.AxisAngleDecomposition(angle=3 * np.pi, axis=(1, 0, 0), global_phase=1.0)
    canon = aa.canonicalize()
    assert -np.pi <= canon.angle <= np.pi
    assert np.allclose(cirq.unitary(canon), cirq.unitary(aa), atol=1e-06)

def test_axis_angle_equality_s0_22():
    a = decompositions.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1.0)
    b = decompositions.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1.0)
    assert a == b
    c = decompositions.AxisAngleDecomposition(angle=0.6, axis=(1, 0, 0), global_phase=1.0)
    assert a != c

def test_axis_angle_str_repr_s0_23():
    aa = decompositions.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1.0)
    s = str(aa)
    r = repr(aa)
    assert 'π' in s
    assert 'AxisAngleDecomposition' in r

def test_kak_decomposition_unitary_roundtrip_s0_24():
    rng = np.random.default_rng(21)
    for _ in range(5):
        mat = _random_unitary_4x4(rng)
        kak = decompositions.kak_decomposition(mat)
        assert np.allclose(cirq.unitary(kak), mat, atol=1e-06)

def test_kak_decomposition_identity_input_s0_25():
    kak = decompositions.kak_decomposition(np.eye(4))
    assert np.allclose(cirq.unitary(kak), np.eye(4), atol=1e-06)

def test_kak_decomposition_passthrough_s0_26():
    kak = decompositions.kak_decomposition(np.eye(4))
    assert decompositions.kak_decomposition(kak) is kak

def test_kak_decomposition_invalid_shape_s0_27():
    with pytest.raises(ValueError, match='4x4 unitary'):
        decompositions.kak_decomposition(np.eye(3))

def test_kak_decomposition_non_unitary_s0_28():
    with pytest.raises(ValueError, match='4x4 unitary'):
        decompositions.kak_decomposition(np.zeros((4, 4)))

def test_kak_decomposition_str_repr_s0_29():
    kak = decompositions.kak_decomposition(np.eye(4))
    s = str(kak)
    r = repr(kak)
    assert 'KAK' in s
    assert 'KakDecomposition' in r

def test_kak_decomposition_equality_s0_30():
    a = decompositions.kak_decomposition(np.eye(4))
    b = decompositions.kak_decomposition(np.eye(4))
    assert a == b

def test_kak_canonicalize_vector_basic_s0_31():
    kak = decompositions.kak_canonicalize_vector(0.1, 0.2, 0.3)
    x, y, z = kak.interaction_coefficients
    assert abs(x) >= abs(y) >= abs(z)
    assert x >= 0
    assert y >= 0

def test_kak_canonicalize_vector_negative_s0_32():
    kak = decompositions.kak_canonicalize_vector(-0.1, -0.2, -0.3)
    x, y, z = kak.interaction_coefficients
    assert abs(x) >= abs(y) >= abs(z)
    assert x >= 0

def test_kak_canonicalize_vector_large_s0_33():
    kak = decompositions.kak_canonicalize_vector(2.0, 3.0, 4.0)
    x, y, z = kak.interaction_coefficients
    assert -np.pi / 4 <= x <= np.pi / 4
    assert abs(x) >= abs(y) >= abs(z)

def test_kak_canonicalize_vector_boundary_s0_34():
    kak = decompositions.kak_canonicalize_vector(np.pi / 4, 0.0, -0.1)
    x, y, z = kak.interaction_coefficients
    assert x >= 0

def test_kak_vector_identity_s0_35():
    v = decompositions.kak_vector(np.eye(4))
    assert np.allclose(v, np.zeros(3), atol=1e-06)

def test_kak_vector_batch_s0_36():
    mats = np.stack([np.eye(4), np.eye(4)])
    v = decompositions.kak_vector(mats)
    assert v.shape == (2, 3)
    assert np.allclose(v, np.zeros((2, 3)), atol=1e-06)

def test_kak_vector_empty_s0_37():
    v = decompositions.kak_vector(np.zeros((0, 4, 4), dtype=complex))
    assert v.shape == (0, 3)

def test_kak_vector_bad_shape_s0_38():
    with pytest.raises(ValueError, match='shape'):
        decompositions.kak_vector(np.eye(3))

def test_kak_vector_negative_atol_s0_39():
    with pytest.raises(ValueError, match='atol'):
        decompositions.kak_vector(np.eye(4), atol=-1.0)

def test_kak_vector_non_unitary_s0_40():
    with pytest.raises(ValueError, match='unitary'):
        decompositions.kak_vector(np.zeros((4, 4)))

def test_kak_vector_roundtrip_with_kak_decomposition_s0_41():
    rng = np.random.default_rng(33)
    for _ in range(5):
        mat = _random_unitary_4x4(rng)
        kak = decompositions.kak_decomposition(mat)
        v = decompositions.kak_vector(mat)
        assert np.allclose(v, np.array(kak.interaction_coefficients), atol=1e-06)

def test_num_cnots_identity_s0_42():
    assert decompositions.num_cnots_required(np.eye(4)) == 0

def test_num_cnots_bad_shape_s0_43():
    with pytest.raises(ValueError, match='4,4'):
        decompositions.num_cnots_required(np.eye(3))

def test_num_cnots_returns_valid_range_s0_44():
    rng = np.random.default_rng(44)
    for _ in range(10):
        mat = _random_unitary_4x4(rng)
        n = decompositions.num_cnots_required(mat)
        assert n in (0, 1, 2, 3)

def test_num_cnots_cnot_s0_45():
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    assert decompositions.num_cnots_required(cnot) == 1

def test_extract_right_diag_identity_s0_46():
    d = decompositions.extract_right_diag(np.eye(4))
    assert np.allclose(d, np.eye(4), atol=1e-06)
    assert np.allclose(np.diag(np.diag(d)), d)

def test_extract_right_diag_shape_and_unitary_s0_47():
    rng = np.random.default_rng(55)
    for _ in range(5):
        mat = _random_unitary_4x4(rng)
        d = decompositions.extract_right_diag(mat)
        assert d.shape == (4, 4)
        assert np.allclose(d, np.diag(np.diag(d)), atol=1e-06)
        assert np.allclose(d @ np.conj(d.T), np.eye(4), atol=1e-06)

def test_scatter_plot_single_ndarray_s0_48():
    import matplotlib
    matplotlib.use('Agg')
    ax = decompositions.scatter_plot_normalized_kak_interaction_coefficients(np.eye(4))
    assert ax is not None

def test_scatter_plot_iterable_s0_49():
    import matplotlib
    matplotlib.use('Agg')
    ax = decompositions.scatter_plot_normalized_kak_interaction_coefficients([np.eye(4), np.eye(4)])
    assert ax is not None

def test_scatter_plot_no_frame_s0_50():
    import matplotlib
    matplotlib.use('Agg')
    ax = decompositions.scatter_plot_normalized_kak_interaction_coefficients([np.eye(4)], include_frame=False)
    assert ax is not None

def test_scatter_plot_with_kak_decomposition_s0_51():
    import matplotlib
    matplotlib.use('Agg')
    kak = decompositions.kak_decomposition(np.eye(4))
    ax = decompositions.scatter_plot_normalized_kak_interaction_coefficients([kak])
    assert ax is not None

def test_kak_decomposition_cnot_s0_52():
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    kak = decompositions.kak_decomposition(cnot)
    assert np.allclose(cirq.unitary(kak), cnot, atol=1e-06)
    assert decompositions.num_cnots_required(cnot) == 1

def test_kak_decomposition_swap_s0_53():
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    kak = decompositions.kak_decomposition(swap)
    assert np.allclose(cirq.unitary(kak), swap, atol=1e-06)

def test_kak_decomposition_random_consistency_s0_54():
    rng = np.random.default_rng(77)
    for _ in range(5):
        mat = _random_unitary_4x4(rng)
        kak = decompositions.kak_decomposition(mat)
        assert np.allclose(cirq.unitary(kak), mat, atol=1e-06)
        v = decompositions.kak_vector(mat)
        assert np.allclose(v, np.array(kak.interaction_coefficients), atol=1e-06)

def test_kak_decomposition_no_check_preconditions_s0_55():
    mat = np.eye(4) * 2.0
    try:
        decompositions.kak_decomposition(mat, check_preconditions=False)
    except ValueError as e:
        assert '4x4 unitary' not in str(e)

def test_axis_angle_canonicalize_roundtrip_many_s0_56():
    rng = np.random.default_rng(88)
    for _ in range(20):
        mat = _random_unitary_2x2(rng)
        aa = decompositions.axis_angle(mat)
        canon = aa.canonicalize()
        assert np.allclose(cirq.unitary(canon), mat, atol=1e-06)
        assert -np.pi <= canon.angle <= np.pi

def test_axis_angle_decomposition_value_equality_canonical_s0_57():
    a = decompositions.axis_angle(np.array([[0, 1], [1, 0]], dtype=complex))
    b = decompositions.axis_angle(np.array([[0, 1], [1, 0]], dtype=complex))
    assert a == b

def test_kron_factor_non_unitary_but_kronecker_s0_58():
    a = np.array([[1, 0], [0, 2]], dtype=complex)
    b = np.array([[1, 0], [0, 3]], dtype=complex)
    mat = np.kron(a, b)
    g, fa, fb = decompositions.kron_factor_4x4_to_2x2s(mat)
    assert np.allclose(mat, g * np.kron(fa, fb), atol=1e-06)

def test_kron_factor_single_nonzero_entry_s0_59():
    mat = np.zeros((4, 4), dtype=complex)
    mat[0, 0] = 1.0
    g, fa, fb = decompositions.kron_factor_4x4_to_2x2s(mat)
    assert np.allclose(mat, g * np.kron(fa, fb), atol=1e-06)

def test_unitary_eig_4x4_unitary_s0_60():
    rng = np.random.default_rng(101)
    mat = _random_unitary_4x4(rng)
    vals, vecs = decompositions.unitary_eig(mat)
    recon = vecs @ np.diag(vals) @ np.conj(vecs.T)
    assert np.allclose(recon, mat, atol=1e-06)
    assert np.allclose(vecs @ np.conj(vecs.T), np.eye(4), atol=1e-06)

def test_unitary_eig_4x4_hermitian_s0_61():
    rng = np.random.default_rng(102)
    z = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    mat = z + np.conj(z.T)
    vals, vecs = decompositions.unitary_eig(mat)
    recon = vecs @ np.diag(vals) @ np.conj(vecs.T)
    assert np.allclose(recon, mat, atol=1e-06)

def test_map_eigenvalues_4x4_identity_s0_62():
    rng = np.random.default_rng(103)
    mat = _random_unitary_4x4(rng)
    out = decompositions.map_eigenvalues(mat, lambda v: v)
    assert np.allclose(out, mat, atol=1e-06)

def test_map_eigenvalues_4x4_exp_s0_63():
    rng = np.random.default_rng(104)
    z = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    mat = z + np.conj(z.T)
    out = decompositions.map_eigenvalues(mat, lambda v: np.exp(1j * v))
    assert np.allclose(out @ np.conj(out.T), np.eye(4), atol=1e-06)

def test_num_cnots_swap_s0_64():
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    n = decompositions.num_cnots_required(swap)
    assert n in (2, 3)

def test_num_cnots_product_of_single_qubit_s0_65():
    a = np.array([[0, 1], [1, 0]], dtype=complex)
    b = np.array([[1, 0], [0, 1j]], dtype=complex)
    mat = np.kron(a, b)
    assert decompositions.num_cnots_required(mat) == 0

# === Segment 1 ===
import cmath
import math
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions

def _random_unitary(n, seed):
    rng = np.random.RandomState(seed)
    m = rng.randn(n, n) + 1j * rng.randn(n, n)
    q, r = np.linalg.qr(m)
    return q * (np.diag(r) / np.abs(np.diag(r)))

def _special_unitary(n, seed):
    u = _random_unitary(n, seed)
    return u / np.sqrt(np.linalg.det(u))

def _random_su2(seed):
    return _special_unitary(2, seed)

def _phase_matrix(angle):
    return np.diag([1, np.exp(1j * angle)])

def _rotation_matrix(angle):
    c, s = (np.cos(angle), np.sin(angle))
    return np.array([[c, -s], [s, c]])

def _reconstruct_zyz_s1(right, rot, bottom):
    return _phase_matrix(right) @ _rotation_matrix(rot) @ _phase_matrix(bottom)

def _global_phase_ratio(recon, mat):
    """Return scalar c such that recon ~= c * mat, using the largest-magnitude entry."""
    idx = np.unravel_index(np.argmax(np.abs(mat)), mat.shape)
    m = mat[idx]
    r = recon[idx]
    if abs(m) < 1e-12:
        return 1.0
    return r / m

def _assert_up_to_global_phase(recon, mat, atol=1e-08):
    ratio = _global_phase_ratio(recon, mat)
    np.testing.assert_allclose(recon, mat * ratio, atol=atol)

def test_deconstruct_identity_s1_1():
    right, rot, bottom = decompositions.deconstruct_single_qubit_matrix_into_angles(np.eye(2))
    assert not math.isnan(right)
    assert not math.isnan(rot)
    assert not math.isnan(bottom)

def test_deconstruct_zero_offdiag_no_nan_s1_2():
    mat = np.diag([1, 1j])
    right, rot, bottom = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    assert not math.isnan(right)
    assert not math.isnan(rot)
    assert not math.isnan(bottom)

def test_deconstruct_zero_diag_no_nan_s1_3():
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    right, rot, bottom = decompositions.deconstruct_single_qubit_matrix_into_angles(mat)
    assert not math.isnan(right)
    assert not math.isnan(rot)
    assert not math.isnan(bottom)

def test_unitary_eig_non_normal_raises_s1_4():
    mat = np.array([[1, 1], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='normal'):
        decompositions.unitary_eig(mat)

def test_unitary_eig_non_normal_no_check_s1_5():
    mat = np.array([[1, 1], [0, 1]], dtype=complex)
    vals, v = decompositions.unitary_eig(mat, check_preconditions=False)
    assert vals.shape == (2,)
    assert v.shape == (2, 2)

def test_unitary_eig_hermitian_s1_6():
    mat = np.array([[1, 0], [0, -1]], dtype=complex)
    vals, v = decompositions.unitary_eig(mat)
    np.testing.assert_allclose(np.sort(np.real(vals)), [-1, 1], atol=1e-08)
    np.testing.assert_allclose(v @ v.conj().T, np.eye(2), atol=1e-08)

def test_unitary_eig_unitary_s1_7():
    u = _random_unitary(3, 7)
    vals, v = decompositions.unitary_eig(u)
    np.testing.assert_allclose(np.abs(vals), np.ones(3), atol=1e-08)
    np.testing.assert_allclose(v @ v.conj().T, np.eye(3), atol=1e-08)

def test_unitary_eig_normal_not_hermitian_s1_8():
    mat = np.diag([1, 1j]).astype(complex)
    vals, v = decompositions.unitary_eig(mat)
    np.testing.assert_allclose(np.sort(np.abs(vals)), [1, 1], atol=1e-08)

def test_unitary_eig_atol_boundary_s1_9():
    mat = np.array([[1, 1e-12], [0, 1]], dtype=complex)
    vals, v = decompositions.unitary_eig(mat, atol=1e-08)
    assert vals.shape == (2,)

def test_map_eigenvalues_identity_s1_10():
    mat = _random_unitary(3, 11)
    out = decompositions.map_eigenvalues(mat, lambda v: v)
    np.testing.assert_allclose(out, mat, atol=1e-08)

def test_map_eigenvalues_non_normal_raises_s1_11():
    mat = np.array([[1, 1], [0, 1]], dtype=complex)
    with pytest.raises(ValueError):
        decompositions.map_eigenvalues(mat, lambda v: v)

def test_map_eigenvalues_atol_kwarg_s1_12():
    mat = np.diag([1, 1j]).astype(complex)
    out = decompositions.map_eigenvalues(mat, lambda v: v, atol=1e-08)
    np.testing.assert_allclose(out, mat, atol=1e-08)

def test_kron_factor_valid_s1_13():
    a = _random_unitary(2, 1)
    b = _random_unitary(2, 2)
    g = np.exp(1j * 0.7)
    mat = g * np.kron(a, b)
    g2, a2, b2 = decompositions.kron_factor_4x4_to_2x2s(mat)
    np.testing.assert_allclose(mat, g2 * np.kron(a2, b2), atol=1e-08)

def test_kron_factor_non_kronecker_raises_s1_14():
    mat = np.eye(4, dtype=complex)
    mat[0, 1] = 1.0
    with pytest.raises(ValueError, match='Invalid 4x4 kronecker product'):
        decompositions.kron_factor_4x4_to_2x2s(mat)

def test_kron_factor_zero_matrix_raises_s1_15():
    mat = np.zeros((4, 4), dtype=complex)
    with pytest.raises(ValueError):
        decompositions.kron_factor_4x4_to_2x2s(mat)

def test_kron_factor_negative_g_s1_16():
    a = _random_unitary(2, 3)
    b = _random_unitary(2, 4)
    g = -1.0
    mat = g * np.kron(a, b)
    g2, a2, b2 = decompositions.kron_factor_4x4_to_2x2s(mat)
    np.testing.assert_allclose(mat, g2 * np.kron(a2, b2), atol=1e-08)
    assert np.real(g2) >= 0

def test_kron_factor_rtol_atol_s1_17():
    a = _random_unitary(2, 5)
    b = _random_unitary(2, 6)
    mat = np.kron(a, b)
    g2, a2, b2 = decompositions.kron_factor_4x4_to_2x2s(mat, rtol=1e-05, atol=1e-08)
    np.testing.assert_allclose(mat, g2 * np.kron(a2, b2), atol=1e-08)

def test_so4_to_magic_su2s_bad_shape_raises_s1_18():
    with pytest.raises(ValueError, match='special orthogonal'):
        decompositions.so4_to_magic_su2s(np.eye(3))

def test_so4_to_magic_su2s_not_special_orthogonal_raises_s1_19():
    with pytest.raises(ValueError, match='special orthogonal'):
        decompositions.so4_to_magic_su2s(np.eye(4) * 2)

def test_so4_to_magic_su2s_no_check_s1_20():
    mat = np.eye(4)
    a, b = decompositions.so4_to_magic_su2s(mat, check_preconditions=False)
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)

def test_axis_angle_decomposition_normalized_axis_s1_21():
    d = decompositions.AxisAngleDecomposition(angle=0.5, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    assert d.axis == (1.0, 0.0, 0.0)
    assert d.angle == 0.5
    assert d.global_phase == 1.0

def test_axis_angle_decomposition_unnormalized_axis_raises_s1_22():
    with pytest.raises(ValueError, match='normalized'):
        decompositions.AxisAngleDecomposition(angle=0.5, axis=(1.0, 1.0, 0.0), global_phase=1.0)

def test_axis_angle_decomposition_value_equality_s1_23():
    d1 = decompositions.AxisAngleDecomposition(angle=0.5, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    d2 = decompositions.AxisAngleDecomposition(angle=0.5, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    assert d1 == d2

def test_axis_angle_decomposition_value_inequality_s1_24():
    d1 = decompositions.AxisAngleDecomposition(angle=0.5, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    d2 = decompositions.AxisAngleDecomposition(angle=0.6, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    assert d1 != d2

def test_axis_angle_decomposition_unitary_s1_25():
    d = decompositions.AxisAngleDecomposition(angle=0.5, axis=(0.0, 0.0, 1.0), global_phase=1.0)
    u = cirq.unitary(d)
    expected = np.diag([np.exp(-1j * 0.25), np.exp(1j * 0.25)])
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_axis_angle_decomposition_canonicalize_s1_26():
    d = decompositions.AxisAngleDecomposition(angle=4 * np.pi, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert -np.pi <= c.angle <= np.pi

def test_axis_angle_decomposition_canonicalize_negative_sum_s1_27():
    d = decompositions.AxisAngleDecomposition(angle=0.5, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
    c = d.canonicalize()
    assert c.axis[0] >= 0

def test_axis_angle_decomposition_str_s1_28():
    d = decompositions.AxisAngleDecomposition(angle=np.pi, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    s = str(d)
    assert 'X' in s

def test_axis_angle_decomposition_repr_s1_29():
    d = decompositions.AxisAngleDecomposition(angle=0.5, axis=(1.0, 0.0, 0.0), global_phase=1.0)
    r = repr(d)
    assert 'AxisAngleDecomposition' in r

def test_axis_angle_identity_s1_30():
    d = decompositions.axis_angle(np.eye(2))
    assert d.angle == 0
    assert d.axis == (1, 0, 0)

def test_axis_angle_z_rotation_s1_31():
    u = np.diag([np.exp(-1j * 0.3), np.exp(1j * 0.3)])
    d = decompositions.axis_angle(u)
    np.testing.assert_allclose(cirq.unitary(d), u, atol=1e-08)

def test_axis_angle_random_s1_32():
    u = _random_unitary(2, 42)
    d = decompositions.axis_angle(u)
    np.testing.assert_allclose(cirq.unitary(d), u, atol=1e-08)

def test_axis_angle_asserts_unitary_s1_33():
    with pytest.raises(AssertionError):
        decompositions.axis_angle(np.array([[1, 0], [0, 2]], dtype=complex))

def test_axis_angle_asserts_shape_s1_34():
    with pytest.raises(AssertionError):
        decompositions.axis_angle(np.eye(3))

def test_kak_decomposition_defaults_s1_35():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert k.global_phase == 1
    np.testing.assert_allclose(k.single_qubit_operations_before[0], np.eye(2))
    np.testing.assert_allclose(k.single_qubit_operations_after[0], np.eye(2))

def test_kak_decomposition_value_equality_s1_36():
    k1 = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    k2 = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert k1 == k2

def test_kak_decomposition_value_inequality_s1_37():
    k1 = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    k2 = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.4))
    assert k1 != k2

def test_kak_decomposition_unitary_s1_38():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    u = cirq.unitary(k)
    assert u.shape == (4, 4)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(4), atol=1e-08)

def test_kak_decomposition_str_s1_39():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    s = str(k)
    assert 'KAK' in s

def test_kak_decomposition_repr_s1_40():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    r = repr(k)
    assert 'KakDecomposition' in r

def test_scatter_plot_single_ndarray_s1_41():
    import matplotlib
    matplotlib.use('Agg')
    u = cirq.unitary(cirq.CNOT)
    ax = decompositions.scatter_plot_normalized_kak_interaction_coefficients(u)
    assert ax is not None

def test_scatter_plot_iterable_s1_42():
    import matplotlib
    matplotlib.use('Agg')
    us = [cirq.unitary(cirq.CNOT), cirq.unitary(cirq.ISWAP)]
    ax = decompositions.scatter_plot_normalized_kak_interaction_coefficients(us)
    assert ax is not None

def test_scatter_plot_no_frame_s1_43():
    import matplotlib
    matplotlib.use('Agg')
    u = cirq.unitary(cirq.CNOT)
    ax = decompositions.scatter_plot_normalized_kak_interaction_coefficients(u, include_frame=False)
    assert ax is not None

def test_scatter_plot_with_ax_s1_44():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    u = cirq.unitary(cirq.CNOT)
    out = decompositions.scatter_plot_normalized_kak_interaction_coefficients(u, ax=ax)
    assert out is ax

def test_scatter_plot_kak_decomposition_s1_45():
    import matplotlib
    matplotlib.use('Agg')
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    ax = decompositions.scatter_plot_normalized_kak_interaction_coefficients([k])
    assert ax is not None

@pytest.mark.parametrize('x,y,z', [(0.0, 0.0, 0.0), (0.1, 0.2, 0.3), (-0.1, 0.2, 0.3), (np.pi / 4, 0.0, 0.0), (0.0, np.pi / 4, 0.0), (0.0, 0.0, np.pi / 4), (np.pi / 2, np.pi / 2, np.pi / 2)])
def test_kak_canonicalize_vector_s1_46(x, y, z):
    k = decompositions.kak_canonicalize_vector(x, y, z)
    assert len(k.interaction_coefficients) == 3
    assert k.global_phase != 0

def test_kak_canonicalize_vector_atol_s1_47():
    k = decompositions.kak_canonicalize_vector(0.1, 0.2, 0.3, atol=1e-06)
    assert len(k.interaction_coefficients) == 3

def test_kak_canonicalize_vector_unitary_roundtrip_s1_48():
    k = decompositions.kak_canonicalize_vector(0.1, 0.2, 0.3)
    u = cirq.unitary(k)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(4), atol=1e-08)

def test_kak_decomposition_ndarray_s1_49():
    u = cirq.unitary(cirq.CNOT)
    k = decompositions.kak_decomposition(u)
    assert isinstance(k, decompositions.KakDecomposition)

def test_kak_decomposition_passthrough_s1_50():
    k = decompositions.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    out = decompositions.kak_decomposition(k)
    assert out is k

def test_kak_decomposition_gate_s1_51():
    k = decompositions.kak_decomposition(cirq.CNOT)
    assert isinstance(k, decompositions.KakDecomposition)

def test_kak_decomposition_operation_s1_52():
    q = cirq.LineQubit.range(2)
    op = cirq.CNOT(*q)
    k = decompositions.kak_decomposition(op)
    assert isinstance(k, decompositions.KakDecomposition)

def test_kak_decomposition_bad_shape_raises_s1_53():
    with pytest.raises(ValueError, match='4x4 unitary'):
        decompositions.kak_decomposition(np.eye(3))

def test_kak_decomposition_non_unitary_raises_s1_54():
    with pytest.raises(ValueError, match='4x4 unitary'):
        decompositions.kak_decomposition(np.eye(4) * 2)

def test_kak_decomposition_no_check_s1_55():
    k = decompositions.kak_decomposition(np.eye(4), check_preconditions=False)
    assert isinstance(k, decompositions.KakDecomposition)

def test_kak_decomposition_roundtrip_s1_56():
    u = cirq.unitary(cirq.ISWAP)
    k = decompositions.kak_decomposition(u)
    np.testing.assert_allclose(cirq.unitary(k), u, atol=1e-06)

def test_kak_vector_single_s1_57():
    u = cirq.unitary(cirq.CNOT)
    v = decompositions.kak_vector(u)
    assert v.shape == (3,)

def test_kak_vector_batch_s1_58():
    us = np.array([cirq.unitary(cirq.CNOT), cirq.unitary(cirq.ISWAP)])
    v = decompositions.kak_vector(us)
    assert v.shape == (2, 3)

def test_kak_vector_empty_s1_59():
    v = decompositions.kak_vector([])
    assert v.shape == (0, 3)

def test_kak_vector_bad_shape_raises_s1_60():
    with pytest.raises(ValueError, match='shape'):
        decompositions.kak_vector(np.eye(3))

def test_kak_vector_negative_atol_raises_s1_61():
    with pytest.raises(ValueError, match='atol'):
        decompositions.kak_vector(cirq.unitary(cirq.CNOT), atol=-1.0)

def test_kak_vector_non_unitary_raises_s1_62():
    with pytest.raises(ValueError, match='unitary'):
        decompositions.kak_vector(np.eye(4) * 2)

def test_kak_vector_no_check_s1_63():
    v = decompositions.kak_vector(cirq.unitary(cirq.CNOT), check_preconditions=False)
    assert v.shape == (3,)

def test_kak_vector_rtol_atol_s1_64():
    u = cirq.unitary(cirq.CNOT)
    v = decompositions.kak_vector(u, rtol=1e-05, atol=1e-08)
    assert v.shape == (3,)

def test_num_cnots_required_identity_s1_65():
    assert decompositions.num_cnots_required(np.eye(4)) == 0

def test_num_cnots_required_cnot_s1_66():
    assert decompositions.num_cnots_required(cirq.unitary(cirq.CNOT)) == 1

def test_num_cnots_required_iswap_s1_67():
    assert decompositions.num_cnots_required(cirq.unitary(cirq.ISWAP)) == 2

def test_num_cnots_required_bad_shape_raises_s1_68():
    with pytest.raises(ValueError, match='shape'):
        decompositions.num_cnots_required(np.eye(3))

def test_num_cnots_required_atol_s1_69():
    assert decompositions.num_cnots_required(np.eye(4), atol=1e-06) == 0

def test_num_cnots_required_three_s1_70():
    u = _random_unitary(4, 99)
    n = decompositions.num_cnots_required(u)
    assert n in (0, 1, 2, 3)

def test_extract_right_diag_identity_s1_71():
    d = decompositions.extract_right_diag(np.eye(4))
    assert d.shape == (4, 4)
    np.testing.assert_allclose(np.abs(np.diag(d)), np.ones(4), atol=1e-08)

def test_extract_right_diag_cnot_s1_72():
    d = decompositions.extract_right_diag(cirq.unitary(cirq.CNOT))
    assert d.shape == (4, 4)
    np.testing.assert_allclose(d @ d.conj().T, np.eye(4), atol=1e-08)

def test_extract_right_diag_diagonal_s1_73():
    d = decompositions.extract_right_diag(np.diag([1, 1j, -1, -1j]))
    assert d.shape == (4, 4)

def test_extract_right_diag_first_last_one_s1_74():
    d = decompositions.extract_right_diag(cirq.unitary(cirq.ISWAP))
    assert np.isclose(d[0, 0], 1)
    assert np.isclose(d[3, 3], 1)

# === Segment 2 ===
import cmath
import math
import numpy as np
import pytest
import cirq
from cirq.linalg import decompositions as dec

def _random_unitary_s2(n, seed):
    rng = np.random.RandomState(seed)
    m = rng.randn(n, n) + 1j * rng.randn(n, n)
    q, r = np.linalg.qr(m)
    d = np.diagonal(r)
    q = q * (d / np.abs(d))
    return q

def _pauli_x():
    return np.array([[0, 1], [1, 0]], dtype=np.complex128)

def _pauli_y():
    return np.array([[0, -1j], [1j, 0]], dtype=np.complex128)

def _pauli_z():
    return np.array([[1, 0], [0, -1]], dtype=np.complex128)

def _phase_matrix_s2(angle):
    return np.diag([1, np.exp(1j * angle)])

def _rotation_matrix_s2(angle):
    c, s = (np.cos(angle), np.sin(angle))
    return np.array([[c, -s], [s, c]])

def _reconstruct_zyz_s2(right_phase, rotation, bottom_phase):
    return _phase_matrix_s2(bottom_phase) @ _rotation_matrix_s2(rotation) @ _phase_matrix_s2(right_phase)

def _assert_equal_up_to_global_phase(a, b, atol=1e-06):
    idx = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    if abs(b[idx]) < 1e-12:
        assert np.allclose(a, b, atol=atol)
        return
    g = a[idx] / b[idx]
    assert abs(abs(g) - 1) < 1e-06
    assert np.allclose(a, g * b, atol=atol)

def test_deconstruct_identity_s2_1():
    rp, rot, bp = dec.deconstruct_single_qubit_matrix_into_angles(np.eye(2))
    assert not math.isnan(rp)
    assert not math.isnan(rot)
    assert not math.isnan(bp)
    assert rot == pytest.approx(0, abs=1e-08)

def test_deconstruct_paulis_no_nan_s2_2():
    for m in [_pauli_x(), _pauli_y(), _pauli_z()]:
        rp, rot, bp = dec.deconstruct_single_qubit_matrix_into_angles(m)
        assert not math.isnan(rp)
        assert not math.isnan(rot)
        assert not math.isnan(bp)

def test_deconstruct_zero_top_row_s2_3():
    m = np.array([[0, 0], [1, 0]], dtype=np.complex128)
    rp, rot, bp = dec.deconstruct_single_qubit_matrix_into_angles(m)
    assert not math.isnan(rp)
    assert not math.isnan(rot)
    assert not math.isnan(bp)

def test_deconstruct_round_trip_t_and_s_s2_4():
    t = np.diag([1, np.exp(1j * np.pi / 4)])
    s = np.diag([1, 1j])
    for u in [t, s]:
        rp, rot, bp = dec.deconstruct_single_qubit_matrix_into_angles(u)
        recon = _reconstruct_zyz_s2(rp, rot, bp)
        _assert_equal_up_to_global_phase(u, recon, atol=1e-06)

def test_unitary_eig_non_normal_raises_s2_5():
    m = np.array([[0, 1], [0, 0]], dtype=np.complex128)
    assert not cirq.is_normal(m)
    with pytest.raises(ValueError, match='normal'):
        dec.unitary_eig(m)

def test_unitary_eig_non_normal_no_check_s2_6():
    m = np.array([[0, 1], [0, 0]], dtype=np.complex128)
    vals, vecs = dec.unitary_eig(m, check_preconditions=False)
    assert vals.shape == (2,)
    assert vecs.shape == (2, 2)

def test_unitary_eig_hermitian_s2_7():
    m = np.array([[2, 1], [1, 2]], dtype=np.complex128)
    vals, vecs = dec.unitary_eig(m)
    assert np.allclose(np.sort(vals.real), [1, 3])
    assert np.allclose(vecs.conj().T @ vecs, np.eye(2), atol=1e-08)

def test_unitary_eig_unitary_s2_8():
    u = _random_unitary_s2(2, 42)
    vals, vecs = dec.unitary_eig(u)
    assert np.allclose(np.abs(vals), 1, atol=1e-08)
    assert np.allclose(vecs.conj().T @ vecs, np.eye(2), atol=1e-08)

def test_unitary_eig_normal_not_hermitian_s2_9():
    m = np.diag([1, 1j]).astype(np.complex128)
    vals, vecs = dec.unitary_eig(m)
    assert np.allclose(np.sort_complex(vals), np.sort_complex([1, 1j]))

def test_map_eigenvalues_identity_func_s2_10():
    m = _random_unitary_s2(3, 7)
    out = dec.map_eigenvalues(m, lambda v: v)
    assert np.allclose(out, m, atol=1e-06)

def test_map_eigenvalues_exp_hermitian_is_unitary_s2_11():
    h = np.array([[1, 0.5j], [-0.5j, 2]], dtype=np.complex128)
    out = dec.map_eigenvalues(h, lambda v: np.exp(1j * v))
    assert cirq.is_unitary(out, atol=1e-08)

def test_map_eigenvalues_non_normal_propagates_s2_12():
    m = np.array([[0, 1], [0, 0]], dtype=np.complex128)
    with pytest.raises(ValueError):
        dec.map_eigenvalues(m, lambda v: v)

def test_map_eigenvalues_shape_preserved_s2_13():
    m = _random_unitary_s2(4, 11)
    out = dec.map_eigenvalues(m, lambda v: v ** 2)
    assert out.shape == (4, 4)

def test_kron_factor_valid_s2_14():
    a = _random_unitary_s2(2, 1)
    b = _random_unitary_s2(2, 2)
    m = np.kron(a, b)
    g, f1, f2 = dec.kron_factor_4x4_to_2x2s(m)
    assert np.allclose(m, g * np.kron(f1, f2), atol=1e-06)

def test_kron_factor_with_global_phase_s2_15():
    a = _random_unitary_s2(2, 3)
    b = _random_unitary_s2(2, 4)
    m = (0.5 + 0.5j) * np.kron(a, b)
    g, f1, f2 = dec.kron_factor_4x4_to_2x2s(m)
    assert np.allclose(m, g * np.kron(f1, f2), atol=1e-06)

def test_kron_factor_non_kronecker_raises_s2_16():
    m = _random_unitary_s2(4, 5)
    with pytest.raises(ValueError, match='Invalid 4x4 kronecker product'):
        dec.kron_factor_4x4_to_2x2s(m)

def test_kron_factor_zero_matrix_raises_s2_17():
    m = np.zeros((4, 4), dtype=np.complex128)
    with pytest.raises(ValueError, match='Invalid 4x4 kronecker product'):
        dec.kron_factor_4x4_to_2x2s(m)

def test_kron_factor_negative_real_g_s2_18():
    a = _random_unitary_s2(2, 6)
    b = _random_unitary_s2(2, 8)
    m = -1.0 * np.kron(a, b)
    g, f1, f2 = dec.kron_factor_4x4_to_2x2s(m)
    assert np.real(g) >= 0
    assert np.allclose(m, g * np.kron(f1, f2), atol=1e-06)

def test_so4_to_magic_su2s_bad_shape_raises_s2_19():
    with pytest.raises(ValueError, match='special orthogonal'):
        dec.so4_to_magic_su2s(np.eye(3))

def test_so4_to_magic_su2s_non_orthogonal_raises_s2_20():
    m = np.eye(4) * 2
    with pytest.raises(ValueError, match='special orthogonal'):
        dec.so4_to_magic_su2s(m)

def test_so4_to_magic_su2s_no_check_s2_21():
    m = np.eye(4)
    out_a, out_b = dec.so4_to_magic_su2s(m, check_preconditions=False)
    assert out_a.shape == (2, 2)
    assert out_b.shape == (2, 2)

def test_axis_angle_decomposition_normalized_ok_s2_22():
    d = dec.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1.0)
    assert d.angle == 0.5
    assert d.axis == (1, 0, 0)

def test_axis_angle_decomposition_unnormalized_raises_s2_23():
    with pytest.raises(ValueError, match='normalized'):
        dec.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0.5), global_phase=1.0)

def test_axis_angle_decomposition_zero_axis_raises_s2_24():
    with pytest.raises(ValueError, match='normalized'):
        dec.AxisAngleDecomposition(angle=0.5, axis=(0, 0, 0), global_phase=1.0)

def test_axis_angle_decomposition_value_equality_s2_25():
    d1 = dec.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1.0)
    d2 = dec.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1.0)
    assert d1 == d2

def test_axis_angle_decomposition_unitary_s2_26():
    d = dec.AxisAngleDecomposition(angle=0.7, axis=(0, 1, 0), global_phase=1.0)
    u = cirq.unitary(d)
    assert cirq.is_unitary(u, atol=1e-08)

def test_axis_angle_decomposition_canonicalize_s2_27():
    d = dec.AxisAngleDecomposition(angle=4 * np.pi, axis=(1, 0, 0), global_phase=1.0)
    c = d.canonicalize()
    assert -np.pi <= c.angle <= np.pi

def test_axis_angle_identity_s2_28():
    d = dec.axis_angle(np.eye(2))
    assert d.angle == pytest.approx(0, abs=1e-08)
    assert np.isclose(np.linalg.norm(d.axis), 1, atol=1e-08)

def test_axis_angle_pauli_x_s2_29():
    d = dec.axis_angle(_pauli_x())
    assert np.isclose(abs(d.angle), np.pi, atol=1e-06)

def test_axis_angle_round_trip_s2_30():
    for seed in range(5):
        u = _random_unitary_s2(2, seed + 100)
        d = dec.axis_angle(u)
        recon = cirq.unitary(d)
        _assert_equal_up_to_global_phase(u, recon, atol=1e-06)

def test_axis_angle_bad_shape_asserts_s2_31():
    with pytest.raises(AssertionError):
        dec.axis_angle(np.eye(3))

def test_kak_decomposition_defaults_s2_32():
    k = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert k.global_phase == complex(1)
    assert k.single_qubit_operations_before[0].shape == (2, 2)
    assert k.single_qubit_operations_after[1].shape == (2, 2)

def test_kak_decomposition_value_equality_s2_33():
    k1 = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    k2 = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert k1 == k2

def test_kak_decomposition_unitary_s2_34():
    k = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    u = cirq.unitary(k)
    assert u.shape == (4, 4)
    assert cirq.is_unitary(u, atol=1e-08)

def test_kak_canonicalize_vector_identity_s2_35():
    k = dec.kak_canonicalize_vector(0, 0, 0)
    assert k.interaction_coefficients == pytest.approx((0, 0, 0), abs=1e-08)

def test_kak_canonicalize_vector_sorted_s2_36():
    k = dec.kak_canonicalize_vector(0.1, 0.3, 0.2)
    x, y, z = k.interaction_coefficients
    assert abs(x) >= abs(y) >= abs(z) - 1e-09

def test_kak_canonicalize_vector_in_range_s2_37():
    k = dec.kak_canonicalize_vector(1.0, -0.5, 0.3)
    for c in k.interaction_coefficients:
        assert -np.pi / 4 - 1e-06 <= c <= np.pi / 4 + 1e-06

def test_kak_canonicalize_vector_large_values_s2_38():
    k = dec.kak_canonicalize_vector(10.0, 10.0, 10.0)
    for c in k.interaction_coefficients:
        assert -np.pi / 4 - 1e-06 <= c <= np.pi / 4 + 1e-06

def test_kak_decomposition_identity_s2_39():
    k = dec.kak_decomposition(np.eye(4))
    assert np.allclose(k.interaction_coefficients, (0, 0, 0), atol=1e-06)

def test_kak_decomposition_passthrough_s2_40():
    k = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert dec.kak_decomposition(k) is k

def test_kak_decomposition_bad_shape_raises_s2_41():
    with pytest.raises(ValueError, match='4x4 unitary'):
        dec.kak_decomposition(np.eye(3))

def test_kak_decomposition_non_unitary_raises_s2_42():
    m = np.eye(4) * 2
    with pytest.raises(ValueError, match='4x4 unitary'):
        dec.kak_decomposition(m)

def test_kak_decomposition_no_check_s2_43():
    m = np.eye(4) * 2
    k = dec.kak_decomposition(m, check_preconditions=False)
    assert isinstance(k, dec.KakDecomposition)

def test_kak_decomposition_round_trip_s2_44():
    u = _random_unitary_s2(4, 77)
    k = dec.kak_decomposition(u)
    recon = cirq.unitary(k)
    _assert_equal_up_to_global_phase(u, recon, atol=1e-05)

def test_kak_vector_empty_s2_45():
    out = dec.kak_vector(np.zeros((0, 4, 4), dtype=np.complex128))
    assert out.shape == (0, 3)

def test_kak_vector_bad_shape_raises_s2_46():
    with pytest.raises(ValueError, match='shape'):
        dec.kak_vector(np.eye(3))

def test_kak_vector_negative_atol_raises_s2_47():
    with pytest.raises(ValueError, match='atol'):
        dec.kak_vector(np.eye(4), atol=-1.0)

def test_kak_vector_non_unitary_raises_s2_48():
    m = np.eye(4) * 2
    with pytest.raises(ValueError, match='unitary'):
        dec.kak_vector(m)

def test_kak_vector_identity_s2_49():
    out = dec.kak_vector(np.eye(4))
    assert np.allclose(out, np.zeros(3), atol=1e-06)

def test_kak_vector_batch_s2_50():
    u = _random_unitary_s2(4, 3)
    batch = np.stack([u, u])
    out = dec.kak_vector(batch)
    assert out.shape == (2, 3)
    assert np.allclose(out[0], out[1], atol=1e-08)

def test_kak_vector_in_weyl_chamber_s2_51():
    u = _random_unitary_s2(4, 9)
    v = dec.kak_vector(u)
    assert np.all(v <= np.pi / 4 + 1e-06)
    assert np.all(v >= -np.pi / 4 - 1e-06)

def test_num_cnots_required_identity_s2_52():
    assert dec.num_cnots_required(np.eye(4)) == 0

def test_num_cnots_required_bad_shape_raises_s2_53():
    with pytest.raises(ValueError, match='shape'):
        dec.num_cnots_required(np.eye(3))

def test_num_cnots_required_range_s2_54():
    for seed in range(5):
        u = _random_unitary_s2(4, seed + 200)
        n = dec.num_cnots_required(u)
        assert n in (0, 1, 2, 3)

def test_num_cnots_required_cnot_s2_55():
    cnot = cirq.unitary(cirq.CNOT)
    n = dec.num_cnots_required(cnot)
    assert n in (0, 1)

def test_extract_right_diag_shape_s2_56():
    u = _random_unitary_s2(4, 13)
    d = dec.extract_right_diag(u)
    assert d.shape == (4, 4)
    assert np.allclose(d, np.diag(np.diagonal(d)))

def test_extract_right_diag_unitary_s2_57():
    u = _random_unitary_s2(4, 17)
    d = dec.extract_right_diag(u)
    assert cirq.is_unitary(d, atol=1e-08)

def test_extract_right_diag_identity_s2_58():
    d = dec.extract_right_diag(np.eye(4))
    assert np.allclose(d, np.eye(4), atol=1e-08)

def test_scatter_plot_single_ndarray_s2_59():
    import matplotlib
    matplotlib.use('Agg')
    u = _random_unitary_s2(4, 31)
    ax = dec.scatter_plot_normalized_kak_interaction_coefficients(u)
    assert ax is not None

def test_scatter_plot_iterable_s2_60():
    import matplotlib
    matplotlib.use('Agg')
    us = [_random_unitary_s2(4, s) for s in range(3)]
    ax = dec.scatter_plot_normalized_kak_interaction_coefficients(us)
    assert ax is not None

def test_scatter_plot_no_frame_s2_61():
    import matplotlib
    matplotlib.use('Agg')
    u = _random_unitary_s2(4, 41)
    ax = dec.scatter_plot_normalized_kak_interaction_coefficients(u, include_frame=False)
    assert ax is not None

def test_scatter_plot_empty_s2_62():
    import matplotlib
    matplotlib.use('Agg')
    ax = dec.scatter_plot_normalized_kak_interaction_coefficients([])
    assert ax is not None
