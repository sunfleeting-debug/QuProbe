import numpy as np
import pytest
from cirq.linalg import transformations as tf

from cirq.linalg.transformations import EntangledStateError, RaiseValueErrorIfNotProvided


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(1234)
    yield


# ---------------------------------------------------------------- reflection


def test_reflection_matrix_pow_identity():
    np.testing.assert_allclose(tf.reflection_matrix_pow(np.eye(2), 0.5), np.eye(2))


def test_reflection_matrix_pow_pauli_x_squared_is_identity():
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    result = tf.reflection_matrix_pow(x, 2.0)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-9)


def test_reflection_matrix_pow_half_squares_to_matrix():
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    half = tf.reflection_matrix_pow(x, 0.5)
    np.testing.assert_allclose(half @ half, x, atol=1e-9)


def test_reflection_matrix_pow_exponent_zero_projection():
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    result = tf.reflection_matrix_pow(x, 0.0)
    np.testing.assert_allclose(result @ result, result, atol=1e-9)


# ---------------------------------------------------------- match_global_phase


def test_match_global_phase_uses_largest_entry():
    a = np.array([1, 2, 3], dtype=complex)
    b = a * np.exp(1j * 0.3)
    a2, b2 = tf.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2, atol=1e-12)


def test_match_global_phase_different_shape_copies():
    a = np.array([1, 2], dtype=complex)
    b = np.array([1, 2, 3], dtype=complex)
    a2, b2 = tf.match_global_phase(a, b)
    np.testing.assert_array_equal(a2, a)
    np.testing.assert_array_equal(b2, b)
    assert a2 is not a and b2 is not b


def test_match_global_phase_empty():
    a = np.array([], dtype=complex)
    b = np.array([], dtype=complex)
    a2, b2 = tf.match_global_phase(a, b)
    assert a2.size == 0 and b2.size == 0


def test_match_global_phase_axis_aligned_real():
    a = np.array([1.0, -2.0])
    b = np.array([-1.0, 2.0])
    a2, b2 = tf.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2)


def test_match_global_phase_axis_aligned_imag():
    a = np.array([1j, 2.0])
    b = a * 1j
    a2, b2 = tf.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2, atol=1e-12)


def test_match_global_phase_matrix():
    a = np.eye(2, dtype=complex)
    b = a * 1j
    a2, b2 = tf.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2, atol=1e-12)


# ------------------------------------------------------ targeted_left_multiply


def test_targeted_left_multiply_first_axis():
    mat = np.array([[1, 2], [3, 4]])
    t = np.arange(4)
    out = tf.targeted_left_multiply(mat, t, [0])
    expected = np.zeros(4)
    expected[0] = 1 * 0 + 2 * 2
    expected[1] = 3 * 0 + 4 * 2
    expected[2] = 1 * 1 + 2 * 3
    expected[3] = 3 * 1 + 4 * 3
    np.testing.assert_allclose(out, expected)


def test_targeted_left_multiply_second_axis():
    mat = np.array([[1, 2], [3, 4]])
    t = np.arange(4)
    out = tf.targeted_left_multiply(mat, t, [1])
    expected = np.zeros(4)
    expected[0] = 1 * 0 + 2 * 1
    expected[1] = 3 * 0 + 4 * 1
    expected[2] = 1 * 2 + 2 * 3
    expected[3] = 3 * 2 + 4 * 3
    np.testing.assert_allclose(out, expected)


def test_targeted_left_multiply_out_reuse():
    mat = np.eye(2)
    t = np.arange(4)
    buf = np.zeros(4)
    out = tf.targeted_left_multiply(mat, t, [1], out=buf)
    assert out is buf
    np.testing.assert_allclose(out, t)


def test_targeted_left_multiply_out_is_target_raises():
    mat = np.eye(2)
    t = np.arange(4)
    with pytest.raises(ValueError, match="out is right_target or out is left_matrix"):
        tf.targeted_left_multiply(mat, t, [0], out=t)


def test_targeted_left_multiply_out_is_matrix_raises():
    mat = np.eye(2)
    t = np.arange(4)
    with pytest.raises(ValueError):
        tf.targeted_left_multiply(mat, t, [0], out=mat)


def test_targeted_left_multiply_matrix_rhs():
    old = np.eye(4)
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    new = tf.targeted_left_multiply(cnot.reshape((2, 2, 2, 2)), old, [0, 1])
    np.testing.assert_allclose(new.reshape(4, 4), cnot)


def test_targeted_left_multiply_matches_manual_einsum():
    rng = np.random.default_rng(7)
    left = rng.standard_normal((2, 2))
    right = rng.standard_normal((2, 2, 2))
    out = tf.targeted_left_multiply(left, right, [1])
    expected = np.einsum(left, [0], right, [2, 0, 3], [2, 1, 3])
    np.testing.assert_allclose(out, expected)


# -------------------------------------------------------- conjugate about


def test_targeted_conjugate_about_shape_and_explicit_indices():
    rng = np.random.default_rng(0)
    t = rng.standard_normal(4)
    target = np.eye(4)
    result = tf.targeted_conjugate_about(t, target, [0])
    assert result.shape == (4,)
    result2 = tf.targeted_conjugate_about(t, target, [0], conj_indices=[1])
    assert result2.shape == (4,)


def test_targeted_conjugate_about_buffer_and_out():
    rng = np.random.default_rng(2)
    t = rng.standard_normal(4)
    target = np.eye(4)
    buf = np.zeros_like(target)
    out = np.zeros_like(target)
    result = tf.targeted_conjugate_about(t, target, [0], buffer=buf, out=out)
    assert result is out


def test_targeted_conjugate_about_unitary_preserves_identity_proportional():
    t = np.array([1, 0, 0, 0], dtype=complex)
    target = np.eye(4)
    result = tf.targeted_conjugate_about(t, target, [0])
    np.testing.assert_allclose(result, target, atol=1e-9)


# -------------------------------------------------------- _build_from_slices


def test_build_from_slices_sum_into_top():
    source = np.arange(27, dtype=float).reshape(3, 3, 3)
    out = np.zeros_like(source)
    args = [
        tf._BuildFromSlicesArgs((tf._SliceConfig(axis=1, source_index=i, target_index=2),), 1)
        for i in range(3)
    ]
    tf._build_from_slices(args, source, out)
    np.testing.assert_allclose(out[:, 2, :], source.sum(axis=1))


def test_build_from_slices_intersection_edge():
    source = np.zeros((3, 3, 3))
    source[0, :, 0] = np.arange(3)
    out = np.zeros_like(source)
    args = [
        tf._BuildFromSlicesArgs(
            (
                tf._SliceConfig(axis=1, source_index=0, target_index=2),
                tf._SliceConfig(axis=2, source_index=0, target_index=2),
            ),
            scale=1,
        )
    ]
    tf._build_from_slices(args, source, out)
    np.testing.assert_allclose(out[2, :, 2], source[0, :, 0])


def test_build_from_slices_scale_applied():
    source = np.ones((2, 2))
    out = np.zeros((2, 2))
    args = [
        tf._BuildFromSlicesArgs((tf._SliceConfig(axis=0, source_index=0, target_index=1),), 3.0)
    ]
    tf._build_from_slices(args, source, out)
    np.testing.assert_allclose(out[1, :], 3.0)


def test_build_from_slices_resets_output():
    source = np.ones((2, 2))
    out = np.full((2, 2), 99.0)
    tf._build_from_slices([], source, out)
    np.testing.assert_allclose(out, 0.0)


def test_slice_config_dataclass_equality():
    a = tf._SliceConfig(axis=1, source_index=0, target_index=2)
    b = tf._SliceConfig(axis=1, source_index=0, target_index=2)
    assert a == b
    assert a != tf._SliceConfig(axis=1, source_index=0, target_index=1)


# ----------------------------------------------------- apply_matrix_to_slices


def test_apply_matrix_to_slices_identity():
    t = np.arange(4, dtype=float)
    np.testing.assert_allclose(tf.apply_matrix_to_slices(t, np.eye(2), [1, 2]), t)


def test_apply_matrix_to_slices_swap():
    t = np.arange(4, dtype=float)
    mat = np.array([[0, 1], [1, 0]], dtype=float)
    np.testing.assert_allclose(tf.apply_matrix_to_slices(t, mat, [1, 2]), [0, 2, 1, 3])


def test_apply_matrix_to_slices_out_copy():
    t = np.arange(4, dtype=float)
    buf = np.zeros(4)
    out = tf.apply_matrix_to_slices(t, np.eye(2), [1, 2], out=buf)
    assert out is buf
    np.testing.assert_allclose(out, t)


def test_apply_matrix_to_slices_out_is_target_raises():
    t = np.arange(4, dtype=float)
    with pytest.raises(ValueError, match="write output over the input"):
        tf.apply_matrix_to_slices(t, np.eye(2), [1, 2], out=t)


def test_apply_matrix_to_slices_bad_matrix_shape_raises():
    t = np.arange(4, dtype=float)
    with pytest.raises(ValueError, match="matrix.shape"):
        tf.apply_matrix_to_slices(t, np.eye(3), [1, 2])


def test_apply_matrix_to_slices_multidim_slices():
    t = np.zeros((2, 2, 2), dtype=float)
    t[0, 0, 0] = 1.0
    t[0, 0, 1] = 2.0
    mat = np.array([[0, 1], [1, 0]])
    out = tf.apply_matrix_to_slices(t, mat, [(0, 0, 0), (0, 0, 1)])
    assert out[0, 0, 0] == 2.0
    assert out[0, 0, 1] == 1.0


def test_apply_matrix_to_slices_matches_manual():
    rng = np.random.default_rng(5)
    t = rng.standard_normal(4)
    mat = rng.standard_normal((2, 2))
    out = tf.apply_matrix_to_slices(t, mat, [1, 3])
    expected = t.copy()
    expected[1] = mat[0, 0] * t[1] + mat[0, 1] * t[3]
    expected[3] = mat[1, 0] * t[1] + mat[1, 1] * t[3]
    np.testing.assert_allclose(out, expected)


# -------------------------------------------------------------- partial_trace


def test_partial_trace_keep_all():
    tensor = np.eye(4).reshape(2, 2, 2, 2)
    result = tf.partial_trace(tensor, [0, 1])
    np.testing.assert_allclose(result.reshape(4, 4), np.eye(4))


def test_partial_trace_keep_one():
    state = np.array([1, 0, 0, 0], dtype=complex)
    rho = np.outer(state, state.conj()).reshape(2, 2, 2, 2)
    result = tf.partial_trace(rho, [0])
    np.testing.assert_allclose(result.reshape(2, 2), np.array([[1, 0], [0, 0]]))


def test_partial_trace_reordered_indices():
    tensor = np.arange(16).reshape(2, 2, 2, 2)
    result = tf.partial_trace(tensor, [1])
    expected = np.einsum(tensor, [1, 0, 1, 0])
    np.testing.assert_allclose(result, expected)


def test_partial_trace_scalar_trace():
    tensor = np.eye(4).reshape(2, 2, 2, 2)
    result = tf.partial_trace(tensor, [])
    np.testing.assert_allclose(np.atleast_1d(result), [np.trace(np.eye(4))])


def test_partial_trace_bad_shape_raises():
    tensor = np.zeros((2, 3, 2, 4))
    with pytest.raises(ValueError, match="Tensors must have shape"):
        tf.partial_trace(tensor, [0])


def test_partial_trace_index_out_of_range_raises():
    tensor = np.eye(4).reshape(2, 2, 2, 2)
    with pytest.raises(ValueError, match="keep_indices"):
        tf.partial_trace(tensor, [2])


# -------------------------------------- partial_trace_of_state_vector_as_mixture


def test_mixture_product_state():
    psi = np.array([1, 0, 0, 0], dtype=complex)
    mixture = tf.partial_trace_of_state_vector_as_mixture(psi, [0])
    assert len(mixture) == 1
    p, state = mixture[0]
    assert p == pytest.approx(1.0)
    assert state.shape == (2,)


def test_mixture_entangled_state_multi_component():
    psi = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    mixture = tf.partial_trace_of_state_vector_as_mixture(psi, [0])
    assert len(mixture) == 2
    assert sum(p for p, _ in mixture) == pytest.approx(1.0)


def test_mixture_non_power_of_two_raises():
    psi = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match="Cannot infer underlying shape"):
        tf.partial_trace_of_state_vector_as_mixture(psi, [0])


def test_mixture_multidim_returns_expected_shape():
    psi = np.zeros((2, 2, 2), dtype=complex)
    psi[0, 0, 0] = 1.0
    mixture = tf.partial_trace_of_state_vector_as_mixture(psi, [0, 2])
    assert mixture[0][1].shape == (2, 2)


def test_mixture_zero_probability_components_removed():
    psi = np.array([1, 0, 0, 0], dtype=complex)
    mixture = tf.partial_trace_of_state_vector_as_mixture(psi, [0, 1])
    assert all(p > 0 for p, _ in mixture)


# ----------------------------------------------------------- sub_state_vector


def test_sub_state_vector_product_state():
    psi = np.array([1, 0, 0, 0], dtype=complex)
    out = tf.sub_state_vector(psi, [0])
    assert out.shape == (2,)
    np.testing.assert_allclose(np.abs(out), [1, 0], atol=1e-8)


def test_sub_state_vector_permuted_shape():
    psi = np.zeros((2, 2), dtype=complex)
    psi[0, 0] = 1.0
    out = tf.sub_state_vector(psi, [0, 1])
    assert out.shape == (2, 2)


def test_sub_state_vector_entangled_raises():
    psi = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    with pytest.raises(EntangledStateError):
        tf.sub_state_vector(psi, [0])


def test_sub_state_vector_default_none_returned():
    psi = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    assert tf.sub_state_vector(psi, [0], default=None) is None


def test_sub_state_vector_default_array_returned():
    psi = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    marker = np.array([1, 2, 3])
    assert tf.sub_state_vector(psi, [0], default=marker) is marker


def test_sub_state_vector_not_power_of_two_raises():
    psi = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match="does not represent a state over qubits"):
        tf.sub_state_vector(psi, [0])


def test_sub_state_vector_unnormalized_raises():
    psi = np.array([1, 0, 0, 2], dtype=complex)
    with pytest.raises(ValueError, match="normalized"):
        tf.sub_state_vector(psi, [0])


def test_sub_state_vector_duplicate_indices_raises():
    psi = np.array([1, 0, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match="unique"):
        tf.sub_state_vector(psi, [0, 0])


def test_sub_state_vector_bad_index_raises():
    psi = np.array([1, 0, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match="invalid subset"):
        tf.sub_state_vector(psi, [5])


def test_sub_state_vector_bad_shape_raises():
    psi = np.ones(8, dtype=complex) / np.sqrt(8)
    bad = psi.reshape(2, 4)
    with pytest.raises(ValueError, match="must be shaped like"):
        tf.sub_state_vector(bad, [0])


def test_sub_state_vector_keep_subset_of_three_qubits():
    psi = np.zeros(8, dtype=complex)
    psi[0] = 1.0
    out = tf.sub_state_vector(psi, [1, 2])
    assert out.shape == (2, 2)


def test_sub_state_vector_returns_normalized_state():
    psi = np.array([0, 0, 0, 1], dtype=complex)
    out = tf.sub_state_vector(psi, [1])
    assert np.linalg.norm(out) == pytest.approx(1.0)


# --------------------------------------------------------------- to_special


def test_to_special_identity():
    np.testing.assert_allclose(tf.to_special(np.eye(2)), np.eye(2))


def test_to_special_determinant_one():
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    assert np.linalg.det(tf.to_special(x)) == pytest.approx(1.0)


def test_to_special_phase_matrix():
    u = 1j * np.eye(2)
    assert np.linalg.det(tf.to_special(u)) == pytest.approx(1.0)


def test_to_special_hadamard_unchanged():
    h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    special = tf.to_special(h)
    assert np.linalg.det(special) == pytest.approx(1.0)
    np.testing.assert_allclose(special, h)


def test_to_special_scalar_phase_removed():
    shift = np.exp(1j * 0.4)
    u = shift * np.array([[0, 1], [1, 0]], dtype=complex)
    special = tf.to_special(u)
    assert np.linalg.det(special) == pytest.approx(1.0)


# -------------------------------------------- kronecker product helpers


def test_state_vector_kronecker_product_shape():
    t1 = np.array([1, 0], dtype=complex)
    t2 = np.array([0, 1], dtype=complex)
    out = tf.state_vector_kronecker_product(t1, t2)
    assert out.shape == (2, 2)
    np.testing.assert_allclose(out.reshape(4), np.kron(t1, t2))


def test_state_vector_kronecker_product_multi_axis():
    t1 = np.zeros((2, 2), dtype=complex)
    t2 = np.zeros((2, 3), dtype=complex)
    out = tf.state_vector_kronecker_product(t1, t2)
    assert out.shape == (2, 2, 2, 3)


def test_density_matrix_kronecker_product_known():
    a = np.array([[1, 0], [0, 0]], dtype=complex)
    b = np.array([[0, 0], [0, 1]], dtype=complex)
    out = tf.density_matrix_kronecker_product(a, b)
    assert out.shape == (4, 4)
    np.testing.assert_allclose(out, np.kron(a, b))


def test_density_matrix_kronecker_product_roundtrip():
    psi1 = np.array([1, 1], dtype=complex) / np.sqrt(2)
    psi2 = np.array([1, -1], dtype=complex) / np.sqrt(2)
    rho1 = np.outer(psi1, psi1.conj())
    rho2 = np.outer(psi2, psi2.conj())
    merged = tf.density_matrix_kronecker_product(rho1, rho2)
    psi = np.kron(psi1, psi2)
    np.testing.assert_allclose(merged, np.outer(psi, psi.conj()), atol=1e-12)


# ------------------------------------------------------ factor_state_vector


def test_factor_state_vector_product_state():
    psi1 = np.array([1, 1], dtype=complex) / np.sqrt(2)
    psi2 = np.array([1, -1], dtype=complex) / np.sqrt(2)
    full = np.outer(psi1, psi2).reshape(4)
    extracted, remainder = tf.factor_state_vector(full, [0])
    assert extracted.shape == (2,)
    np.testing.assert_allclose(np.kron(extracted, remainder), full, atol=1e-8)


def test_factor_state_vector_entangled_raises():
    full = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    with pytest.raises(EntangledStateError):
        tf.factor_state_vector(full, [0])


def test_factor_state_vector_no_validate_returns_arrays():
    full = np.arange(4, dtype=complex)
    extracted, remainder = tf.factor_state_vector(full, [0], validate=False)
    assert extracted.shape == (2,)
    assert remainder.shape == (2,)


def test_factor_state_vector_unnormalized_raises():
    full = np.array([1, 0, 0, 0], dtype=complex) * 3
    with pytest.raises(ValueError, match="normalized"):
        tf.factor_state_vector(full, [0])


# ------------------------------------------------------ factor_density_matrix


def test_factor_density_matrix_product():
    psi1 = np.array([1, 0], dtype=complex)
    psi2 = np.array([1, 1], dtype=complex) / np.sqrt(2)
    psi = np.kron(psi1, psi2)
    rho = np.outer(psi, psi.conj())
    extracted, remainder = tf.factor_density_matrix(rho, [0])
    assert extracted.shape == (2, 2)
    assert remainder.shape == (2, 2)
    np.testing.assert_allclose(np.kron(extracted, remainder), rho, atol=1e-8)


def test_factor_density_matrix_not_factorable_raises():
    rho = np.zeros((4, 4), dtype=complex)
    rho[0, 0] = rho[3, 3] = 0.5
    rho[0, 3] = rho[3, 0] = 0.5
    with pytest.raises(ValueError):
        tf.factor_density_matrix(rho, [0])


def test_factor_density_matrix_no_validate():
    rho = np.eye(4) / 4
    extracted, remainder = tf.factor_density_matrix(rho, [0], validate=False)
    assert extracted.shape == (2, 2)
    assert remainder.shape == (2, 2)


# ---------------------------------------------------- transpose helpers


def test_transpose_state_vector_to_axis_order():
    t = np.arange(24).reshape(2, 3, 4)
    np.testing.assert_array_equal(
        tf.transpose_state_vector_to_axis_order(t, [2, 0, 1]), np.transpose(t, [2, 0, 1])
    )


def test_transpose_state_vector_to_axis_order_bad_axes_raises():
    t = np.arange(24).reshape(2, 3, 4)
    with pytest.raises(AssertionError):
        tf.transpose_state_vector_to_axis_order(t, [0, 1])


def test_transpose_density_matrix_to_axis_order():
    t = np.arange(64).reshape(2, 2, 2, 2, 2, 2)
    expected = np.transpose(t, [2, 1, 0, 5, 4, 3])
    np.testing.assert_array_equal(tf.transpose_density_matrix_to_axis_order(t, [2, 1, 0]), expected)


def test_transpose_density_matrix_to_axis_order_identity():
    t = np.arange(16).reshape(2, 2, 2, 2)
    np.testing.assert_array_equal(tf.transpose_density_matrix_to_axis_order(t, [0, 1]), t)


# -------------------------------------------------------- internal helpers


def test_volumes():
    assert tf._volumes([2, 3, 4]) == [12, 4, 1]
    assert tf._volumes([]) == []
    assert tf._volumes([5]) == [1]


def test_coordinates_from_index_roundtrip():
    vol = tf._volumes([2, 3, 4])
    for idx in range(24):
        coords = tf._coordinates_from_index(idx, vol)
        assert tf._index_from_coordinates(coords, vol) == idx


def test_coordinates_and_index_known_values():
    vol = tf._volumes([2, 3, 4])
    assert tuple(tf._coordinates_from_index(13, vol)) == (1, 0, 1)
    assert tf._index_from_coordinates((1, 0, 1), vol) == 13


def test_transpose_flattened_array_matches_numpy():
    t = np.arange(6)
    expected = np.transpose(t.reshape(2, 3), [1, 0]).reshape(-1)
    np.testing.assert_array_equal(tf.transpose_flattened_array(t, (2, 3), [1, 0]), expected)


def test_transpose_flattened_array_3d():
    t = np.arange(24)
    expected = np.transpose(t.reshape(2, 3, 4), [2, 0, 1]).reshape(-1)
    np.testing.assert_array_equal(tf.transpose_flattened_array(t, (2, 3, 4), [2, 0, 1]), expected)


def test_transpose_flattened_array_non_flat_input():
    t = np.arange(6).reshape(2, 3)
    expected = np.transpose(t, [1, 0]).reshape(-1)
    np.testing.assert_array_equal(tf.transpose_flattened_array(t, (2, 3), [1, 0]), expected)


def test_transpose_flattened_array_identity():
    t = np.arange(6)
    np.testing.assert_array_equal(tf.transpose_flattened_array(t, (2, 3), [0, 1]), t)


# ----------------------------------------------------- numpy support helpers


def test_can_numpy_support_shape():
    assert tf.can_numpy_support_shape([2, 2])
    assert tf.can_numpy_support_shape([])
    assert not tf.can_numpy_support_shape([-1, 2])


def test_can_numpy_support_dims_cached():
    assert tf._can_numpy_support_dims(3) is True


# ------------------------------------------------------------- phase_delta


def test_phase_delta_identity():
    assert tf.phase_delta(np.eye(2), np.eye(2)) == pytest.approx(1.0)


def test_phase_delta_pure_phase():
    u1 = np.eye(2)
    u2 = np.exp(1j * 0.7) * np.eye(2)
    assert tf.phase_delta(u1, u2) == pytest.approx(np.exp(1j * 0.7))


def test_phase_delta_arbitrary_unitaries():
    u1 = np.array([[1, 0], [0, -1]], dtype=complex)
    u2 = np.exp(1j * 1.2) * u1
    assert tf.phase_delta(u1, u2) == pytest.approx(np.exp(1j * 1.2))


# ----------------------------------------------------------------- sentinel


def test_raise_value_error_if_not_provided_is_empty_ndarray():
    assert isinstance(RaiseValueErrorIfNotProvided, np.ndarray)
    assert RaiseValueErrorIfNotProvided.size == 0


def test_entangled_state_error_is_value_error():
    assert issubclass(EntangledStateError, ValueError)

