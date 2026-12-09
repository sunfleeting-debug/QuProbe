from __future__ import annotations

# === Segment 0 ===
import numpy as np
import pytest
from cirq.linalg.transformations import EntangledStateError, sub_state_vector

def test_sub_state_vector_flat_shape_and_phase_s0_1():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([0.0, 1.0], dtype=np.complex128)
    state = np.kron(a, b)
    out = sub_state_vector(state, [0])
    assert out.shape == (2,)
    assert np.isclose(np.linalg.norm(out), 1.0)
    assert np.isclose(abs(out[0]), 1.0)
    assert np.isclose(abs(out[1]), 0.0)

def test_sub_state_vector_tensor_shape_s0_2():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([0.0, 1.0], dtype=np.complex128)
    state = np.kron(a, b).reshape(2, 2)
    out = sub_state_vector(state, [1])
    assert out.shape == (2,)
    assert np.isclose(np.linalg.norm(out), 1.0)
    assert np.isclose(abs(out[1]), 1.0)

def test_sub_state_vector_keep_multiple_qubits_s0_3():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([0.0, 1.0], dtype=np.complex128)
    c = np.array([1.0, 0.0], dtype=np.complex128)
    state = np.kron(np.kron(a, b), c)
    out = sub_state_vector(state, [0, 2])
    assert out.shape == (4,)
    assert np.isclose(np.linalg.norm(out), 1.0)
    assert np.isclose(abs(out[0]), 1.0)

def test_sub_state_vector_tensor_shape_multiple_keep_s0_4():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([0.0, 1.0], dtype=np.complex128)
    c = np.array([1.0, 0.0], dtype=np.complex128)
    state = np.kron(np.kron(a, b), c).reshape(2, 2, 2)
    out = sub_state_vector(state, [0, 2])
    assert out.shape == (2, 2)
    assert np.isclose(np.linalg.norm(out), 1.0)
    assert np.isclose(abs(out[0, 0]), 1.0)

def test_sub_state_vector_invalid_size_s0_5():
    with pytest.raises(ValueError, match='does not represent a state over qubits'):
        sub_state_vector(np.array([1.0, 0.0, 0.0], dtype=np.complex128), [0])

def test_sub_state_vector_invalid_shape_s0_6():
    state = np.zeros((4, 4), dtype=np.complex128)
    state[0, 0] = 1.0
    with pytest.raises(ValueError, match='must be shaped like'):
        sub_state_vector(state, [0])

def test_sub_state_vector_unnormalized_s0_7():
    state = np.array([2.0, 0.0], dtype=np.complex128)
    with pytest.raises(ValueError, match='must be normalized'):
        sub_state_vector(state, [0])

def test_sub_state_vector_duplicate_indices_s0_8():
    state = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    with pytest.raises(ValueError, match='must be unique'):
        sub_state_vector(state, [0, 0])

def test_sub_state_vector_out_of_range_indices_s0_9():
    state = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    with pytest.raises(ValueError, match='invalid subset'):
        sub_state_vector(state, [2])

def test_sub_state_vector_entangled_raises_s0_10():
    state = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    with pytest.raises(EntangledStateError, match='could not be factored'):
        sub_state_vector(state, [0])

def test_sub_state_vector_entangled_default_s0_11():
    state = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    sentinel = np.array([42.0])
    out = sub_state_vector(state, [0], default=sentinel)
    assert out is sentinel

def test_sub_state_vector_entangled_default_none_s0_12():
    state = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    out = sub_state_vector(state, [0], default=None)
    assert out is None

def test_sub_state_vector_phase_is_randomized_s0_13():
    state = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    np.random.seed(1234)
    out1 = sub_state_vector(state, [0])
    np.random.seed(5678)
    out2 = sub_state_vector(state, [0])
    assert np.isclose(np.linalg.norm(out1), 1.0)
    assert np.isclose(np.linalg.norm(out2), 1.0)
    ratio = out1[0] / out2[0]
    assert np.isclose(abs(ratio), 1.0)

# === Segment 1 ===
import numpy as np
import pytest
from cirq.linalg.transformations import partial_trace_of_state_vector_as_mixture, EntangledStateError

def test_partial_trace_of_state_vector_as_mixture_1d_pure_s1_1():
    sv = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    result = partial_trace_of_state_vector_as_mixture(sv, [0])
    assert len(result) == 1
    prob, state = result[0]
    assert prob == 1.0
    assert state.shape == (2,)
    np.testing.assert_allclose(state, np.array([1.0, 0.0]), atol=1e-08)

def test_partial_trace_of_state_vector_as_mixture_1d_bad_size_s1_2():
    sv = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    with pytest.raises(ValueError, match='Cannot infer underlying shape'):
        partial_trace_of_state_vector_as_mixture(sv, [0])

def test_partial_trace_of_state_vector_as_mixture_nd_pure_s1_3():
    sv = np.zeros((2, 2), dtype=np.complex128)
    sv[0, 0] = 1.0
    result = partial_trace_of_state_vector_as_mixture(sv, [0])
    assert len(result) == 1
    prob, state = result[0]
    assert prob == 1.0
    assert state.shape == (2,)
    np.testing.assert_allclose(state, np.array([1.0, 0.0]), atol=1e-08)

def test_partial_trace_of_state_vector_as_mixture_entangled_s1_4():
    sv = np.zeros((2, 2), dtype=np.complex128)
    sv[0, 0] = 1.0 / np.sqrt(2)
    sv[1, 1] = 1.0 / np.sqrt(2)
    result = partial_trace_of_state_vector_as_mixture(sv, [0])
    assert len(result) == 2
    probs = sorted((p for p, _ in result))
    np.testing.assert_allclose(probs, [0.5, 0.5], atol=1e-08)
    for prob, state in result:
        assert state.shape == (2,)
        assert np.isclose(np.linalg.norm(state), 1.0, atol=1e-08)

def test_partial_trace_of_state_vector_as_mixture_1d_entangled_s1_5():
    sv = np.zeros(4, dtype=np.complex128)
    sv[0] = 1.0 / np.sqrt(2)
    sv[3] = 1.0 / np.sqrt(2)
    result = partial_trace_of_state_vector_as_mixture(sv, [0])
    assert len(result) == 2
    probs = sorted((p for p, _ in result))
    np.testing.assert_allclose(probs, [0.5, 0.5], atol=1e-08)
    for prob, state in result:
        assert state.shape == (2,)
        assert np.isclose(np.linalg.norm(state), 1.0, atol=1e-08)

def test_partial_trace_of_state_vector_as_mixture_entangled_keep_both_s1_6():
    sv = np.zeros((2, 2), dtype=np.complex128)
    sv[0, 0] = 1.0 / np.sqrt(2)
    sv[1, 1] = 1.0 / np.sqrt(2)
    result = partial_trace_of_state_vector_as_mixture(sv, [0, 1])
    assert len(result) == 1
    prob, state = result[0]
    assert prob == 1.0
    assert state.shape == (2, 2)
    np.testing.assert_allclose(state, sv, atol=1e-08)

# === Segment 2 ===
import numpy as np
import pytest
from cirq.linalg.transformations import factor_state_vector, EntangledStateError

def test_factor_state_vector_unnormalized_raises_value_error_s2_1():
    t = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    assert not np.isclose(np.linalg.norm(t), 1)
    with pytest.raises(ValueError, match='Input state must be normalized.'):
        factor_state_vector(t, [0], validate=True)
    try:
        factor_state_vector(t, [0], validate=True)
    except EntangledStateError:
        pytest.fail('Expected plain ValueError for unnormalized input, got EntangledStateError')
    except ValueError:
        pass

def test_factor_state_vector_unnormalized_raises_value_error_2_s2_2():
    t = np.array([3.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    assert not np.isclose(np.linalg.norm(t), 1)
    with pytest.raises(ValueError, match='Input state must be normalized.'):
        factor_state_vector(t, [0], validate=True)

def test_factor_state_vector_separable_returns_factors_s2_3():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    t = np.kron(a, b)
    extracted, remainder = factor_state_vector(t, [0], validate=True)
    reconstructed = np.kron(extracted, remainder)
    overlap = np.abs(np.vdot(reconstructed, t))
    assert np.isclose(overlap, 1.0, atol=1e-07)

def test_factor_state_vector_validate_false_skips_validation_s2_4():
    t = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    extracted, remainder = factor_state_vector(t, [0], validate=False)
    assert np.isclose(np.linalg.norm(extracted), 1.0, atol=1e-07)
    assert remainder.shape == ()

# === Segment 3 ===
import numpy as np
import pytest
from cirq.linalg.transformations import targeted_left_multiply

def test_targeted_left_multiply_basic_s3_1():
    state = np.array([1.0, 0.0, 0.0, 0.0]).reshape((2, 2))
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = targeted_left_multiply(x, state, [0])
    expected = np.array([0.0, 0.0, 1.0, 0.0]).reshape((2, 2))
    np.testing.assert_allclose(result, expected)

def test_targeted_left_multiply_axis_order_s3_2():
    state = np.array([1.0, 0.0, 0.0, 0.0]).reshape((2, 2))
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = targeted_left_multiply(x, state, [1])
    expected = np.array([0.0, 1.0, 0.0, 0.0]).reshape((2, 2))
    np.testing.assert_allclose(result, expected)

def test_targeted_left_multiply_two_qubit_matrix_s3_3():
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=float).reshape((2, 2, 2, 2))
    state = np.array([0.0, 0.0, 1.0, 0.0]).reshape((2, 2))
    result = targeted_left_multiply(cnot, state, [0, 1])
    expected = np.array([0.0, 0.0, 0.0, 1.0]).reshape((2, 2))
    np.testing.assert_allclose(result, expected)

def test_targeted_left_multiply_out_buffer_s3_4():
    state = np.array([1.0, 0.0, 0.0, 0.0]).reshape((2, 2))
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    out = np.empty_like(state)
    result = targeted_left_multiply(x, state, [0], out=out)
    assert result is out
    expected = np.array([0.0, 0.0, 1.0, 0.0]).reshape((2, 2))
    np.testing.assert_allclose(out, expected)

def test_targeted_left_multiply_out_is_right_target_raises_s3_5():
    state = np.array([1.0, 0.0, 0.0, 0.0]).reshape((2, 2))
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match='out is right_target or out is left_matrix'):
        targeted_left_multiply(x, state, [0], out=state)

def test_targeted_left_multiply_out_is_left_matrix_raises_s3_6():
    state = np.array([1.0, 0.0, 0.0, 0.0]).reshape((2, 2))
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match='out is right_target or out is left_matrix'):
        targeted_left_multiply(x, state, [0], out=x)

def test_targeted_left_multiply_optimize_path_s3_7():
    shape = (2,) * 26
    state = np.zeros(shape, dtype=float)
    state[(0,) * 26] = 1.0
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = targeted_left_multiply(x, state, [0])
    expected = np.zeros(shape, dtype=float)
    expected[(1,) + (0,) * 25] = 1.0
    np.testing.assert_allclose(result, expected)

# === Segment 4 ===
import numpy as np
import pytest
from cirq.linalg.transformations import apply_matrix_to_slices

def test_apply_matrix_to_slices_out_is_target_raises_s4_1():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.eye(2)
    with pytest.raises(ValueError, match="Can't write output over the input."):
        apply_matrix_to_slices(target, matrix, [1, 2], out=target)

def test_apply_matrix_to_slices_bad_matrix_shape_raises_s4_2():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.eye(3)
    with pytest.raises(ValueError, match='matrix.shape != \\(len\\(slices\\), len\\(slices\\)\\)'):
        apply_matrix_to_slices(target, matrix, [1, 2])

def test_apply_matrix_to_slices_default_out_creates_copy_s4_3():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = apply_matrix_to_slices(target, matrix, [1, 2])
    np.testing.assert_allclose(result, [1.0, 3.0, 2.0, 4.0])
    np.testing.assert_allclose(target, [1.0, 2.0, 3.0, 4.0])
    assert result is not target

def test_apply_matrix_to_slices_provided_out_copies_target_s4_4():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    out = np.zeros(4)
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = apply_matrix_to_slices(target, matrix, [1, 2], out=out)
    assert result is out
    np.testing.assert_allclose(out, [1.0, 3.0, 2.0, 4.0])
    np.testing.assert_allclose(target, [1.0, 2.0, 3.0, 4.0])

def test_apply_matrix_to_slices_offdiagonal_and_diagonal_terms_s4_5():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.array([[2.0, 3.0], [5.0, 7.0]])
    result = apply_matrix_to_slices(target, matrix, [1, 2])
    expected = np.array([1.0, 2.0 * 2.0 + 3.0 * 3.0, 2.0 * 5.0 + 3.0 * 7.0, 4.0])
    np.testing.assert_allclose(result, expected)

def test_apply_matrix_to_slices_multidimensional_slices_s4_6():
    target = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4)
    matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
    slices = [(slice(None), 0, slice(None)), (slice(None), 1, slice(None))]
    result = apply_matrix_to_slices(target, matrix, slices)
    expected = np.copy(target)
    a = target[slices[0]]
    b = target[slices[1]]
    expected[slices[0]] = a * 1.0 + b * 2.0
    expected[slices[1]] = a * 3.0 + b * 4.0
    np.testing.assert_allclose(result, expected)
    np.testing.assert_allclose(target, np.arange(24, dtype=float).reshape(2, 3, 4))

def test_apply_matrix_to_slices_identity_matrix_preserves_target_s4_7():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.eye(2)
    result = apply_matrix_to_slices(target, matrix, [1, 2])
    np.testing.assert_allclose(result, target)
    assert result is not target

# === Segment 5 ===
import numpy as np
import pytest
from cirq.linalg.transformations import reflection_matrix_pow

def test_reflection_matrix_pow_identity_like_s5_1():
    m = np.diag([1.0, -1.0])
    result = reflection_matrix_pow(m, 1.0)
    np.testing.assert_allclose(result, m, atol=1e-08)

def test_reflection_matrix_pow_square_s5_2():
    m = np.diag([1.0, -1.0])
    result = reflection_matrix_pow(m, 2.0)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_reflection_matrix_pow_half_s5_3():
    m = np.diag([1.0, -1.0])
    result = reflection_matrix_pow(m, 0.5)
    expected = np.diag([1.0, 1j])
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_reflection_matrix_pow_complex_phase_s5_4():
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = reflection_matrix_pow(m, 1.0)
    np.testing.assert_allclose(result, m, atol=1e-08)

def test_reflection_matrix_pow_complex_phase_square_s5_5():
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = reflection_matrix_pow(m, 2.0)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_reflection_matrix_pow_arbitrary_exponent_s5_6():
    m = np.diag([1.0, -1.0])
    exponent = 0.25
    result = reflection_matrix_pow(m, exponent)
    expected = np.diag([1.0, np.exp(1j * np.pi * exponent)])
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_reflection_matrix_pow_4x4_s5_7():
    m = np.diag([1.0, -1.0, 1.0, -1.0])
    result = reflection_matrix_pow(m, 1.0)
    np.testing.assert_allclose(result, m, atol=1e-08)
    result2 = reflection_matrix_pow(m, 2.0)
    np.testing.assert_allclose(result2, np.eye(4), atol=1e-08)

# === Segment 6 ===
import numpy as np
import pytest
from cirq.linalg.transformations import transpose_flattened_array

def test_transpose_flattened_array_flat_input_s6_1():
    t = np.arange(6)
    shape = (2, 3)
    axes = (1, 0)
    result = transpose_flattened_array(t, shape, axes)
    expected = np.transpose(t.reshape(shape), axes).reshape((-1,))
    np.testing.assert_array_equal(result, expected)
    assert result.shape == (6,)

def test_transpose_flattened_array_non_flat_input_s6_2():
    t = np.arange(6).reshape(2, 3)
    shape = (2, 3)
    axes = (1, 0)
    result = transpose_flattened_array(t, shape, axes)
    expected = np.transpose(t.reshape(shape), axes).reshape((-1,))
    np.testing.assert_array_equal(result, expected)
    assert result.shape == (6,)

def test_transpose_flattened_array_3d_identity_s6_3():
    t = np.arange(24)
    shape = (2, 3, 4)
    axes = (0, 1, 2)
    result = transpose_flattened_array(t, shape, axes)
    expected = np.transpose(t.reshape(shape), axes).reshape((-1,))
    np.testing.assert_array_equal(result, expected)

def test_transpose_flattened_array_3d_permutation_s6_4():
    t = np.arange(24)
    shape = (2, 3, 4)
    axes = (2, 0, 1)
    result = transpose_flattened_array(t, shape, axes)
    expected = np.transpose(t.reshape(shape), axes).reshape((-1,))
    np.testing.assert_array_equal(result, expected)

def test_transpose_flattened_array_4d_permutation_s6_5():
    t = np.arange(120)
    shape = (2, 3, 4, 5)
    axes = (3, 1, 0, 2)
    result = transpose_flattened_array(t, shape, axes)
    expected = np.transpose(t.reshape(shape), axes).reshape((-1,))
    np.testing.assert_array_equal(result, expected)

def test_transpose_flattened_array_singleton_dims_s6_6():
    t = np.arange(6)
    shape = (1, 2, 1, 3)
    axes = (3, 1, 0, 2)
    result = transpose_flattened_array(t, shape, axes)
    expected = np.transpose(t.reshape(shape), axes).reshape((-1,))
    np.testing.assert_array_equal(result, expected)

def test_transpose_flattened_array_float_dtype_s6_7():
    t = np.linspace(0.0, 1.0, 12)
    shape = (3, 4)
    axes = (1, 0)
    result = transpose_flattened_array(t, shape, axes)
    expected = np.transpose(t.reshape(shape), axes).reshape((-1,))
    np.testing.assert_allclose(result, expected)
    assert result.dtype == t.dtype

def test_transpose_flattened_array_complex_dtype_s6_8():
    t = np.arange(8) + 1j * np.arange(8)
    shape = (2, 2, 2)
    axes = (1, 2, 0)
    result = transpose_flattened_array(t, shape, axes)
    expected = np.transpose(t.reshape(shape), axes).reshape((-1,))
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == t.dtype

def test_transpose_flattened_array_axes_as_list_s6_9():
    t = np.arange(6)
    shape = [2, 3]
    axes = [1, 0]
    result = transpose_flattened_array(t, shape, axes)
    expected = np.transpose(t.reshape(tuple(shape)), tuple(axes)).reshape((-1,))
    np.testing.assert_array_equal(result, expected)

def test_transpose_flattened_array_axes_as_tuple_s6_10():
    t = np.arange(6)
    shape = (2, 3)
    axes = (1, 0)
    result = transpose_flattened_array(t, shape, axes)
    expected = np.transpose(t.reshape(shape), axes).reshape((-1,))
    np.testing.assert_array_equal(result, expected)

def test_transpose_flattened_array_does_not_mutate_input_s6_11():
    t = np.arange(6)
    t_copy = t.copy()
    transpose_flattened_array(t, (2, 3), (1, 0))
    np.testing.assert_array_equal(t, t_copy)

def test_transpose_flattened_array_returns_new_array_s6_12():
    t = np.arange(6)
    result = transpose_flattened_array(t, (2, 3), (1, 0))
    assert result is not t
    result[0] = -1
    assert t[0] == 0

# === Segment 7 ===
import numpy as np
import pytest
from cirq.linalg.transformations import density_matrix_kronecker_product

def test_density_matrix_kronecker_product_qubit_s7_1():
    t1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    t2 = np.array([[0.5, 0.5], [0.5, 0.5]])
    result = density_matrix_kronecker_product(t1, t2)
    expected = np.kron(t1, t2)
    assert result.shape == (2, 2, 2, 2)
    np.testing.assert_allclose(result.reshape(4, 4), expected)

def test_density_matrix_kronecker_product_qutrit_s7_2():
    t1 = np.eye(3) / 3.0
    t2 = np.eye(3) / 3.0
    result = density_matrix_kronecker_product(t1, t2)
    expected = np.kron(t1, t2)
    assert result.shape == (3, 3, 3, 3)
    np.testing.assert_allclose(result.reshape(9, 9), expected)

def test_density_matrix_kronecker_product_mixed_dims_s7_3():
    t1 = np.eye(2) / 2.0
    t2 = np.eye(3) / 3.0
    result = density_matrix_kronecker_product(t1, t2)
    expected = np.kron(t1, t2)
    assert result.shape == (2, 3, 2, 3)
    np.testing.assert_allclose(result.reshape(6, 6), expected)

def test_density_matrix_kronecker_product_multiqudit_s7_4():
    t1 = np.eye(4) / 4.0
    t2 = np.eye(2) / 2.0
    result = density_matrix_kronecker_product(t1, t2)
    expected = np.kron(t1, t2)
    assert result.shape == (4, 2, 4, 2)
    np.testing.assert_allclose(result.reshape(8, 8), expected)

def test_density_matrix_kronecker_product_non_square_raises_s7_5():
    t1 = np.ones((2, 3))
    t2 = np.eye(2)
    with pytest.raises(ValueError):
        density_matrix_kronecker_product(t1, t2)

# === Segment 8 ===
import numpy as np
import pytest
from cirq.linalg.transformations import to_special

def test_to_special_identity_s8_1():
    u = np.eye(2, dtype=complex)
    result = to_special(u)
    np.testing.assert_allclose(result, np.eye(2, dtype=complex), atol=1e-12)
    assert np.isclose(np.linalg.det(result), 1.0)

def test_to_special_phase_matrix_s8_2():
    u = np.array([[1j, 0], [0, 1j]], dtype=complex)
    result = to_special(u)
    assert np.isclose(np.linalg.det(result), 1.0)
    np.testing.assert_allclose(result, u * -1j, atol=1e-12)

def test_to_special_returns_special_unitary_s8_3():
    u = np.array([[0, 1], [1, 0]], dtype=complex)
    result = to_special(u)
    assert np.isclose(np.linalg.det(result), 1.0)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(2), atol=1e-12)

def test_to_special_3d_s8_4():
    u = np.eye(3, dtype=complex) * np.exp(1j * 0.3)
    result = to_special(u)
    assert np.isclose(np.linalg.det(result), 1.0)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(3), atol=1e-12)

def test_to_special_zero_determinant_ignores_errors_s8_5():
    u = np.array([[0, 0], [0, 0]], dtype=complex)
    with np.errstate(all='raise'):
        result = to_special(u)
    assert result.shape == (2, 2)
    assert np.all(np.isnan(result) | (result == 0))

# === Segment 9 ===
import numpy as np
import pytest
from cirq.linalg.transformations import transpose_state_vector_to_axis_order

def test_transpose_state_vector_to_axis_order_identity_s9_1():
    t = np.arange(8).reshape(2, 2, 2)
    result = transpose_state_vector_to_axis_order(t, [0, 1, 2])
    np.testing.assert_array_equal(result, t)

def test_transpose_state_vector_to_axis_order_permutation_s9_2():
    t = np.arange(24).reshape(2, 3, 4)
    result = transpose_state_vector_to_axis_order(t, [2, 0, 1])
    expected = np.moveaxis(t, [2, 0, 1], range(3))
    np.testing.assert_array_equal(result, expected)
    assert result.shape == (4, 2, 3)

def test_transpose_state_vector_to_axis_order_1d_s9_3():
    t = np.array([1, 2, 3, 4])
    result = transpose_state_vector_to_axis_order(t, [0])
    np.testing.assert_array_equal(result, t)

def test_transpose_state_vector_to_axis_order_assertion_missing_axis_s9_4():
    t = np.arange(8).reshape(2, 2, 2)
    with pytest.raises(AssertionError, match='All axes must be provided.'):
        transpose_state_vector_to_axis_order(t, [0, 1])

def test_transpose_state_vector_to_axis_order_assertion_duplicate_axis_s9_5():
    t = np.arange(8).reshape(2, 2, 2)
    with pytest.raises(AssertionError, match='All axes must be provided.'):
        transpose_state_vector_to_axis_order(t, [0, 0, 1])

def test_transpose_state_vector_to_axis_order_assertion_out_of_range_s9_6():
    t = np.arange(8).reshape(2, 2, 2)
    with pytest.raises(AssertionError, match='All axes must be provided.'):
        transpose_state_vector_to_axis_order(t, [0, 1, 3])

# === Segment 10 ===
import numpy as np
import pytest
from cirq.linalg.transformations import transpose_density_matrix_to_axis_order

def test_transpose_density_matrix_to_axis_order_identity_s10_1():
    t = np.arange(16).reshape(2, 2, 2, 2)
    result = transpose_density_matrix_to_axis_order(t, [0, 1])
    np.testing.assert_array_equal(result, t)

def test_transpose_density_matrix_to_axis_order_swap_s10_2():
    t = np.arange(16).reshape(2, 2, 2, 2)
    result = transpose_density_matrix_to_axis_order(t, [1, 0])
    expected = np.transpose(t, (1, 0, 3, 2))
    np.testing.assert_array_equal(result, expected)

def test_transpose_density_matrix_to_axis_order_three_qubits_s10_3():
    t = np.arange(64).reshape(2, 2, 2, 2, 2, 2)
    result = transpose_density_matrix_to_axis_order(t, [2, 0, 1])
    expected = np.transpose(t, (2, 0, 1, 5, 3, 4))
    np.testing.assert_array_equal(result, expected)

def test_transpose_density_matrix_to_axis_order_accepts_tuple_s10_4():
    t = np.arange(16).reshape(2, 2, 2, 2)
    result = transpose_density_matrix_to_axis_order(t, (1, 0))
    expected = np.transpose(t, (1, 0, 3, 2))
    np.testing.assert_array_equal(result, expected)

def test_transpose_density_matrix_to_axis_order_does_not_mutate_input_axes_s10_5():
    t = np.arange(16).reshape(2, 2, 2, 2)
    axes = [1, 0]
    transpose_density_matrix_to_axis_order(t, axes)
    assert axes == [1, 0]

def test_transpose_density_matrix_to_axis_order_returns_new_array_s10_6():
    t = np.arange(16).reshape(2, 2, 2, 2)
    result = transpose_density_matrix_to_axis_order(t, [0, 1])
    assert result is not t
    np.testing.assert_array_equal(result, t)

# === Segment 11 ===
import numpy as np
import pytest
from cirq.linalg.transformations import phase_delta

def test_phase_delta_identity_s11_1():
    u1 = np.eye(2, dtype=complex)
    u2 = np.eye(2, dtype=complex)
    assert phase_delta(u1, u2) == pytest.approx(1.0)

def test_phase_delta_global_phase_s11_2():
    u1 = np.eye(2, dtype=complex)
    phase = np.exp(1j * 0.7)
    u2 = phase * u1
    assert phase_delta(u1, u2) == pytest.approx(phase)

def test_phase_delta_uses_largest_abs_cell_s11_3():
    u1 = np.array([[0.0, 0.0], [0.0, 3.0]], dtype=complex)
    phase = np.exp(1j * 1.3)
    u2 = phase * u1
    result = phase_delta(u1, u2)
    assert result == pytest.approx(phase)
    np.testing.assert_allclose(u1 * result, u2)

def test_phase_delta_non_square_shape_s11_4():
    u1 = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=complex)
    phase = np.exp(-1j * 0.4)
    u2 = phase * u1
    result = phase_delta(u1, u2)
    assert result == pytest.approx(phase)
    np.testing.assert_allclose(u1 * result, u2)

def test_phase_delta_returns_complex_s11_5():
    u1 = np.eye(3, dtype=complex)
    u2 = np.exp(1j * 0.2) * u1
    result = phase_delta(u1, u2)
    assert isinstance(result, complex)
    assert result == pytest.approx(np.exp(1j * 0.2))

# === Segment 12 ===
import numpy as np
import pytest
from cirq.linalg import transformations

def test_can_numpy_support_shape_empty_s12_1():
    assert transformations.can_numpy_support_shape(()) is True

def test_can_numpy_support_shape_positive_s12_2():
    assert transformations.can_numpy_support_shape((1,)) is True
    assert transformations.can_numpy_support_shape((2, 3)) is True
    assert transformations.can_numpy_support_shape((0, 5)) is True

def test_can_numpy_support_shape_negative_s12_3():
    assert transformations.can_numpy_support_shape((-1,)) is False
    assert transformations.can_numpy_support_shape((2, -3)) is False
    assert transformations.can_numpy_support_shape((-1, 5, 7)) is False

def test_can_numpy_support_shape_too_many_dims_s12_4():
    too_many = (1,) * 100
    assert transformations.can_numpy_support_shape(too_many) is False

def test_can_numpy_support_shape_negative_and_too_many_dims_s12_5():
    shape = (-1,) + (1,) * 100
    assert transformations.can_numpy_support_shape(shape) is False

# === Segment 13 ===
import numpy as np
import pytest
from cirq.linalg.transformations import _build_from_slices, _BuildFromSlicesArgs, _SliceConfig

def test_build_from_slices_single_axis_sum_s13_1():
    source = np.arange(27, dtype=np.float64).reshape(3, 3, 3)
    out = np.full((3, 3, 3), 999.0)
    args = [_BuildFromSlicesArgs((_SliceConfig(axis=1, source_index=0, target_index=2),), 1), _BuildFromSlicesArgs((_SliceConfig(axis=1, source_index=1, target_index=2),), 1), _BuildFromSlicesArgs((_SliceConfig(axis=1, source_index=2, target_index=2),), 1)]
    result = _build_from_slices(args, source, out)
    assert result is out
    expected = np.zeros((3, 3, 3))
    expected[:, 2, :] = source[:, 0, :] + source[:, 1, :] + source[:, 2, :]
    np.testing.assert_array_equal(out, expected)

def test_build_from_slices_intersection_and_scale_s13_2():
    source = np.arange(27, dtype=np.float64).reshape(3, 3, 3)
    out = np.zeros((3, 3, 3))
    args = [_BuildFromSlicesArgs((_SliceConfig(axis=1, source_index=0, target_index=2), _SliceConfig(axis=2, source_index=0, target_index=2)), scale=2.5)]
    result = _build_from_slices(args, source, out)
    assert result is out
    expected = np.zeros((3, 3, 3))
    expected[:, 2, 2] = 2.5 * source[:, 0, 0]
    np.testing.assert_array_equal(out, expected)

def test_build_from_slices_empty_args_zeroes_out_s13_3():
    source = np.arange(8, dtype=np.float64).reshape(2, 2, 2)
    out = np.full((2, 2, 2), 7.0)
    result = _build_from_slices([], source, out)
    assert result is out
    np.testing.assert_array_equal(out, np.zeros((2, 2, 2)))

def test_build_from_slices_overwrites_existing_out_s13_4():
    source = np.ones((2, 2), dtype=np.float64)
    out = np.full((2, 2), 3.0)
    args = [_BuildFromSlicesArgs((_SliceConfig(axis=0, source_index=0, target_index=1),), 1)]
    result = _build_from_slices(args, source, out)
    assert result is out
    expected = np.zeros((2, 2))
    expected[1, :] = source[0, :]
    np.testing.assert_array_equal(out, expected)

def test_build_from_slices_1d_s13_5():
    source = np.array([1.0, 2.0, 3.0])
    out = np.zeros(3)
    args = [_BuildFromSlicesArgs((_SliceConfig(axis=0, source_index=2, target_index=0),), 4.0)]
    result = _build_from_slices(args, source, out)
    assert result is out
    np.testing.assert_array_equal(out, np.array([12.0, 0.0, 0.0]))

# === Segment 14 ===
import numpy as np
import pytest
from cirq.linalg.transformations import match_global_phase

def test_match_global_phase_shape_mismatch_s14_1():
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    b = np.array([[1.0, 2.0, 3.0]])
    a2, b2 = match_global_phase(a, b)
    np.testing.assert_array_equal(a2, a)
    np.testing.assert_array_equal(b2, b)
    assert a2 is not a
    assert b2 is not b

def test_match_global_phase_empty_s14_2():
    a = np.array([])
    b = np.array([])
    a2, b2 = match_global_phase(a, b)
    np.testing.assert_array_equal(a2, a)
    np.testing.assert_array_equal(b2, b)
    assert a2 is not a
    assert b2 is not b

def test_match_global_phase_axis_aligned_negative_real_s14_3():
    a = np.array([[-2.0, 1.0], [3.0, 4.0]])
    b = np.array([[-2.0, 1.0], [3.0, 4.0]])
    a2, b2 = match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2)
    np.testing.assert_allclose(a2, a)

def test_match_global_phase_axis_aligned_positive_real_s14_4():
    a = np.array([[2.0, 1.0], [3.0, 4.0]])
    b = np.array([[2.0, 1.0], [3.0, 4.0]])
    a2, b2 = match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2)
    np.testing.assert_allclose(a2, a)

def test_match_global_phase_axis_aligned_negative_imag_s14_5():
    a = np.array([[1.0, -2j], [3.0, 4.0]])
    b = np.array([[1.0, -2j], [3.0, 4.0]])
    a2, b2 = match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2)
    np.testing.assert_allclose(a2, a)

def test_match_global_phase_axis_aligned_positive_imag_s14_6():
    a = np.array([[1.0, 2j], [3.0, 4.0]])
    b = np.array([[1.0, 2j], [3.0, 4.0]])
    a2, b2 = match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2)
    np.testing.assert_allclose(a2, a)

def test_match_global_phase_general_phase_s14_7():
    a = np.array([[1.0 + 1j, 2.0], [3.0, 4.0]])
    b = a * np.exp(1j * 0.7)
    a2, b2 = match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2)
    np.testing.assert_allclose(a2, a)

# === Segment 15 ===
import numpy as np
import pytest
from cirq.linalg.transformations import targeted_conjugate_about

def test_targeted_conjugate_about_default_conj_indices_s15_1():
    tensor = np.arange(16, dtype=np.complex128).reshape(2, 2, 2, 2)
    target = np.arange(16, dtype=np.complex128).reshape(2, 2, 2, 2) + 1.0
    result = targeted_conjugate_about(tensor, target, indices=[0, 1])
    expected = np.einsum('abij,ijkl,mnkl->abmn', tensor, target, np.conjugate(tensor))
    np.testing.assert_allclose(result, expected)

def test_targeted_conjugate_about_explicit_conj_indices_s15_2():
    tensor = np.arange(16, dtype=np.complex128).reshape(2, 2, 2, 2)
    target = np.arange(16, dtype=np.complex128).reshape(2, 2, 2, 2) + 1.0
    result = targeted_conjugate_about(tensor, target, indices=[0, 1], conj_indices=[2, 3])
    expected = np.einsum('abij,ijkl,mnkl->abmn', tensor, target, np.conjugate(tensor))
    np.testing.assert_allclose(result, expected)

def test_targeted_conjugate_about_with_buffer_and_out_s15_3():
    tensor = np.arange(16, dtype=np.complex128).reshape(2, 2, 2, 2)
    target = np.arange(16, dtype=np.complex128).reshape(2, 2, 2, 2) + 1.0
    buffer = np.zeros_like(target)
    out = np.zeros_like(target)
    result = targeted_conjugate_about(tensor, target, indices=[0, 1], buffer=buffer, out=out)
    assert result is out
    expected = targeted_conjugate_about(tensor, target, indices=[0, 1])
    np.testing.assert_allclose(result, expected)
