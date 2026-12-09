import numpy as np
import pytest

from cirq.linalg.transformations import (
    EntangledStateError,
    RaiseValueErrorIfNotProvided,
    apply_matrix_to_slices,
    can_numpy_support_shape,
    density_matrix_kronecker_product,
    factor_density_matrix,
    factor_state_vector,
    match_global_phase,
    partial_trace,
    partial_trace_of_state_vector_as_mixture,
    phase_delta,
    reflection_matrix_pow,
    state_vector_kronecker_product,
    sub_state_vector,
    targeted_conjugate_about,
    targeted_left_multiply,
    to_special,
    transpose_density_matrix_to_axis_order,
    transpose_flattened_array,
    transpose_state_vector_to_axis_order,
)


def test_reflection_matrix_pow_identity():
    m = np.eye(2)
    result = reflection_matrix_pow(m, 1.0)
    np.testing.assert_allclose(result, m, atol=1e-8)


def test_reflection_matrix_pow_square():
    m = np.diag([1.0, -1.0])
    result = reflection_matrix_pow(m, 2.0)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-8)


def test_reflection_matrix_pow_zero():
    m = np.diag([1.0, -1.0])
    result = reflection_matrix_pow(m, 0.0)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-8)


def test_match_global_phase_basic():
    a = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([[1j, 0.0], [0.0, 1j]])
    a2, b2 = match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2, atol=1e-8)


def test_match_global_phase_empty():
    a = np.array([])
    b = np.array([])
    a2, b2 = match_global_phase(a, b)
    np.testing.assert_array_equal(a2, a)
    np.testing.assert_array_equal(b2, b)


def test_match_global_phase_shape_mismatch():
    a = np.eye(2)
    b = np.eye(3)
    a2, b2 = match_global_phase(a, b)
    np.testing.assert_array_equal(a2, a)
    np.testing.assert_array_equal(b2, b)


def test_targeted_left_multiply_basic():
    m = np.array([[1.0, 2.0], [3.0, 4.0]])
    t = np.array([1.0, 1.0])
    result = targeted_left_multiply(m, t, [0])
    np.testing.assert_allclose(result, [3.0, 7.0])


def test_targeted_left_multiply_out():
    m = np.array([[1.0, 2.0], [3.0, 4.0]])
    t = np.array([1.0, 1.0])
    out = np.zeros(2)
    result = targeted_left_multiply(m, t, [0], out=out)
    assert result is out
    np.testing.assert_allclose(out, [3.0, 7.0])


def test_targeted_left_multiply_out_is_input():
    m = np.array([[1.0, 2.0], [3.0, 4.0]])
    t = np.array([1.0, 1.0])
    with pytest.raises(ValueError):
        targeted_left_multiply(m, t, [0], out=t)
    with pytest.raises(ValueError):
        targeted_left_multiply(m, t, [0], out=m)


def test_targeted_conjugate_about_basic():
    tensor = np.array([[1.0, 0.0], [0.0, 1.0]])
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = targeted_conjugate_about(tensor, target, [0])
    assert result.shape == target.shape


def test_apply_matrix_to_slices_basic():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    slices = [0, 1]
    result = apply_matrix_to_slices(target, matrix, slices)
    np.testing.assert_allclose(result, [2.0, 1.0, 3.0, 4.0])


def test_apply_matrix_to_slices_out():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    slices = [0, 1]
    out = np.zeros(4)
    result = apply_matrix_to_slices(target, matrix, slices, out=out)
    assert result is out
    np.testing.assert_allclose(out, [2.0, 1.0, 3.0, 4.0])


def test_apply_matrix_to_slices_out_is_target():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    slices = [0, 1]
    with pytest.raises(ValueError):
        apply_matrix_to_slices(target, matrix, slices, out=target)


def test_apply_matrix_to_slices_bad_shape():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.eye(3)
    slices = [0, 1]
    with pytest.raises(ValueError):
        apply_matrix_to_slices(target, matrix, slices)


def test_partial_trace_basic():
    t = np.eye(4).reshape(2, 2, 2, 2)
    result = partial_trace(t, [0])
    assert result.shape == (2, 2)


def test_partial_trace_bad_shape():
    t = np.zeros((2, 2, 3, 3))
    with pytest.raises(ValueError):
        partial_trace(t, [0])


def test_partial_trace_bad_indices():
    t = np.eye(4).reshape(2, 2, 2, 2)
    with pytest.raises(ValueError):
        partial_trace(t, [2])


def test_partial_trace_of_state_vector_as_mixture_product():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    mixture = partial_trace_of_state_vector_as_mixture(sv, [0])
    assert len(mixture) == 1
    p, state = mixture[0]
    assert np.isclose(p, 1.0)
    np.testing.assert_allclose(np.abs(state), [1.0, 0.0], atol=1e-8)


def test_partial_trace_of_state_vector_as_mixture_entangled():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    mixture = partial_trace_of_state_vector_as_mixture(sv, [0])
    total = sum(p for p, _ in mixture)
    assert np.isclose(total, 1.0)


def test_partial_trace_of_state_vector_as_mixture_bad_size():
    sv = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        partial_trace_of_state_vector_as_mixture(sv, [0])


def test_sub_state_vector_product():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    result = sub_state_vector(sv, [0])
    np.testing.assert_allclose(np.abs(result), [1.0, 0.0], atol=1e-8)


def test_sub_state_vector_entangled_default():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    result = sub_state_vector(sv, [0], default=None)
    assert result is None


def test_sub_state_vector_entangled_raises():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    with pytest.raises(EntangledStateError):
        sub_state_vector(sv, [0])


def test_sub_state_vector_bad_size():
    sv = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        sub_state_vector(sv, [0])


def test_sub_state_vector_not_normalized():
    sv = np.array([1.0, 0.0, 0.0, 0.0]) * 2
    with pytest.raises(ValueError):
        sub_state_vector(sv, [0])


def test_sub_state_vector_duplicate_indices():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        sub_state_vector(sv, [0, 0])


def test_sub_state_vector_bad_indices():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        sub_state_vector(sv, [2])


def test_to_special():
    u = np.array([[1j, 0.0], [0.0, 1j]])
    result = to_special(u)
    assert np.isclose(np.linalg.det(result), 1.0)


def test_state_vector_kronecker_product():
    t1 = np.array([1.0, 0.0])
    t2 = np.array([0.0, 1.0])
    result = state_vector_kronecker_product(t1, t2)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, [[0.0, 1.0], [0.0, 0.0]])


def test_density_matrix_kronecker_product():
    t1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    t2 = np.array([[0.0, 0.0], [0.0, 1.0]])
    result = density_matrix_kronecker_product(t1, t2)
    assert result.shape == (2, 2, 2, 2)
    np.testing.assert_allclose(result[0, 1, 0, 1], 1.0)
    assert np.isclose(np.trace(result.reshape(4, 4)), 1.0)


def test_factor_state_vector_product():
    # Use a 3-qubit state so that factoring over a single axis gives
    # a (2,) extracted part and a (2, 2) remainder.
    t = np.zeros((2, 2, 2))
    t[0, 0, 0] = 1.0
    a, b = factor_state_vector(t, [0])
    assert a.shape == (2,)
    assert b.shape == (2, 2)
    reconstructed = state_vector_kronecker_product(a, b)
    np.testing.assert_allclose(reconstructed, t, atol=1e-8)


def test_factor_state_vector_entangled():
    # GHZ-like state over 3 qubits: (|000> + |111>)/sqrt(2).
    t = np.zeros((2, 2, 2))
    t[0, 0, 0] = 1.0 / np.sqrt(2)
    t[1, 1, 1] = 1.0 / np.sqrt(2)
    with pytest.raises(EntangledStateError):
        factor_state_vector(t, [0])


def test_factor_state_vector_not_normalized():
    t = np.array([1.0, 0.0, 0.0, 0.0]) * 2
    with pytest.raises(ValueError):
        factor_state_vector(t, [0])


def test_factor_density_matrix_product():
    t = np.zeros((2, 2, 2, 2))
    t[0, 0, 0, 0] = 1.0
    a, b = factor_density_matrix(t, [0])
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)


def test_factor_density_matrix_bad():
    t = np.eye(4).reshape(2, 2, 2, 2)
    with pytest.raises(ValueError):
        factor_density_matrix(t, [0])


def test_transpose_state_vector_to_axis_order():
    t = np.arange(8).reshape(2, 2, 2)
    result = transpose_state_vector_to_axis_order(t, [2, 0, 1])
    assert result.shape == (2, 2, 2)
    np.testing.assert_array_equal(result, np.transpose(t, [2, 0, 1]))


def test_transpose_density_matrix_to_axis_order():
    t = np.arange(16).reshape(2, 2, 2, 2)
    result = transpose_density_matrix_to_axis_order(t, [1, 0])
    assert result.shape == (2, 2, 2, 2)


def test_transpose_flattened_array():
    t = np.arange(8)
    result = transpose_flattened_array(t, [2, 2, 2], [2, 0, 1])
    expected = np.transpose(np.arange(8).reshape(2, 2, 2), [2, 0, 1]).reshape(-1)
    np.testing.assert_array_equal(result, expected)


def test_can_numpy_support_shape():
    assert can_numpy_support_shape([2, 2])
    assert not can_numpy_support_shape([-1, 2])


def test_phase_delta():
    u1 = np.eye(2)
    u2 = 1j * np.eye(2)
    result = phase_delta(u1, u2)
    assert np.isclose(result, 1j)


def test_raise_value_error_if_not_provided():
    assert isinstance(RaiseValueErrorIfNotProvided, np.ndarray)
    assert RaiseValueErrorIfNotProvided.size == 0