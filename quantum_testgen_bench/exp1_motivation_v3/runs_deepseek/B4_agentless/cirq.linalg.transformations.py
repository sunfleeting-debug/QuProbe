# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.linalg.transformations import reflection_matrix_pow, match_global_phase, targeted_left_multiply, targeted_conjugate_about, apply_matrix_to_slices, partial_trace, EntangledStateError, partial_trace_of_state_vector_as_mixture, sub_state_vector, to_special, state_vector_kronecker_product, density_matrix_kronecker_product, factor_state_vector, factor_density_matrix, transpose_state_vector_to_axis_order, transpose_density_matrix_to_axis_order, transpose_flattened_array, can_numpy_support_shape, phase_delta, RaiseValueErrorIfNotProvided

def test_reflection_matrix_pow_identity_exponents_s0_1():
    m = np.diag([1.0, -1.0])
    np.testing.assert_allclose(reflection_matrix_pow(m, 0), np.eye(2), atol=1e-08)
    np.testing.assert_allclose(reflection_matrix_pow(m, 1), m, atol=1e-08)
    np.testing.assert_allclose(reflection_matrix_pow(m, 2), np.eye(2), atol=1e-08)

def test_reflection_matrix_pow_negative_and_fractional_s0_2():
    m = np.diag([1.0, -1.0])
    inv = reflection_matrix_pow(m, -1)
    np.testing.assert_allclose(inv @ m, np.eye(2), atol=1e-08)
    half = reflection_matrix_pow(m, 0.5)
    np.testing.assert_allclose(half @ half, m, atol=1e-08)

def test_reflection_matrix_pow_2x2_hadamard_s0_3():
    h = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
    sq = reflection_matrix_pow(h, 2)
    np.testing.assert_allclose(sq, np.eye(2), atol=1e-08)

def test_match_global_phase_shape_mismatch_returns_copies_s0_4():
    a = np.array([1.0, 2.0])
    b = np.array([1.0, 2.0, 3.0])
    ra, rb = match_global_phase(a, b)
    np.testing.assert_array_equal(ra, a)
    np.testing.assert_array_equal(rb, b)
    assert ra is not a
    assert rb is not b

def test_match_global_phase_empty_s0_5():
    a = np.array([])
    b = np.array([])
    ra, rb = match_global_phase(a, b)
    assert ra.size == 0 and rb.size == 0

def test_match_global_phase_agrees_on_phase_s0_6():
    a = np.array([1.0, 1j])
    b = np.array([1.0, 1.0])
    ra, rb = match_global_phase(a, b)
    k = max(np.ndindex(*b.shape), key=lambda t: abs(b[t].item()))
    assert np.isclose(ra[k] / rb[k], abs(ra[k]) / abs(rb[k]))

def test_match_global_phase_pure_imaginary_branch_s0_7():
    a = np.array([1j, 1.0])
    b = np.array([1j, 1.0])
    ra, rb = match_global_phase(a, b)
    assert ra.shape == a.shape
    assert rb.shape == b.shape

def test_match_global_phase_negative_real_branch_s0_8():
    a = np.array([-1.0, 1.0])
    b = np.array([-1.0, 1.0])
    ra, rb = match_global_phase(a, b)
    assert ra.shape == a.shape

def test_targeted_left_multiply_out_is_input_raises_s0_9():
    m = np.eye(2)
    t = np.ones((2, 2))
    with pytest.raises(ValueError, match='out is right_target or out is left_matrix'):
        targeted_left_multiply(m, t, [0], out=t)
    with pytest.raises(ValueError, match='out is right_target or out is left_matrix'):
        targeted_left_multiply(m, t, [0], out=m)

def test_targeted_left_multiply_basic_s0_10():
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    t = np.array([1.0, 0.0])
    result = targeted_left_multiply(m, t, [0])
    np.testing.assert_allclose(result, [0.0, 1.0])

def test_targeted_left_multiply_out_provided_s0_11():
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    t = np.array([1.0, 0.0])
    out = np.empty(2, dtype=complex)
    result = targeted_left_multiply(m, t, [0], out=out)
    assert result is out
    np.testing.assert_allclose(out, [0.0, 1.0])

def test_targeted_conjugate_about_default_conj_indices_s0_12():
    tensor = np.eye(2)
    target = np.eye(4).reshape(2, 2, 2, 2)
    result = targeted_conjugate_about(tensor, target, [0])
    assert result.shape == target.shape

def test_targeted_conjugate_about_explicit_buffer_out_s0_13():
    tensor = np.eye(2)
    target = np.eye(4).reshape(2, 2, 2, 2)
    buffer = np.empty_like(target)
    out = np.empty_like(target)
    result = targeted_conjugate_about(tensor, target, [0], buffer=buffer, out=out)
    assert result is out

def test_targeted_conjugate_about_explicit_conj_indices_s0_14():
    tensor = np.eye(2)
    target = np.eye(4).reshape(2, 2, 2, 2)
    result = targeted_conjugate_about(tensor, target, [0], conj_indices=[1])
    assert result.shape == target.shape

def test_apply_matrix_to_slices_out_is_target_raises_s0_15():
    target = np.zeros((2, 2))
    with pytest.raises(ValueError, match="Can't write output over the input."):
        apply_matrix_to_slices(target, np.eye(2), [0, 1], out=target)

def test_apply_matrix_to_slices_bad_matrix_shape_raises_s0_16():
    target = np.zeros((2, 2))
    with pytest.raises(ValueError, match='matrix.shape !='):
        apply_matrix_to_slices(target, np.eye(3), [0, 1])

def test_apply_matrix_to_slices_basic_s0_17():
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = apply_matrix_to_slices(target, m, [0, 1])
    np.testing.assert_allclose(result, np.array([[0.0, 1.0], [1.0, 0.0]]))

def test_apply_matrix_to_slices_out_provided_s0_18():
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    out = np.empty_like(target)
    result = apply_matrix_to_slices(target, m, [0, 1], out=out)
    assert result is out

def test_partial_trace_bad_shape_raises_s0_19():
    tensor = np.zeros((2, 3, 2, 2))
    with pytest.raises(ValueError, match='Tensors must have shape'):
        partial_trace(tensor, [0])

def test_partial_trace_bad_keep_indices_raises_s0_20():
    tensor = np.eye(4).reshape(2, 2, 2, 2)
    with pytest.raises(ValueError, match='keep_indices were'):
        partial_trace(tensor, [2])

def test_partial_trace_keep_all_s0_21():
    tensor = np.eye(4).reshape(2, 2, 2, 2)
    result = partial_trace(tensor, [0, 1])
    np.testing.assert_allclose(result, tensor)

def test_partial_trace_keep_none_s0_22():
    tensor = np.eye(4).reshape(2, 2, 2, 2)
    result = partial_trace(tensor, [])
    assert result.shape == ()

def test_entangled_state_error_is_value_error_s0_23():
    assert issubclass(EntangledStateError, ValueError)

def test_partial_trace_of_state_vector_as_mixture_bad_size_raises_s0_24():
    state = np.ones(3) / np.sqrt(3)
    with pytest.raises(ValueError, match='Cannot infer underlying shape'):
        partial_trace_of_state_vector_as_mixture(state, [0])

def test_partial_trace_of_state_vector_as_mixture_product_state_s0_25():
    state = np.array([1.0, 0.0, 0.0, 0.0])
    mixture = partial_trace_of_state_vector_as_mixture(state, [0])
    assert len(mixture) == 1
    p, vec = mixture[0]
    assert np.isclose(p, 1.0)
    np.testing.assert_allclose(np.abs(vec), [1.0, 0.0], atol=1e-08)

def test_partial_trace_of_state_vector_as_mixture_entangled_s0_26():
    bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    mixture = partial_trace_of_state_vector_as_mixture(bell, [0])
    total = sum((p for p, _ in mixture))
    assert np.isclose(total, 1.0)
    assert len(mixture) == 2

def test_partial_trace_of_state_vector_as_mixture_shaped_input_s0_27():
    bell = np.array([1.0, 0.0, 0.0, 1.0]).reshape(2, 2) / np.sqrt(2)
    mixture = partial_trace_of_state_vector_as_mixture(bell, [0])
    assert len(mixture) == 2

def test_sub_state_vector_not_power_of_two_raises_s0_28():
    state = np.ones(3) / np.sqrt(3)
    with pytest.raises(ValueError, match='does not represent a'):
        sub_state_vector(state, [0])

def test_sub_state_vector_bad_shape_raises_s0_29():
    state = np.ones((2, 4)) / np.sqrt(8)
    with pytest.raises(ValueError, match='must be shaped like'):
        sub_state_vector(state, [0])

def test_sub_state_vector_unnormalized_raises_s0_30():
    state = np.array([1.0, 1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='must be normalized'):
        sub_state_vector(state, [0])

def test_sub_state_vector_duplicate_keep_indices_raises_s0_31():
    state = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='must be unique'):
        sub_state_vector(state, [0, 0])

def test_sub_state_vector_invalid_subset_raises_s0_32():
    state = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='invalid subset'):
        sub_state_vector(state, [5])

def test_sub_state_vector_negative_index_raises_s0_33():
    state = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='invalid subset'):
        sub_state_vector(state, [-1])

def test_sub_state_vector_product_state_s0_34():
    state = np.array([1.0, 0.0, 0.0, 0.0])
    result = sub_state_vector(state, [0])
    assert result.shape == (2,)
    np.testing.assert_allclose(np.abs(result), [1.0, 0.0], atol=1e-08)

def test_sub_state_vector_entangled_default_raises_s0_35():
    bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    with pytest.raises(EntangledStateError):
        sub_state_vector(bell, [0])

def test_sub_state_vector_entangled_default_returned_s0_36():
    bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    sentinel = np.array([42.0])
    result = sub_state_vector(bell, [0], default=sentinel)
    assert result is sentinel

def test_sub_state_vector_shaped_input_s0_37():
    state = np.array([1.0, 0.0, 0.0, 0.0]).reshape(2, 2)
    result = sub_state_vector(state, [0])
    assert result.shape == (2,)

def test_to_special_identity_s0_38():
    u = np.eye(2)
    result = to_special(u)
    assert np.isclose(np.linalg.det(result), 1.0)

def test_to_special_phase_matrix_s0_39():
    u = np.diag([1j, 1j])
    result = to_special(u)
    assert np.isclose(np.linalg.det(result), 1.0)

def test_state_vector_kronecker_product_basic_s0_40():
    t1 = np.array([1.0, 0.0])
    t2 = np.array([0.0, 1.0])
    result = state_vector_kronecker_product(t1, t2)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, np.outer(t1, t2).reshape(2, 2))

def test_state_vector_kronecker_product_1d_s0_41():
    t1 = np.array([1.0, 2.0])
    t2 = np.array([3.0, 4.0])
    result = state_vector_kronecker_product(t1, t2)
    assert result.shape == (2, 2)

def test_density_matrix_kronecker_product_basic_s0_42():
    t1 = np.eye(2)
    t2 = np.eye(2)
    result = density_matrix_kronecker_product(t1, t2)
    assert result.shape == (2, 2, 2, 2)

def test_density_matrix_kronecker_product_4x4_s0_43():
    t1 = np.eye(2)
    t2 = np.eye(4).reshape(2, 2, 2, 2)
    result = density_matrix_kronecker_product(t1, t2)
    assert result.shape == (2, 2, 2, 2, 2, 2)

def test_factor_state_vector_basic_s0_44():
    state = np.array([1.0, 0.0, 0.0, 0.0]).reshape(2, 2)
    a, b = factor_state_vector(state, [0])
    assert a.shape == (2,)
    assert b.shape == (2,)

def test_factor_state_vector_entangled_raises_s0_45():
    bell = np.array([1.0, 0.0, 0.0, 1.0]).reshape(2, 2) / np.sqrt(2)
    with pytest.raises(EntangledStateError):
        factor_state_vector(bell, [0])

def test_factor_state_vector_unnormalized_raises_s0_46():
    state = np.array([1.0, 1.0, 0.0, 0.0]).reshape(2, 2)
    with pytest.raises(ValueError, match='must be normalized'):
        factor_state_vector(state, [0])

def test_factor_state_vector_no_validate_s0_47():
    bell = np.array([1.0, 0.0, 0.0, 1.0]).reshape(2, 2) / np.sqrt(2)
    a, b = factor_state_vector(bell, [0], validate=False)
    assert a.shape == (2,)
    assert b.shape == (2,)

def test_factor_density_matrix_basic_s0_48():
    psi = np.array([1.0, 0.0, 0.0, 0.0])
    rho = np.outer(psi, np.conj(psi)).reshape(2, 2, 2, 2)
    a, b = factor_density_matrix(rho, [0])
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)

def test_factor_density_matrix_product_mixed_s0_49():
    rho0 = np.array([[1.0, 0.0], [0.0, 0.0]])
    rho1 = np.eye(2) / 2
    rho = density_matrix_kronecker_product(rho0, rho1)
    a, b = factor_density_matrix(rho, [0])
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)

def test_factor_density_matrix_entangled_raises_s0_50():
    bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    rho = np.outer(bell, np.conj(bell)).reshape(2, 2, 2, 2)
    with pytest.raises(ValueError, match='cannot be factored'):
        factor_density_matrix(rho, [0])

def test_factor_density_matrix_no_validate_s0_51():
    bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    rho = np.outer(bell, np.conj(bell)).reshape(2, 2, 2, 2)
    a, b = factor_density_matrix(rho, [0], validate=False)
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)

def test_transpose_state_vector_to_axis_order_bad_axes_raises_s0_52():
    t = np.zeros((2, 2, 2))
    with pytest.raises(AssertionError, match='All axes must be provided'):
        transpose_state_vector_to_axis_order(t, [0, 1])

def test_transpose_state_vector_to_axis_order_basic_s0_53():
    t = np.arange(8).reshape(2, 2, 2)
    result = transpose_state_vector_to_axis_order(t, [2, 0, 1])
    assert result.shape == (2, 2, 2)

def test_transpose_density_matrix_to_axis_order_basic_s0_54():
    t = np.arange(16).reshape(2, 2, 2, 2)
    result = transpose_density_matrix_to_axis_order(t, [1, 0])
    assert result.shape == (2, 2, 2, 2)

def test_transpose_flattened_array_basic_s0_55():
    t = np.arange(6)
    result = transpose_flattened_array(t, [2, 3], [1, 0])
    assert result.shape == (6,)

def test_transpose_flattened_array_2d_input_s0_56():
    t = np.arange(6).reshape(2, 3)
    result = transpose_flattened_array(t, [2, 3], [1, 0])
    assert result.shape == (6,)

def test_can_numpy_support_shape_negative_dim_s0_57():
    assert not can_numpy_support_shape([-1, 2])

def test_can_numpy_support_shape_valid_s0_58():
    assert can_numpy_support_shape([2, 3])

def test_can_numpy_support_shape_empty_s0_59():
    assert can_numpy_support_shape([])

def test_phase_delta_basic_s0_60():
    u1 = np.eye(2)
    u2 = 1j * np.eye(2)
    result = phase_delta(u1, u2)
    assert np.isclose(result, 1j)

def test_phase_delta_same_matrix_s0_61():
    u1 = np.eye(2)
    result = phase_delta(u1, u1)
    assert np.isclose(result, 1.0)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations as tr

def test_reflection_matrix_pow_identity_exponents_s1_1():
    m = np.diag([1.0, -1.0])
    np.testing.assert_allclose(tr.reflection_matrix_pow(m, 0), np.eye(2), atol=1e-08)
    np.testing.assert_allclose(tr.reflection_matrix_pow(m, 1), m, atol=1e-08)
    np.testing.assert_allclose(tr.reflection_matrix_pow(m, 2), np.eye(2), atol=1e-08)

def test_reflection_matrix_pow_negative_and_fractional_s1_2():
    m = np.diag([1.0, -1.0])
    np.testing.assert_allclose(tr.reflection_matrix_pow(m, -1), m, atol=1e-08)
    half = tr.reflection_matrix_pow(m, 0.5)
    np.testing.assert_allclose(half @ half, m, atol=1e-08)

def test_reflection_matrix_pow_offdiagonal_s1_3():
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    np.testing.assert_allclose(tr.reflection_matrix_pow(m, 1), m, atol=1e-08)
    np.testing.assert_allclose(tr.reflection_matrix_pow(m, 2), np.eye(2), atol=1e-08)

def test_match_global_phase_agrees_on_largest_entry_s1_4():
    a = np.array([[1.0, 0.0], [0.0, 1j]])
    b = np.array([[1j, 0.0], [0.0, 1.0]])
    a2, b2 = tr.match_global_phase(a, b)
    assert np.isclose(b2[0, 0].imag, 0.0, atol=1e-08)
    assert b2[0, 0].real > 0
    assert np.isclose(a2[0, 0] / b2[0, 0], 1.0, atol=1e-08)

def test_match_global_phase_shape_mismatch_returns_copies_s1_5():
    a = np.array([1.0, 2.0])
    b = np.array([1.0, 2.0, 3.0])
    a2, b2 = tr.match_global_phase(a, b)
    np.testing.assert_array_equal(a2, a)
    np.testing.assert_array_equal(b2, b)
    assert a2 is not a
    assert b2 is not b

def test_match_global_phase_empty_s1_6():
    a = np.array([])
    b = np.array([])
    a2, b2 = tr.match_global_phase(a, b)
    assert a2.size == 0
    assert b2.size == 0

def test_targeted_left_multiply_single_axis_s1_7():
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    t = np.array([1.0, 0.0])
    result = tr.targeted_left_multiply(m, t, [0])
    np.testing.assert_allclose(result, np.array([0.0, 1.0]), atol=1e-08)

def test_targeted_left_multiply_two_axes_s1_8():
    m = np.eye(4).reshape(2, 2, 2, 2)
    t = np.arange(4.0).reshape(2, 2)
    result = tr.targeted_left_multiply(m, t, [0, 1])
    np.testing.assert_allclose(result, t, atol=1e-08)

def test_targeted_left_multiply_out_alias_raises_s1_9():
    m = np.eye(2)
    t = np.array([1.0, 0.0])
    with pytest.raises(ValueError):
        tr.targeted_left_multiply(m, t, [0], out=t)
    with pytest.raises(ValueError):
        tr.targeted_left_multiply(m, t, [0], out=m)

def test_targeted_left_multiply_out_argument_s1_10():
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    t = np.array([1.0, 0.0])
    out = np.empty(2)
    result = tr.targeted_left_multiply(m, t, [0], out=out)
    assert result is out
    np.testing.assert_allclose(out, np.array([0.0, 1.0]), atol=1e-08)

def test_targeted_conjugate_about_default_conj_indices_s1_11():
    tensor = np.array([[1.0, 0.0], [0.0, 1.0]])
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = tr.targeted_conjugate_about(tensor, target, [0])
    assert result.shape == target.shape

def test_targeted_conjugate_about_explicit_conj_indices_s1_12():
    tensor = np.array([[1.0, 0.0], [0.0, 1.0]])
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = tr.targeted_conjugate_about(tensor, target, [0], conj_indices=[1])
    assert result.shape == target.shape

def test_apply_matrix_to_slices_basic_s1_13():
    target = np.array([1.0, 2.0, 3.0])
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = tr.apply_matrix_to_slices(target, matrix, [0, 1])
    np.testing.assert_allclose(result, np.array([2.0, 1.0, 3.0]), atol=1e-08)

def test_apply_matrix_to_slices_out_is_target_raises_s1_14():
    target = np.array([1.0, 2.0])
    matrix = np.eye(2)
    with pytest.raises(ValueError):
        tr.apply_matrix_to_slices(target, matrix, [0, 1], out=target)

def test_apply_matrix_to_slices_bad_matrix_shape_raises_s1_15():
    target = np.array([1.0, 2.0])
    matrix = np.eye(3)
    with pytest.raises(ValueError):
        tr.apply_matrix_to_slices(target, matrix, [0, 1])

def test_apply_matrix_to_slices_out_argument_s1_16():
    target = np.array([1.0, 2.0, 3.0])
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    out = np.empty_like(target)
    result = tr.apply_matrix_to_slices(target, matrix, [0, 1], out=out)
    assert result is out
    np.testing.assert_allclose(out, np.array([2.0, 1.0, 3.0]), atol=1e-08)

def test_partial_trace_keep_all_s1_17():
    t = np.eye(4).reshape(2, 2, 2, 2)
    result = tr.partial_trace(t, [0, 1])
    np.testing.assert_allclose(result, t, atol=1e-08)

def test_partial_trace_keep_none_s1_18():
    t = np.eye(4).reshape(2, 2, 2, 2)
    result = tr.partial_trace(t, [])
    assert result.shape == ()
    np.testing.assert_allclose(result, 4.0, atol=1e-08)

def test_partial_trace_keep_one_s1_19():
    t = np.eye(4).reshape(2, 2, 2, 2)
    result = tr.partial_trace(t, [0])
    np.testing.assert_allclose(result, 2 * np.eye(2), atol=1e-08)

def test_partial_trace_bad_shape_raises_s1_20():
    t = np.zeros((2, 3, 2, 2))
    with pytest.raises(ValueError):
        tr.partial_trace(t, [0])

def test_partial_trace_bad_keep_indices_raises_s1_21():
    t = np.eye(4).reshape(2, 2, 2, 2)
    with pytest.raises(ValueError):
        tr.partial_trace(t, [2])

def test_entangled_state_error_is_value_error_s1_22():
    assert issubclass(tr.EntangledStateError, ValueError)

def test_partial_trace_of_state_vector_as_mixture_product_state_s1_23():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    mixture = tr.partial_trace_of_state_vector_as_mixture(sv, [0])
    assert len(mixture) == 1
    p, vec = mixture[0]
    assert np.isclose(p, 1.0, atol=1e-08)
    np.testing.assert_allclose(np.abs(vec), np.array([1.0, 0.0]), atol=1e-08)

def test_partial_trace_of_state_vector_as_mixture_entangled_s1_24():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    mixture = tr.partial_trace_of_state_vector_as_mixture(sv, [0])
    total = sum((p for p, _ in mixture))
    assert np.isclose(total, 1.0, atol=1e-08)

def test_partial_trace_of_state_vector_as_mixture_bad_size_raises_s1_25():
    sv = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        tr.partial_trace_of_state_vector_as_mixture(sv, [0])

def test_partial_trace_of_state_vector_as_mixture_shaped_input_s1_26():
    sv = np.zeros((2, 2))
    sv[0, 0] = 1.0
    mixture = tr.partial_trace_of_state_vector_as_mixture(sv, [0])
    assert len(mixture) == 1

def test_sub_state_vector_product_state_s1_27():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    result = tr.sub_state_vector(sv, [0])
    np.testing.assert_allclose(np.abs(result), np.array([1.0, 0.0]), atol=1e-08)

def test_sub_state_vector_entangled_raises_s1_28():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    with pytest.raises(tr.EntangledStateError):
        tr.sub_state_vector(sv, [0])

def test_sub_state_vector_default_returned_s1_29():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    sentinel = np.array([42.0])
    result = tr.sub_state_vector(sv, [0], default=sentinel)
    assert result is sentinel

def test_sub_state_vector_bad_size_raises_s1_30():
    sv = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        tr.sub_state_vector(sv, [0])

def test_sub_state_vector_unnormalized_raises_s1_31():
    sv = np.array([2.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        tr.sub_state_vector(sv, [0])

def test_sub_state_vector_duplicate_keep_indices_raises_s1_32():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        tr.sub_state_vector(sv, [0, 0])

def test_sub_state_vector_invalid_keep_indices_raises_s1_33():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        tr.sub_state_vector(sv, [2])

def test_sub_state_vector_shaped_input_s1_34():
    sv = np.zeros((2, 2))
    sv[0, 0] = 1.0
    result = tr.sub_state_vector(sv, [0])
    assert result.shape == (2,)

def test_to_special_det_one_s1_35():
    u = np.array([[1j, 0.0], [0.0, 1j]])
    result = tr.to_special(u)
    assert np.isclose(np.linalg.det(result), 1.0, atol=1e-08)

def test_to_special_already_special_s1_36():
    u = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = tr.to_special(u)
    np.testing.assert_allclose(result, u, atol=1e-08)

def test_state_vector_kronecker_product_s1_37():
    t1 = np.array([1.0, 0.0])
    t2 = np.array([0.0, 1.0])
    result = tr.state_vector_kronecker_product(t1, t2)
    np.testing.assert_allclose(result, np.array([[0.0, 1.0], [0.0, 0.0]]), atol=1e-08)

def test_state_vector_kronecker_product_shape_s1_38():
    t1 = np.zeros((2, 2))
    t2 = np.zeros((2, 2))
    result = tr.state_vector_kronecker_product(t1, t2)
    assert result.shape == (2, 2, 2, 2)

def test_density_matrix_kronecker_product_s1_39():
    t1 = np.eye(2) / 2
    t2 = np.eye(2) / 2
    result = tr.density_matrix_kronecker_product(t1, t2)
    assert result.shape == (2, 2, 2, 2)
    np.testing.assert_allclose(result.reshape(4, 4), np.eye(4) / 4, atol=1e-08)

def test_factor_state_vector_product_s1_40():
    t = np.array([1.0, 0.0, 0.0, 0.0])
    a, b = tr.factor_state_vector(t, [0])
    np.testing.assert_allclose(tr.state_vector_kronecker_product(a, b).reshape(-1), t, atol=1e-08)

def test_factor_state_vector_unnormalized_raises_s1_41():
    t = np.array([2.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        tr.factor_state_vector(t, [0])

def test_factor_density_matrix_product_s1_42():
    t = np.eye(4).reshape(2, 2, 2, 2) / 4
    a, b = tr.factor_density_matrix(t, [0])
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)

def test_factor_density_matrix_entangled_raises_s1_43():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    rho = np.outer(sv, sv.conj()).reshape(2, 2, 2, 2)
    with pytest.raises(ValueError):
        tr.factor_density_matrix(rho, [0])

def test_factor_density_matrix_validate_false_s1_44():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    rho = np.outer(sv, sv.conj()).reshape(2, 2, 2, 2)
    a, b = tr.factor_density_matrix(rho, [0], validate=False)
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)

def test_transpose_state_vector_to_axis_order_identity_s1_45():
    t = np.arange(8.0).reshape(2, 2, 2)
    result = tr.transpose_state_vector_to_axis_order(t, [0, 1, 2])
    np.testing.assert_array_equal(result, t)

def test_transpose_state_vector_to_axis_order_swap_s1_46():
    t = np.arange(8.0).reshape(2, 2, 2)
    result = tr.transpose_state_vector_to_axis_order(t, [1, 0, 2])
    np.testing.assert_array_equal(result, np.transpose(t, (1, 0, 2)))

def test_transpose_state_vector_to_axis_order_bad_axes_raises_s1_47():
    t = np.arange(8.0).reshape(2, 2, 2)
    with pytest.raises(AssertionError):
        tr.transpose_state_vector_to_axis_order(t, [0, 1])

def test_transpose_density_matrix_to_axis_order_identity_s1_48():
    t = np.arange(16.0).reshape(2, 2, 2, 2)
    result = tr.transpose_density_matrix_to_axis_order(t, [0, 1])
    np.testing.assert_array_equal(result, t)

def test_transpose_density_matrix_to_axis_order_swap_s1_49():
    t = np.arange(16.0).reshape(2, 2, 2, 2)
    result = tr.transpose_density_matrix_to_axis_order(t, [1, 0])
    expected = np.transpose(t, (1, 0, 3, 2))
    np.testing.assert_array_equal(result, expected)

def test_transpose_flattened_array_identity_s1_50():
    t = np.arange(8.0)
    result = tr.transpose_flattened_array(t, [2, 2, 2], [0, 1, 2])
    np.testing.assert_array_equal(result, t)

def test_transpose_flattened_array_swap_s1_51():
    t = np.arange(8.0)
    result = tr.transpose_flattened_array(t, [2, 2, 2], [1, 0, 2])
    expected = np.transpose(t.reshape(2, 2, 2), (1, 0, 2)).reshape(-1)
    np.testing.assert_array_equal(result, expected)

def test_transpose_flattened_array_2d_s1_52():
    t = np.arange(6.0)
    result = tr.transpose_flattened_array(t, [2, 3], [1, 0])
    expected = np.transpose(t.reshape(2, 3), (1, 0)).reshape(-1)
    np.testing.assert_array_equal(result, expected)

def test_can_numpy_support_shape_valid_s1_53():
    assert tr.can_numpy_support_shape([2, 3, 4])
    assert tr.can_numpy_support_shape([])

def test_can_numpy_support_shape_negative_s1_54():
    assert not tr.can_numpy_support_shape([2, -1, 4])

def test_can_numpy_support_shape_too_many_dims_s1_55():
    assert not tr.can_numpy_support_shape([1] * 100)

def test_phase_delta_identical_s1_56():
    u = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = tr.phase_delta(u, u)
    assert np.isclose(result, 1.0, atol=1e-08)

def test_phase_delta_phase_shift_s1_57():
    u1 = np.array([[1.0, 0.0], [0.0, 1.0]])
    u2 = np.array([[1j, 0.0], [0.0, 1.0]])
    result = tr.phase_delta(u1, u2)
    assert np.isclose(result, 1j, atol=1e-08)

def test_phase_delta_largest_entry_s1_58():
    u1 = np.array([[0.1, 0.0], [0.0, 1.0]])
    u2 = np.array([[0.1, 0.0], [0.0, 1j]])
    result = tr.phase_delta(u1, u2)
    assert np.isclose(result, 1j, atol=1e-08)

# === Segment 2 ===
import numpy as np
import pytest
from cirq.linalg import transformations as tr
from cirq.linalg.transformations import EntangledStateError, RaiseValueErrorIfNotProvided, apply_matrix_to_slices, can_numpy_support_shape, density_matrix_kronecker_product, factor_density_matrix, factor_state_vector, match_global_phase, partial_trace, partial_trace_of_state_vector_as_mixture, phase_delta, reflection_matrix_pow, state_vector_kronecker_product, sub_state_vector, targeted_conjugate_about, targeted_left_multiply, to_special, transpose_density_matrix_to_axis_order, transpose_flattened_array, transpose_state_vector_to_axis_order

def test_reflection_matrix_pow_identity_exponents_s2_1():
    m = np.diag([1.0, -1.0])
    assert np.allclose(reflection_matrix_pow(m, 0), np.eye(2))
    assert np.allclose(reflection_matrix_pow(m, 1), m)
    assert np.allclose(reflection_matrix_pow(m, 2), np.eye(2))

def test_reflection_matrix_pow_fractional_matches_sqrt_s2_2():
    m = np.diag([1.0, -1.0])
    root = reflection_matrix_pow(m, 0.5)
    assert np.allclose(root @ root, m, atol=1e-08)

def test_reflection_matrix_pow_negative_exponent_s2_3():
    m = np.diag([1.0, -1.0])
    inv = reflection_matrix_pow(m, -1)
    assert np.allclose(inv @ m, np.eye(2), atol=1e-08)

def test_reflection_matrix_pow_eigenvalue_prescription_s2_4():
    m = np.diag([1.0, -1.0])
    for x in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, -0.5, -1.0]:
        got = reflection_matrix_pow(m, x)
        expected = np.diag([1.0, complex(-1) ** x])
        assert np.allclose(got, expected, atol=1e-08), x

def test_reflection_matrix_pow_offdiagonal_reflection_s2_5():
    h = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert np.allclose(reflection_matrix_pow(h, 0), np.eye(2))
    assert np.allclose(reflection_matrix_pow(h, 1), h)
    assert np.allclose(reflection_matrix_pow(h, 2), np.eye(2), atol=1e-08)

def test_reflection_matrix_pow_integer_roundtrip_s2_6():
    m = np.diag([1.0, -1.0])
    for a in [-2, -1, 0, 1, 2, 3]:
        for b in [-1, 0, 1, 2]:
            lhs = reflection_matrix_pow(reflection_matrix_pow(m, a), b)
            rhs = reflection_matrix_pow(m, a * b)
            assert np.allclose(lhs, rhs, atol=1e-08), (a, b)

def test_match_global_phase_shape_mismatch_copies_s2_7():
    a = np.array([1.0, 2.0])
    b = np.array([1.0])
    ra, rb = match_global_phase(a, b)
    assert np.array_equal(ra, a)
    assert np.array_equal(rb, b)
    assert ra is not a
    assert rb is not b

def test_match_global_phase_empty_s2_8():
    a = np.array([])
    b = np.array([])
    ra, rb = match_global_phase(a, b)
    assert ra.size == 0
    assert rb.size == 0

def test_match_global_phase_agrees_on_phase_s2_9():
    a = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.exp(1j * 0.7) * a
    ra, rb = match_global_phase(a, b)
    assert np.allclose(ra, rb)

def test_match_global_phase_real_negative_s2_10():
    a = np.array([[-1.0, 0.0], [0.0, 1.0]])
    b = np.array([[-1.0, 0.0], [0.0, 1.0]])
    ra, rb = match_global_phase(a, b)
    assert np.allclose(ra, rb)

def test_match_global_phase_pure_imaginary_s2_11():
    a = np.array([[1j, 0.0], [0.0, 1.0]])
    b = np.array([[1j, 0.0], [0.0, 1.0]])
    ra, rb = match_global_phase(a, b)
    assert np.allclose(ra, rb)

def test_match_global_phase_pure_negative_imaginary_s2_12():
    a = np.array([[-1j, 0.0], [0.0, 1.0]])
    b = np.array([[-1j, 0.0], [0.0, 1.0]])
    ra, rb = match_global_phase(a, b)
    assert np.allclose(ra, rb)

def test_targeted_left_multiply_single_axis_s2_13():
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    t = np.array([1.0, 2.0])
    res = targeted_left_multiply(m, t, [0])
    assert np.allclose(res, m @ t)

def test_targeted_left_multiply_two_qubit_s2_14():
    m = np.eye(4).reshape(2, 2, 2, 2)
    t = np.arange(4.0).reshape(2, 2)
    res = targeted_left_multiply(m, t, [0, 1])
    assert np.allclose(res, t)

def test_targeted_left_multiply_out_aliasing_error_s2_15():
    m = np.eye(2)
    t = np.array([1.0, 2.0])
    with pytest.raises(ValueError):
        targeted_left_multiply(m, t, [0], out=t)
    with pytest.raises(ValueError):
        targeted_left_multiply(m, t, [0], out=m)

def test_targeted_left_multiply_out_buffer_s2_16():
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    t = np.array([1.0, 2.0])
    out = np.zeros(2)
    res = targeted_left_multiply(m, t, [0], out=out)
    assert res is out
    assert np.allclose(out, m @ t)

def test_targeted_left_multiply_axis_subset_s2_17():
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    t = np.arange(8.0).reshape(2, 2, 2)
    res = targeted_left_multiply(m, t, [1])
    expected = np.einsum('ab,ibc->iac', m, t)
    assert np.allclose(res, expected)

def test_targeted_conjugate_about_default_conj_indices_s2_18():
    tensor = np.array([[0.0, 1.0], [1.0, 0.0]])
    target = np.eye(2)
    res = targeted_conjugate_about(tensor, target, [0])
    expected = tensor @ target @ tensor.conj().T
    assert np.allclose(res, expected)

def test_targeted_conjugate_about_explicit_conj_indices_s2_19():
    tensor = np.array([[0.0, 1.0], [1.0, 0.0]])
    target = np.eye(2)
    res = targeted_conjugate_about(tensor, target, [0], conj_indices=[1])
    assert res.shape == target.shape

def test_targeted_conjugate_about_buffer_and_out_s2_20():
    tensor = np.array([[0.0, 1.0], [1.0, 0.0]])
    target = np.eye(2)
    buffer = np.zeros_like(target)
    out = np.zeros_like(target)
    res = targeted_conjugate_about(tensor, target, [0], buffer=buffer, out=out)
    assert res is out

def test_apply_matrix_to_slices_basic_s2_21():
    target = np.array([1.0, 2.0, 3.0])
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    res = apply_matrix_to_slices(target, m, [0, 1])
    assert np.allclose(res[:2], [2.0, 1.0])
    assert res[2] == 3.0

def test_apply_matrix_to_slices_out_is_target_error_s2_22():
    target = np.array([1.0, 2.0])
    m = np.eye(2)
    with pytest.raises(ValueError):
        apply_matrix_to_slices(target, m, [0, 1], out=target)

def test_apply_matrix_to_slices_bad_matrix_shape_s2_23():
    target = np.array([1.0, 2.0])
    m = np.eye(3)
    with pytest.raises(ValueError):
        apply_matrix_to_slices(target, m, [0, 1])

def test_apply_matrix_to_slices_out_provided_s2_24():
    target = np.array([1.0, 2.0, 3.0])
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    out = np.zeros(3)
    res = apply_matrix_to_slices(target, m, [0, 1], out=out)
    assert res is out
    assert np.allclose(out[:2], [2.0, 1.0])

def test_apply_matrix_to_slices_ellipsis_and_slice_s2_25():
    target = np.arange(8.0).reshape(2, 2, 2)
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    res = apply_matrix_to_slices(target, m, [0, 1])
    assert res.shape == target.shape

def test_partial_trace_keep_all_s2_26():
    t = np.eye(4).reshape(2, 2, 2, 2)
    res = partial_trace(t, [0, 1])
    assert np.allclose(res, t)

def test_partial_trace_keep_none_s2_27():
    t = np.eye(4).reshape(2, 2, 2, 2)
    res = partial_trace(t, [])
    assert np.allclose(res, np.trace(t.reshape(4, 4)))

def test_partial_trace_keep_one_s2_28():
    t = np.eye(4).reshape(2, 2, 2, 2)
    res = partial_trace(t, [0])
    assert res.shape == (2, 2)

def test_partial_trace_shape_mismatch_error_s2_29():
    with pytest.raises(ValueError):
        partial_trace(np.zeros((2, 3, 2, 4)), [0])

def test_partial_trace_keep_index_too_large_s2_30():
    t = np.eye(4).reshape(2, 2, 2, 2)
    with pytest.raises(ValueError):
        partial_trace(t, [2])

def test_entangled_state_error_is_value_error_s2_31():
    assert issubclass(EntangledStateError, ValueError)

def test_partial_trace_of_state_vector_product_state_s2_32():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    mixture = partial_trace_of_state_vector_as_mixture(sv, [0])
    assert len(mixture) == 1
    p, vec = mixture[0]
    assert np.isclose(p, 1.0)
    assert np.allclose(np.abs(vec), [1.0, 0.0])

def test_partial_trace_of_state_vector_entangled_s2_33():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    mixture = partial_trace_of_state_vector_as_mixture(sv, [0])
    total_p = sum((p for p, _ in mixture))
    assert np.isclose(total_p, 1.0)

def test_partial_trace_of_state_vector_bad_size_s2_34():
    sv = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        partial_trace_of_state_vector_as_mixture(sv, [0])

def test_partial_trace_of_state_vector_shaped_s2_35():
    sv = np.zeros((2, 2))
    sv[0, 0] = 1.0
    mixture = partial_trace_of_state_vector_as_mixture(sv, [0])
    assert len(mixture) == 1

def test_sub_state_vector_product_state_s2_36():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    res = sub_state_vector(sv, [0])
    assert res.shape == (2,)
    assert np.isclose(np.linalg.norm(res), 1.0)

def test_sub_state_vector_shaped_input_s2_37():
    sv = np.zeros((2, 2))
    sv[0, 0] = 1.0
    res = sub_state_vector(sv, [0])
    assert res.shape == (2,)

def test_sub_state_vector_entangled_default_s2_38():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    with pytest.raises(EntangledStateError):
        sub_state_vector(sv, [0])

def test_sub_state_vector_entangled_default_provided_s2_39():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    sentinel = np.array([42.0])
    res = sub_state_vector(sv, [0], default=sentinel)
    assert res is sentinel

def test_sub_state_vector_bad_size_s2_40():
    sv = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        sub_state_vector(sv, [0])

def test_sub_state_vector_not_normalized_s2_41():
    sv = np.array([1.0, 0.0, 0.0, 0.0]) * 2.0
    with pytest.raises(ValueError):
        sub_state_vector(sv, [0])

def test_sub_state_vector_duplicate_indices_s2_42():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        sub_state_vector(sv, [0, 0])

def test_sub_state_vector_invalid_indices_s2_43():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        sub_state_vector(sv, [2])

def test_sub_state_vector_bad_shape_s2_44():
    sv = np.zeros((2, 2, 2))
    with pytest.raises(ValueError):
        sub_state_vector(sv, [0])

def test_to_special_det_one_s2_45():
    u = np.eye(2)
    res = to_special(u)
    assert np.isclose(np.linalg.det(res), 1.0)
    assert np.allclose(res, u)

def test_to_special_phase_adjustment_s2_46():
    u = np.eye(2) * np.exp(1j * 0.3)
    res = to_special(u)
    assert np.isclose(np.linalg.det(res), 1.0)

def test_state_vector_kronecker_product_basic_s2_47():
    t1 = np.array([1.0, 0.0])
    t2 = np.array([0.0, 1.0])
    res = state_vector_kronecker_product(t1, t2)
    assert res.shape == (2, 2)
    assert np.allclose(res, np.outer(t1, t2).reshape(2, 2))

def test_state_vector_kronecker_product_shapes_s2_48():
    t1 = np.zeros((2, 2))
    t2 = np.zeros((2,))
    res = state_vector_kronecker_product(t1, t2)
    assert res.shape == (2, 2, 2)

def test_density_matrix_kronecker_product_basic_s2_49():
    rho1 = np.eye(2) / 2
    rho2 = np.eye(2) / 2
    res = density_matrix_kronecker_product(rho1, rho2)
    assert res.shape == (2, 2, 2, 2)
    assert np.allclose(res.reshape(4, 4), np.kron(rho1, rho2))

def test_density_matrix_kronecker_product_roundtrip_s2_50():
    rho1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    rho2 = np.array([[0.0, 0.0], [0.0, 1.0]])
    res = density_matrix_kronecker_product(rho1, rho2)
    assert np.allclose(res.reshape(4, 4), np.kron(rho1, rho2))

def test_factor_state_vector_product_s2_51():
    t = np.outer([1.0, 0.0], [0.0, 1.0]).reshape(2, 2)
    a, b = factor_state_vector(t, [0])
    assert np.allclose(np.outer(a, b).reshape(2, 2), t)

def test_factor_state_vector_not_normalized_s2_52():
    t = np.array([2.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        factor_state_vector(t, [0])

def test_factor_density_matrix_product_s2_53():
    rho = np.kron(np.array([[1.0, 0.0], [0.0, 0.0]]), np.array([[0.0, 0.0], [0.0, 1.0]]))
    t = rho.reshape(2, 2, 2, 2)
    a, b = factor_density_matrix(t, [0])
    assert np.allclose(np.kron(a, b), rho)

def test_factor_density_matrix_entangled_raises_s2_54():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    rho = np.outer(sv, sv).reshape(2, 2, 2, 2)
    with pytest.raises(ValueError):
        factor_density_matrix(rho, [0])

def test_factor_density_matrix_no_validate_s2_55():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    rho = np.outer(sv, sv).reshape(2, 2, 2, 2)
    a, b = factor_density_matrix(rho, [0], validate=False)
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)

def test_transpose_state_vector_to_axis_order_identity_s2_56():
    t = np.arange(8.0).reshape(2, 2, 2)
    res = transpose_state_vector_to_axis_order(t, [0, 1, 2])
    assert np.allclose(res, t)

def test_transpose_state_vector_to_axis_order_permute_s2_57():
    t = np.arange(8.0).reshape(2, 2, 2)
    res = transpose_state_vector_to_axis_order(t, [2, 0, 1])
    assert np.allclose(res, np.moveaxis(t, [2, 0, 1], range(3)))

def test_transpose_state_vector_to_axis_order_bad_axes_s2_58():
    t = np.arange(8.0).reshape(2, 2, 2)
    with pytest.raises(AssertionError):
        transpose_state_vector_to_axis_order(t, [0, 1])

def test_transpose_density_matrix_to_axis_order_identity_s2_59():
    t = np.eye(4).reshape(2, 2, 2, 2)
    res = transpose_density_matrix_to_axis_order(t, [0, 1])
    assert np.allclose(res, t)

def test_transpose_density_matrix_to_axis_order_permute_s2_60():
    t = np.arange(16.0).reshape(2, 2, 2, 2)
    res = transpose_density_matrix_to_axis_order(t, [1, 0])
    assert res.shape == t.shape

def test_transpose_flattened_array_identity_s2_61():
    t = np.arange(8.0)
    res = transpose_flattened_array(t, [2, 2, 2], [0, 1, 2])
    assert np.allclose(res, t)

def test_transpose_flattened_array_permute_s2_62():
    t = np.arange(8.0)
    res = transpose_flattened_array(t, [2, 2, 2], [2, 0, 1])
    expected = np.moveaxis(t.reshape(2, 2, 2), [2, 0, 1], range(3)).reshape(-1)
    assert np.allclose(res, expected)

def test_transpose_flattened_array_2d_s2_63():
    t = np.arange(6.0)
    res = transpose_flattened_array(t, [2, 3], [1, 0])
    expected = t.reshape(2, 3).T.reshape(-1)
    assert np.allclose(res, expected)

def test_can_numpy_support_shape_positive_s2_64():
    assert can_numpy_support_shape([2, 3, 4])

def test_can_numpy_support_shape_empty_s2_65():
    assert can_numpy_support_shape([])

def test_can_numpy_support_shape_negative_s2_66():
    assert not can_numpy_support_shape([2, -1])

def test_can_numpy_support_shape_zero_s2_67():
    assert can_numpy_support_shape([0, 3])

def test_phase_delta_identical_s2_68():
    u = np.eye(2)
    assert np.isclose(phase_delta(u, u), 1.0)

def test_phase_delta_global_phase_s2_69():
    u1 = np.eye(2)
    u2 = np.exp(1j * 0.5) * np.eye(2)
    assert np.isclose(phase_delta(u1, u2), np.exp(1j * 0.5))

def test_phase_delta_max_index_s2_70():
    u1 = np.array([[1.0, 0.0], [0.0, 2.0]])
    u2 = np.array([[1.0, 0.0], [0.0, 2.0]]) * np.exp(1j * 0.3)
    assert np.isclose(phase_delta(u1, u2), np.exp(1j * 0.3))

def test_build_from_slices_via_apply_matrix_s2_71():
    target = np.arange(6.0).reshape(2, 3)
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    res = apply_matrix_to_slices(target, m, [0, 1])
    assert res.shape == target.shape

def test_volumes_and_coordinates_s2_72():
    shape = [2, 3, 4]
    vol = tr._volumes(shape)
    assert vol == [12, 4, 1]
    coords = tr._coordinates_from_index(13, vol)
    assert coords == (1, 0, 1)
    assert tr._index_from_coordinates(coords, vol) == 13

def test_can_numpy_support_dims_cache_s2_73():
    assert tr._can_numpy_support_dims(3)
    assert tr._can_numpy_support_dims(3)
