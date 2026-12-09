# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations

def test_reflection_matrix_pow_identity_s0_1_s0_1():
    m = np.eye(2)
    result = transformations.reflection_matrix_pow(m, 0.5)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_reflection_matrix_pow_square_is_identity_s0_2_s0_2():
    m = np.array([[0, 1], [1, 0]], dtype=complex)
    result = transformations.reflection_matrix_pow(m, 2)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_reflection_matrix_pow_zero_s0_3_s0_3():
    m = np.array([[0, 1], [1, 0]], dtype=complex)
    result = transformations.reflection_matrix_pow(m, 0)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_match_global_phase_identical_s0_4_s0_4():
    a = np.array([[1, 0], [0, 1j]], dtype=complex)
    b = np.array([[1, 0], [0, 1j]], dtype=complex)
    a2, b2 = transformations.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2, atol=1e-08)

def test_match_global_phase_differing_phase_s0_5_s0_5():
    a = np.array([[1, 0], [0, 1j]], dtype=complex)
    b = a * np.exp(1j * 0.7)
    a2, b2 = transformations.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2, atol=1e-08)

def test_match_global_phase_empty_s0_6_s0_6():
    a = np.array([], dtype=complex)
    b = np.array([], dtype=complex)
    a2, b2 = transformations.match_global_phase(a, b)
    assert a2.size == 0
    assert b2.size == 0

def test_match_global_phase_shape_mismatch_s0_7_s0_7():
    a = np.array([[1, 0]], dtype=complex)
    b = np.array([[1], [0]], dtype=complex)
    a2, b2 = transformations.match_global_phase(a, b)
    np.testing.assert_allclose(a2, a)
    np.testing.assert_allclose(b2, b)

def test_targeted_left_multiply_single_axis_s0_8_s0_8():
    m = np.array([[0, 1], [1, 0]], dtype=complex)
    t = np.array([1, 0], dtype=complex)
    result = transformations.targeted_left_multiply(m, t, [0])
    np.testing.assert_allclose(result, np.array([0, 1], dtype=complex))

def test_targeted_left_multiply_two_axes_s0_9_s0_9():
    m = np.eye(4).reshape(2, 2, 2, 2)
    t = np.zeros((2, 2), dtype=complex)
    t[0, 0] = 1
    result = transformations.targeted_left_multiply(m, t, [0, 1])
    np.testing.assert_allclose(result, t)

def test_targeted_left_multiply_out_param_s0_10_s0_10():
    m = np.array([[0, 1], [1, 0]], dtype=complex)
    t = np.array([1, 0], dtype=complex)
    out = np.zeros(2, dtype=complex)
    result = transformations.targeted_left_multiply(m, t, [0], out=out)
    assert result is out
    np.testing.assert_allclose(out, np.array([0, 1], dtype=complex))

def test_targeted_left_multiply_out_is_input_raises_s0_11_s0_11():
    m = np.array([[0, 1], [1, 0]], dtype=complex)
    t = np.array([1, 0], dtype=complex)
    with pytest.raises(ValueError):
        transformations.targeted_left_multiply(m, t, [0], out=t)
    with pytest.raises(ValueError):
        transformations.targeted_left_multiply(m, t, [0], out=m)

def test_targeted_conjugate_about_basic_s0_12_s0_12():
    tensor = np.array([[1, 0], [0, 1]], dtype=complex)
    target = np.array([[1, 0], [0, 1]], dtype=complex)
    result = transformations.targeted_conjugate_about(tensor, target, [0])
    assert result.shape == target.shape

def test_apply_matrix_to_slices_basic_s0_13_s0_13():
    target = np.array([1, 0, 0, 1], dtype=complex)
    matrix = np.array([[0, 1], [1, 0]], dtype=complex)
    result = transformations.apply_matrix_to_slices(target, matrix, [0, 1])
    np.testing.assert_allclose(result, np.array([0, 1, 0, 1], dtype=complex))

def test_apply_matrix_to_slices_out_param_s0_14_s0_14():
    target = np.array([1, 0, 0, 1], dtype=complex)
    matrix = np.array([[0, 1], [1, 0]], dtype=complex)
    out = np.zeros(4, dtype=complex)
    result = transformations.apply_matrix_to_slices(target, matrix, [0, 1], out=out)
    assert result is out
    np.testing.assert_allclose(out, np.array([0, 1, 0, 1], dtype=complex))

def test_apply_matrix_to_slices_out_is_target_raises_s0_15_s0_15():
    target = np.array([1, 0, 0, 1], dtype=complex)
    matrix = np.array([[0, 1], [1, 0]], dtype=complex)
    with pytest.raises(ValueError):
        transformations.apply_matrix_to_slices(target, matrix, [0, 1], out=target)

def test_apply_matrix_to_slices_bad_matrix_shape_raises_s0_16_s0_16():
    target = np.array([1, 0, 0, 1], dtype=complex)
    matrix = np.eye(3, dtype=complex)
    with pytest.raises(ValueError):
        transformations.apply_matrix_to_slices(target, matrix, [0, 1])

def test_partial_trace_keep_one_s0_17_s0_17():
    rho = np.eye(4, dtype=complex).reshape(2, 2, 2, 2)
    result = transformations.partial_trace(rho, [0])
    assert result.shape == (2, 2)

def test_partial_trace_keep_all_s0_18_s0_18():
    rho = np.eye(4, dtype=complex).reshape(2, 2, 2, 2)
    result = transformations.partial_trace(rho, [0, 1])
    np.testing.assert_allclose(result, rho)

def test_partial_trace_bad_shape_raises_s0_19_s0_19():
    rho = np.eye(6, dtype=complex).reshape(2, 3, 3, 2)
    with pytest.raises(ValueError):
        transformations.partial_trace(rho, [0])

def test_partial_trace_bad_keep_indices_raises_s0_20_s0_20():
    rho = np.eye(4, dtype=complex).reshape(2, 2, 2, 2)
    with pytest.raises(ValueError):
        transformations.partial_trace(rho, [2])

def test_partial_trace_of_state_vector_as_mixture_product_state_s0_21_s0_21():
    state = np.array([1, 0, 0, 0], dtype=complex)
    mixture = transformations.partial_trace_of_state_vector_as_mixture(state, [0])
    assert len(mixture) == 1
    p, vec = mixture[0]
    assert np.isclose(p, 1.0)
    np.testing.assert_allclose(np.abs(vec), np.array([1, 0]), atol=1e-08)

def test_partial_trace_of_state_vector_as_mixture_entangled_s0_22_s0_22():
    state = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    mixture = transformations.partial_trace_of_state_vector_as_mixture(state, [0])
    total_p = sum((p for p, _ in mixture))
    assert np.isclose(total_p, 1.0, atol=1e-06)

def test_partial_trace_of_state_vector_as_mixture_bad_size_raises_s0_23_s0_23():
    state = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError):
        transformations.partial_trace_of_state_vector_as_mixture(state, [0])

def test_sub_state_vector_product_state_s0_24_s0_24():
    state = np.array([1, 0, 0, 0], dtype=complex)
    result = transformations.sub_state_vector(state, [0])
    assert result.shape == (2,)
    np.testing.assert_allclose(np.abs(result), np.array([1, 0]), atol=1e-08)

def test_sub_state_vector_entangled_raises_s0_25_s0_25():
    state = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    with pytest.raises(transformations.EntangledStateError):
        transformations.sub_state_vector(state, [0])

def test_sub_state_vector_entangled_default_s0_26_s0_26():
    state = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    default = np.array([0, 0], dtype=complex)
    result = transformations.sub_state_vector(state, [0], default=default)
    np.testing.assert_allclose(result, default)

def test_sub_state_vector_bad_size_raises_s0_27_s0_27():
    state = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError):
        transformations.sub_state_vector(state, [0])

def test_sub_state_vector_unnormalized_raises_s0_28_s0_28():
    state = np.array([1, 0, 0, 0], dtype=complex) * 2
    with pytest.raises(ValueError):
        transformations.sub_state_vector(state, [0])

def test_sub_state_vector_duplicate_indices_raises_s0_29_s0_29():
    state = np.array([1, 0, 0, 0], dtype=complex)
    with pytest.raises(ValueError):
        transformations.sub_state_vector(state, [0, 0])

def test_sub_state_vector_invalid_indices_raises_s0_30_s0_30():
    state = np.array([1, 0, 0, 0], dtype=complex)
    with pytest.raises(ValueError):
        transformations.sub_state_vector(state, [5])

def test_to_special_identity_s0_31_s0_31():
    u = np.eye(2, dtype=complex)
    result = transformations.to_special(u)
    assert np.isclose(np.linalg.det(result), 1.0)

def test_to_special_phase_s0_32_s0_32():
    u = np.eye(2, dtype=complex) * np.exp(1j * 0.5)
    result = transformations.to_special(u)
    assert np.isclose(np.linalg.det(result), 1.0)

def test_state_vector_kronecker_product_s0_33_s0_33():
    t1 = np.array([1, 0], dtype=complex)
    t2 = np.array([0, 1], dtype=complex)
    result = transformations.state_vector_kronecker_product(t1, t2)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, np.outer(t1, t2))

def test_factor_state_vector_product_s0_34_s0_34():
    t = np.array([1, 0, 0, 0], dtype=complex).reshape(2, 2)
    a, b = transformations.factor_state_vector(t, [0])
    np.testing.assert_allclose(np.abs(a), np.array([1, 0]), atol=1e-08)
    np.testing.assert_allclose(np.abs(b), np.array([1, 0]), atol=1e-08)

def test_factor_state_vector_entangled_raises_s0_35_s0_35():
    t = np.array([1, 0, 0, 1], dtype=complex).reshape(2, 2) / np.sqrt(2)
    with pytest.raises(transformations.EntangledStateError):
        transformations.factor_state_vector(t, [0])

def test_factor_state_vector_unnormalized_raises_s0_36_s0_36():
    t = np.array([1, 0, 0, 0], dtype=complex).reshape(2, 2) * 2
    with pytest.raises(ValueError):
        transformations.factor_state_vector(t, [0])

def test_factor_density_matrix_product_s0_37_s0_37():
    t = np.zeros((2, 2, 2, 2), dtype=complex)
    t[0, 0, 0, 0] = 1
    a, b = transformations.factor_density_matrix(t, [0])
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)

def test_factor_density_matrix_entangled_raises_s0_38_s0_38():
    t = np.zeros((2, 2, 2, 2), dtype=complex)
    t[0, 0, 0, 0] = 0.5
    t[0, 0, 1, 1] = 0.5
    t[1, 1, 0, 0] = 0.5
    t[1, 1, 1, 1] = 0.5
    with pytest.raises(ValueError):
        transformations.factor_density_matrix(t, [0])

def test_transpose_state_vector_to_axis_order_s0_39_s0_39():
    t = np.arange(8).reshape(2, 2, 2)
    result = transformations.transpose_state_vector_to_axis_order(t, [2, 0, 1])
    np.testing.assert_allclose(result, np.transpose(t, [2, 0, 1]))

def test_transpose_density_matrix_to_axis_order_s0_40_s0_40():
    t = np.arange(16).reshape(2, 2, 2, 2)
    result = transformations.transpose_density_matrix_to_axis_order(t, [1, 0])
    assert result.shape == (2, 2, 2, 2)

def test_transpose_flattened_array_s0_41_s0_41():
    t = np.arange(8)
    result = transformations.transpose_flattened_array(t, [2, 2, 2], [2, 0, 1])
    expected = np.transpose(np.arange(8).reshape(2, 2, 2), [2, 0, 1]).reshape(-1)
    np.testing.assert_allclose(result, expected)

def test_can_numpy_support_shape_s0_42_s0_42():
    assert transformations.can_numpy_support_shape([2, 2])
    assert not transformations.can_numpy_support_shape([-1, 2])

def test_phase_delta_s0_43_s0_43():
    u1 = np.eye(2, dtype=complex)
    u2 = np.eye(2, dtype=complex) * np.exp(1j * 0.5)
    result = transformations.phase_delta(u1, u2)
    assert np.isclose(result, np.exp(1j * 0.5))
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations as t

def test_reflection_matrix_pow_identity_s1_1_s0_44():
    m = np.eye(2)
    result = t.reflection_matrix_pow(m, 3.5)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_reflection_matrix_pow_zero_exponent_s1_2_s0_45():
    m = np.diag([1.0, -1.0])
    result = t.reflection_matrix_pow(m, 0)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_match_global_phase_shape_mismatch_s1_3_s0_46():
    a = np.eye(2)
    b = np.eye(3)
    ra, rb = t.match_global_phase(a, b)
    np.testing.assert_array_equal(ra, a)
    np.testing.assert_array_equal(rb, b)

def test_match_global_phase_empty_s1_4_s0_47():
    a = np.zeros((0, 0), dtype=complex)
    b = np.zeros((0, 0), dtype=complex)
    ra, rb = t.match_global_phase(a, b)
    assert ra.shape == (0, 0)
    assert rb.shape == (0, 0)

def test_match_global_phase_pure_imaginary_s1_5_s0_48():
    a = np.array([[1j, 0], [0, 1j]])
    b = np.array([[1j, 0], [0, 1j]])
    ra, rb = t.match_global_phase(a, b)
    np.testing.assert_allclose(ra, rb)

def test_match_global_phase_negative_real_s1_6_s0_49():
    a = np.array([[-1.0, 0], [0, -1.0]])
    b = np.array([[-1.0, 0], [0, -1.0]])
    ra, rb = t.match_global_phase(a, b)
    np.testing.assert_allclose(ra, rb)

def test_targeted_left_multiply_out_is_input_raises_s1_7_s0_50():
    m = np.eye(2)
    target = np.eye(2)
    with pytest.raises(ValueError, match='out is right_target or out is left_matrix'):
        t.targeted_left_multiply(m, target, [0], out=target)
    with pytest.raises(ValueError, match='out is right_target or out is left_matrix'):
        t.targeted_left_multiply(m, target, [0], out=m)

def test_targeted_left_multiply_with_out_s1_8_s0_51():
    m = np.array([[0, 1], [1, 0]])
    target = np.array([1.0, 0.0])
    out = np.zeros(2)
    result = t.targeted_left_multiply(m, target, [0], out=out)
    assert result is out
    np.testing.assert_allclose(out, [0.0, 1.0])

def test_targeted_conjugate_about_default_conj_indices_s1_9_s0_52():
    tensor = np.array([[1.0, 0.0], [0.0, 1.0]])
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = t.targeted_conjugate_about(tensor, target, [0])
    assert result.shape == tensor.shape

def test_targeted_conjugate_about_with_buffer_and_out_s1_10_s0_53():
    tensor = np.array([[1.0, 0.0], [0.0, 1.0]])
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    buffer = np.zeros_like(tensor)
    out = np.zeros_like(tensor)
    result = t.targeted_conjugate_about(tensor, target, [0], buffer=buffer, out=out)
    assert result is out

def test_apply_matrix_to_slices_out_is_target_raises_s1_11_s0_54():
    target = np.zeros((2, 2))
    matrix = np.eye(2)
    with pytest.raises(ValueError, match="Can't write output over the input."):
        t.apply_matrix_to_slices(target, matrix, [0, 1], out=target)

def test_apply_matrix_to_slices_bad_matrix_shape_s1_12_s0_55():
    target = np.zeros((2, 2))
    matrix = np.eye(3)
    with pytest.raises(ValueError, match='matrix.shape !='):
        t.apply_matrix_to_slices(target, matrix, [0, 1])

def test_apply_matrix_to_slices_with_out_s1_13_s0_56():
    target = np.array([[1.0, 2.0], [3.0, 4.0]])
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    out = np.zeros_like(target)
    result = t.apply_matrix_to_slices(target, matrix, [0, 1], out=out)
    assert result is out
    np.testing.assert_allclose(out, [[3.0, 4.0], [1.0, 2.0]])

def test_partial_trace_bad_shape_s1_14_s0_57():
    tensor = np.zeros((2, 3, 2, 2))
    with pytest.raises(ValueError, match='Tensors must have shape'):
        t.partial_trace(tensor, [0])

def test_partial_trace_keep_index_out_of_range_s1_15_s0_58():
    tensor = np.zeros((2, 2, 2, 2))
    with pytest.raises(ValueError, match='keep_indices were'):
        t.partial_trace(tensor, [2])

def test_partial_trace_keep_none_s1_16_s0_59():
    tensor = np.zeros((2, 2, 2, 2))
    result = t.partial_trace(tensor, [])
    assert result.shape == ()

def test_partial_trace_of_state_vector_as_mixture_bad_size_s1_17_s0_60():
    sv = np.ones(3) / np.sqrt(3)
    with pytest.raises(ValueError, match='Cannot infer underlying shape'):
        t.partial_trace_of_state_vector_as_mixture(sv, [0])

def test_partial_trace_of_state_vector_as_mixture_product_state_s1_18_s0_61():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    mixture = t.partial_trace_of_state_vector_as_mixture(sv, [0])
    assert len(mixture) == 1
    p, state = mixture[0]
    assert np.isclose(p, 1.0)
    np.testing.assert_allclose(np.abs(state), [1.0, 0.0], atol=1e-08)

def test_partial_trace_of_state_vector_as_mixture_entangled_s1_19_s0_62():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    mixture = t.partial_trace_of_state_vector_as_mixture(sv, [0])
    total = sum((p for p, _ in mixture))
    assert np.isclose(total, 1.0)

def test_sub_state_vector_not_power_of_two_s1_20_s0_63():
    sv = np.ones(3) / np.sqrt(3)
    with pytest.raises(ValueError, match='does not represent a state over qubits'):
        t.sub_state_vector(sv, [0])

def test_sub_state_vector_bad_shape_s1_21_s0_64():
    sv = np.ones((2, 4)) / np.sqrt(8)
    with pytest.raises(ValueError, match='must be shaped like'):
        t.sub_state_vector(sv, [0])

def test_sub_state_vector_not_normalized_s1_22_s0_65():
    sv = np.array([1.0, 1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='must be normalized'):
        t.sub_state_vector(sv, [0])

def test_sub_state_vector_duplicate_keep_indices_s1_23_s0_66():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='must be unique'):
        t.sub_state_vector(sv, [0, 0])

def test_sub_state_vector_invalid_keep_indices_s1_24_s0_67():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='invalid subset'):
        t.sub_state_vector(sv, [5])

def test_sub_state_vector_entangled_default_raises_s1_25_s0_68():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    with pytest.raises(t.EntangledStateError):
        t.sub_state_vector(sv, [0])

def test_sub_state_vector_entangled_with_default_s1_26_s0_69():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    sentinel = np.array([42.0])
    result = t.sub_state_vector(sv, [0], default=sentinel)
    assert result is sentinel

def test_sub_state_vector_product_state_s1_27_s0_70():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    result = t.sub_state_vector(sv, [0])
    np.testing.assert_allclose(np.abs(result), [1.0, 0.0], atol=1e-08)

def test_to_special_determinant_s1_28_s0_71():
    u = np.array([[0, 1], [1, 0]], dtype=complex)
    result = t.to_special(u)
    assert np.isclose(np.linalg.det(result), 1.0)

def test_state_vector_kronecker_product_shapes_s1_29_s0_72():
    t1 = np.array([1.0, 0.0])
    t2 = np.array([0.0, 1.0])
    result = t.state_vector_kronecker_product(t1, t2)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, [[0.0, 1.0], [0.0, 0.0]])

def test_density_matrix_kronecker_product_shapes_s1_30_s0_73():
    t1 = np.eye(2) / 2
    t2 = np.eye(2) / 2
    result = t.density_matrix_kronecker_product(t1, t2)
    assert result.shape == (2, 2, 2, 2)

def test_factor_state_vector_unnormalized_s1_31_s0_74():
    t1 = np.array([2.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='must be normalized'):
        t.factor_state_vector(t1, [0])

def test_factor_state_vector_no_validate_s1_32_s0_75():
    t1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    a, b = t.factor_state_vector(t1, [0], validate=False)
    assert a.shape == (2,)
    assert b.shape == (2,)

def test_transpose_state_vector_to_axis_order_bad_axes_s1_33_s0_76():
    t1 = np.zeros((2, 2, 2))
    with pytest.raises(AssertionError):
        t.transpose_state_vector_to_axis_order(t1, [0, 1])

def test_transpose_state_vector_to_axis_order_ok_s1_34_s0_77():
    t1 = np.arange(8).reshape(2, 2, 2)
    result = t.transpose_state_vector_to_axis_order(t1, [2, 0, 1])
    np.testing.assert_array_equal(result, np.transpose(t1, [2, 0, 1]))

def test_transpose_density_matrix_to_axis_order_s1_35_s0_78():
    t1 = np.arange(16).reshape(2, 2, 2, 2)
    result = t.transpose_density_matrix_to_axis_order(t1, [1, 0])
    assert result.shape == (2, 2, 2, 2)

def test_transpose_flattened_array_reshapes_s1_36_s0_79():
    t1 = np.arange(8)
    result = t.transpose_flattened_array(t1, [2, 2, 2], [2, 0, 1])
    assert result.shape == (8,)

def test_can_numpy_support_shape_negative_s1_37_s0_80():
    assert not t.can_numpy_support_shape([-1, 2])

def test_can_numpy_support_shape_empty_s1_38_s0_81():
    assert t.can_numpy_support_shape([])

def test_phase_delta_s1_39_s0_82():
    u1 = np.array([[1.0, 0.0], [0.0, 1.0]])
    u2 = np.array([[1j, 0.0], [0.0, 1j]])
    delta = t.phase_delta(u1, u2)
    assert np.isclose(delta, 1j)

# === Segment 1 ===
import numpy as np
import cirq.linalg.transformations as t

def test_transpose_flattened_array_non_square_axes_s1_1():
    data = np.arange(6)
    result = t.transpose_flattened_array(data, [2, 3], [1, 0])
    expected = np.transpose(data.reshape(2, 3), [1, 0]).reshape(-1)
    np.testing.assert_array_equal(result, expected)
