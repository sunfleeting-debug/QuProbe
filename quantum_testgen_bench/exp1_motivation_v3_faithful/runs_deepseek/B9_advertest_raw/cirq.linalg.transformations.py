# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations as t

def test_reflection_matrix_pow_identity_s0_1():
    m = np.eye(2)
    result = t.reflection_matrix_pow(m, 1.0)
    np.testing.assert_allclose(result, m, atol=1e-08)

def test_reflection_matrix_pow_pauli_z_s0_2():
    m = np.diag([1.0, -1.0])
    result = t.reflection_matrix_pow(m, 0.5)
    expected = np.diag([1.0, 1j])
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_reflection_matrix_pow_exponent_zero_s0_3():
    m = np.diag([1.0, -1.0])
    result = t.reflection_matrix_pow(m, 0.0)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_reflection_matrix_pow_exponent_two_s0_4():
    m = np.diag([1.0, -1.0])
    result = t.reflection_matrix_pow(m, 2.0)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_match_global_phase_basic_s0_5():
    a = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([[1j, 0.0], [0.0, 1j]])
    a2, b2 = t.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2, atol=1e-08)

def test_match_global_phase_shape_mismatch_s0_6():
    a = np.array([[1.0, 0.0]])
    b = np.array([[1.0], [0.0]])
    a2, b2 = t.match_global_phase(a, b)
    np.testing.assert_array_equal(a2, a)
    np.testing.assert_array_equal(b2, b)

def test_match_global_phase_empty_s0_7():
    a = np.array([])
    b = np.array([])
    a2, b2 = t.match_global_phase(a, b)
    assert a2.size == 0
    assert b2.size == 0

def test_match_global_phase_negative_real_s0_8():
    a = np.array([[-1.0, 0.0], [0.0, 1.0]])
    b = np.array([[1.0, 0.0], [0.0, 1.0]])
    a2, b2 = t.match_global_phase(a, b)
    np.testing.assert_allclose(a2, -a, atol=1e-08)
    np.testing.assert_allclose(b2, b, atol=1e-08)
    assert np.isclose(a2[0, 0], b2[0, 0])

def test_match_global_phase_pure_imaginary_s0_9():
    a = np.array([[1j, 0.0], [0.0, 1.0]])
    b = np.array([[1.0, 0.0], [0.0, 1.0]])
    a2, b2 = t.match_global_phase(a, b)
    np.testing.assert_allclose(a2, -1j * a, atol=1e-08)
    np.testing.assert_allclose(b2, b, atol=1e-08)
    assert np.isclose(a2[0, 0], b2[0, 0])

def test_targeted_left_multiply_basic_s0_10():
    left = np.array([[1.0, 0.0], [0.0, 1.0]])
    right = np.array([1.0, 0.0])
    result = t.targeted_left_multiply(left, right, [0])
    np.testing.assert_allclose(result, right, atol=1e-08)

def test_targeted_left_multiply_pauli_x_s0_11():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.array([1.0, 0.0])
    result = t.targeted_left_multiply(left, right, [0])
    np.testing.assert_allclose(result, [0.0, 1.0], atol=1e-08)

def test_targeted_left_multiply_out_is_right_target_s0_12():
    left = np.eye(2)
    right = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match='out is right_target or out is left_matrix'):
        t.targeted_left_multiply(left, right, [0], out=right)

def test_targeted_left_multiply_out_is_left_matrix_s0_13():
    left = np.eye(2)
    right = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match='out is right_target or out is left_matrix'):
        t.targeted_left_multiply(left, right, [0], out=left)

def test_targeted_left_multiply_with_out_s0_14():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.array([1.0, 0.0])
    out = np.zeros(2)
    result = t.targeted_left_multiply(left, right, [0], out=out)
    assert result is out
    np.testing.assert_allclose(out, [0.0, 1.0], atol=1e-08)

def test_targeted_left_multiply_two_axes_s0_15():
    left = np.eye(4).reshape(2, 2, 2, 2)
    right = np.zeros((2, 2))
    right[0, 0] = 1.0
    result = t.targeted_left_multiply(left, right, [0, 1])
    assert result.shape == (2, 2)

def test_targeted_conjugate_about_basic_s0_16():
    tensor = np.array([[1.0, 0.0], [0.0, 1.0]])
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = t.targeted_conjugate_about(tensor, target, [0])
    assert result.shape == target.shape

def test_targeted_conjugate_about_with_conj_indices_s0_17():
    tensor = np.array([[1.0, 0.0], [0.0, 1.0]])
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = t.targeted_conjugate_about(tensor, target, [0], conj_indices=[1])
    assert result.shape == target.shape

def test_apply_matrix_to_slices_basic_s0_18():
    target = np.array([1.0, 0.0])
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = t.apply_matrix_to_slices(target, matrix, [0, 1])
    np.testing.assert_allclose(result, [0.0, 1.0], atol=1e-08)

def test_apply_matrix_to_slices_out_is_target_s0_19():
    target = np.array([1.0, 0.0])
    matrix = np.eye(2)
    with pytest.raises(ValueError, match="Can't write output over the input."):
        t.apply_matrix_to_slices(target, matrix, [0, 1], out=target)

def test_apply_matrix_to_slices_bad_matrix_shape_s0_20():
    target = np.array([1.0, 0.0])
    matrix = np.eye(3)
    with pytest.raises(ValueError, match='matrix.shape != '):
        t.apply_matrix_to_slices(target, matrix, [0, 1])

def test_apply_matrix_to_slices_with_out_s0_21():
    target = np.array([1.0, 0.0])
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    out = np.zeros(2)
    result = t.apply_matrix_to_slices(target, matrix, [0, 1], out=out)
    assert result is out
    np.testing.assert_allclose(out, [0.0, 1.0], atol=1e-08)

def test_partial_trace_basic_s0_22():
    tensor = np.eye(4).reshape(2, 2, 2, 2)
    result = t.partial_trace(tensor, [0])
    assert result.shape == (2, 2)

def test_partial_trace_keep_none_s0_23():
    tensor = np.eye(4).reshape(2, 2, 2, 2)
    result = t.partial_trace(tensor, [])
    assert result.shape == ()

def test_partial_trace_bad_shape_s0_24():
    tensor = np.zeros((2, 3, 2, 4))
    with pytest.raises(ValueError, match='Tensors must have shape'):
        t.partial_trace(tensor, [0])

def test_partial_trace_bad_keep_indices_s0_25():
    tensor = np.eye(4).reshape(2, 2, 2, 2)
    with pytest.raises(ValueError, match='keep_indices were'):
        t.partial_trace(tensor, [2])

def test_partial_trace_of_state_vector_as_mixture_product_s0_26():
    state = np.array([1.0, 0.0, 0.0, 0.0])
    result = t.partial_trace_of_state_vector_as_mixture(state, [0])
    assert len(result) == 1
    p, vec = result[0]
    assert np.isclose(p, 1.0)
    np.testing.assert_allclose(np.abs(vec), [1.0, 0.0], atol=1e-08)

def test_partial_trace_of_state_vector_as_mixture_entangled_s0_27():
    state = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    result = t.partial_trace_of_state_vector_as_mixture(state, [0])
    total = sum((p for p, _ in result))
    assert np.isclose(total, 1.0, atol=1e-06)

def test_partial_trace_of_state_vector_as_mixture_bad_size_s0_28():
    state = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='Cannot infer underlying shape'):
        t.partial_trace_of_state_vector_as_mixture(state, [0])

def test_sub_state_vector_product_s0_29():
    state = np.array([1.0, 0.0, 0.0, 0.0])
    result = t.sub_state_vector(state, [0])
    np.testing.assert_allclose(np.abs(result), [1.0, 0.0], atol=1e-08)

def test_sub_state_vector_entangled_raises_s0_30():
    state = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    with pytest.raises(t.EntangledStateError):
        t.sub_state_vector(state, [0])

def test_sub_state_vector_entangled_default_s0_31():
    state = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    default = np.array([0.0, 0.0])
    result = t.sub_state_vector(state, [0], default=default)
    np.testing.assert_array_equal(result, default)

def test_sub_state_vector_bad_size_s0_32():
    state = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='does not represent a state over qubits'):
        t.sub_state_vector(state, [0])

def test_sub_state_vector_not_normalized_s0_33():
    state = np.array([1.0, 0.0, 0.0, 0.0]) * 2
    with pytest.raises(ValueError, match='must be normalized'):
        t.sub_state_vector(state, [0])

def test_sub_state_vector_duplicate_indices_s0_34():
    state = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='must be unique'):
        t.sub_state_vector(state, [0, 0])

def test_sub_state_vector_invalid_indices_s0_35():
    state = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='invalid subset'):
        t.sub_state_vector(state, [5])

def test_sub_state_vector_tensor_shape_s0_36():
    state = np.zeros((2, 2))
    state[0, 0] = 1.0
    result = t.sub_state_vector(state, [0])
    assert result.shape == (2,)

def test_sub_state_vector_bad_shape_s0_37():
    state = np.zeros((4, 4))
    state[0, 0] = 1.0
    with pytest.raises(ValueError, match='must be shaped like'):
        t.sub_state_vector(state, [0])

def test_to_special_identity_s0_38():
    u = np.eye(2)
    result = t.to_special(u)
    assert np.isclose(np.linalg.det(result), 1.0, atol=1e-08)

def test_to_special_phase_s0_39():
    u = np.array([[1j, 0.0], [0.0, 1j]])
    result = t.to_special(u)
    assert np.isclose(np.linalg.det(result), 1.0, atol=1e-08)

def test_state_vector_kronecker_product_basic_s0_40():
    t1 = np.array([1.0, 0.0])
    t2 = np.array([0.0, 1.0])
    result = t.state_vector_kronecker_product(t1, t2)
    np.testing.assert_allclose(result, [0.0, 1.0, 0.0, 0.0], atol=1e-08)

def test_state_vector_kronecker_product_tensor_s0_41():
    t1 = np.array([1.0, 0.0])
    t2 = np.array([0.0, 1.0])
    result = t.state_vector_kronecker_product(t1, t2)
    assert result.shape == (2, 2)

def test_density_matrix_kronecker_product_basic_s0_42():
    t1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    t2 = np.array([[0.0, 0.0], [0.0, 1.0]])
    result = t.density_matrix_kronecker_product(t1, t2)
    assert result.shape == (4, 4)
    assert np.isclose(np.trace(result), 1.0)

def test_factor_state_vector_product_s0_43():
    state = np.array([1.0, 0.0, 0.0, 0.0])
    a, b = t.factor_state_vector(state, [0])
    np.testing.assert_allclose(np.abs(a), [1.0, 0.0], atol=1e-08)
    np.testing.assert_allclose(np.abs(b), [1.0, 0.0], atol=1e-08)

def test_factor_state_vector_entangled_s0_44():
    state = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    with pytest.raises(t.EntangledStateError):
        t.factor_state_vector(state, [0])

def test_factor_state_vector_not_normalized_s0_45():
    state = np.array([1.0, 0.0, 0.0, 0.0]) * 2
    with pytest.raises(ValueError, match='must be normalized'):
        t.factor_state_vector(state, [0])

def test_factor_state_vector_no_validate_s0_46():
    state = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    a, b = t.factor_state_vector(state, [0], validate=False)
    assert a.shape == (2,)
    assert b.shape == (2,)

def test_factor_density_matrix_product_s0_47():
    rho = np.zeros((4, 4))
    rho[0, 0] = 1.0
    a, b = t.factor_density_matrix(rho, [0])
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)

def test_factor_density_matrix_bad_s0_48():
    rho = np.eye(4) / 4
    with pytest.raises(ValueError, match='cannot be factored'):
        t.factor_density_matrix(rho, [0])

def test_factor_density_matrix_no_validate_s0_49():
    rho = np.eye(4) / 4
    a, b = t.factor_density_matrix(rho, [0], validate=False)
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)

def test_transpose_state_vector_to_axis_order_identity_s0_50():
    state = np.arange(8).reshape(2, 2, 2)
    result = t.transpose_state_vector_to_axis_order(state, [0, 1, 2])
    np.testing.assert_array_equal(result, state)

def test_transpose_state_vector_to_axis_order_swap_s0_51():
    state = np.arange(8).reshape(2, 2, 2)
    result = t.transpose_state_vector_to_axis_order(state, [1, 0, 2])
    np.testing.assert_array_equal(result, np.transpose(state, [1, 0, 2]))

def test_transpose_density_matrix_to_axis_order_identity_s0_52():
    rho = np.arange(16).reshape(2, 2, 2, 2)
    result = t.transpose_density_matrix_to_axis_order(rho, [0, 1])
    np.testing.assert_array_equal(result, rho)

def test_transpose_density_matrix_to_axis_order_swap_s0_53():
    rho = np.arange(16).reshape(2, 2, 2, 2)
    result = t.transpose_density_matrix_to_axis_order(rho, [1, 0])
    expected = np.transpose(rho, [1, 0, 3, 2])
    np.testing.assert_array_equal(result, expected)

def test_volumes_basic_s0_54():
    result = t._volumes([2, 3, 4])
    assert result == [12, 4, 1]

def test_volumes_empty_s0_55():
    result = t._volumes([])
    assert result == []

def test_coordinates_from_index_basic_s0_56():
    result = t._coordinates_from_index(5, [12, 4, 1])
    assert result == (0, 1, 1)

def test_index_from_coordinates_basic_s0_57():
    result = t._index_from_coordinates((0, 1, 1), [12, 4, 1])
    assert result == 5

def test_transpose_flattened_array_identity_s0_58():
    arr = np.arange(8)
    result = t.transpose_flattened_array(arr, [2, 2, 2], [0, 1, 2])
    np.testing.assert_array_equal(result, arr)

def test_transpose_flattened_array_swap_s0_59():
    arr = np.arange(8)
    result = t.transpose_flattened_array(arr, [2, 2, 2], [1, 0, 2])
    expected = np.transpose(arr.reshape(2, 2, 2), [1, 0, 2]).reshape(-1)
    np.testing.assert_array_equal(result, expected)

def test_transpose_flattened_array_2d_s0_60():
    arr = np.arange(4)
    result = t.transpose_flattened_array(arr, [2, 2], [1, 0])
    expected = np.transpose(arr.reshape(2, 2), [1, 0]).reshape(-1)
    np.testing.assert_array_equal(result, expected)

def test_can_numpy_support_shape_positive_s0_61():
    assert t.can_numpy_support_shape([2, 3, 4])

def test_can_numpy_support_shape_negative_s0_62():
    assert not t.can_numpy_support_shape([-1, 2])

def test_can_numpy_support_shape_empty_s0_63():
    assert t.can_numpy_support_shape([])

def test_phase_delta_basic_s0_64():
    u1 = np.eye(2)
    u2 = 1j * np.eye(2)
    result = t.phase_delta(u1, u2)
    assert np.isclose(result, 1j)

def test_phase_delta_identity_s0_65():
    u1 = np.eye(2)
    u2 = np.eye(2)
    result = t.phase_delta(u1, u2)
    assert np.isclose(result, 1.0)

# === Segment 1 ===
import numpy as np
import cirq.linalg.transformations as t

def test_reflection_matrix_pow_nonunit_exponent_s1_1():
    reflection_matrix = np.diag([1.0, -1.0])
    exponent = 3.0
    result = t.reflection_matrix_pow(reflection_matrix, exponent)
    expected = np.diag([1.0, -1.0])
    np.testing.assert_allclose(result, expected, atol=1e-08)

# === Segment 2 ===
import numpy as np
import cirq.linalg.transformations as t

def test_targeted_left_multiply_optimize_boundary_26_s2_1():
    k = 1
    d = 12
    left_matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    right_target = np.arange(2 ** d, dtype=float).reshape((2,) * d)
    target_axes = [0]
    result = t.targeted_left_multiply(left_matrix, right_target, target_axes)
    expected = np.swapaxes(right_target, 0, 0)
    work_indices = tuple(range(k))
    data_indices = tuple(range(k, k + d))
    used_data_indices = tuple((data_indices[q] for q in target_axes))
    input_indices = work_indices + used_data_indices
    output_indices = list(data_indices)
    for w, t_ax in zip(work_indices, target_axes):
        output_indices[t_ax] = w
    expected = np.einsum(left_matrix, input_indices, right_target, data_indices, output_indices, optimize=False)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(result, np.flip(right_target, axis=0))

# === Segment 3 ===
import numpy as np
import cirq.linalg.transformations as t

def test_build_from_slices_initializes_out_to_zero_s3_1():
    source = np.array([10.0, 20.0, 30.0, 40.0])
    out = np.full(4, 999.0)
    args = [t._BuildFromSlicesArgs(slices=(t._SliceConfig(axis=0, source_index=1, target_index=0),), scale=1.0)]
    result = t._build_from_slices(args, source, out)
    expected = np.array([20.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(result, expected)
    assert result[1] == 0.0
    assert result[2] == 0.0
    assert result[3] == 0.0

# === Segment 4 ===
import numpy as np
import cirq.linalg.transformations as t

def test_build_from_slices_accumulates_with_addition_s4_1():
    source = np.array([10.0, 20.0, 30.0, 40.0])
    out = np.zeros(4)
    args = [t._BuildFromSlicesArgs(slices=(t._SliceConfig(axis=0, source_index=0, target_index=0),), scale=1.0), t._BuildFromSlicesArgs(slices=(t._SliceConfig(axis=0, source_index=1, target_index=0),), scale=1.0)]
    result = t._build_from_slices(args, source, out)
    expected = np.array([30.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(result, expected)
    assert result[0] == 30.0

# === Segment 5 ===
import numpy as np
import cirq.linalg.transformations as t

def test_reflection_matrix_pow_exponent_affects_pos_factor_s5_1():
    R = np.array([[0, 1j], [1j, 0]], dtype=complex)
    exponent = 2.0
    result = t.reflection_matrix_pow(R, exponent)
    squared_phase = np.dot(R[:, 0], R[0, :])
    phase = complex(np.sqrt(squared_phase))
    i_mat = np.eye(R.shape[0]) * phase
    pos_part = (i_mat + R) * 0.5
    neg_part = (i_mat - R) * 0.5
    pos_factor = phase ** (exponent - 1)
    neg_factor = pos_factor * complex(-1) ** exponent
    expected = pos_factor * pos_part + neg_part * neg_factor
    np.testing.assert_allclose(result, expected, atol=1e-08)
    pos_factor_mutant = phase ** (exponent + 1)
    neg_factor_mutant = pos_factor_mutant * complex(-1) ** exponent
    mutant_result = pos_factor_mutant * pos_part + neg_part * neg_factor_mutant
    assert not np.allclose(result, mutant_result, atol=1e-08)

# === Segment 6 ===
import numpy as np
import cirq.linalg.transformations as t

def test_reflection_matrix_pow_pos_factor_exponent_sign_s6_1():
    R = np.array([[0, 1j], [1j, 0]], dtype=complex)
    exponent = 2.0
    result = t.reflection_matrix_pow(R, exponent)
    squared_phase = np.dot(R[:, 0], R[0, :])
    phase = complex(np.sqrt(squared_phase))
    i_mat = np.eye(R.shape[0]) * phase
    pos_part = (i_mat + R) * 0.5
    neg_part = (i_mat - R) * 0.5
    pos_factor = phase ** (exponent - 1)
    neg_factor = pos_factor * complex(-1) ** exponent
    expected = pos_factor * pos_part + neg_part * neg_factor
    np.testing.assert_allclose(result, expected, atol=1e-08)
    pos_factor_mutant = phase ** (1 - exponent)
    neg_factor_mutant = pos_factor_mutant * complex(-1) ** exponent
    mutant_result = pos_factor_mutant * pos_part + neg_part * neg_factor_mutant
    assert not np.allclose(result, mutant_result, atol=1e-08)

# === Segment 7 ===
import numpy as np
import cirq.linalg.transformations as t

def test_reflection_matrix_pow_pos_factor_exponent_minus_one_s7_1():
    R = np.array([[0, 1j], [1j, 0]], dtype=complex)
    exponent = 2.0
    result = t.reflection_matrix_pow(R, exponent)
    squared_phase = np.dot(R[:, 0], R[0, :])
    phase = complex(np.sqrt(squared_phase))
    i_mat = np.eye(R.shape[0]) * phase
    pos_part = (i_mat + R) * 0.5
    neg_part = (i_mat - R) * 0.5
    pos_factor = phase ** (exponent - 1)
    neg_factor = pos_factor * complex(-1) ** exponent
    expected = pos_factor * pos_part + neg_part * neg_factor
    np.testing.assert_allclose(result, expected, atol=1e-08)
    pos_factor_mutant = phase ** (exponent - 2)
    neg_factor_mutant = pos_factor_mutant * complex(-1) ** exponent
    mutant_result = pos_factor_mutant * pos_part + neg_part * neg_factor_mutant
    assert not np.allclose(result, mutant_result, atol=1e-08)

# === Segment 8 ===
import numpy as np
import cirq.linalg.transformations as t

def test_match_global_phase_dephase_sign_s8_1():
    a = np.array([[1 + 0j, 0], [0, 1 + 0j]], dtype=complex)
    b = np.array([[3 + 4j, 0], [0, 0]], dtype=complex)
    a_out, b_out = t.match_global_phase(a, b)
    k = max(np.ndindex(*a.shape), key=lambda t_: abs(b[t_].item()))
    r = np.real(b[k])
    i = np.imag(b[k])
    expected_dephase_b = np.exp(-1j * np.arctan2(i, r))
    expected_b = b * expected_dephase_b
    np.testing.assert_allclose(b_out, expected_b, atol=1e-08)
    mutant_dephase_b = np.exp(1j * np.arctan2(i, r))
    mutant_b = b * mutant_dephase_b
    assert not np.allclose(b_out, mutant_b, atol=1e-08)

# === Segment 9 ===
import numpy as np
import cirq.linalg.transformations as t

def test_match_global_phase_dephase_arctan2_argument_order_s9_1():
    a = np.array([[1 + 0j, 0], [0, 1 + 0j]], dtype=complex)
    b = np.array([[3 + 4j, 0], [0, 0]], dtype=complex)
    a_out, b_out = t.match_global_phase(a, b)
    k = max(np.ndindex(*a.shape), key=lambda t_: abs(b[t_].item()))
    r = np.real(b[k])
    i = np.imag(b[k])
    expected_dephase_b = np.exp(-1j * np.arctan2(i, r))
    expected_b = b * expected_dephase_b
    np.testing.assert_allclose(b_out, expected_b, atol=1e-08)
    mutant_dephase_b = np.exp(-1j * np.arctan2(r, i))
    mutant_b = b * mutant_dephase_b
    assert not np.allclose(b_out, mutant_b, atol=1e-08)

# === Segment 10 ===
import numpy as np
import cirq.linalg.transformations as t

def test_match_global_phase_dephase_exact_value_s10_1():
    a = np.array([[1 + 0j, 0], [0, 1 + 0j]], dtype=complex)
    b = np.array([[3 + 4j, 0], [0, 0]], dtype=complex)
    a_out, b_out = t.match_global_phase(a, b)
    k = max(np.ndindex(*a.shape), key=lambda t_: abs(b[t_].item()))
    r = np.real(b[k])
    i = np.imag(b[k])
    expected_dephase_b = np.exp(-1j * np.arctan2(i, r))
    expected_b = b * expected_dephase_b
    np.testing.assert_allclose(b_out, expected_b, atol=1e-08)
    assert np.isclose(abs(expected_dephase_b), 1.0, atol=1e-08)
    assert not np.isclose(np.imag(expected_dephase_b), 0.0, atol=1e-08)

# === Segment 11 ===
import numpy as np
import cirq.linalg.transformations as t

def test_match_global_phase_dephase_double_angle_s11_1():
    a = np.array([[1 + 0j, 0], [0, 1 + 0j]], dtype=complex)
    b = np.array([[3 + 4j, 0], [0, 0]], dtype=complex)
    a_out, b_out = t.match_global_phase(a, b)
    k = max(np.ndindex(*a.shape), key=lambda t_: abs(b[t_].item()))
    r = np.real(b[k])
    i = np.imag(b[k])
    expected_dephase_b = np.exp(-1j * np.arctan2(i, r))
    expected_b = b * expected_dephase_b
    np.testing.assert_allclose(b_out, expected_b, atol=1e-08)
    mutant_dephase_b = np.exp(-2j * np.arctan2(i, r))
    mutant_b = b * mutant_dephase_b
    assert not np.allclose(b_out, mutant_b, atol=1e-08)

# === Segment 12 ===
import numpy as np
import cirq.linalg.transformations as t

def test_match_global_phase_dephase_arctan2_branch_exact_s12_1():
    a = np.array([[1 + 0j, 0], [0, 1 + 0j]], dtype=complex)
    b = np.array([[3 + 4j, 0], [0, 0]], dtype=complex)
    a_out, b_out = t.match_global_phase(a, b)
    k = max(np.ndindex(*a.shape), key=lambda t_: abs(b[t_].item()))
    r = np.real(b[k])
    i = np.imag(b[k])
    expected_dephase_b = np.exp(-1j * np.arctan2(i, r))
    expected_b = b * expected_dephase_b
    np.testing.assert_allclose(b_out, expected_b, atol=1e-12)
    assert np.isclose(abs(expected_dephase_b), 1.0, atol=1e-12)
    assert not np.isclose(np.imag(expected_dephase_b), 0.0, atol=1e-12)
    assert expected_dephase_b == np.exp(-1j * np.arctan2(4.0, 3.0))

# === Segment 13 ===
import numpy as np
import cirq.linalg.transformations as t

def test_match_global_phase_dephase_negated_imaginary_s13_1():
    a = np.array([[1 + 0j, 0], [0, 1 + 0j]], dtype=complex)
    b = np.array([[3 + 4j, 0], [0, 0]], dtype=complex)
    a_out, b_out = t.match_global_phase(a, b)
    k = max(np.ndindex(*a.shape), key=lambda t_: abs(b[t_].item()))
    r = np.real(b[k])
    i = np.imag(b[k])
    expected_dephase_b = np.exp(-1j * np.arctan2(i, r))
    expected_b = b * expected_dephase_b
    np.testing.assert_allclose(b_out, expected_b, atol=1e-12)
    mutant_dephase_b = np.exp(-1j * np.arctan2(-i, r))
    mutant_b = b * mutant_dephase_b
    assert not np.allclose(b_out, mutant_b, atol=1e-08)
    assert not np.isclose(expected_dephase_b, mutant_dephase_b, atol=1e-08)

# === Segment 14 ===
import numpy as np
import cirq.linalg.transformations as t

def test_match_global_phase_dephase_negated_real_part_s14_1():
    a = np.array([[1 + 0j, 0], [0, 1 + 0j]], dtype=complex)
    b = np.array([[3 + 4j, 0], [0, 0]], dtype=complex)
    a_out, b_out = t.match_global_phase(a, b)
    k = max(np.ndindex(*a.shape), key=lambda t_: abs(b[t_].item()))
    r = np.real(b[k])
    i = np.imag(b[k])
    expected_dephase_b = np.exp(-1j * np.arctan2(i, r))
    expected_b = b * expected_dephase_b
    np.testing.assert_allclose(b_out, expected_b, atol=1e-12)
    mutant_dephase_b = np.exp(-1j * np.arctan2(i, -r))
    mutant_b = b * mutant_dephase_b
    assert not np.allclose(b_out, mutant_b, atol=1e-08)
    assert not np.isclose(expected_dephase_b, mutant_dephase_b, atol=1e-08)

# === Segment 15 ===
import numpy as np
import cirq.linalg.transformations as t

def test_targeted_left_multiply_optimize_boundary_26_s15_1():
    rng = np.random.RandomState(1234)
    left_matrix = rng.randn(2, 2).astype(np.float32)
    right_target = rng.randn(2, *[2] * 24).astype(np.float32)
    result = t.targeted_left_multiply(left_matrix, right_target, [0])
    k = 1
    d = 25
    work_indices = tuple(range(k))
    data_indices = tuple(range(k, k + d))
    used_data_indices = tuple((data_indices[q] for q in [0]))
    input_indices = work_indices + used_data_indices
    output_indices = list(data_indices)
    for w, tgt in zip(work_indices, [0]):
        output_indices[tgt] = w
    reference = np.einsum(left_matrix, input_indices, right_target, data_indices, output_indices, dtype=np.float32, optimize=False)
    assert not np.array_equal(result, reference)

# === Segment 16 ===
import numpy as np
import cirq.linalg.transformations as t
from unittest import mock

def test_targeted_left_multiply_optimize_above_26_s16_1():
    rng = np.random.RandomState(42)
    left_matrix = rng.randn(2, 2).astype(np.float32)
    right_target = rng.randn(2, *[2] * 25).astype(np.float32)
    captured = {}
    real_einsum = np.einsum

    def spy_einsum(*args, **kwargs):
        captured['optimize'] = kwargs.get('optimize', False)
        return real_einsum(*args, **kwargs)
    with mock.patch.object(np, 'einsum', spy_einsum):
        t.targeted_left_multiply(left_matrix, right_target, [0])
    assert captured['optimize'] is True

# === Segment 17 ===
import numpy as np
import cirq.linalg.transformations as t
from unittest import mock

def test_targeted_left_multiply_optimize_threshold_26_s17_1():
    rng = np.random.RandomState(1234)
    left_matrix = rng.randn(2, 2).astype(np.float32)
    right_target = rng.randn(2, *[2] * 24).astype(np.float32)
    captured = {}
    real_einsum = np.einsum

    def spy_einsum(*args, **kwargs):
        captured['optimize'] = kwargs.get('optimize', False)
        return real_einsum(*args, **kwargs)
    with mock.patch.object(np, 'einsum', spy_einsum):
        t.targeted_left_multiply(left_matrix, right_target, [0])
    rng = np.random.RandomState(1234)
    left_matrix = rng.randn(2, 2).astype(np.float32)
    right_target = rng.randn(2, *[2] * 23).astype(np.float32)
    captured = {}
    real_einsum = np.einsum

    def spy_einsum(*args, **kwargs):
        captured['optimize'] = kwargs.get('optimize', False)
        return real_einsum(*args, **kwargs)
    with mock.patch.object(np, 'einsum', spy_einsum):
        t.targeted_left_multiply(left_matrix, right_target, [0])
    assert captured['optimize'] is False

# === Segment 18 ===
import numpy as np
import cirq.linalg.transformations as t

def test_reflection_matrix_pow_uses_shape0_for_eye_s18_1():

    class ShapeTrick(np.ndarray):

        def __new__(cls, arr):
            obj = np.asarray(arr).view(cls)
            return obj

        @property
        def shape(self):
            return (2, 3)
    base = np.array([[0.0, 1.0], [1.0, 0.0]])
    trick = base.view(np.ndarray).copy()
    recorded = {}
    real_eye = np.eye

    def spy_eye(n, *args, **kwargs):
        recorded['n'] = n
        return real_eye(n, *args, **kwargs)
    reflection_matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    exponent = 0.5
    orig_eye = np.eye
    np.eye = spy_eye
    try:
        t.reflection_matrix_pow(reflection_matrix, exponent)
    finally:
        np.eye = orig_eye
    assert recorded['n'] == reflection_matrix.shape[0]
