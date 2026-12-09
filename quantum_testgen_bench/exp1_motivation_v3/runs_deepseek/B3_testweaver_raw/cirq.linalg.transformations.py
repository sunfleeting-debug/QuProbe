# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations

def test_reflection_matrix_pow_identity_s0_1():
    m = np.eye(2)
    result = transformations.reflection_matrix_pow(m, 0.5)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_reflection_matrix_pow_squared_is_identity_s0_2():
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = transformations.reflection_matrix_pow(m, 2.0)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_match_global_phase_returns_same_shape_s0_3():
    a = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([[1j, 0.0], [0.0, 1j]])
    a2, b2 = transformations.match_global_phase(a, b)
    assert a2.shape == a.shape
    assert b2.shape == b.shape

def test_match_global_phase_aligns_entries_s0_4():
    a = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([[1j, 0.0], [0.0, 1j]])
    a2, b2 = transformations.match_global_phase(a, b)
    k = max(np.ndindex(*b.shape), key=lambda t: abs(b[t].item()))
    assert np.isclose(b2[k].imag, 0.0, atol=1e-08)
    assert b2[k].real > 0

def test_match_global_phase_empty_s0_5():
    a = np.array([])
    b = np.array([])
    a2, b2 = transformations.match_global_phase(a, b)
    assert a2.size == 0
    assert b2.size == 0

def test_targeted_left_multiply_basic_s0_6():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.array([1.0, 0.0])
    result = transformations.targeted_left_multiply(left, right, [0])
    np.testing.assert_allclose(result, np.array([0.0, 1.0]), atol=1e-08)

def test_targeted_left_multiply_out_param_s0_7():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.array([1.0, 0.0])
    out = np.zeros(2)
    result = transformations.targeted_left_multiply(left, right, [0], out=out)
    assert result is out
    np.testing.assert_allclose(out, np.array([0.0, 1.0]), atol=1e-08)

def test_targeted_left_multiply_out_is_input_raises_s0_8():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.array([1.0, 0.0])
    with pytest.raises(ValueError):
        transformations.targeted_left_multiply(left, right, [0], out=right)
    with pytest.raises(ValueError):
        transformations.targeted_left_multiply(left, right, [0], out=left)

def test_targeted_conjugate_about_basic_s0_9():
    tensor = np.array([[1.0, 0.0], [0.0, 1.0]])
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = transformations.targeted_conjugate_about(tensor, target, [0])
    assert result.shape == target.shape

def test_apply_matrix_to_slices_basic_s0_10():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    slices = [0, 1]
    result = transformations.apply_matrix_to_slices(target, matrix, slices)
    np.testing.assert_allclose(result, np.array([2.0, 1.0, 3.0, 4.0]), atol=1e-08)

def test_apply_matrix_to_slices_out_param_s0_11():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    slices = [0, 1]
    out = np.zeros(4)
    result = transformations.apply_matrix_to_slices(target, matrix, slices, out=out)
    assert result is out
    np.testing.assert_allclose(out, np.array([2.0, 1.0, 3.0, 4.0]), atol=1e-08)

def test_apply_matrix_to_slices_out_is_target_raises_s0_12():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    slices = [0, 1]
    with pytest.raises(ValueError):
        transformations.apply_matrix_to_slices(target, matrix, slices, out=target)

def test_apply_matrix_to_slices_bad_matrix_shape_raises_s0_13():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    slices = [0, 1]
    with pytest.raises(ValueError):
        transformations.apply_matrix_to_slices(target, matrix, slices)

def test_partial_trace_basic_s0_14():
    psi = np.zeros(4)
    psi[0] = 1.0
    rho = np.outer(psi, psi).reshape(2, 2, 2, 2)
    result = transformations.partial_trace(rho, [0])
    np.testing.assert_allclose(result, np.array([[1.0, 0.0], [0.0, 0.0]]), atol=1e-08)

def test_partial_trace_bad_shape_raises_s0_15():
    tensor = np.zeros((2, 3, 2, 4))
    with pytest.raises(ValueError):
        transformations.partial_trace(tensor, [0])

def test_partial_trace_bad_keep_indices_raises_s0_16():
    tensor = np.zeros((2, 2, 2, 2))
    with pytest.raises(ValueError):
        transformations.partial_trace(tensor, [2])

def test_partial_trace_of_state_vector_as_mixture_product_state_s0_17():
    psi = np.zeros(4)
    psi[0] = 1.0
    mixture = transformations.partial_trace_of_state_vector_as_mixture(psi, [0])
    assert len(mixture) == 1
    prob, state = mixture[0]
    assert np.isclose(prob, 1.0, atol=1e-08)
    assert state.shape == (2,)

def test_partial_trace_of_state_vector_as_mixture_entangled_s0_18():
    psi = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    mixture = transformations.partial_trace_of_state_vector_as_mixture(psi, [0])
    total = sum((p for p, _ in mixture))
    assert np.isclose(total, 1.0, atol=1e-06)

def test_sub_state_vector_product_state_s0_19():
    psi = np.zeros(4)
    psi[0] = 1.0
    result = transformations.sub_state_vector(psi, [0])
    assert result.shape == (2,)
    assert np.isclose(np.linalg.norm(result), 1.0, atol=1e-06)

def test_sub_state_vector_default_on_entangled_s0_20():
    psi = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    default = np.array([0.0, 0.0])
    result = transformations.sub_state_vector(psi, [0], default=default)
    np.testing.assert_allclose(result, default)

def test_sub_state_vector_entangled_raises_s0_21():
    psi = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    with pytest.raises(transformations.EntangledStateError):
        transformations.sub_state_vector(psi, [0])

def test_sub_state_vector_bad_size_raises_s0_22():
    psi = np.zeros(3)
    with pytest.raises(ValueError):
        transformations.sub_state_vector(psi, [0])

def test_sub_state_vector_unnormalized_raises_s0_23():
    psi = np.array([1.0, 0.0, 0.0, 0.0]) * 2.0
    with pytest.raises(ValueError):
        transformations.sub_state_vector(psi, [0])

def test_to_special_determinant_one_s0_24():
    u = np.array([[1j, 0.0], [0.0, 1j]])
    result = transformations.to_special(u)
    assert np.isclose(np.linalg.det(result), 1.0, atol=1e-08)

def test_to_special_identity_s0_25():
    u = np.eye(2)
    result = transformations.to_special(u)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_state_vector_kronecker_product_basic_s0_26():
    t1 = np.array([1.0, 0.0])
    t2 = np.array([0.0, 1.0])
    result = transformations.state_vector_kronecker_product(t1, t2)
    np.testing.assert_allclose(result, np.array([[0.0, 1.0], [0.0, 0.0]]), atol=1e-08)

def test_density_matrix_kronecker_product_basic_s0_27():
    t1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    t2 = np.array([[0.0, 0.0], [0.0, 1.0]])
    result = transformations.density_matrix_kronecker_product(t1, t2)
    assert result.shape == (2, 2, 2, 2)
    expected = np.zeros((2, 2, 2, 2))
    expected[0, 0, 1, 1] = 1.0
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_factor_state_vector_product_state_s0_28():
    psi = np.zeros(4)
    psi[0] = 1.0
    t = psi.reshape(2, 2)
    a, b = transformations.factor_state_vector(t, [0])
    assert a.shape == (2,)
    assert b.shape == (2,)
    np.testing.assert_allclose(np.kron(a, b), t.reshape(-1), atol=1e-07)

def test_factor_state_vector_entangled_raises_s0_29():
    psi = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    t = psi.reshape(2, 2)
    with pytest.raises(transformations.EntangledStateError):
        transformations.factor_state_vector(t, [0])

def test_factor_density_matrix_product_state_s0_30():
    psi = np.zeros(4)
    psi[0] = 1.0
    rho = np.outer(psi, psi).reshape(2, 2, 2, 2)
    a, b = transformations.factor_density_matrix(rho, [0])
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)

def test_transpose_state_vector_to_axis_order_basic_s0_31():
    t = np.arange(8).reshape(2, 2, 2)
    result = transformations.transpose_state_vector_to_axis_order(t, [2, 0, 1])
    assert result.shape == (2, 2, 2)
    np.testing.assert_allclose(result, np.transpose(t, [2, 0, 1]))

def test_transpose_density_matrix_to_axis_order_basic_s0_32():
    t = np.arange(16).reshape(2, 2, 2, 2)
    result = transformations.transpose_density_matrix_to_axis_order(t, [1, 0])
    assert result.shape == (2, 2, 2, 2)

def test_transpose_flattened_array_basic_s0_33():
    t = np.arange(8)
    result = transformations.transpose_flattened_array(t, [2, 2, 2], [2, 0, 1])
    assert result.shape == (8,)
    expected = np.transpose(t.reshape(2, 2, 2), [2, 0, 1]).reshape(-1)
    np.testing.assert_allclose(result, expected)

def test_can_numpy_support_shape_positive_s0_34():
    assert transformations.can_numpy_support_shape([2, 3, 4])

def test_can_numpy_support_shape_negative_s0_35():
    assert not transformations.can_numpy_support_shape([-1, 2])

def test_phase_delta_basic_s0_36():
    u1 = np.eye(2)
    u2 = 1j * np.eye(2)
    result = transformations.phase_delta(u1, u2)
    assert np.isclose(result, 1j, atol=1e-08)

def test_phase_delta_identity_s0_37():
    u1 = np.eye(2)
    u2 = np.eye(2)
    result = transformations.phase_delta(u1, u2)
    assert np.isclose(result, 1.0, atol=1e-08)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations as t

def test_reflection_matrix_pow_identity_s1_1():
    m = np.eye(2)
    result = t.reflection_matrix_pow(m, 0.5)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_reflection_matrix_pow_exponent_zero_s1_2():
    m = np.diag([1.0, -1.0])
    result = t.reflection_matrix_pow(m, 0.0)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_match_global_phase_shape_mismatch_s1_3():
    a = np.eye(2)
    b = np.eye(3)
    ra, rb = t.match_global_phase(a, b)
    np.testing.assert_array_equal(ra, a)
    np.testing.assert_array_equal(rb, b)

def test_match_global_phase_empty_s1_4():
    a = np.array([])
    b = np.array([])
    ra, rb = t.match_global_phase(a, b)
    assert ra.size == 0
    assert rb.size == 0

def test_match_global_phase_pure_imaginary_s1_5():
    a = np.array([[1j, 0], [0, 1]])
    b = np.array([[1j, 0], [0, 1]])
    ra, rb = t.match_global_phase(a, b)
    np.testing.assert_allclose(ra, rb)

def test_match_global_phase_negative_real_s1_6():
    a = np.array([[-1.0, 0], [0, 1]])
    b = np.array([[-1.0, 0], [0, 1]])
    ra, rb = t.match_global_phase(a, b)
    np.testing.assert_allclose(ra, rb)

def test_targeted_left_multiply_out_is_input_raises_s1_7():
    m = np.eye(2)
    target = np.eye(2)
    with pytest.raises(ValueError, match='out is right_target or out is left_matrix'):
        t.targeted_left_multiply(m, target, [0], out=target)
    with pytest.raises(ValueError, match='out is right_target or out is left_matrix'):
        t.targeted_left_multiply(m, target, [0], out=m)

def test_targeted_left_multiply_with_out_s1_8():
    m = np.array([[0, 1], [1, 0]])
    target = np.array([1.0, 0.0])
    out = np.zeros(2)
    result = t.targeted_left_multiply(m, target, [0], out=out)
    assert result is out
    np.testing.assert_allclose(out, [0.0, 1.0])

def test_targeted_conjugate_about_default_conj_indices_s1_9():
    tensor = np.array([[1.0, 0.0], [0.0, 1.0]])
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = t.targeted_conjugate_about(tensor, target, [0])
    assert result.shape == tensor.shape

def test_apply_matrix_to_slices_out_is_target_raises_s1_10():
    target = np.zeros((2, 2))
    matrix = np.eye(2)
    with pytest.raises(ValueError, match="Can't write output over the input."):
        t.apply_matrix_to_slices(target, matrix, [0, 1], out=target)

def test_apply_matrix_to_slices_bad_matrix_shape_s1_11():
    target = np.zeros((2, 2))
    matrix = np.eye(3)
    with pytest.raises(ValueError, match='matrix.shape'):
        t.apply_matrix_to_slices(target, matrix, [0, 1])

def test_apply_matrix_to_slices_with_out_s1_12():
    target = np.array([[1.0, 2.0], [3.0, 4.0]])
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    out = np.zeros_like(target)
    result = t.apply_matrix_to_slices(target, matrix, [0, 1], out=out)
    assert result is out
    np.testing.assert_allclose(out, [[3.0, 4.0], [1.0, 2.0]])

def test_partial_trace_bad_shape_s1_13():
    tensor = np.zeros((2, 3, 2, 2))
    with pytest.raises(ValueError, match='Tensors must have shape'):
        t.partial_trace(tensor, [0])

def test_partial_trace_keep_index_out_of_range_s1_14():
    tensor = np.zeros((2, 2, 2, 2))
    with pytest.raises(ValueError, match='keep_indices'):
        t.partial_trace(tensor, [2])

def test_partial_trace_of_state_vector_as_mixture_bad_size_s1_15():
    sv = np.ones(3) / np.sqrt(3)
    with pytest.raises(ValueError, match='Cannot infer underlying shape'):
        t.partial_trace_of_state_vector_as_mixture(sv, [0])

def test_partial_trace_of_state_vector_as_mixture_product_state_s1_16():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    mixture = t.partial_trace_of_state_vector_as_mixture(sv, [0])
    assert len(mixture) == 1
    p, state = mixture[0]
    assert np.isclose(p, 1.0)
    np.testing.assert_allclose(state, [1.0, 0.0])

def test_sub_state_vector_not_power_of_two_s1_17():
    sv = np.ones(3) / np.sqrt(3)
    with pytest.raises(ValueError, match='does not represent a state over qubits'):
        t.sub_state_vector(sv, [0])

def test_sub_state_vector_bad_shape_s1_18():
    sv = np.ones((2, 3)) / np.sqrt(6)
    with pytest.raises(ValueError, match='must be shaped like'):
        t.sub_state_vector(sv, [0])

def test_sub_state_vector_not_normalized_s1_19():
    sv = np.array([1.0, 1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='must be normalized'):
        t.sub_state_vector(sv, [0])

def test_sub_state_vector_duplicate_keep_indices_s1_20():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='must be unique'):
        t.sub_state_vector(sv, [0, 0])

def test_sub_state_vector_invalid_keep_indices_s1_21():
    sv = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='invalid subset'):
        t.sub_state_vector(sv, [5])

def test_sub_state_vector_entangled_no_default_s1_22():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    with pytest.raises(t.EntangledStateError):
        t.sub_state_vector(sv, [0])

def test_sub_state_vector_entangled_with_default_s1_23():
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    default = np.array([0.0, 0.0])
    result = t.sub_state_vector(sv, [0], default=default)
    assert result is default

def test_sub_state_vector_2d_shape_s1_24():
    sv = np.zeros((2, 2))
    sv[0, 0] = 1.0
    result = t.sub_state_vector(sv, [0])
    assert result.shape == (2,)

def test_to_special_determinant_s1_25():
    u = np.array([[0, 1], [1, 0]], dtype=complex)
    result = t.to_special(u)
    assert np.isclose(np.linalg.det(result), 1.0)

def test_state_vector_kronecker_product_shapes_s1_26():
    t1 = np.array([1.0, 0.0])
    t2 = np.array([0.0, 1.0])
    result = t.state_vector_kronecker_product(t1, t2)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, [[0.0, 1.0], [0.0, 0.0]])

def test_density_matrix_kronecker_product_shapes_s1_27():
    t1 = np.eye(2) / 2
    t2 = np.eye(2) / 2
    result = t.density_matrix_kronecker_product(t1, t2)
    assert result.shape == (2, 2, 2, 2)

def test_factor_state_vector_unnormalized_s1_28():
    t1 = np.array([1.0, 1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='must be normalized'):
        t.factor_state_vector(t1, [0])

def test_factor_state_vector_entangled_s1_29():
    t1 = np.zeros(8)
    t1[0] = 1.0 / np.sqrt(2)
    t1[7] = 1.0 / np.sqrt(2)
    with pytest.raises(t.EntangledStateError):
        t.factor_state_vector(t1, [0])

def test_factor_state_vector_no_validate_s1_30():
    t1 = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    a, b = t.factor_state_vector(t1, [0], validate=False)
    assert a.shape == (4,)
    assert b.shape == (4,)

def test_factor_density_matrix_validate_failure_s1_31():
    psi = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    rho = np.outer(psi, psi.conj()).reshape(2, 2, 2, 2)
    with pytest.raises(ValueError, match='cannot be factored'):
        t.factor_density_matrix(rho, [0])

def test_factor_density_matrix_no_validate_s1_32():
    psi = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    rho = np.outer(psi, psi.conj()).reshape(2, 2, 2, 2)
    a, b = t.factor_density_matrix(rho, [0], validate=False)
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)

def test_transpose_state_vector_to_axis_order_assertion_s1_33():
    t1 = np.zeros((2, 2, 2))
    with pytest.raises(AssertionError):
        t.transpose_state_vector_to_axis_order(t1, [0, 1])

def test_transpose_flattened_array_reshapes_s1_34():
    t1 = np.arange(8)
    result = t.transpose_flattened_array(t1, [2, 2, 2], [2, 0, 1])
    assert result.shape == (8,)

def test_can_numpy_support_shape_negative_s1_35():
    assert not t.can_numpy_support_shape([-1, 2])

def test_can_numpy_support_shape_empty_s1_36():
    assert t.can_numpy_support_shape([])

def test_phase_delta_s1_37():
    u1 = np.eye(2)
    u2 = np.eye(2) * np.exp(1j * 0.5)
    delta = t.phase_delta(u1, u2)
    assert np.isclose(delta, np.exp(1j * 0.5))

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations

def test_targeted_left_multiply_multiple_args_s2_1():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = transformations.targeted_left_multiply(left, right, [0])
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, np.array([[0.0, 1.0], [1.0, 0.0]]), atol=1e-08)

def test_targeted_left_multiply_multiple_args_with_out_s2_2():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.array([[1.0, 0.0], [0.0, 1.0]])
    out = np.zeros((2, 2))
    result = transformations.targeted_left_multiply(left, right, [0], out=out)
    assert result is out
    np.testing.assert_allclose(out, np.array([[0.0, 1.0], [1.0, 0.0]]), atol=1e-08)

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations

def test_targeted_left_multiply_with_slices_s3_1():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4)
    targets = [0]
    result = transformations.targeted_left_multiply(left, right, targets)
    assert result.shape == right.shape
    expected = np.einsum('ab,b...->a...', left, right)
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_targeted_left_multiply_slices_out_param_s3_2():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4)
    out = np.zeros_like(right)
    result = transformations.targeted_left_multiply(left, right, [0], out=out)
    assert result is out
    expected = np.einsum('ab,b...->a...', left, right)
    np.testing.assert_allclose(out, expected, atol=1e-08)

# === Segment 4 ===
import numpy as np
import pytest
from cirq.linalg import transformations

def test_match_global_phase_dephase_general_complex_entry_s4_1():
    a = np.array([[1.0 + 0j, 0.0 + 0j], [0.0 + 0j, 0.0 + 0j]])
    b = np.array([[3.0 + 4j, 0.0 + 0j], [0.0 + 0j, 0.0 + 0j]])
    a2, b2 = transformations.match_global_phase(a, b)
    assert np.isclose(b2[0, 0].imag, 0.0, atol=1e-08)
    assert b2[0, 0].real > 0
    expected_phase = np.exp(-1j * np.arctan2(4.0, 3.0))
    np.testing.assert_allclose(b2[0, 0], (3.0 + 4j) * expected_phase, atol=1e-08)
    np.testing.assert_allclose(a2[0, 0], 1.0 + 0j, atol=1e-08)

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations

def test_targeted_left_multiply_ndim_gt_1_s5_1():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    source = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = transformations.targeted_left_multiply(left, source, [0])
    expected = np.array([[0.0, 1.0], [1.0, 0.0]])
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_targeted_left_multiply_ndim_gt_1_out_param_s5_2():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    source = np.array([[1.0, 0.0], [0.0, 1.0]])
    out = np.zeros((2, 2))
    result = transformations.targeted_left_multiply(left, source, [0], out=out)
    assert result is out
    expected = np.array([[0.0, 1.0], [1.0, 0.0]])
    np.testing.assert_allclose(out, expected, atol=1e-08)

# === Segment 6 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations

def test_targeted_left_multiply_high_dim_triggers_source_slice_s6_1():
    left = np.eye(2)
    right = np.zeros((2, 2, 2))
    right[0, 0, 0] = 1.0
    result = transformations.targeted_left_multiply(left, right, [0])
    assert result.shape == right.shape
    np.testing.assert_allclose(result, right, atol=1e-08)

def test_targeted_left_multiply_3d_targets_s6_2():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.zeros((2, 2, 2))
    right[0, 0, 0] = 1.0
    result = transformations.targeted_left_multiply(left, right, [0])
    expected = np.zeros((2, 2, 2))
    expected[1, 0, 0] = 1.0
    np.testing.assert_allclose(result, expected, atol=1e-08)

# === Segment 7 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations

def test_targeted_left_multiply_high_dim_target_slice_s7_1():
    left = np.eye(4).reshape(2, 2, 2, 2)
    right = np.arange(4, dtype=float).reshape(2, 2)
    result = transformations.targeted_left_multiply(left, right, [0, 1])
    assert result.shape == right.shape
    np.testing.assert_allclose(result, right, atol=1e-08)

# === Segment 8 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations

def test_targeted_left_multiply_axis_slice_assignment_s8_1():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.zeros((2, 2, 2), dtype=float)
    right[0, 0, 0] = 1.0
    result = transformations.targeted_left_multiply(left, right, [1])
    assert result.shape == right.shape
    expected = np.zeros((2, 2, 2), dtype=float)
    expected[0, 1, 0] = 1.0
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_targeted_left_multiply_axis_slice_assignment_out_s8_2():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.zeros((2, 2, 2), dtype=float)
    right[0, 0, 0] = 1.0
    out = np.zeros_like(right)
    result = transformations.targeted_left_multiply(left, right, [1], out=out)
    assert result is out
    expected = np.zeros((2, 2, 2), dtype=float)
    expected[0, 1, 0] = 1.0
    np.testing.assert_allclose(out, expected, atol=1e-08)

# === Segment 9 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations

def test_targeted_left_multiply_axis_slice_assignment_s9_1():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.zeros((2, 2))
    right[0, 0] = 1.0
    result = transformations.targeted_left_multiply(left, right, [0])
    expected = np.zeros((2, 2))
    expected[1, 0] = 1.0
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_targeted_left_multiply_axis_slice_assignment_2d_target_s9_2():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.zeros((2, 3))
    right[0, 1] = 1.0
    result = transformations.targeted_left_multiply(left, right, [0])
    expected = np.zeros((2, 3))
    expected[1, 1] = 1.0
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_targeted_left_multiply_axis_slice_assignment_3d_target_s9_3():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.zeros((2, 2, 2))
    right[0, 1, 1] = 1.0
    result = transformations.targeted_left_multiply(left, right, [0])
    expected = np.zeros((2, 2, 2))
    expected[1, 1, 1] = 1.0
    np.testing.assert_allclose(result, expected, atol=1e-08)

# === Segment 10 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations

def test_targeted_left_multiply_out_param_returns_out_s10_1():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.array([1.0, 0.0])
    out = np.zeros(2)
    result = transformations.targeted_left_multiply(left, right, [0], out=out)
    assert result is out
    np.testing.assert_allclose(out, np.array([0.0, 1.0]), atol=1e-08)

# === Segment 11 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations

def test_targeted_left_multiply_keep_indices_shape_s11_1():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.array([1.0, 0.0])
    result = transformations.targeted_left_multiply(left, right, [0])
    assert result.shape == (2,)
    np.testing.assert_allclose(result, np.array([0.0, 1.0]), atol=1e-08)

def test_targeted_left_multiply_keep_indices_shape_3d_s11_2():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.zeros((2, 3, 4))
    right[0, 0, 0] = 1.0
    result = transformations.targeted_left_multiply(left, right, [0])
    assert result.shape == (2, 3, 4)
    np.testing.assert_allclose(result[1, 0, 0], 1.0, atol=1e-08)
    np.testing.assert_allclose(result[0, 0, 0], 0.0, atol=1e-08)

# === Segment 12 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations

def test_targeted_left_multiply_ret_shape_annotation_path_s12_1():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.array([1.0, 0.0])
    result = transformations.targeted_left_multiply(left, right, [0])
    np.testing.assert_allclose(result, np.array([0.0, 1.0]), atol=1e-08)
    left2 = np.eye(4).reshape(2, 2, 2, 2)
    right2 = np.arange(4, dtype=float).reshape(2, 2)
    result2 = transformations.targeted_left_multiply(left2, right2, [0, 1])
    assert result2.shape == right2.shape

# === Segment 13 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations

def test_targeted_left_multiply_invalid_state_vector_shape_raises_s13_1():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    bad_state = np.zeros((2, 3))
    with pytest.raises(ValueError, match='Input state_vector must be shaped like \\(2 \\*\\* n,\\) or \\(2,\\) \\* n'):
        transformations.targeted_left_multiply(left, bad_state, [1])

# === Segment 14 ===
import numpy as np
import pytest
import cirq
from cirq.linalg import transformations

def test_targeted_left_multiply_out_is_input_raises_s14_1():
    left = np.array([[0.0, 1.0], [1.0, 0.0]])
    right = np.array([1.0, 0.0])
    with pytest.raises(ValueError):
        transformations.targeted_left_multiply(left, right, [0], out=right)
    with pytest.raises(ValueError):
        transformations.targeted_left_multiply(left, right, [0], out=left)
