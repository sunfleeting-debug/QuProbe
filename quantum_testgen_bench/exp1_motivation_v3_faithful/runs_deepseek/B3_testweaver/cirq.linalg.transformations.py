# === Segment 0 ===
import numpy as np
import pytest
from cirq.linalg.transformations import sub_state_vector
from cirq.linalg.transformations import EntangledStateError

def test_sub_state_vector_product_state_1d_s0_1():
    state = np.array([1, 1, 0, 0], dtype=complex) / np.sqrt(2)
    result = sub_state_vector(state, [0])
    assert result.shape == (2,)
    assert np.isclose(abs(result[0]), 1.0, atol=1e-06)
    assert np.isclose(abs(result[1]), 0.0, atol=1e-06)

def test_sub_state_vector_product_state_2d_shape_s0_2():
    state = np.array([[1, 1], [0, 0]], dtype=complex) / np.sqrt(2)
    result = sub_state_vector(state, [0])
    assert result.shape == (2,)
    assert np.isclose(abs(result[0]), 1.0, atol=1e-06)
    assert np.isclose(abs(result[1]), 0.0, atol=1e-06)

def test_sub_state_vector_keep_both_qubits_s0_3():
    state = np.array([1, 1, 0, 0], dtype=complex) / np.sqrt(2)
    result = sub_state_vector(state, [0, 1])
    assert result.shape == (4,)
    overlap = np.abs(np.vdot(state, result))
    assert np.isclose(overlap, 1.0, atol=1e-06)

def test_sub_state_vector_keep_second_qubit_s0_4():
    state = np.array([1, 0, 1, 0], dtype=complex) / np.sqrt(2)
    result = sub_state_vector(state, [1])
    assert result.shape == (2,)
    assert np.isclose(abs(result[0]), 1.0, atol=1e-06)
    assert np.isclose(abs(result[1]), 0.0, atol=1e-06)

def test_sub_state_vector_entangled_raises_s0_5():
    state = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    with pytest.raises(EntangledStateError):
        sub_state_vector(state, [0])

def test_sub_state_vector_entangled_default_s0_6():
    state = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    default = np.array([0, 0], dtype=complex)
    result = sub_state_vector(state, [0], default=default)
    assert result is default

def test_sub_state_vector_invalid_size_s0_7():
    state = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError):
        sub_state_vector(state, [0])

def test_sub_state_vector_invalid_shape_s0_8():
    state = np.zeros((2, 3), dtype=complex)
    with pytest.raises(ValueError):
        sub_state_vector(state, [0])

def test_sub_state_vector_not_normalized_s0_9():
    state = np.array([1, 1, 0, 0], dtype=complex)
    with pytest.raises(ValueError):
        sub_state_vector(state, [0])

def test_sub_state_vector_duplicate_indices_s0_10():
    state = np.array([1, 1, 0, 0], dtype=complex) / np.sqrt(2)
    with pytest.raises(ValueError):
        sub_state_vector(state, [0, 0])

def test_sub_state_vector_index_out_of_range_s0_11():
    state = np.array([1, 1, 0, 0], dtype=complex) / np.sqrt(2)
    with pytest.raises(ValueError):
        sub_state_vector(state, [2])

# === Segment 1 ===
import numpy as np
import pytest
from cirq.linalg.transformations import partial_trace_of_state_vector_as_mixture, factor_state_vector, partial_trace, EntangledStateError

def test_partial_trace_of_state_vector_as_mixture_product_state_s1_1():
    state = np.array([1, 0, 0, 0], dtype=np.complex128)
    mixture = partial_trace_of_state_vector_as_mixture(state, [0])
    assert len(mixture) == 1
    prob, vec = mixture[0]
    assert prob == pytest.approx(1.0)
    assert vec.shape == (2,)
    np.testing.assert_allclose(vec, np.array([1, 0], dtype=np.complex128), atol=1e-08)

def test_partial_trace_of_state_vector_as_mixture_entangled_bell_s1_2():
    state = np.array([1, 0, 0, 1], dtype=np.complex128) / np.sqrt(2)
    mixture = partial_trace_of_state_vector_as_mixture(state, [0])
    assert len(mixture) == 2
    probs = sorted((p for p, _ in mixture))
    np.testing.assert_allclose(probs, [0.5, 0.5], atol=1e-08)
    for prob, vec in mixture:
        assert vec.shape == (2,)
        assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-08)

def test_partial_trace_of_state_vector_as_mixture_keep_all_s1_3():
    state = np.array([1, 0, 0, 0], dtype=np.complex128)
    mixture = partial_trace_of_state_vector_as_mixture(state, [0, 1])
    assert len(mixture) == 1
    prob, vec = mixture[0]
    assert prob == pytest.approx(1.0)
    assert vec.shape == (4,)
    np.testing.assert_allclose(vec.reshape(-1), state, atol=1e-08)

def test_partial_trace_of_state_vector_as_mixture_keep_none_s1_4():
    state = np.array([1, 0, 0, 0], dtype=np.complex128)
    mixture = partial_trace_of_state_vector_as_mixture(state, [])
    assert len(mixture) == 1
    prob, vec = mixture[0]
    assert prob == pytest.approx(1.0)
    assert vec.shape == (1,)

def test_partial_trace_of_state_vector_as_mixture_multidimensional_input_s1_5():
    state = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    mixture = partial_trace_of_state_vector_as_mixture(state, [0])
    assert len(mixture) == 1
    prob, vec = mixture[0]
    assert prob == pytest.approx(1.0)
    assert vec.shape == (2,)
    np.testing.assert_allclose(vec, np.array([1, 0], dtype=np.complex128), atol=1e-08)

def test_partial_trace_of_state_vector_as_mixture_invalid_one_dim_size_s1_6():
    state = np.array([1, 0, 0], dtype=np.complex128)
    with pytest.raises(ValueError, match='Cannot infe'):
        partial_trace_of_state_vector_as_mixture(state, [0])

def test_partial_trace_of_state_vector_as_mixture_three_qubits_s1_7():
    state = np.zeros(8, dtype=np.complex128)
    state[0] = 1.0
    mixture = partial_trace_of_state_vector_as_mixture(state, [0, 1])
    assert len(mixture) == 1
    prob, vec = mixture[0]
    assert prob == pytest.approx(1.0)
    assert vec.shape == (4,)
    np.testing.assert_allclose(vec.reshape(-1), np.array([1, 0, 0, 0], dtype=np.complex128), atol=1e-08)

# === Segment 2 ===
import numpy as np
import pytest
from cirq.linalg.transformations import apply_matrix_to_slices

def test_apply_matrix_to_slices_identity_s2_1():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.eye(2)
    result = apply_matrix_to_slices(target, matrix, [1, 2])
    np.testing.assert_allclose(result, target)

def test_apply_matrix_to_slices_swap_s2_2():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = apply_matrix_to_slices(target, matrix, [1, 2])
    np.testing.assert_allclose(result, [1.0, 3.0, 2.0, 4.0])

def test_apply_matrix_to_slices_general_matrix_s2_3():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.array([[2.0, 3.0], [5.0, 7.0]])
    result = apply_matrix_to_slices(target, matrix, [0, 2])
    expected = np.array([2.0 * 1.0 + 3.0 * 3.0, 2.0, 5.0 * 1.0 + 7.0 * 3.0, 4.0])
    np.testing.assert_allclose(result, expected)

def test_apply_matrix_to_slices_does_not_modify_input_s2_4():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    original = target.copy()
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    apply_matrix_to_slices(target, matrix, [1, 2])
    np.testing.assert_allclose(target, original)

def test_apply_matrix_to_slices_out_parameter_s2_5():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    out = np.zeros(4)
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = apply_matrix_to_slices(target, matrix, [1, 2], out=out)
    assert result is out
    np.testing.assert_allclose(out, [1.0, 3.0, 2.0, 4.0])

def test_apply_matrix_to_slices_out_equals_target_raises_s2_6():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.eye(2)
    with pytest.raises(ValueError, match="Can't write output over the input."):
        apply_matrix_to_slices(target, matrix, [1, 2], out=target)

def test_apply_matrix_to_slices_bad_matrix_shape_raises_s2_7():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.eye(3)
    with pytest.raises(ValueError, match='matrix.shape'):
        apply_matrix_to_slices(target, matrix, [1, 2])

def test_apply_matrix_to_slices_multidimensional_slices_s2_8():
    target = np.arange(16, dtype=float).reshape(4, 4)
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = apply_matrix_to_slices(target, matrix, [slice(0, 2), slice(2, 4)])
    expected = target.copy()
    expected[0:2, :] = target[2:4, :]
    expected[2:4, :] = target[0:2, :]
    np.testing.assert_allclose(result, expected)

def test_apply_matrix_to_slices_single_slice_s2_9():
    target = np.array([1.0, 2.0, 3.0])
    matrix = np.array([[3.0]])
    result = apply_matrix_to_slices(target, matrix, [1])
    np.testing.assert_allclose(result, [1.0, 6.0, 3.0])

def test_apply_matrix_to_slices_empty_slices_s2_10():
    target = np.array([1.0, 2.0, 3.0])
    matrix = np.zeros((0, 0))
    result = apply_matrix_to_slices(target, matrix, [])
    np.testing.assert_allclose(result, target)

def test_apply_matrix_to_slices_complex_dtype_s2_11():
    target = np.array([1.0 + 1j, 2.0 - 1j, 3.0 + 0j])
    matrix = np.array([[0.0, 1j], [1j, 0.0]])
    result = apply_matrix_to_slices(target, matrix, [0, 2])
    expected = np.array([1j * (3.0 + 0j), 2.0 - 1j, 1j * (1.0 + 1j)])
    np.testing.assert_allclose(result, expected)

# === Segment 3 ===
import numpy as np
import pytest
from cirq.linalg.transformations import match_global_phase

def test_match_global_phase_identical_s3_1():
    a = np.array([[1, 2], [3, 4]], dtype=complex)
    b = a.copy()
    a2, b2 = match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2)

def test_match_global_phase_global_phase_difference_s3_2():
    a = np.array([[1, 2j], [3, 4]], dtype=complex)
    phase = np.exp(1j * 0.7)
    b = a * phase
    a2, b2 = match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2, atol=1e-12)

def test_match_global_phase_returns_copies_for_mismatched_shapes_s3_3():
    a = np.array([[1, 2], [3, 4]], dtype=complex)
    b = np.array([[1, 2, 3]], dtype=complex)
    a2, b2 = match_global_phase(a, b)
    np.testing.assert_array_equal(a2, a)
    np.testing.assert_array_equal(b2, b)
    assert a2 is not a
    assert b2 is not b

def test_match_global_phase_empty_array_s3_4():
    a = np.array([], dtype=complex)
    b = np.array([], dtype=complex)
    a2, b2 = match_global_phase(a, b)
    assert a2.shape == a.shape
    assert b2.shape == b.shape
    assert a2.size == 0
    assert b2.size == 0

def test_match_global_phase_zero_matrix_s3_5():
    a = np.zeros((2, 2), dtype=complex)
    b = np.zeros((2, 2), dtype=complex)
    a2, b2 = match_global_phase(a, b)
    np.testing.assert_array_equal(a2, a)
    np.testing.assert_array_equal(b2, b)

def test_match_global_phase_axis_aligned_real_negative_s3_6():
    a = np.array([[-1.0, 0.0], [0.0, 1.0]], dtype=complex)
    b = np.array([[-1.0, 0.0], [0.0, 1.0]], dtype=complex)
    a2, b2 = match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2)

def test_match_global_phase_axis_aligned_imaginary_s3_7():
    a = np.array([[1j, 0.0], [0.0, 1.0]], dtype=complex)
    b = np.array([[1j, 0.0], [0.0, 1.0]], dtype=complex)
    a2, b2 = match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2)

def test_match_global_phase_relative_phase_preserved_s3_8():
    a = np.array([[1, 2], [3, 4]], dtype=complex)
    phase = np.exp(1j * 1.234)
    b = a * phase
    a2, b2 = match_global_phase(a, b)
    ratio = a2 / b2
    np.testing.assert_allclose(ratio, ratio.flat[0], atol=1e-12)

def test_match_global_phase_uses_largest_entry_s3_9():
    a = np.array([[1, 2j], [3, 4]], dtype=complex)
    b = np.array([[1, 100j], [3, 4]], dtype=complex)
    a2, b2 = match_global_phase(a, b)
    k = (0, 1)
    assert np.isclose(np.angle(a2[k]), 0.0, atol=1e-12)
    assert np.isclose(np.angle(b2[k]), 0.0, atol=1e-12)

def test_match_global_phase_does_not_modify_inputs_s3_10():
    a = np.array([[1, 2j], [3, 4]], dtype=complex)
    b = np.array([[1, 2j], [3, 4]], dtype=complex) * np.exp(1j * 0.5)
    a_orig = a.copy()
    b_orig = b.copy()
    match_global_phase(a, b)
    np.testing.assert_array_equal(a, a_orig)
    np.testing.assert_array_equal(b, b_orig)

# === Segment 4 ===
import numpy as np
import pytest
from cirq.linalg.transformations import reflection_matrix_pow

def test_reflection_matrix_pow_identity_s4_1():
    m = np.diag([1.0, -1.0])
    result = reflection_matrix_pow(m, 1.0)
    np.testing.assert_allclose(result, m, atol=1e-08)

def test_reflection_matrix_pow_square_s4_2():
    m = np.diag([1.0, -1.0])
    result = reflection_matrix_pow(m, 2.0)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_reflection_matrix_pow_half_s4_3():
    m = np.diag([1.0, -1.0])
    result = reflection_matrix_pow(m, 0.5)
    np.testing.assert_allclose(result @ result, m, atol=1e-08)

def test_reflection_matrix_pow_zero_s4_4():
    m = np.diag([1.0, -1.0])
    result = reflection_matrix_pow(m, 0.0)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_reflection_matrix_pow_2x2_offdiagonal_s4_5():
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = reflection_matrix_pow(m, 1.0)
    np.testing.assert_allclose(result, m, atol=1e-08)

def test_reflection_matrix_pow_2x2_offdiagonal_square_s4_6():
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = reflection_matrix_pow(m, 2.0)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_reflection_matrix_pow_4x4_s4_7():
    m = np.diag([1.0, -1.0, 1.0, -1.0])
    result = reflection_matrix_pow(m, 1.0)
    np.testing.assert_allclose(result, m, atol=1e-08)

def test_reflection_matrix_pow_4x4_square_s4_8():
    m = np.diag([1.0, -1.0, 1.0, -1.0])
    result = reflection_matrix_pow(m, 2.0)
    np.testing.assert_allclose(result, np.eye(4), atol=1e-08)

def test_reflection_matrix_pow_negative_exponent_s4_9():
    m = np.diag([1.0, -1.0])
    result = reflection_matrix_pow(m, -1.0)
    np.testing.assert_allclose(result, m, atol=1e-08)

def test_reflection_matrix_pow_fractional_exponent_s4_10():
    m = np.diag([1.0, -1.0])
    result = reflection_matrix_pow(m, 0.25)
    r = result
    for _ in range(3):
        r = r @ result
    np.testing.assert_allclose(r, m, atol=1e-08)

def test_reflection_matrix_pow_complex_phase_s4_11():
    m = np.array([[0.0, 1j], [1j, 0.0]])
    result = reflection_matrix_pow(m, 1.0)
    np.testing.assert_allclose(result, m, atol=1e-08)

def test_reflection_matrix_pow_complex_phase_square_s4_12():
    m = np.array([[0.0, 1j], [1j, 0.0]])
    result = reflection_matrix_pow(m, 2.0)
    np.testing.assert_allclose(result, -np.eye(2), atol=1e-08)

# === Segment 5 ===
import numpy as np
import pytest
from cirq.linalg.transformations import transpose_flattened_array

def test_transpose_flattened_array_2d_s5_1():
    t = np.arange(6)
    shape = (2, 3)
    axes = (1, 0)
    result = transpose_flattened_array(t, shape, axes)
    expected = np.transpose(t.reshape(shape), axes).reshape((-1,))
    np.testing.assert_array_equal(result, expected)

def test_transpose_flattened_array_3d_s5_2():
    t = np.arange(24)
    shape = (2, 3, 4)
    axes = (2, 0, 1)
    result = transpose_flattened_array(t, shape, axes)
    expected = np.transpose(t.reshape(shape), axes).reshape((-1,))
    np.testing.assert_array_equal(result, expected)

def test_transpose_flattened_array_identity_s5_3():
    t = np.arange(12)
    shape = (3, 4)
    axes = (0, 1)
    result = transpose_flattened_array(t, shape, axes)
    np.testing.assert_array_equal(result, t)

def test_transpose_flattened_array_1d_s5_4():
    t = np.arange(5)
    shape = (5,)
    axes = (0,)
    result = transpose_flattened_array(t, shape, axes)
    np.testing.assert_array_equal(result, t)

def test_transpose_flattened_array_non_flat_input_s5_5():
    t = np.arange(6).reshape(2, 3)
    shape = (2, 3)
    axes = (1, 0)
    result = transpose_flattened_array(t, shape, axes)
    expected = np.transpose(t.reshape(shape), axes).reshape((-1,))
    np.testing.assert_array_equal(result, expected)

def test_transpose_flattened_array_4d_s5_6():
    t = np.arange(2 * 3 * 4 * 5)
    shape = (2, 3, 4, 5)
    axes = (3, 1, 0, 2)
    result = transpose_flattened_array(t, shape, axes)
    expected = np.transpose(t.reshape(shape), axes).reshape((-1,))
    np.testing.assert_array_equal(result, expected)

def test_transpose_flattened_array_single_element_s5_7():
    t = np.array([42])
    shape = (1, 1)
    axes = (1, 0)
    result = transpose_flattened_array(t, shape, axes)
    np.testing.assert_array_equal(result, np.array([42]))

def test_transpose_flattened_array_dtype_preserved_s5_8():
    t = np.arange(6, dtype=np.int32)
    shape = (2, 3)
    axes = (1, 0)
    result = transpose_flattened_array(t, shape, axes)
    assert result.dtype == t.dtype

def test_transpose_flattened_array_does_not_modify_input_s5_9():
    t = np.arange(6)
    original = t.copy()
    shape = (2, 3)
    axes = (1, 0)
    transpose_flattened_array(t, shape, axes)
    np.testing.assert_array_equal(t, original)

# === Segment 6 ===
import numpy as np
import pytest
from cirq.linalg.transformations import density_matrix_kronecker_product

def test_density_matrix_kronecker_product_qubit_s6_1():
    t1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    t2 = np.array([[0.0, 0.0], [0.0, 1.0]])
    result = density_matrix_kronecker_product(t1, t2)
    expected = np.kron(t1, t2).reshape(2, 2, 2, 2)
    assert result.shape == (2, 2, 2, 2)
    np.testing.assert_allclose(result, expected)

def test_density_matrix_kronecker_product_general_qubits_s6_2():
    rng = np.random.RandomState(0)
    a = rng.rand(2, 2, 2, 2)
    t1 = a @ np.conj(a.transpose(2, 3, 0, 1))
    b = rng.rand(2, 2, 2, 2)
    t2 = b @ np.conj(b.transpose(2, 3, 0, 1))
    result = density_matrix_kronecker_product(t1, t2)
    expected = np.kron(t1.reshape(4, 4), t2.reshape(4, 4)).reshape(2, 2, 2, 2, 2, 2, 2, 2)
    assert result.shape == (2, 2, 2, 2, 2, 2, 2, 2)
    np.testing.assert_allclose(result, expected)

def test_density_matrix_kronecker_product_mixed_dims_s6_3():
    t1 = np.array([[0.5, 0.5], [0.5, 0.5]])
    t2 = np.eye(3) / 3.0
    result = density_matrix_kronecker_product(t1, t2)
    expected = np.kron(t1, t2).reshape(2, 3, 2, 3)
    assert result.shape == (2, 3, 2, 3)
    np.testing.assert_allclose(result, expected)

def test_density_matrix_kronecker_product_trace_preserved_s6_4():
    t1 = np.array([[0.7, 0.2], [0.2, 0.3]])
    t2 = np.array([[0.4, 0.1], [0.1, 0.6]])
    result = density_matrix_kronecker_product(t1, t2)
    np.testing.assert_allclose(np.trace(result.reshape(4, 4)), 1.0)

def test_density_matrix_kronecker_product_hermitian_s6_5():
    t1 = np.array([[0.7, 0.2], [0.2, 0.3]])
    t2 = np.array([[0.4, 0.1j], [-0.1j, 0.6]])
    result = density_matrix_kronecker_product(t1, t2)
    result_2d = result.reshape(4, 4)
    np.testing.assert_allclose(result_2d, np.conj(result_2d.T))

def test_density_matrix_kronecker_product_identity_s6_6():
    t1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    t2 = np.array([[1.0, 0.0], [0.0, 0.0]])
    result = density_matrix_kronecker_product(t1, t2)
    expected = np.zeros((2, 2, 2, 2))
    expected[0, 0, 0, 0] = 1.0
    np.testing.assert_allclose(result, expected)

# === Segment 7 ===
import numpy as np
import pytest
from cirq.linalg.transformations import targeted_conjugate_about

def test_targeted_conjugate_about_basic_s7_1():
    tensor = np.array([[1.0, 2.0], [3.0, 4.0]])
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = targeted_conjugate_about(tensor, target, indices=[0])
    expected = tensor @ target @ tensor.conj().T
    np.testing.assert_allclose(result, expected)

def test_targeted_conjugate_about_non_identity_target_s7_2():
    tensor = np.array([[1.0, 2.0], [3.0, 4.0]])
    target = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = targeted_conjugate_about(tensor, target, indices=[0])
    expected = tensor @ target @ tensor.conj().T
    np.testing.assert_allclose(result, expected)

def test_targeted_conjugate_about_complex_s7_3():
    tensor = np.array([[1.0 + 1j, 2.0 - 1j], [3.0, 4.0 + 2j]])
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = targeted_conjugate_about(tensor, target, indices=[0])
    expected = tensor @ target @ tensor.conj().T
    np.testing.assert_allclose(result, expected)

def test_targeted_conjugate_about_explicit_conj_indices_s7_4():
    tensor = np.array([[1.0, 2.0], [3.0, 4.0]])
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = targeted_conjugate_about(tensor, target, indices=[0], conj_indices=[1])
    expected = tensor @ target @ tensor.conj().T
    np.testing.assert_allclose(result, expected)

def test_targeted_conjugate_about_out_buffer_s7_5():
    tensor = np.array([[1.0, 2.0], [3.0, 4.0]])
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    out = np.zeros_like(target)
    result = targeted_conjugate_about(tensor, target, indices=[0], out=out)
    assert result is out
    expected = tensor @ target @ tensor.conj().T
    np.testing.assert_allclose(result, expected)

def test_targeted_conjugate_about_buffer_s7_6():
    tensor = np.array([[1.0, 2.0], [3.0, 4.0]])
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    buffer = np.zeros_like(target)
    result = targeted_conjugate_about(tensor, target, indices=[0], buffer=buffer)
    expected = tensor @ target @ tensor.conj().T
    np.testing.assert_allclose(result, expected)

def test_targeted_conjugate_about_4d_tensor_s7_7():
    rng = np.random.default_rng(1234)
    tensor = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    target = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    result = targeted_conjugate_about(tensor, target, indices=[0])
    expected = tensor @ target @ tensor.conj().T
    np.testing.assert_allclose(result, expected)

def test_targeted_conjugate_about_ndim_target_s7_8():
    rng = np.random.default_rng(42)
    tensor = rng.standard_normal((2, 2, 2, 2))
    target = rng.standard_normal((2, 2, 2, 2))
    result = targeted_conjugate_about(tensor, target, indices=[0, 1])
    t_mat = tensor.reshape(4, 4)
    target_mat = target.reshape(4, 4)
    expected = (t_mat @ target_mat @ t_mat.conj().T).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(result, expected)

def test_targeted_conjugate_about_identity_target_s7_9():
    tensor = np.array([[1.0, 2.0], [3.0, 4.0]])
    target = np.eye(2)
    result = targeted_conjugate_about(tensor, target, indices=[0])
    expected = tensor @ tensor.conj().T
    np.testing.assert_allclose(result, expected)

def test_targeted_conjugate_about_zero_tensor_s7_10():
    tensor = np.zeros((2, 2))
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = targeted_conjugate_about(tensor, target, indices=[0])
    np.testing.assert_allclose(result, np.zeros((2, 2)))

def test_targeted_conjugate_about_hermitian_result_s7_11():
    rng = np.random.default_rng(7)
    tensor = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    target = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    target = target + target.conj().T
    result = targeted_conjugate_about(tensor, target, indices=[0])
    np.testing.assert_allclose(result, result.conj().T, atol=1e-10)

# === Segment 8 ===
import numpy as np
import pytest
from cirq.linalg.transformations import transpose_state_vector_to_axis_order

def test_transpose_state_vector_to_axis_order_identity_s8_1():
    t = np.arange(8).reshape(2, 2, 2)
    result = transpose_state_vector_to_axis_order(t, [0, 1, 2])
    np.testing.assert_array_equal(result, t)

def test_transpose_state_vector_to_axis_order_swap_axes_s8_2():
    t = np.arange(24).reshape(2, 3, 4)
    result = transpose_state_vector_to_axis_order(t, [2, 0, 1])
    expected = np.moveaxis(t, [2, 0, 1], range(3))
    np.testing.assert_array_equal(result, expected)
    assert result.shape == (4, 2, 3)

def test_transpose_state_vector_to_axis_order_reverse_axes_s8_3():
    t = np.arange(24).reshape(2, 3, 4)
    result = transpose_state_vector_to_axis_order(t, [2, 1, 0])
    expected = np.transpose(t, (2, 1, 0))
    np.testing.assert_array_equal(result, expected)
    assert result.shape == (4, 3, 2)

def test_transpose_state_vector_to_axis_order_1d_s8_4():
    t = np.arange(5)
    result = transpose_state_vector_to_axis_order(t, [0])
    np.testing.assert_array_equal(result, t)

def test_transpose_state_vector_to_axis_order_4d_s8_5():
    t = np.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5)
    axes = [3, 1, 0, 2]
    result = transpose_state_vector_to_axis_order(t, axes)
    expected = np.moveaxis(t, axes, range(4))
    np.testing.assert_array_equal(result, expected)
    assert result.shape == (5, 3, 2, 4)

def test_transpose_state_vector_to_axis_order_invalid_axes_missing_s8_6():
    t = np.arange(8).reshape(2, 2, 2)
    with pytest.raises(AssertionError):
        transpose_state_vector_to_axis_order(t, [0, 1])

def test_transpose_state_vector_to_axis_order_invalid_axes_duplicate_s8_7():
    t = np.arange(8).reshape(2, 2, 2)
    with pytest.raises(AssertionError):
        transpose_state_vector_to_axis_order(t, [0, 0, 2])

def test_transpose_state_vector_to_axis_order_invalid_axes_out_of_range_s8_8():
    t = np.arange(8).reshape(2, 2, 2)
    with pytest.raises(AssertionError):
        transpose_state_vector_to_axis_order(t, [0, 1, 3])

def test_transpose_state_vector_to_axis_order_preserves_values_s8_9():
    t = np.arange(24).reshape(2, 3, 4)
    result = transpose_state_vector_to_axis_order(t, [1, 2, 0])
    assert sorted(result.flatten().tolist()) == sorted(t.flatten().tolist())

# === Segment 9 ===
import numpy as np
import pytest
from cirq.linalg.transformations import phase_delta

def test_phase_delta_identity_s9_1():
    u1 = np.eye(2, dtype=complex)
    u2 = np.eye(2, dtype=complex)
    assert phase_delta(u1, u2) == pytest.approx(1.0)

def test_phase_delta_global_phase_s9_2():
    u1 = np.eye(2, dtype=complex)
    phase = np.exp(1j * 0.7)
    u2 = phase * u1
    assert phase_delta(u1, u2) == pytest.approx(phase)

def test_phase_delta_global_phase_negative_s9_3():
    u1 = np.eye(2, dtype=complex)
    phase = np.exp(-1j * 1.3)
    u2 = phase * u1
    assert phase_delta(u1, u2) == pytest.approx(phase)

def test_phase_delta_arbitrary_unitary_s9_4():
    u1 = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    phase = np.exp(1j * 0.3)
    u2 = phase * u1
    assert phase_delta(u1, u2) == pytest.approx(phase)

def test_phase_delta_round_trip_s9_5():
    rng = np.random.default_rng(1234)
    a = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    q, r = np.linalg.qr(a)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    u1 = q * ph
    phase = np.exp(1j * 2.1)
    u2 = phase * u1
    delta = phase_delta(u1, u2)
    assert delta == pytest.approx(phase)
    np.testing.assert_allclose(u1 * delta, u2, atol=1e-12)

def test_phase_delta_single_element_s9_6():
    u1 = np.array([[2.0 + 0j]])
    u2 = np.array([[2j]])
    assert phase_delta(u1, u2) == pytest.approx(1j)

def test_phase_delta_uses_largest_abs_entry_s9_7():
    u1 = np.array([[3.0, 0.0], [0.0, 1.0]], dtype=complex)
    phase = np.exp(1j * 0.5)
    u2 = phase * u1
    assert phase_delta(u1, u2) == pytest.approx(phase)

def test_phase_delta_returns_complex_s9_8():
    u1 = np.eye(2, dtype=complex)
    u2 = np.exp(1j * 0.1) * u1
    result = phase_delta(u1, u2)
    assert isinstance(result, complex)

# === Segment 10 ===
import numpy as np
from cirq.linalg.transformations import _build_from_slices, _BuildFromSlicesArgs, _SliceConfig

def test_build_from_slices_executes_main_loop_s10_1():
    """Test that _build_from_slices executes the for loop at line 241.

    This test constructs the required dataclass instances and calls
    _build_from_slices, ensuring the loop body at line 241 is reached
    and the slicing/accumulation logic works correctly.
    """
    source = np.array([1.0, 2.0, 3.0, 4.0])
    out = np.zeros(4)
    slice_config = _SliceConfig(axis=0, source_index=slice(0, 2), target_index=slice(0, 2))
    build_args = _BuildFromSlicesArgs(slices=[slice_config], scale=1.0)
    result = _build_from_slices([build_args], source, out)
    expected = np.array([1.0, 2.0, 0.0, 0.0])
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(out, expected)

def test_build_from_slices_multiple_args_iterates_loop_s10_2():
    """Test that the loop at line 241 iterates over multiple args.

    This exercises the loop more thoroughly by providing two
    _BuildFromSlicesArgs entries, verifying accumulation and scaling.
    """
    source = np.array([1.0, 2.0, 3.0, 4.0])
    out = np.zeros(4)
    config1 = _SliceConfig(axis=0, source_index=slice(0, 2), target_index=slice(0, 2))
    args1 = _BuildFromSlicesArgs(slices=[config1], scale=1.0)
    config2 = _SliceConfig(axis=0, source_index=slice(2, 4), target_index=slice(2, 4))
    args2 = _BuildFromSlicesArgs(slices=[config2], scale=2.0)
    result = _build_from_slices([args1, args2], source, out)
    expected = np.array([1.0, 2.0, 6.0, 8.0])
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(out, expected)

# === Segment 11 ===
from cirq.linalg.transformations import _can_numpy_support_dims

def test_can_numpy_support_dims_executes_try_block_s11_1():
    """Calling _can_numpy_support_dims with a fresh argument executes the try block at line 818."""
    _can_numpy_support_dims.cache_clear()
    result_small = _can_numpy_support_dims(1)
    assert isinstance(result_small, bool)
    assert result_small is True
    result_large = _can_numpy_support_dims(1000)
    assert isinstance(result_large, bool)
    assert result_large is False

# === Segment 12 ===
import numpy as np
import pytest
from cirq.linalg.transformations import partial_trace

def test_partial_trace_raises_on_mismatched_half_dimensions_s12_1():
    """Test that partial_trace raises ValueError when the first half of the
    tensor's dimensions do not match the second half.

    This exercises the validation branch at line 404 of
    cirq/linalg/transformations.py.
    """
    tensor = np.zeros((2, 3, 2, 4), dtype=np.complex128)
    with pytest.raises(ValueError, match='Tensors must have shape'):
        partial_trace(tensor, keep_indices=[0])
    with pytest.raises(ValueError) as exc_info:
        partial_trace(tensor, keep_indices=[0])
    assert '(2, 3, 2, 4)' in str(exc_info.value)

def test_partial_trace_raises_on_mismatched_first_dimension_s12_2():
    """Another case where the first pair of dimensions mismatches."""
    tensor = np.zeros((3, 2, 4, 2), dtype=np.complex128)
    with pytest.raises(ValueError, match='Tensors must have shape'):
        partial_trace(tensor, keep_indices=[0, 1])

def test_partial_trace_raises_on_single_qubit_mismatch_s12_3():
    """A 2D tensor (single qubit) with mismatched dimensions."""
    tensor = np.zeros((2, 3), dtype=np.complex128)
    with pytest.raises(ValueError, match='Tensors must have shape'):
        partial_trace(tensor, keep_indices=[])

# === Segment 13 ===
import numpy as np
import pytest
from cirq.linalg.transformations import factor_state_vector

def test_factor_state_vector_raises_for_unnormalized_input_s13_1():
    """Reaching line 682: unnormalized input that fails reconstruction.

    The factorization extracts normalized slices and reconstructs a
    normalized product state.  If the input is not normalized, the
    reconstruction will not match the input, and since the norm is not
    close to 1, a ValueError is raised.
    """
    t = np.array([[2.0, 0.0], [0.0, 0.0]])
    assert not np.isclose(np.linalg.norm(t), 1)
    with pytest.raises(ValueError, match='Input state must be normalized.'):
        factor_state_vector(t, [0])

def test_factor_state_vector_raises_for_unnormalized_bell_like_input_s13_2():
    """Another unnormalized input (scaled Bell state) reaching line 682."""
    t = 2.0 * np.array([[1.0, 0.0], [0.0, 1.0]]) / np.sqrt(2.0)
    assert not np.isclose(np.linalg.norm(t), 1)
    with pytest.raises(ValueError, match='Input state must be normalized.'):
        factor_state_vector(t, [0])

# === Segment 14 ===
import numpy as np
import pytest
from cirq.linalg.transformations import factor_density_matrix

def test_factor_density_matrix_reaches_line_718_s14_1():
    """Test that factor_density_matrix reaches line 718 (remaining_axes computation).

    This test creates a valid product state density matrix for a 2-qubit system
    and calls factor_density_matrix with axes=[0]. This should:
    1. Pass validation (the state is factorizable)
    2. Execute line 717 (partial_trace)
    3. Execute line 718 (remaining_axes computation)
    4. Return the factored density matrices
    """
    rho0 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho1 = np.array([[0, 0], [0, 1]], dtype=complex)
    t = np.einsum('ik,jl->ijkl', rho0, rho1)
    assert t.shape == (2, 2, 2, 2)
    assert np.isclose(np.einsum('ijij->', t), 1.0)
    result = factor_density_matrix(t, axes=[0])
    assert isinstance(result, tuple)
    assert len(result) == 2
    for rho in result:
        assert isinstance(rho, np.ndarray)
        assert rho.shape == (2, 2)
        assert np.isclose(np.trace(rho), 1.0)
        assert np.allclose(rho, rho.conj().T)
        eigenvalues = np.linalg.eigvalsh(rho)
        assert np.all(eigenvalues >= -1e-10)
    reconstructed = np.einsum('ik,jl->ijkl', result[0], result[1])
    if not np.allclose(reconstructed, t):
        reconstructed = np.einsum('ik,jl->ijkl', result[1], result[0])
    assert np.allclose(reconstructed, t)

def test_factor_density_matrix_reaches_line_718_with_validate_false_s14_2():
    """Test factor_density_matrix with validate=False to ensure line 718 is reached.

    This test uses validate=False to bypass validation checks and directly
    reach the partial_trace and remaining_axes computation.
    """
    rho0 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    t = np.einsum('ik,jl->ijkl', rho0, rho1)
    result = factor_density_matrix(t, axes=[0], validate=False)
    assert isinstance(result, tuple)
    assert len(result) == 2
    for rho in result:
        assert rho.shape == (2, 2)
        assert np.isclose(np.trace(rho), 1.0)

# === Segment 15 ===
import numpy as np
import pytest
from cirq.linalg.transformations import targeted_left_multiply

def test_targeted_left_multiply_out_is_input_raises_s15_1():
    """Line 147: out aliases right_target or left_matrix must raise ValueError."""
    left_matrix = np.eye(2)
    right_target = np.eye(2)
    with pytest.raises(ValueError, match='out is right_target or out is left_matrix'):
        targeted_left_multiply(left_matrix, right_target, [0], out=right_target)
    with pytest.raises(ValueError, match='out is right_target or out is left_matrix'):
        targeted_left_multiply(left_matrix, right_target, [0], out=left_matrix)

# === Segment 16 ===
import numpy as np
import pytest
from cirq.linalg.transformations import partial_trace

def test_partial_trace_keep_indices_out_of_range_s16_1():
    tensor = np.zeros((2, 2, 2, 2), dtype=np.complex128)
    with pytest.raises(ValueError, match='keep_indices were'):
        partial_trace(tensor, [2])

# === Segment 17 ===
import numpy as np
from cirq.linalg.transformations import sub_state_vector

def test_sub_state_vector_ret_shape_execution_s17_1():
    state = np.zeros(8, dtype=complex)
    state[0] = 1 / np.sqrt(2)
    state[2] = 1 / np.sqrt(2)
    result = sub_state_vector(state, [0, 1])
    assert result.shape == (4,)
    assert np.isclose(abs(result[0]), 1 / np.sqrt(2), atol=1e-06)
    assert np.isclose(abs(result[1]), 1 / np.sqrt(2), atol=1e-06)
    assert np.isclose(abs(result[2]), 0.0, atol=1e-06)
    assert np.isclose(abs(result[3]), 0.0, atol=1e-06)

# === Segment 18 ===
import numpy as np
import pytest
from cirq.linalg.transformations import sub_state_vector

def test_sub_state_vector_invalid_shape_power_of_two_size_s18_1():
    state = np.zeros((1, 4), dtype=complex)
    with pytest.raises(ValueError, match='Input state_vector must be shaped like \\(2 \\*\\* n,\\) or \\(2,\\) \\* n'):
        sub_state_vector(state, [0])

# === Segment 19 ===
import numpy as np
from cirq.linalg.transformations import to_special

def test_to_special_identity_s19_1():
    u = np.eye(2, dtype=complex)
    result = to_special(u)
    assert result.shape == (2, 2)
    assert np.isclose(np.linalg.det(result), 1.0, atol=1e-06)

def test_to_special_phase_matrix_s19_2():
    u = np.array([[1j, 0], [0, 1j]], dtype=complex)
    result = to_special(u)
    assert result.shape == (2, 2)
    assert np.isclose(np.linalg.det(result), 1.0, atol=1e-06)

# === Segment 20 ===
import numpy as np
import pytest
from cirq.linalg.transformations import factor_density_matrix

def test_factor_density_matrix_raises_for_entangled_state_s20_1():
    """Test that factor_density_matrix raises ValueError for an entangled state.

    This test creates a Bell state density matrix for a 2-qubit system,
    which is entangled and cannot be factored into a product of two
    single-qubit density matrices. Calling factor_density_matrix with
    validate=True (default) should:
    1. Pass the initial validation (it's a valid density matrix)
    2. Execute line 717 (partial_trace)
    3. Execute line 718 (remaining_axes computation)
    4. Execute line 719 (partial_trace for remainder)
    5. Execute line 720 (validate check)
    6. Execute lines 721-723 (reconstruction)
    7. Fail the check at line 724
    8. Execute line 725 (raise ValueError)
    """
    bell_state = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(bell_state, bell_state.conj())
    t = rho.reshape(2, 2, 2, 2)
    assert t.shape == (2, 2, 2, 2)
    assert np.isclose(np.einsum('ijij->', t), 1.0)
    assert np.allclose(t, np.einsum('ijkl->klij', t))
    with pytest.raises(ValueError, match='The tensor cannot be factored by the requested axes'):
        factor_density_matrix(t, axes=[0])

def test_factor_density_matrix_raises_for_entangled_state_axes_1_s20_2():
    """Test that factor_density_matrix raises ValueError for an entangled state
    when factoring along axes=[1].

    This is a variant of the previous test to ensure line 725 is reached
    regardless of which axis is requested.
    """
    bell_state = np.array([0, 1, 1, 0], dtype=complex) / np.sqrt(2)
    rho = np.outer(bell_state, bell_state.conj())
    t = rho.reshape(2, 2, 2, 2)
    assert t.shape == (2, 2, 2, 2)
    assert np.isclose(np.einsum('ijij->', t), 1.0)
    with pytest.raises(ValueError, match='The tensor cannot be factored by the requested axes'):
        factor_density_matrix(t, axes=[1])

# === Segment 21 ===
import numpy as np
import pytest
from cirq.linalg.transformations import can_numpy_support_shape

def test_can_numpy_support_shape_valid_s21_1():
    """Test that can_numpy_support_shape returns True for a valid shape.

    This test directly calls can_numpy_support_shape, which executes line 827:
        return min(shape, default=0) >= 0 and _can_numpy_support_dims(len(shape))
    """
    assert can_numpy_support_shape((2, 3)) is True
    assert can_numpy_support_shape((4,)) is True
    assert can_numpy_support_shape(()) is True

def test_can_numpy_support_shape_invalid_negative_s21_2():
    """Test that can_numpy_support_shape returns False for a shape with negative dimension.

    This also executes line 827.
    """
    assert can_numpy_support_shape((-1, 2)) is False
