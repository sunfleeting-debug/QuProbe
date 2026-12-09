# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.linalg.transformations import sub_state_vector, EntangledStateError

def test_sub_state_vector_flat_shape_pure_s0_1():
    a = np.array([1, 0], dtype=complex)
    b = np.array([1, 1], dtype=complex) / np.sqrt(2)
    state = np.kron(a, b)
    assert state.shape == (4,)
    result = sub_state_vector(state, [0])
    assert result.shape == (2,)
    assert np.isclose(abs(result[0]), 1, atol=1e-06)
    assert np.isclose(abs(result[1]), 0, atol=1e-06)

def test_sub_state_vector_tensor_shape_pure_s0_2():
    a = np.array([1, 0], dtype=complex)
    b = np.array([1, 1], dtype=complex) / np.sqrt(2)
    state = np.kron(a, b).reshape(2, 2)
    assert state.shape == (2, 2)
    result = sub_state_vector(state, [1])
    assert result.shape == (2,)
    assert np.isclose(abs(result[0]), 1 / np.sqrt(2), atol=1e-06)
    assert np.isclose(abs(result[1]), 1 / np.sqrt(2), atol=1e-06)

def test_sub_state_vector_tensor_shape_keep_two_s0_3():
    a = np.array([1, 0], dtype=complex)
    b = np.array([1, 1], dtype=complex) / np.sqrt(2)
    c = np.array([1, 0], dtype=complex)
    state = np.kron(np.kron(a, b), c).reshape(2, 2, 2)
    result = sub_state_vector(state, [0, 1])
    assert result.shape == (2, 2)

def test_sub_state_vector_not_power_of_two_raises_s0_4():
    state = np.ones(3, dtype=complex) / np.sqrt(3)
    with pytest.raises(ValueError, match='does not represent a state over qubits'):
        sub_state_vector(state, [0])

def test_sub_state_vector_bad_shape_raises_s0_5():
    state = np.zeros((4, 1), dtype=complex)
    state[0, 0] = 1
    with pytest.raises(ValueError, match='must be shaped like'):
        sub_state_vector(state, [0])

def test_sub_state_vector_unnormalized_raises_s0_6():
    state = np.array([1, 0, 0, 0], dtype=complex) * 2
    with pytest.raises(ValueError, match='must be normalized'):
        sub_state_vector(state, [0])

def test_sub_state_vector_duplicate_indices_raises_s0_7():
    state = np.array([1, 0, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match='must be unique'):
        sub_state_vector(state, [0, 0])

def test_sub_state_vector_invalid_subset_raises_s0_8():
    state = np.array([1, 0, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match='invalid subset'):
        sub_state_vector(state, [5])

def test_sub_state_vector_entangled_raises_s0_9():
    state = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    with pytest.raises(EntangledStateError):
        sub_state_vector(state, [0])

def test_sub_state_vector_entangled_returns_default_s0_10():
    state = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    default = np.array([9, 9], dtype=complex)
    result = sub_state_vector(state, [0], default=default)
    assert result is default

def test_sub_state_vector_entangled_default_none_s0_11():
    state = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    result = sub_state_vector(state, [0], default=None)
    assert result is None

def test_sub_state_vector_global_phase_randomized_s0_12(monkeypatch):
    monkeypatch.setattr(np.random, 'random', lambda: 0.25)
    a = np.array([1, 0], dtype=complex)
    b = np.array([1, 1], dtype=complex) / np.sqrt(2)
    state = np.kron(a, b)
    result = sub_state_vector(state, [0])
    expected_phase = np.exp(2j * np.pi * 0.25)
    assert np.isclose(result[0], expected_phase, atol=1e-06)
    assert np.isclose(result[1], 0, atol=1e-06)

# === Segment 1 ===
import numpy as np
import pytest
import cirq

def test_apply_matrix_to_slices_out_is_target_s1_1():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.eye(2)
    with pytest.raises(ValueError, match="Can't write output over the input."):
        cirq.linalg.transformations.apply_matrix_to_slices(target=target, matrix=matrix, slices=[1, 2], out=target)

def test_apply_matrix_to_slices_bad_matrix_shape_s1_2():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.eye(3)
    with pytest.raises(ValueError, match='matrix.shape != \\(len\\(slices\\), len\\(slices\\)\\)'):
        cirq.linalg.transformations.apply_matrix_to_slices(target=target, matrix=matrix, slices=[1, 2])

def test_apply_matrix_to_slices_out_none_s1_3():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = cirq.linalg.transformations.apply_matrix_to_slices(target=target, matrix=matrix, slices=[1, 2])
    np.testing.assert_allclose(result, [1.0, 3.0, 2.0, 4.0])
    np.testing.assert_allclose(target, [1.0, 2.0, 3.0, 4.0])

def test_apply_matrix_to_slices_out_provided_s1_4():
    target = np.array([1.0, 2.0, 3.0, 4.0])
    out = np.zeros(4)
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = cirq.linalg.transformations.apply_matrix_to_slices(target=target, matrix=matrix, slices=[1, 2], out=out)
    assert result is out
    np.testing.assert_allclose(out, [1.0, 3.0, 2.0, 4.0])
    np.testing.assert_allclose(target, [1.0, 2.0, 3.0, 4.0])

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from cirq.linalg.transformations import partial_trace_of_state_vector_as_mixture

def test_1d_pure_state_factoring_s2_1():
    state = np.array([1, 0, 0, 0], dtype=np.complex128)
    mixture = partial_trace_of_state_vector_as_mixture(state, [0])
    assert len(mixture) == 1
    prob, vec = mixture[0]
    assert prob == 1.0
    assert vec.shape == (2,)
    np.testing.assert_allclose(vec, np.array([1, 0], dtype=np.complex128))

def test_1d_invalid_size_raises_s2_2():
    state = np.array([1, 0, 0], dtype=np.complex128)
    with pytest.raises(ValueError, match='Cannot infer underlying shape'):
        partial_trace_of_state_vector_as_mixture(state, [0])

def test_multidim_pure_state_factoring_s2_3():
    state = np.zeros((2, 2, 2), dtype=np.complex128)
    state[0, 0, 0] = 1.0
    mixture = partial_trace_of_state_vector_as_mixture(state, [0, 2])
    assert len(mixture) == 1
    prob, vec = mixture[0]
    assert prob == 1.0
    assert vec.shape == (2, 2)
    np.testing.assert_allclose(vec, np.array([[1, 0], [0, 0]], dtype=np.complex128))

def test_entangled_state_falls_back_to_mixture_s2_4():
    state = np.array([1, 0, 0, 1], dtype=np.complex128) / np.sqrt(2)
    mixture = partial_trace_of_state_vector_as_mixture(state, [0])
    assert len(mixture) == 2
    total_prob = sum((p for p, _ in mixture))
    np.testing.assert_allclose(total_prob, 1.0, atol=1e-08)
    for prob, vec in mixture:
        np.testing.assert_allclose(prob, 0.5, atol=1e-08)
        assert vec.shape == (2,)
        np.testing.assert_allclose(np.linalg.norm(vec), 1.0, atol=1e-08)
    rho = sum((p * np.outer(v, np.conj(v)) for p, v in mixture))
    np.testing.assert_allclose(rho, np.eye(2) / 2, atol=1e-08)

def test_entangled_multidim_mixture_s2_5():
    state = np.zeros((2, 2, 2), dtype=np.complex128)
    state[0, 0, 0] = 1 / np.sqrt(2)
    state[1, 1, 1] = 1 / np.sqrt(2)
    mixture = partial_trace_of_state_vector_as_mixture(state, [0, 2])
    total_prob = sum((p for p, _ in mixture))
    np.testing.assert_allclose(total_prob, 1.0, atol=1e-08)
    for prob, vec in mixture:
        assert vec.shape == (2, 2)
        assert prob > 0.0
    rho = sum((p * np.outer(v.reshape(-1), np.conj(v.reshape(-1))) for p, v in mixture))
    expected = np.zeros((4, 4), dtype=np.complex128)
    expected[0, 0] = 0.5
    expected[3, 3] = 0.5
    np.testing.assert_allclose(rho, expected, atol=1e-08)

def test_zero_probability_components_filtered_s2_6():
    state = np.array([1, 0, 0, 0], dtype=np.complex128)
    mixture = partial_trace_of_state_vector_as_mixture(state, [1])
    assert len(mixture) == 1
    prob, vec = mixture[0]
    assert prob == 1.0
    np.testing.assert_allclose(vec, np.array([1, 0], dtype=np.complex128))

# === Segment 3 ===
import numpy as np
import pytest
import cirq.linalg.transformations as transformations

def test_match_global_phase_different_shapes_s3_1():
    a = np.array([[1, 2], [3, 4]], dtype=complex)
    b = np.array([[1, 2, 3]], dtype=complex)
    a2, b2 = transformations.match_global_phase(a, b)
    np.testing.assert_array_equal(a2, a)
    np.testing.assert_array_equal(b2, b)
    assert a2 is not a
    assert b2 is not b

def test_match_global_phase_empty_s3_2():
    a = np.array([], dtype=complex)
    b = np.array([], dtype=complex)
    a2, b2 = transformations.match_global_phase(a, b)
    np.testing.assert_array_equal(a2, a)
    np.testing.assert_array_equal(b2, b)
    assert a2 is not a
    assert b2 is not b

def test_match_global_phase_axis_aligned_negative_real_s3_3():
    a = np.array([-3.0 + 0j, 1.0 + 0j])
    b = np.array([-3.0 + 0j, 1.0 + 0j])
    a2, b2 = transformations.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2)
    k = max(np.ndindex(*a.shape), key=lambda t: abs(b[t].item()))
    assert np.real(a2[k]) > 0
    assert np.imag(a2[k]) == pytest.approx(0.0)

def test_match_global_phase_axis_aligned_positive_real_s3_4():
    a = np.array([3.0 + 0j, 1.0 + 0j])
    b = np.array([3.0 + 0j, 1.0 + 0j])
    a2, b2 = transformations.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2)
    k = max(np.ndindex(*a.shape), key=lambda t: abs(b[t].item()))
    assert np.real(a2[k]) > 0
    assert np.imag(a2[k]) == pytest.approx(0.0)

def test_match_global_phase_axis_aligned_negative_imag_s3_5():
    a = np.array([-2j, 1.0 + 0j])
    b = np.array([-2j, 1.0 + 0j])
    a2, b2 = transformations.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2)
    k = max(np.ndindex(*a.shape), key=lambda t: abs(b[t].item()))
    assert np.real(a2[k]) > 0
    assert np.imag(a2[k]) == pytest.approx(0.0)

def test_match_global_phase_axis_aligned_positive_imag_s3_6():
    a = np.array([2j, 1.0 + 0j])
    b = np.array([2j, 1.0 + 0j])
    a2, b2 = transformations.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2)
    k = max(np.ndindex(*a.shape), key=lambda t: abs(b[t].item()))
    assert np.real(a2[k]) > 0
    assert np.imag(a2[k]) == pytest.approx(0.0)

def test_match_global_phase_general_phase_s3_7():
    a = np.array([1.0 + 2j, 3.0 - 1j])
    b = np.array([1.0 + 2j, 3.0 - 1j])
    a2, b2 = transformations.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2)
    k = max(np.ndindex(*a.shape), key=lambda t: abs(b[t].item()))
    assert np.real(a2[k]) > 0
    assert np.imag(a2[k]) == pytest.approx(0.0)

def test_match_global_phase_relative_phase_s3_8():
    a = np.array([1.0 + 2j, 3.0 - 1j])
    phase = np.exp(1j * 0.7)
    b = a * phase
    a2, b2 = transformations.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2)

# === Segment 4 ===
import numpy as np
import pytest
import cirq

def test_targeted_left_multiply_out_is_right_target_s4_1():
    left_matrix = np.eye(2)
    right_target = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match='out is right_target or out is left_matrix'):
        cirq.targeted_left_multiply(left_matrix, right_target, [0], out=right_target)

def test_targeted_left_multiply_out_is_left_matrix_s4_2():
    left_matrix = np.eye(2)
    right_target = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match='out is right_target or out is left_matrix'):
        cirq.targeted_left_multiply(left_matrix, right_target, [0], out=left_matrix)

def test_targeted_left_multiply_basic_s4_3():
    left_matrix = np.array([[0, 1], [1, 0]])
    right_target = np.array([1.0, 0.0])
    result = cirq.targeted_left_multiply(left_matrix, right_target, [0])
    np.testing.assert_allclose(result, [0.0, 1.0])

def test_targeted_left_multiply_with_out_buffer_s4_4():
    left_matrix = np.array([[0, 1], [1, 0]])
    right_target = np.array([1.0, 0.0])
    out = np.empty_like(right_target)
    result = cirq.targeted_left_multiply(left_matrix, right_target, [0], out=out)
    assert result is out
    np.testing.assert_allclose(out, [0.0, 1.0])

def test_targeted_left_multiply_multi_axis_s4_5():
    left_matrix = np.eye(4).reshape(2, 2, 2, 2)
    right_target = np.arange(8, dtype=float).reshape(2, 2, 2)
    result = cirq.targeted_left_multiply(left_matrix, right_target, [0, 2])
    assert result.shape == right_target.shape
    np.testing.assert_allclose(result, right_target)

def test_targeted_left_multiply_optimize_branch_s4_6():
    n = 13
    left_matrix = np.eye(2)
    right_target = np.zeros((2,) * n)
    right_target[(0,) * n] = 1.0
    result = cirq.targeted_left_multiply(left_matrix, right_target, [0])
    assert result.shape == right_target.shape
    np.testing.assert_allclose(result, right_target)

# === Segment 5 ===
import numpy as np
import pytest
import cirq

def test_partial_trace_invalid_shape_raises_s5_1():
    tensor = np.zeros((2, 3, 2, 4))
    with pytest.raises(ValueError, match='Tensors must have shape'):
        cirq.linalg.transformations.partial_trace(tensor, [0])

def test_partial_trace_invalid_keep_indices_raises_s5_2():
    tensor = np.zeros((2, 3, 2, 3))
    with pytest.raises(ValueError, match='keep_indices were'):
        cirq.linalg.transformations.partial_trace(tensor, [0, 2])

def test_partial_trace_valid_s5_3():
    tensor = np.zeros((2, 3, 2, 3))
    result = cirq.linalg.transformations.partial_trace(tensor, [0])
    assert result.shape == (2, 2)

# === Segment 6 ===
import numpy as np
import pytest
import cirq.linalg.transformations as transformations

def test_transpose_flattened_array_1d_input_s6_1():
    t = np.array([1, 2, 3, 4, 5, 6])
    shape = [2, 3]
    axes = [1, 0]
    result = transformations.transpose_flattened_array(t, shape, axes)
    expected = np.transpose(t.reshape(shape), axes).reshape((-1,))
    np.testing.assert_array_equal(result, expected)

def test_transpose_flattened_array_multidim_input_s6_2():
    t = np.arange(24).reshape((2, 3, 4))
    shape = [2, 3, 4]
    axes = [2, 0, 1]
    result = transformations.transpose_flattened_array(t, shape, axes)
    expected = np.transpose(t.reshape(shape), axes).reshape((-1,))
    np.testing.assert_array_equal(result, expected)
    assert result.shape == (24,)

def test_transpose_flattened_array_identity_axes_s6_3():
    t = np.arange(6).reshape((2, 3))
    shape = [2, 3]
    axes = [0, 1]
    result = transformations.transpose_flattened_array(t, shape, axes)
    np.testing.assert_array_equal(result, np.arange(6))

def test_transpose_flattened_array_does_not_mutate_input_s6_4():
    t = np.arange(24).reshape((2, 3, 4))
    original = t.copy()
    transformations.transpose_flattened_array(t, [2, 3, 4], [1, 2, 0])
    np.testing.assert_array_equal(t, original)

# === Segment 7 ===
import numpy as np
import pytest
import cirq.linalg.transformations as transformations

def test_reflection_matrix_pow_identity_s7_1():
    m = np.diag([1.0, -1.0])
    result = transformations.reflection_matrix_pow(m, 1.0)
    np.testing.assert_allclose(result, m, atol=1e-08)

def test_reflection_matrix_pow_squared_is_identity_s7_2():
    m = np.diag([1.0, -1.0])
    result = transformations.reflection_matrix_pow(m, 2.0)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-08)

def test_reflection_matrix_pow_half_s7_3():
    m = np.diag([1.0, -1.0])
    result = transformations.reflection_matrix_pow(m, 0.5)
    np.testing.assert_allclose(result @ result, m, atol=1e-08)

def test_reflection_matrix_pow_complex_phase_s7_4():
    m = np.array([[1j, 0.0], [0.0, -1j]])
    result = transformations.reflection_matrix_pow(m, 1.0)
    np.testing.assert_allclose(result, m, atol=1e-08)

def test_reflection_matrix_pow_complex_phase_squared_s7_5():
    m = np.array([[1j, 0.0], [0.0, -1j]])
    result = transformations.reflection_matrix_pow(m, 2.0)
    np.testing.assert_allclose(result, -np.eye(2), atol=1e-08)

def test_reflection_matrix_pow_three_dimensional_s7_6():
    m = np.diag([1.0, 1.0, -1.0])
    result = transformations.reflection_matrix_pow(m, 1.0)
    np.testing.assert_allclose(result, m, atol=1e-08)

def test_reflection_matrix_pow_returns_ndarray_s7_7():
    m = np.diag([1.0, -1.0])
    result = transformations.reflection_matrix_pow(m, 1.5)
    assert isinstance(result, np.ndarray)
    assert result.shape == m.shape

# === Segment 8 ===
import numpy as np
import pytest
import cirq.linalg.transformations as transformations

def test_density_matrix_kronecker_product_basic_s8_1():
    t1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    t2 = np.array([[0.5, 0.5], [0.5, 0.5]])
    result = transformations.density_matrix_kronecker_product(t1, t2)
    assert result.shape == (2, 2, 2, 2)
    expected = np.kron(t1, t2).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(result, expected)

def test_density_matrix_kronecker_product_qubits_s8_2():
    t1 = np.array([[0.5, 0.5], [0.5, 0.5]])
    t2 = np.array([[1.0, 0.0], [0.0, 0.0]])
    result = transformations.density_matrix_kronecker_product(t1, t2)
    assert result.shape == (2, 2, 2, 2)
    np.testing.assert_allclose(result, np.kron(t1, t2).reshape(2, 2, 2, 2))

def test_density_matrix_kronecker_product_multidim_s8_3():
    t1 = np.arange(2 * 3 * 2 * 3, dtype=float).reshape(2, 3, 2, 3)
    t2 = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = transformations.density_matrix_kronecker_product(t1, t2)
    assert result.shape == (2, 3, 2, 2, 3, 2)
    t1_flat = t1.reshape(6, 6)
    t2_flat = t2.reshape(2, 2)
    expected = np.kron(t1_flat, t2_flat).reshape(2, 3, 2, 2, 3, 2)
    np.testing.assert_allclose(result, expected)

def test_density_matrix_kronecker_product_both_multidim_s8_4():
    t1 = np.arange(2 * 2 * 2 * 2, dtype=float).reshape(2, 2, 2, 2)
    t2 = np.arange(2 * 3 * 2 * 3, dtype=float).reshape(2, 3, 2, 3)
    result = transformations.density_matrix_kronecker_product(t1, t2)
    assert result.shape == (2, 2, 2, 3, 2, 2, 2, 3)
    t1_flat = t1.reshape(4, 4)
    t2_flat = t2.reshape(6, 6)
    expected = np.kron(t1_flat, t2_flat).reshape(2, 2, 2, 3, 2, 2, 2, 3)
    np.testing.assert_allclose(result, expected)

def test_density_matrix_kronecker_product_trace_preserved_s8_5():
    t1 = np.array([[0.7, 0.2], [0.2, 0.3]])
    t2 = np.array([[0.4, 0.1], [0.1, 0.6]])
    result = transformations.density_matrix_kronecker_product(t1, t2)
    assert result.shape == (2, 2, 2, 2)
    np.testing.assert_allclose(np.einsum('ijij->', result), 1.0)
    np.testing.assert_allclose(result, np.kron(t1, t2).reshape(2, 2, 2, 2))

# === Segment 9 ===
import numpy as np
import pytest
import cirq.linalg.transformations as transformations

def test_targeted_conjugate_about_default_conj_indices_s9_1():
    tensor = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.complex128).reshape(2, 2, 2, 2)
    target = np.eye(4, dtype=np.complex128).reshape(2, 2, 2, 2)
    result = transformations.targeted_conjugate_about(tensor, target, [0, 1])
    expected = np.eye(4, dtype=np.complex128).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_targeted_conjugate_about_explicit_conj_indices_s9_2():
    tensor = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.complex128).reshape(2, 2, 2, 2)
    target = np.eye(4, dtype=np.complex128).reshape(2, 2, 2, 2)
    result = transformations.targeted_conjugate_about(tensor, target, [0, 1], conj_indices=[2, 3])
    expected = np.eye(4, dtype=np.complex128).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_targeted_conjugate_about_with_buffer_and_out_s9_3():
    tensor = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.complex128).reshape(2, 2, 2, 2)
    target = np.eye(4, dtype=np.complex128).reshape(2, 2, 2, 2)
    buffer = np.empty_like(target)
    out = np.empty_like(target)
    result = transformations.targeted_conjugate_about(tensor, target, [0, 1], buffer=buffer, out=out)
    assert result is out
    expected = np.eye(4, dtype=np.complex128).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_targeted_conjugate_about_non_identity_s9_4():
    tensor = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.complex128).reshape(2, 2, 2, 2)
    target = np.array([[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 0], [0, 0, 0, 4]], dtype=np.complex128).reshape(2, 2, 2, 2)
    result = transformations.targeted_conjugate_about(tensor, target, [0, 1])
    a = tensor.reshape(4, 4)
    b = target.reshape(4, 4)
    expected = (a @ b @ a.conj().T).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(result, expected, atol=1e-08)

# === Segment 10 ===
import numpy as np
import pytest
import cirq

def test_to_special_returns_special_unitary_s10_1():
    u = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
    result = cirq.to_special(u)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(2), atol=1e-08)
    np.testing.assert_allclose(np.linalg.det(result), 1.0, atol=1e-08)

def test_to_special_identity_s10_2():
    u = np.eye(3, dtype=np.complex128)
    result = cirq.to_special(u)
    np.testing.assert_allclose(result, np.eye(3), atol=1e-08)
    np.testing.assert_allclose(np.linalg.det(result), 1.0, atol=1e-08)

def test_to_special_phase_removed_s10_3():
    u = np.eye(2, dtype=np.complex128) * np.exp(1j * 0.7)
    result = cirq.to_special(u)
    np.testing.assert_allclose(np.linalg.det(result), 1.0, atol=1e-08)
    expected = u * np.linalg.det(u) ** (-1 / len(u))
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_to_special_does_not_mutate_input_s10_4():
    u = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    original = u.copy()
    cirq.to_special(u)
    np.testing.assert_array_equal(u, original)

# === Segment 11 ===
import numpy as np
import pytest
from cirq.linalg.transformations import transpose_state_vector_to_axis_order

def test_transpose_state_vector_to_axis_order_basic_s11_1():
    t = np.arange(24).reshape(2, 3, 4)
    result = transpose_state_vector_to_axis_order(t, [2, 0, 1])
    expected = np.moveaxis(t, [2, 0, 1], range(3))
    np.testing.assert_array_equal(result, expected)
    assert result.shape == (4, 2, 3)

def test_transpose_state_vector_to_axis_order_identity_s11_2():
    t = np.arange(6).reshape(2, 3)
    result = transpose_state_vector_to_axis_order(t, [0, 1])
    np.testing.assert_array_equal(result, t)

def test_transpose_state_vector_to_axis_order_invalid_axes_s11_3():
    t = np.arange(24).reshape(2, 3, 4)
    with pytest.raises(AssertionError, match='All axes must be provided.'):
        transpose_state_vector_to_axis_order(t, [0, 1])
    with pytest.raises(AssertionError, match='All axes must be provided.'):
        transpose_state_vector_to_axis_order(t, [0, 1, 3])

# === Segment 12 ===
import numpy as np
import pytest
import cirq.linalg.transformations as transformations

def test_transpose_density_matrix_to_axis_order_basic_s12_1():
    a, b = (2, 3)
    t = np.arange(a * b * a * b).reshape(a, b, a, b)
    result = transformations.transpose_density_matrix_to_axis_order(t, [1, 0])
    expected = np.moveaxis(t, [1, 0, 3, 2], range(4))
    np.testing.assert_array_equal(result, expected)
    assert result.shape == (b, a, b, a)

def test_transpose_density_matrix_to_axis_order_identity_s12_2():
    a, b, c = (2, 3, 4)
    t = np.arange(a * b * c * a * b * c).reshape(a, b, c, a, b, c)
    result = transformations.transpose_density_matrix_to_axis_order(t, [0, 1, 2])
    np.testing.assert_array_equal(result, t)
    assert result.shape == t.shape

def test_transpose_density_matrix_to_axis_order_three_axes_s12_3():
    a, b, c = (2, 3, 4)
    t = np.arange(a * b * c * a * b * c).reshape(a, b, c, a, b, c)
    result = transformations.transpose_density_matrix_to_axis_order(t, [2, 1, 0])
    expected = np.moveaxis(t, [2, 1, 0, 5, 4, 3], range(6))
    np.testing.assert_array_equal(result, expected)
    assert result.shape == (c, b, a, c, b, a)

def test_transpose_density_matrix_to_axis_order_accepts_tuple_s12_4():
    a, b = (2, 3)
    t = np.arange(a * b * a * b).reshape(a, b, a, b)
    result = transformations.transpose_density_matrix_to_axis_order(t, (1, 0))
    expected = transformations.transpose_density_matrix_to_axis_order(t, [1, 0])
    np.testing.assert_array_equal(result, expected)

def test_transpose_density_matrix_to_axis_order_invalid_raises_s12_5():
    a, b = (2, 3)
    t = np.arange(a * b * a * b).reshape(a, b, a, b)
    with pytest.raises(AssertionError):
        transformations.transpose_density_matrix_to_axis_order(t, [0])

# === Segment 13 ===
import numpy as np
import cirq
from cirq.linalg.transformations import phase_delta

def test_phase_delta_returns_ratio_at_max_abs_cell_s13_1():
    u1 = np.array([[1.0, 0.0], [0.0, 1j]])
    u2 = u1 * np.exp(1j * 0.3)
    result = phase_delta(u1, u2)
    assert np.isclose(result, np.exp(1j * 0.3))
    assert np.allclose(u1 * result, u2)

def test_phase_delta_uses_largest_abs_cell_s13_2():
    u1 = np.array([[0.1, 0.0], [1.0, 0.0]])
    u2 = u1 * np.exp(1j * 0.7)
    result = phase_delta(u1, u2)
    assert np.isclose(result, np.exp(1j * 0.7))
    assert np.allclose(u1 * result, u2)

# === Segment 14 ===
import numpy as np
import pytest
from cirq.linalg.transformations import can_numpy_support_shape

def test_can_numpy_support_shape_valid_s14_1():
    assert can_numpy_support_shape((2, 3)) is True
    assert can_numpy_support_shape([1]) is True
    assert can_numpy_support_shape((0,)) is True

def test_can_numpy_support_shape_empty_s14_2():
    assert can_numpy_support_shape(()) is True
    assert can_numpy_support_shape([]) is True

def test_can_numpy_support_shape_negative_s14_3():
    assert can_numpy_support_shape((-1, 2)) is False
    assert can_numpy_support_shape((3, -5)) is False

def test_can_numpy_support_shape_too_many_dims_s14_4():
    too_many = (1,) * 100
    assert can_numpy_support_shape(too_many) is False

# === Segment 15 ===
import numpy as np
import pytest
from cirq.linalg.transformations import _build_from_slices, _BuildFromSlicesArgs, _SliceConfig

def test_build_from_slices_single_axis_sum_s15_1():
    """Sum all horizontal slices into the top slice along axis 1."""
    source = np.arange(27).reshape(3, 3, 3).astype(complex)
    out = np.empty_like(source)
    result = _build_from_slices([_BuildFromSlicesArgs((_SliceConfig(axis=1, source_index=0, target_index=2),), 1), _BuildFromSlicesArgs((_SliceConfig(axis=1, source_index=1, target_index=2),), 1), _BuildFromSlicesArgs((_SliceConfig(axis=1, source_index=2, target_index=2),), 1)], source, out)
    assert result is out
    expected = np.zeros_like(source)
    expected[:, 2, :] = source[:, 0, :] + source[:, 1, :] + source[:, 2, :]
    np.testing.assert_array_equal(out, expected)

def test_build_from_slices_multi_axis_intersection_s15_2():
    """Move the bottom-left edge to the top-right, leaving everything else zero."""
    source = np.arange(27).reshape(3, 3, 3).astype(complex)
    out = np.empty_like(source)
    result = _build_from_slices([_BuildFromSlicesArgs((_SliceConfig(axis=1, source_index=0, target_index=2), _SliceConfig(axis=2, source_index=0, target_index=2)), scale=1)], source, out)
    assert result is out
    expected = np.zeros_like(source)
    expected[:, 2, 2] = source[:, 0, 0]
    np.testing.assert_array_equal(out, expected)

def test_build_from_slices_scale_and_accumulation_s15_3():
    """Verify scale multiplication and accumulation into the same target."""
    source = np.arange(8).reshape(2, 2, 2).astype(complex)
    out = np.empty_like(source)
    result = _build_from_slices([_BuildFromSlicesArgs((_SliceConfig(axis=0, source_index=0, target_index=1),), 2), _BuildFromSlicesArgs((_SliceConfig(axis=0, source_index=1, target_index=1),), 3)], source, out)
    assert result is out
    expected = np.zeros_like(source)
    expected[1, :, :] = 2 * source[0, :, :] + 3 * source[1, :, :]
    np.testing.assert_array_equal(out, expected)

def test_build_from_slices_empty_args_zeros_out_s15_4():
    """With no args, the output should be entirely zeroed."""
    source = np.arange(27).reshape(3, 3, 3).astype(complex)
    out = np.full_like(source, 7)
    result = _build_from_slices([], source, out)
    assert result is out
    np.testing.assert_array_equal(out, np.zeros_like(source))

def test_build_from_slices_does_not_mutate_source_s15_5():
    """The source tensor must not be modified."""
    source = np.arange(27).reshape(3, 3, 3).astype(complex)
    source_copy = source.copy()
    out = np.empty_like(source)
    _build_from_slices([_BuildFromSlicesArgs((_SliceConfig(axis=0, source_index=1, target_index=0), _SliceConfig(axis=2, source_index=2, target_index=1)), scale=1j)], source, out)
    np.testing.assert_array_equal(source, source_copy)
