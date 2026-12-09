# Copyright 2024 The Cirq Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic unit tests for cirq.linalg.transformations."""

import numpy as np
import pytest

import cirq
from cirq.linalg import transformations as tr


# ---------------------------------------------------------------------------
# reflection_matrix_pow
# ---------------------------------------------------------------------------


def test_reflection_matrix_pow_identity():
    m = np.eye(2)
    np.testing.assert_allclose(tr.reflection_matrix_pow(m, 1), m, atol=1e-8)
    np.testing.assert_allclose(tr.reflection_matrix_pow(m, 0), m, atol=1e-8)


def test_reflection_matrix_pow_pauli_x():
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    # X**0.5 should square back to X.
    half = tr.reflection_matrix_pow(x, 0.5)
    np.testing.assert_allclose(half @ half, x, atol=1e-8)


def test_reflection_matrix_pow_pauli_z():
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    half = tr.reflection_matrix_pow(z, 0.5)
    np.testing.assert_allclose(half @ half, z, atol=1e-8)


def test_reflection_matrix_pow_integer_power():
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(tr.reflection_matrix_pow(x, 2), np.eye(2), atol=1e-8)
    np.testing.assert_allclose(tr.reflection_matrix_pow(x, 3), x, atol=1e-8)


# ---------------------------------------------------------------------------
# match_global_phase
# ---------------------------------------------------------------------------


def test_match_global_phase_different_shapes():
    a = np.eye(2)
    b = np.eye(3)
    a2, b2 = tr.match_global_phase(a, b)
    np.testing.assert_array_equal(a2, a)
    np.testing.assert_array_equal(b2, b)


def test_match_global_phase_empty():
    a = np.array([])
    b = np.array([])
    a2, b2 = tr.match_global_phase(a, b)
    assert a2.size == 0 and b2.size == 0


def test_match_global_phase_removes_phase():
    a = np.array([[1, 0], [0, 1]], dtype=complex)
    phase = np.exp(1j * 0.7)
    b = a * phase
    a2, b2 = tr.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2, atol=1e-8)


def test_match_global_phase_axis_aligned_real():
    a = np.array([[-1.0, 0.0]])
    b = np.array([[-1.0, 0.0]])
    a2, b2 = tr.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2)


def test_match_global_phase_axis_aligned_imag():
    a = np.array([[1j, 0.0]])
    b = np.array([[1j, 0.0]])
    a2, b2 = tr.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2)


# ---------------------------------------------------------------------------
# targeted_left_multiply
# ---------------------------------------------------------------------------


def test_targeted_left_multiply_single_qubit():
    op = cirq.unitary(cirq.X).reshape((2, 2))
    state = np.array([1, 0, 0, 0], dtype=complex).reshape((2, 2))
    result = tr.targeted_left_multiply(op, state, [0])
    expected = np.array([0, 0, 1, 0], dtype=complex).reshape((2, 2))
    np.testing.assert_allclose(result, expected)


def test_targeted_left_multiply_second_axis():
    op = cirq.unitary(cirq.X).reshape((2, 2))
    state = np.array([1, 0, 0, 0], dtype=complex).reshape((2, 2))
    result = tr.targeted_left_multiply(op, state, [1])
    expected = np.array([0, 1, 0, 0], dtype=complex).reshape((2, 2))
    np.testing.assert_allclose(result, expected)


def test_targeted_left_multiply_out_buffer():
    op = cirq.unitary(cirq.X).reshape((2, 2))
    state = np.array([1, 0, 0, 0], dtype=complex).reshape((2, 2))
    out = np.zeros_like(state)
    result = tr.targeted_left_multiply(op, state, [0], out=out)
    assert result is out


def test_targeted_left_multiply_out_is_right_target():
    op = cirq.unitary(cirq.X).reshape((2, 2))
    state = np.array([1, 0, 0, 0], dtype=complex).reshape((2, 2))
    with pytest.raises(ValueError, match='out is right_target or out is left_matrix'):
        tr.targeted_left_multiply(op, state, [0], out=state)


def test_targeted_left_multiply_out_is_left_matrix():
    op = cirq.unitary(cirq.X).reshape((2, 2))
    state = np.array([1, 0, 0, 0], dtype=complex).reshape((2, 2))
    with pytest.raises(ValueError, match='out is right_target or out is left_matrix'):
        tr.targeted_left_multiply(op, state, [0], out=op)


def test_targeted_left_multiply_two_qubit_gate():
    op = cirq.unitary(cirq.CNOT).reshape((2, 2, 2, 2))
    state = np.zeros((2, 2, 2, 2), dtype=complex)
    state[0, 0, 0, 0] = 1
    result = tr.targeted_left_multiply(op, state, [1, 3])
    expected = np.zeros_like(state)
    expected[0, 0, 0, 0] = 1
    np.testing.assert_allclose(result, expected)


# ---------------------------------------------------------------------------
# targeted_conjugate_about
# ---------------------------------------------------------------------------


def test_targeted_conjugate_about_identity():
    tensor = np.eye(2, dtype=complex)
    target = np.array([[1, 2], [3, 4]], dtype=complex)
    result = tr.targeted_conjugate_about(tensor, target, [0])
    np.testing.assert_allclose(result, target, atol=1e-8)


def test_targeted_conjugate_about_x():
    x = cirq.unitary(cirq.X)
    target = np.array([[1, 2], [3, 4]], dtype=complex)
    result = tr.targeted_conjugate_about(x, target, [0])
    expected = x @ target @ x.conj().T
    np.testing.assert_allclose(result, expected, atol=1e-8)


def test_targeted_conjugate_about_with_buffer():
    x = cirq.unitary(cirq.X)
    target = np.array([[1, 2], [3, 4]], dtype=complex)
    buffer = np.zeros_like(target)
    out = np.zeros_like(target)
    result = tr.targeted_conjugate_about(x, target, [0], buffer=buffer, out=out)
    assert result is out


def test_targeted_conjugate_about_explicit_conj_indices():
    x = cirq.unitary(cirq.X)
    target = np.array([[1, 2], [3, 4]], dtype=complex)
    result = tr.targeted_conjugate_about(x, target, [0], conj_indices=[1])
    expected = x @ target @ x.conj().T
    np.testing.assert_allclose(result, expected, atol=1e-8)


# ---------------------------------------------------------------------------
# apply_matrix_to_slices
# ---------------------------------------------------------------------------


def test_apply_matrix_to_slices_basic():
    target = np.array([1, 2, 3, 4], dtype=complex)
    matrix = cirq.unitary(cirq.X)
    result = tr.apply_matrix_to_slices(target, matrix, [1, 2])
    expected = np.array([1, 3, 2, 4], dtype=complex)
    np.testing.assert_allclose(result, expected)


def test_apply_matrix_to_slices_out_is_target():
    target = np.array([1, 2, 3, 4], dtype=complex)
    matrix = cirq.unitary(cirq.X)
    with pytest.raises(ValueError, match="Can't write output over the input."):
        tr.apply_matrix_to_slices(target, matrix, [1, 2], out=target)


def test_apply_matrix_to_slices_bad_matrix_shape():
    target = np.array([1, 2, 3, 4], dtype=complex)
    matrix = np.eye(3)
    with pytest.raises(ValueError, match='matrix.shape'):
        tr.apply_matrix_to_slices(target, matrix, [1, 2])


def test_apply_matrix_to_slices_out_buffer():
    target = np.array([1, 2, 3, 4], dtype=complex)
    matrix = cirq.unitary(cirq.X)
    out = np.zeros_like(target)
    result = tr.apply_matrix_to_slices(target, matrix, [1, 2], out=out)
    assert result is out
    np.testing.assert_allclose(out, np.array([1, 3, 2, 4], dtype=complex))


def test_apply_matrix_to_slices_multidim():
    target = np.arange(8, dtype=complex).reshape((2, 2, 2))
    matrix = cirq.unitary(cirq.X)
    result = tr.apply_matrix_to_slices(target, matrix, [(0, 0), (1, 1)])
    expected = np.copy(target)
    expected[0, 0], expected[1, 1] = target[1, 1], target[0, 0]
    np.testing.assert_allclose(result, expected)


# ---------------------------------------------------------------------------
# partial_trace
# ---------------------------------------------------------------------------


def test_partial_trace_keep_all():
    t = np.arange(16, dtype=complex).reshape((2, 2, 2, 2))
    result = tr.partial_trace(t, [0, 1])
    np.testing.assert_allclose(result, t)


def test_partial_trace_keep_none():
    t = np.arange(16, dtype=complex).reshape((2, 2, 2, 2))
    result = tr.partial_trace(t, [])
    assert result.shape == ()
    np.testing.assert_allclose(result, np.trace(t.reshape(4, 4)))


def test_partial_trace_keep_one():
    t = np.arange(16, dtype=complex).reshape((2, 2, 2, 2))
    result = tr.partial_trace(t, [0])
    assert result.shape == (2, 2)


def test_partial_trace_bad_shape():
    t = np.zeros((2, 3, 2, 2))
    with pytest.raises(ValueError, match='Tensors must have shape'):
        tr.partial_trace(t, [0])


def test_partial_trace_bad_indices():
    t = np.zeros((2, 2, 2, 2))
    with pytest.raises(ValueError, match='keep_indices were'):
        tr.partial_trace(t, [2])


# ---------------------------------------------------------------------------
# EntangledStateError
# ---------------------------------------------------------------------------


def test_entangled_state_error_is_value_error():
    assert issubclass(tr.EntangledStateError, ValueError)


# ---------------------------------------------------------------------------
# partial_trace_of_state_vector_as_mixture
# ---------------------------------------------------------------------------


def test_partial_trace_of_state_vector_as_mixture_pure():
    state = np.zeros(4, dtype=complex)
    state[0] = 1
    mixture = tr.partial_trace_of_state_vector_as_mixture(state, [0])
    assert len(mixture) == 1
    prob, vec = mixture[0]
    assert np.isclose(prob, 1.0)
    assert vec.shape == (2,)


def test_partial_trace_of_state_vector_as_mixture_entangled():
    state = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    mixture = tr.partial_trace_of_state_vector_as_mixture(state, [0])
    total = sum(p for p, _ in mixture)
    assert np.isclose(total, 1.0)


def test_partial_trace_of_state_vector_as_mixture_bad_size():
    state = np.zeros(3, dtype=complex)
    with pytest.raises(ValueError, match='Cannot infer underlying shape'):
        tr.partial_trace_of_state_vector_as_mixture(state, [0])


def test_partial_trace_of_state_vector_as_mixture_multidim():
    state = np.zeros((2, 2), dtype=complex)
    state[0, 0] = 1
    mixture = tr.partial_trace_of_state_vector_as_mixture(state, [0])
    assert len(mixture) == 1
    prob, vec = mixture[0]
    assert np.isclose(prob, 1.0)
    assert vec.shape == (2,)


# ---------------------------------------------------------------------------
# sub_state_vector
# ---------------------------------------------------------------------------


def test_sub_state_vector_product_state():
    state = np.zeros(4, dtype=complex)
    state[0] = 1
    result = tr.sub_state_vector(state, [0])
    assert result.shape == (2,)
    assert np.isclose(np.linalg.norm(result), 1)


def test_sub_state_vector_entangled_raises():
    state = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    with pytest.raises(tr.EntangledStateError):
        tr.sub_state_vector(state, [0])


def test_sub_state_vector_entangled_default():
    state = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    sentinel = np.array([9.0])
    result = tr.sub_state_vector(state, [0], default=sentinel)
    assert result is sentinel


def test_sub_state_vector_bad_size():
    state = np.zeros(3, dtype=complex)
    with pytest.raises(ValueError, match='does not represent a state over qubits'):
        tr.sub_state_vector(state, [0])


def test_sub_state_vector_bad_shape():
    state = np.zeros((4, 2), dtype=complex)
    state[0, 0] = 1
    with pytest.raises(ValueError, match='must be shaped like'):
        tr.sub_state_vector(state, [0])


def test_sub_state_vector_not_normalized():
    state = np.zeros(4, dtype=complex)
    state[0] = 2
    with pytest.raises(ValueError, match='must be normalized'):
        tr.sub_state_vector(state, [0])


def test_sub_state_vector_duplicate_indices():
    state = np.zeros(4, dtype=complex)
    state[0] = 1
    with pytest.raises(ValueError, match='must be unique'):
        tr.sub_state_vector(state, [0, 0])


def test_sub_state_vector_out_of_range():
    state = np.zeros(4, dtype=complex)
    state[0] = 1
    with pytest.raises(ValueError, match='invalid subset'):
        tr.sub_state_vector(state, [5])


def test_sub_state_vector_multidim_shape():
    state = np.zeros((2, 2), dtype=complex)
    state[0, 0] = 1
    result = tr.sub_state_vector(state, [0])
    assert result.shape == (2,)


# ---------------------------------------------------------------------------
# to_special
# ---------------------------------------------------------------------------


def test_to_special_determinant_one():
    u = cirq.unitary(cirq.X)
    s = tr.to_special(u)
    assert np.isclose(np.linalg.det(s), 1.0)


def test_to_special_already_special():
    u = cirq.unitary(cirq.S)
    s = tr.to_special(u)
    assert np.isclose(np.linalg.det(s), 1.0)
    # S has det i, so to_special multiplies by i**(-1/2).
    np.testing.assert_allclose(s @ s.conj().T, np.eye(2), atol=1e-8)


def test_to_special_phase_removed():
    u = cirq.unitary(cirq.X)
    s = tr.to_special(u * np.exp(1j * 0.3))
    assert np.isclose(np.linalg.det(s), 1.0)


# ---------------------------------------------------------------------------
# state_vector_kronecker_product
# ---------------------------------------------------------------------------


def test_state_vector_kronecker_product():
    t1 = np.array([1, 2], dtype=complex)
    t2 = np.array([3, 4], dtype=complex)
    result = tr.state_vector_kronecker_product(t1, t2)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result.reshape(-1), np.kron(t1, t2))


def test_state_vector_kronecker_product_shape():
    t1 = np.zeros((2, 2))
    t2 = np.zeros((2, 2, 2))
    result = tr.state_vector_kronecker_product(t1, t2)
    assert result.shape == (2, 2, 2, 2, 2)


# ---------------------------------------------------------------------------
# density_matrix_kronecker_product
# ---------------------------------------------------------------------------


def test_density_matrix_kronecker_product():
    t1 = np.eye(2, dtype=complex)
    t2 = np.eye(2, dtype=complex)
    result = tr.density_matrix_kronecker_product(t1, t2)
    assert result.shape == (2, 2, 2, 2)
    np.testing.assert_allclose(result.reshape(4, 4), np.kron(t1, t2))


def test_density_matrix_kronecker_product_roundtrip():
    t1 = np.arange(4, dtype=complex).reshape((2, 2))
    t2 = np.arange(4, dtype=complex).reshape((2, 2))
    result = tr.density_matrix_kronecker_product(t1, t2)
    assert result.shape == (2, 2, 2, 2)


# ---------------------------------------------------------------------------
# factor_state_vector
# ---------------------------------------------------------------------------


def test_factor_state_vector_product():
    a = np.array([1, 0], dtype=complex)
    b = np.array([0, 1], dtype=complex)
    t = tr.state_vector_kronecker_product(a, b)
    extracted, remainder = tr.factor_state_vector(t, [0])
    np.testing.assert_allclose(np.abs(extracted), np.abs(a), atol=1e-8)
    np.testing.assert_allclose(np.abs(remainder), np.abs(b), atol=1e-8)


def test_factor_state_vector_entangled():
    t = np.array([1, 0, 0, 1], dtype=complex).reshape((2, 2)) / np.sqrt(2)
    with pytest.raises(tr.EntangledStateError):
        tr.factor_state_vector(t, [0])


def test_factor_state_vector_no_validate():
    t = np.array([1, 0, 0, 1], dtype=complex).reshape((2, 2)) / np.sqrt(2)
    extracted, remainder = tr.factor_state_vector(t, [0], validate=False)
    assert extracted.shape == (2,)
    assert remainder.shape == (2,)


def test_factor_state_vector_unnormalized():
    t = np.array([2, 0, 0, 0], dtype=complex).reshape((2, 2))
    with pytest.raises(ValueError, match='must be normalized'):
        tr.factor_state_vector(t, [0])


# ---------------------------------------------------------------------------
# factor_density_matrix
# ---------------------------------------------------------------------------


def test_factor_density_matrix_product():
    a = np.array([1, 0], dtype=complex)
    b = np.array([0, 1], dtype=complex)
    rho_a = np.outer(a, a.conj())
    rho_b = np.outer(b, b.conj())
    t = tr.density_matrix_kronecker_product(rho_a, rho_b)
    extracted, remainder = tr.factor_density_matrix(t, [0])
    np.testing.assert_allclose(extracted, rho_a, atol=1e-8)
    np.testing.assert_allclose(remainder, rho_b, atol=1e-8)


def test_factor_density_matrix_bad():
    t = np.eye(4, dtype=complex).reshape((2, 2, 2, 2))
    with pytest.raises(ValueError, match='cannot be factored'):
        tr.factor_density_matrix(t, [0])


def test_factor_density_matrix_no_validate():
    t = np.eye(4, dtype=complex).reshape((2, 2, 2, 2))
    extracted, remainder = tr.factor_density_matrix(t, [0], validate=False)
    assert extracted.shape == (2, 2)
    assert remainder.shape == (2, 2)


# ---------------------------------------------------------------------------
# transpose_state_vector_to_axis_order
# ---------------------------------------------------------------------------


def test_transpose_state_vector_to_axis_order():
    t = np.arange(8).reshape((2, 2, 2))
    result = tr.transpose_state_vector_to_axis_order(t, [2, 1, 0])
    np.testing.assert_array_equal(result, np.transpose(t, [2, 1, 0]))


def test_transpose_state_vector_to_axis_order_assert():
    t = np.arange(8).reshape((2, 2, 2))
    with pytest.raises(AssertionError):
        tr.transpose_state_vector_to_axis_order(t, [0, 1])


# ---------------------------------------------------------------------------
# transpose_density_matrix_to_axis_order
# ---------------------------------------------------------------------------


def test_transpose_density_matrix_to_axis_order():
    t = np.arange(16).reshape((2, 2, 2, 2))
    result = tr.transpose_density_matrix_to_axis_order(t, [1, 0])
    expected = np.transpose(t, [1, 0, 3, 2])
    np.testing.assert_array_equal(result, expected)


# ---------------------------------------------------------------------------
# transpose_flattened_array
# ---------------------------------------------------------------------------


def test_transpose_flattened_array():
    t = np.arange(8)
    result = tr.transpose_flattened_array(t, [2, 2, 2], [2, 1, 0])
    expected = np.transpose(t.reshape(2, 2, 2), [2, 1, 0]).reshape(-1)
    np.testing.assert_array_equal(result, expected)


def test_transpose_flattened_array_identity():
    t = np.arange(6)
    result = tr.transpose_flattened_array(t, [2, 3], [0, 1])
    np.testing.assert_array_equal(result, t)


def test_transpose_flattened_array_nonflat_input():
    t = np.arange(8).reshape((2, 2, 2))
    result = tr.transpose_flattened_array(t, [2, 2, 2], [1, 0, 2])
    expected = np.transpose(t, [1, 0, 2]).reshape(-1)
    np.testing.assert_array_equal(result, expected)


# ---------------------------------------------------------------------------
# can_numpy_support_shape
# ---------------------------------------------------------------------------


def test_can_numpy_support_shape_ok():
    assert tr.can_numpy_support_shape([2, 3, 4])


def test_can_numpy_support_shape_negative():
    assert not tr.can_numpy_support_shape([2, -1])


def test_can_numpy_support_shape_empty():
    assert tr.can_numpy_support_shape([])


# ---------------------------------------------------------------------------
# phase_delta
# ---------------------------------------------------------------------------


def test_phase_delta_identity():
    u = cirq.unitary(cirq.X)
    assert np.isclose(tr.phase_delta(u, u), 1.0)


def test_phase_delta_phase():
    u = cirq.unitary(cirq.X)
    phase = np.exp(1j * 0.5)
    assert np.isclose(tr.phase_delta(u, u * phase), phase)


# ---------------------------------------------------------------------------
# _build_from_slices (private but exercised)
# ---------------------------------------------------------------------------


def test_build_from_slices_single():
    source = np.arange(27, dtype=complex).reshape((3, 3, 3))
    out = np.zeros_like(source)
    args = [
        tr._BuildFromSlicesArgs((tr._SliceConfig(axis=1, source_index=i, target_index=2),), 1)
        for i in range(3)
    ]
    result = tr._build_from_slices(args, source, out)
    assert result is out
    expected = np.zeros_like(source)
    expected[:, 2, :] = source.sum(axis=1)
    np.testing.assert_allclose(result, expected)


def test_build_from_slices_scale():
    source = np.arange(27, dtype=complex).reshape((3, 3, 3))
    out = np.zeros_like(source)
    args = [tr._BuildFromSlicesArgs((tr._SliceConfig(axis=0, source_index=0, target_index=1),), 2)]
    result = tr._build_from_slices(args, source, out)
    expected = np.zeros_like(source)
    expected[1] = 2 * source[0]
    np.testing.assert_allclose(result, expected)


# ---------------------------------------------------------------------------
# Additional edge cases and stronger invariants
# ---------------------------------------------------------------------------


def test_reflection_matrix_pow_arbitrary_reflection():
    # A reflection with eigenvalues +1 and -1 along arbitrary axes.
    theta = 0.3
    v = np.array([np.cos(theta), np.sin(theta)], dtype=complex)
    m = np.outer(v, v.conj()) - np.outer(np.array([-v[1], v[0]]), np.array([-v[1], v[0]]).conj())
    half = tr.reflection_matrix_pow(m, 0.5)
    np.testing.assert_allclose(half @ half, m, atol=1e-8)


def test_reflection_matrix_pow_returns_ndarray():
    m = np.eye(2)
    assert isinstance(tr.reflection_matrix_pow(m, 0.5), np.ndarray)


def test_match_global_phase_returns_copies_for_mismatch():
    a = np.eye(2)
    b = np.eye(3)
    a2, b2 = tr.match_global_phase(a, b)
    assert a2 is not a
    assert b2 is not b


def test_match_global_phase_preserves_relative_phase():
    a = np.array([[1, 2j], [3, 4]], dtype=complex)
    phase = np.exp(1j * 1.234)
    b = a * phase
    a2, b2 = tr.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2, atol=1e-8)
    # The relative phase between a and b is preserved.
    np.testing.assert_allclose(a2, a * (b2[0, 0] / a[0, 0]) if a[0, 0] else a2, atol=1e-8)


def test_targeted_left_multiply_matches_manual():
    op = cirq.unitary(cirq.CNOT).reshape((2, 2, 2, 2))
    rng = np.random.RandomState(1234)
    state = rng.randn(2, 2, 2, 2) + 1j * rng.randn(2, 2, 2, 2)
    result = tr.targeted_left_multiply(op, state, [0, 1])
    # Manual: reshape to (4,4), apply op as (4,4) matrix on the left.
    manual = (op.reshape(4, 4) @ state.reshape(4, 4)).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(result, manual, atol=1e-8)


def test_targeted_left_multiply_does_not_modify_input():
    op = cirq.unitary(cirq.X).reshape((2, 2))
    state = np.array([1, 0, 0, 0], dtype=complex).reshape((2, 2))
    original = state.copy()
    tr.targeted_left_multiply(op, state, [0])
    np.testing.assert_array_equal(state, original)


def test_targeted_conjugate_about_preserves_trace():
    x = cirq.unitary(cirq.H)
    target = np.array([[1, 2], [3, 4]], dtype=complex)
    result = tr.targeted_conjugate_about(x, target, [0])
    assert np.isclose(np.trace(result), np.trace(target))


def test_targeted_conjugate_about_hermitian_preserved():
    x = cirq.unitary(cirq.H)
    target = np.array([[1, 2j], [-2j, 3]], dtype=complex)
    assert np.allclose(target, target.conj().T)
    result = tr.targeted_conjugate_about(x, target, [0])
    np.testing.assert_allclose(result, result.conj().T, atol=1e-8)


def test_apply_matrix_to_slices_identity():
    target = np.arange(4, dtype=complex)
    result = tr.apply_matrix_to_slices(target, np.eye(2), [0, 1])
    np.testing.assert_allclose(result, target)


def test_apply_matrix_to_slices_does_not_modify_input():
    target = np.array([1, 2, 3, 4], dtype=complex)
    original = target.copy()
    tr.apply_matrix_to_slices(target, cirq.unitary(cirq.X), [1, 2])
    np.testing.assert_array_equal(target, original)


def test_apply_matrix_to_slices_returns_new_array_by_default():
    target = np.array([1, 2, 3, 4], dtype=complex)
    result = tr.apply_matrix_to_slices(target, cirq.unitary(cirq.X), [1, 2])
    assert result is not target


def test_partial_trace_identity_is_scaled_identity():
    t = np.eye(4, dtype=complex).reshape((2, 2, 2, 2))
    result = tr.partial_trace(t, [0])
    # Tracing out the second qubit of the 4x4 identity gives 2 * I.
    np.testing.assert_allclose(result, 2 * np.eye(2), atol=1e-8)


def test_partial_trace_bell_state():
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(bell, bell.conj()).reshape((2, 2, 2, 2))
    reduced = tr.partial_trace(rho, [0])
    np.testing.assert_allclose(reduced, np.eye(2) / 2, atol=1e-8)


def test_partial_trace_of_state_vector_as_mixture_bell_probs():
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    mixture = tr.partial_trace_of_state_vector_as_mixture(bell, [0])
    probs = sorted(p for p, _ in mixture)
    np.testing.assert_allclose(probs, [0.5, 0.5], atol=1e-8)
    for _, vec in mixture:
        assert np.isclose(np.linalg.norm(vec), 1.0)


def test_partial_trace_of_state_vector_as_mixture_keep_both():
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    mixture = tr.partial_trace_of_state_vector_as_mixture(bell, [0, 1])
    assert len(mixture) == 1
    prob, vec = mixture[0]
    assert np.isclose(prob, 1.0)
    assert vec.shape == (4,)


def test_sub_state_vector_returns_normalized():
    np.random.seed(42)
    a = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    b = np.array([1, -1], dtype=complex) / np.sqrt(2)
    state = tr.state_vector_kronecker_product(a, b).reshape(-1)
    result = tr.sub_state_vector(state, [0])
    assert np.isclose(np.linalg.norm(result), 1.0)
    # Up to global phase, result should match a.
    overlap = abs(np.vdot(result, a))
    assert np.isclose(overlap, 1.0, atol=1e-6)


def test_sub_state_vector_keep_second_qubit():
    np.random.seed(7)
    a = np.array([1, 0], dtype=complex)
    b = np.array([0, 1], dtype=complex)
    state = tr.state_vector_kronecker_product(a, b).reshape(-1)
    result = tr.sub_state_vector(state, [1])
    assert np.isclose(abs(np.vdot(result, b)), 1.0, atol=1e-6)


def test_sub_state_vector_default_none():
    state = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    result = tr.sub_state_vector(state, [0], default=None)
    assert result is None


def test_to_special_unitary_preserved():
    u = cirq.unitary(cirq.H)
    s = tr.to_special(u)
    np.testing.assert_allclose(s @ s.conj().T, np.eye(2), atol=1e-8)
    assert np.isclose(np.linalg.det(s), 1.0)


def test_to_special_1x1():
    result = tr.to_special(np.array([[1j]]))
    np.testing.assert_allclose(result, np.array([[1.0 + 0j]]), atol=1e-8)


def test_state_vector_kronecker_product_roundtrip_factor():
    a = np.array([1, 2, 3, 4], dtype=complex)
    a = a / np.linalg.norm(a)
    b = np.array([1, -1], dtype=complex) / np.sqrt(2)
    t = tr.state_vector_kronecker_product(a, b)
    extracted, remainder = tr.factor_state_vector(t, [0])
    assert np.isclose(abs(np.vdot(extracted, a)), 1.0, atol=1e-8)
    assert np.isclose(abs(np.vdot(remainder, b)), 1.0, atol=1e-8)


def test_density_matrix_kronecker_product_axis_order():
    t1 = np.arange(16, dtype=complex).reshape((2, 2, 2, 2))
    t2 = np.arange(16, dtype=complex).reshape((2, 2, 2, 2))
    result = tr.density_matrix_kronecker_product(t1, t2)
    assert result.shape == (2, 2, 2, 2, 2, 2, 2, 2)


def test_factor_state_vector_axes_order():
    a = np.array([1, 0], dtype=complex)
    b = np.array([0, 1], dtype=complex)
    c = np.array([1, 1], dtype=complex) / np.sqrt(2)
    t = tr.state_vector_kronecker_product(tr.state_vector_kronecker_product(a, b), c)
    extracted, remainder = tr.factor_state_vector(t, [1])
    assert np.isclose(abs(np.vdot(extracted, b)), 1.0, atol=1e-8)


def test_factor_density_matrix_axes_order():
    a = np.array([1, 0], dtype=complex)
    b = np.array([0, 1], dtype=complex)
    rho_a = np.outer(a, a.conj())
    rho_b = np.outer(b, b.conj())
    t = tr.density_matrix_kronecker_product(rho_a, rho_b)
    extracted, remainder = tr.factor_density_matrix(t, [1])
    np.testing.assert_allclose(extracted, rho_b, atol=1e-8)
    np.testing.assert_allclose(remainder, rho_a, atol=1e-8)


def test_transpose_state_vector_roundtrip():
    t = np.arange(8).reshape((2, 2, 2))
    perm = [2, 0, 1]
    result = tr.transpose_state_vector_to_axis_order(t, perm)
    back = tr.transpose_state_vector_to_axis_order(result, np.argsort(perm))
    np.testing.assert_array_equal(back, t)


def test_transpose_density_matrix_roundtrip():
    t = np.arange(16).reshape((2, 2, 2, 2))
    result = tr.transpose_density_matrix_to_axis_order(t, [1, 0])
    back = tr.transpose_density_matrix_to_axis_order(result, [1, 0])
    np.testing.assert_array_equal(back, t)


def test_transpose_flattened_array_matches_numpy():
    rng = np.random.RandomState(99)
    shape = [2, 3, 4]
    t = rng.randn(int(np.prod(shape)))
    for axes in ([0, 1, 2], [2, 1, 0], [1, 2, 0], [2, 0, 1]):
        result = tr.transpose_flattened_array(t, shape, axes)
        expected = np.transpose(t.reshape(shape), axes).reshape(-1)
        np.testing.assert_array_equal(result, expected)


def test_can_numpy_support_shape_too_many_dims():
    assert not tr.can_numpy_support_shape([1] * 100)


def test_can_numpy_support_shape_zero():
    assert tr.can_numpy_support_shape([0, 3])


def test_phase_delta_returns_complex():
    u = cirq.unitary(cirq.X)
    assert isinstance(tr.phase_delta(u, u), complex)


def test_phase_delta_arbitrary_phase():
    u = cirq.unitary(cirq.H)
    phase = np.exp(1j * 2.1)
    delta = tr.phase_delta(u, u * phase)
    np.testing.assert_allclose(delta, phase, atol=1e-8)


def test_volumes():
    assert tr._volumes([2, 3, 4]) == [12, 4, 1]
    assert tr._volumes([]) == []
    assert tr._volumes([5]) == [1]


def test_coordinates_and_index_roundtrip():
    volume = tr._volumes([2, 3, 4])
    for idx in range(24):
        coords = tr._coordinates_from_index(idx, volume)
        assert tr._index_from_coordinates(coords, volume) == idx


def test_build_from_slices_intersection():
    source = np.arange(27, dtype=complex).reshape((3, 3, 3))
    out = np.zeros_like(source)
    args = [
        tr._BuildFromSlicesArgs(
            (
                tr._SliceConfig(axis=1, source_index=0, target_index=2),
                tr._SliceConfig(axis=2, source_index=0, target_index=2),
            ),
            scale=1,
        )
    ]
    result = tr._build_from_slices(args, source, out)
    expected = np.zeros_like(source)
    expected[:, 2, 2] = source[:, 0, 0]
    np.testing.assert_allclose(result, expected)


def test_build_from_slices_zeros_out():
    source = np.ones((3, 3, 3), dtype=complex)
    out = np.full((3, 3, 3), 7.0, dtype=complex)
    result = tr._build_from_slices([], source, out)
    np.testing.assert_allclose(result, np.zeros_like(source))


def test_factor_state_vector_entangled_unnormalized_raises_value_error():
    t = np.array([1, 0, 0, 1], dtype=complex).reshape((2, 2))
    with pytest.raises(ValueError, match='must be normalized'):
        tr.factor_state_vector(t, [0])


def test_factor_state_vector_returns_normalized_parts():
    a = np.array([1, 2j], dtype=complex)
    a = a / np.linalg.norm(a)
    b = np.array([3, -1], dtype=complex)
    b = b / np.linalg.norm(b)
    t = tr.state_vector_kronecker_product(a, b)
    extracted, remainder = tr.factor_state_vector(t, [0])
    assert np.isclose(np.linalg.norm(extracted), 1.0)
    assert np.isclose(np.linalg.norm(remainder), 1.0)


def test_sub_state_vector_default_string():
    state = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    assert tr.sub_state_vector(state, [0], default="X") == "X"


def test_sub_state_vector_atol_loose():
    # A nearly-pure state should factor with a loose tolerance.
    state = np.array([1, 0, 0, 1e-9], dtype=complex)
    state = state / np.linalg.norm(state)
    result = tr.sub_state_vector(state, [0], atol=1e-6)
    assert result.shape == (2,)


def test_partial_trace_of_state_vector_as_mixture_returns_tuple():
    state = np.zeros(4, dtype=complex)
    state[0] = 1
    mixture = tr.partial_trace_of_state_vector_as_mixture(state, [0])
    assert isinstance(mixture, tuple)
    assert all(isinstance(p, float) for p, _ in mixture)


def test_targeted_left_multiply_three_qubit():
    op = cirq.unitary(cirq.CCX).reshape((2, 2, 2, 2, 2, 2))
    state = np.zeros((2, 2, 2, 2, 2, 2), dtype=complex)
    state[1, 1, 0, 0, 0, 0] = 1
    result = tr.targeted_left_multiply(op, state, [0, 1, 2])
    expected = np.zeros_like(state)
    expected[1, 1, 1, 0, 0, 0] = 1
    np.testing.assert_allclose(result, expected, atol=1e-8)


def test_apply_matrix_to_slices_swap():
    target = np.array([1, 2, 3, 4], dtype=complex)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    result = tr.apply_matrix_to_slices(target, swap, [0, 1, 2, 3])
    np.testing.assert_allclose(result, np.array([1, 3, 2, 4], dtype=complex))


def test_match_global_phase_single_element():
    a = np.array([2.0 + 0j])
    b = np.array([2.0j])
    a2, b2 = tr.match_global_phase(a, b)
    np.testing.assert_allclose(a2, b2, atol=1e-8)
