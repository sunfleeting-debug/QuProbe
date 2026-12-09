# Copyright 2024
# Comprehensive pytest suite for cirq.linalg.transformations.
"""Deterministic unit tests for the installed ``cirq.linalg.transformations`` module.

These tests always import from the real installed package, never from
``target_source_readonly``.
"""

from __future__ import annotations

import numpy as np
import pytest

import cirq
from cirq.linalg import transformations as tr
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
    _BuildFromSlicesArgs,
    _SliceConfig,
    _build_from_slices,
    _can_numpy_support_dims,
    _coordinates_from_index,
    _index_from_coordinates,
    _volumes,
)


@pytest.fixture(autouse=True)
def _fixed_seed():
    np.random.seed(1234)
    yield
    np.random.seed(1234)


def _reference_targeted_left_multiply(left, right, axes):
    """Independent reference: move axes to front, matmul, move back."""
    k = len(axes)
    moved = np.moveaxis(right, axes, range(k))
    sh = moved.shape
    dim = int(np.prod(sh[:k]))
    flat = moved.reshape(dim, -1)
    res = (left.reshape(dim, dim) @ flat).reshape(sh)
    return np.moveaxis(res, range(k), axes)


# ---------------------------------------------------------------------------
# Module-level sentinels
# ---------------------------------------------------------------------------
def test_raise_value_error_if_not_provided_sentinel():
    assert isinstance(RaiseValueErrorIfNotProvided, np.ndarray)
    assert RaiseValueErrorIfNotProvided.size == 0


# ---------------------------------------------------------------------------
# reflection_matrix_pow
# ---------------------------------------------------------------------------
class TestReflectionMatrixPow:
    def test_exponent_one_identity_op(self):
        r = cirq.unitary(cirq.X)
        np.testing.assert_allclose(reflection_matrix_pow(r, 1), r, atol=1e-12)

    def test_exponent_zero_is_identity(self):
        r = cirq.unitary(cirq.X)
        np.testing.assert_allclose(reflection_matrix_pow(r, 0), np.eye(2), atol=1e-12)

    def test_exponent_two_is_identity(self):
        r = cirq.unitary(cirq.X)
        np.testing.assert_allclose(reflection_matrix_pow(r, 2), np.eye(2), atol=1e-12)

    @pytest.mark.parametrize("t", [0.0, 0.25, 0.5, 0.75, 1.0, 1.5])
    def test_matches_cirq_fractional_power(self, t):
        r = cirq.unitary(cirq.X)
        got = reflection_matrix_pow(r, t)
        expected = cirq.unitary(cirq.X**t)
        np.testing.assert_allclose(got, expected, atol=1e-12)

    def test_half_then_half_is_original(self):
        r = cirq.unitary(cirq.X)
        half = reflection_matrix_pow(r, 0.5)
        np.testing.assert_allclose(half @ half, r, atol=1e-12)

    def test_result_is_unitary(self):
        r = cirq.unitary(cirq.X)
        for t in (0.3, 0.7, 1.4, -0.5):
            m = reflection_matrix_pow(r, t)
            assert m.shape == r.shape
            np.testing.assert_allclose(m @ m.conj().T, np.eye(2), atol=1e-12)


# ---------------------------------------------------------------------------
# match_global_phase
# ---------------------------------------------------------------------------
class TestMatchGlobalPhase:
    def test_different_shapes_returns_copies(self):
        a = np.array([[1.0, 2.0]])
        b = np.array([1.0, 2.0])
        ra, rb = match_global_phase(a, b)
        assert ra is not a
        assert rb is not b
        np.testing.assert_allclose(ra, a)
        np.testing.assert_allclose(rb, b)

    def test_empty_returns_copies(self):
        a = np.array([])
        b = np.array([])
        ra, rb = match_global_phase(a, b)
        assert ra is not a
        assert ra.size == 0

    def test_phase_related_matrices_become_equal(self):
        a = np.array([[1, 1j], [-1j, 2]], dtype=complex)
        phase = np.exp(0.7j)
        b = a * phase
        ra, rb = match_global_phase(a, b)
        np.testing.assert_allclose(ra, rb, atol=1e-12)

    def test_largest_entry_becomes_positive_real(self):
        a = np.array([[1.0, 2.0], [3.0, 4.0]])
        b = a * np.exp(1.1j)
        ra, rb = match_global_phase(a, b)
        k = max(np.ndindex(*a.shape), key=lambda t: abs(b[t]))
        assert ra[k].imag == pytest.approx(0.0, abs=1e-12)
        assert rb[k].imag == pytest.approx(0.0, abs=1e-12)
        assert ra[k].real >= 0
        assert rb[k].real >= 0

    def test_axis_aligned_real_path(self):
        # Pure real values exercise the ``i == 0`` branch.
        a = np.array([[-5.0, 0.0]])
        b = np.array([[-5.0, 0.0]])
        ra, rb = match_global_phase(a, b)
        np.testing.assert_allclose(ra, [[5.0, 0.0]])
        np.testing.assert_allclose(rb, [[5.0, 0.0]])

    def test_axis_aligned_imaginary_path(self):
        # Pure imaginary values exercise the ``r == 0`` branch.
        a = np.array([[0.0, 3j]])
        b = np.array([[0.0, 3j]])
        ra, rb = match_global_phase(a, b)
        # Largest entry is at index 1 and is phased to a positive real.
        assert ra[0, 1].real > 0
        assert ra[0, 1].imag == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# targeted_left_multiply
# ---------------------------------------------------------------------------
class TestTargetedLeftMultiply:
    def test_out_is_right_target_raises(self):
        x = np.eye(2)
        target = np.eye(2)
        with pytest.raises(ValueError):
            targeted_left_multiply(x, target, [0], out=target)

    def test_out_is_left_matrix_raises(self):
        left = np.eye(2)
        target = np.eye(2)
        with pytest.raises(ValueError):
            targeted_left_multiply(left, target, [0], out=left)

    def test_single_axis_state_vector(self):
        state = np.arange(8).reshape(2, 2, 2).astype(complex)
        x = cirq.unitary(cirq.X)
        got = targeted_left_multiply(x, state, [1])
        expected = np.einsum("ab,ibj->iaj", x, state)
        np.testing.assert_allclose(got, expected)

    def test_two_axis_operation(self):
        state = (np.arange(16) + 1j * np.arange(16)[::-1]).reshape(2, 2, 2, 2)
        cnot = cirq.unitary(cirq.CNOT).reshape(2, 2, 2, 2)
        got = targeted_left_multiply(cnot, state, [0, 2])
        expected = _reference_targeted_left_multiply(cnot, state, [0, 2])
        np.testing.assert_allclose(got, expected)

    def test_default_identity_matrix_leaves_target_unchanged(self):
        target = np.arange(4).reshape(2, 2).astype(complex)
        got = targeted_left_multiply(np.eye(2), target, [0])
        np.testing.assert_allclose(got, target)

    def test_out_buffer_is_used_and_returned(self):
        state = np.arange(8).reshape(2, 2, 2).astype(complex)
        out = np.zeros_like(state)
        got = targeted_left_multiply(cirq.unitary(cirq.X), state, [1], out=out)
        assert got is out

    def test_matrix_target(self):
        old = np.arange(4).reshape(2, 2).astype(complex)
        x = cirq.unitary(cirq.X)
        got = targeted_left_multiply(x, old, [1])
        expected = np.einsum("ab,ca->cb", x, old)
        np.testing.assert_allclose(got, expected)


# ---------------------------------------------------------------------------
# _build_from_slices / dataclasses
# ---------------------------------------------------------------------------
class TestBuildFromSlices:
    def test_dataclass_fields(self):
        c = _SliceConfig(axis=1, source_index=0, target_index=2)
        assert (c.axis, c.source_index, c.target_index) == (1, 0, 2)
        a = _BuildFromSlicesArgs(slices=(c,), scale=1)
        assert a.slices == (c,)
        assert a.scale == 1

    def test_sum_slices_into_top(self):
        source = np.arange(27).reshape(3, 3, 3).astype(complex)
        out = np.zeros_like(source)
        args = [
            _BuildFromSlicesArgs((_SliceConfig(1, 0, 2),), 1),
            _BuildFromSlicesArgs((_SliceConfig(1, 1, 2),), 1),
            _BuildFromSlicesArgs((_SliceConfig(1, 2, 2),), 1),
        ]
        got = _build_from_slices(args, source, out)
        assert got is out
        expected = np.zeros_like(source)
        expected[:, 2, :] = source[:, 0, :] + source[:, 1, :] + source[:, 2, :]
        np.testing.assert_allclose(got, expected)

    def test_intersection_moves_edge(self):
        source = np.arange(27).reshape(3, 3, 3).astype(complex)
        out = np.zeros_like(source)
        args = [
            _BuildFromSlicesArgs(
                (_SliceConfig(1, 0, 2), _SliceConfig(2, 0, 2)),
                scale=1,
            )
        ]
        _build_from_slices(args, source, out)
        expected = np.zeros_like(source)
        expected[:, 2, 2] = source[:, 0, 0]
        np.testing.assert_allclose(out, expected)

    def test_scale_is_applied(self):
        source = np.arange(8).reshape(2, 2, 2).astype(complex)
        out = np.zeros_like(source)
        args = [_BuildFromSlicesArgs((_SliceConfig(0, 1, 0),), scale=2j)]
        _build_from_slices(args, source, out)
        expected = np.zeros_like(source)
        expected[0, :, :] = 2j * source[1, :, :]
        np.testing.assert_allclose(out, expected)


# ---------------------------------------------------------------------------
# targeted_conjugate_about
# ---------------------------------------------------------------------------
class TestTargetedConjugateAbout:
    def test_conjugate_about_matrix(self):
        tensor = np.array([[1, 1j], [2, 0]], dtype=complex)
        target = np.array([[1, 0], [0, -1]], dtype=complex)
        got = targeted_conjugate_about(tensor, target, [0])
        expected = tensor @ target @ tensor.conj().T
        np.testing.assert_allclose(got, expected, atol=1e-12)

    def test_identity_conjugation_returns_target(self):
        target = np.array([[1, 2], [3, 4]], dtype=complex)
        got = targeted_conjugate_about(np.eye(2, dtype=complex), target, [0])
        np.testing.assert_allclose(got, target, atol=1e-12)

    def test_explicit_conj_indices(self):
        tensor = np.array([[1, 1j], [2, 0]], dtype=complex)
        target = np.array([[1, 0], [0, -1]], dtype=complex)
        got = targeted_conjugate_about(tensor, target, [0], conj_indices=[1])
        expected = tensor @ target @ tensor.conj().T
        np.testing.assert_allclose(got, expected, atol=1e-12)

    def test_out_buffer_used(self):
        tensor = np.array([[1, 1j], [2, 0]], dtype=complex)
        target = np.array([[1, 0], [0, -1]], dtype=complex)
        out = np.zeros((2, 2), dtype=complex)
        got = targeted_conjugate_about(tensor, target, [0], out=out)
        assert got is out

    def test_unitary_conjugation_preserves_eigenvalues(self):
        tensor = cirq.unitary(cirq.X**0.5)
        target = cirq.unitary(cirq.Z)
        got = targeted_conjugate_about(tensor, target, [0])
        np.testing.assert_allclose(
            np.sort(np.linalg.eigvalsh(got)),
            np.sort(np.linalg.eigvalsh(target)),
            atol=1e-12,
        )

# ---------------------------------------------------------------------------
# apply_matrix_to_slices
# ---------------------------------------------------------------------------
class TestApplyMatrixToSlices:
    def test_out_is_target_raises(self):
        target = np.arange(4.0)
        with pytest.raises(ValueError):
            apply_matrix_to_slices(target, np.eye(2), [1, 2], out=target)

    def test_wrong_matrix_shape_raises(self):
        target = np.arange(4.0)
        with pytest.raises(ValueError):
            apply_matrix_to_slices(target, np.eye(3), [1, 2])

    def test_swap_on_inner_slices(self):
        target = np.array([1.0, 2.0, 3.0, 4.0])
        swap = np.array([[0.0, 1.0], [1.0, 0.0]])
        got = apply_matrix_to_slices(target, swap, [1, 2])
        np.testing.assert_allclose(got, [1.0, 3.0, 2.0, 4.0])

    def test_does_not_mutate_input_by_default(self):
        target = np.array([1.0, 2.0, 3.0, 4.0])
        before = target.copy()
        apply_matrix_to_slices(target, np.eye(2), [1, 2])
        np.testing.assert_allclose(target, before)

    def test_out_is_filled_and_returned(self):
        target = np.array([1.0, 2.0, 3.0, 4.0])
        out = np.zeros_like(target)
        got = apply_matrix_to_slices(target, np.eye(2), [1, 2], out=out)
        assert got is out
        np.testing.assert_allclose(out, target)

    def test_fractional_swap_example(self):
        t = 0.3
        target = (np.arange(4.0) + 1.0).astype(complex)
        matrix = cirq.unitary(cirq.X**t)
        got = apply_matrix_to_slices(target, matrix, [1, 2])
        expected = target.copy()
        expected[1] = target[1] * matrix[0, 0] + target[2] * matrix[0, 1]
        expected[2] = target[1] * matrix[1, 0] + target[2] * matrix[1, 1]
        np.testing.assert_allclose(got, expected)

    def test_multidimensional_slices(self):
        target = np.array([[1.0, 2.0], [3.0, 4.0]])
        swap_rows = np.array([[0.0, 1.0], [1.0, 0.0]])
        got = apply_matrix_to_slices(target, swap_rows, [0, 1])
        np.testing.assert_allclose(got, [[3.0, 4.0], [1.0, 2.0]])


# ---------------------------------------------------------------------------
# partial_trace
# ---------------------------------------------------------------------------
class TestPartialTrace:
    def test_shape_mismatch_raises(self):
        bad = np.zeros((2, 3, 4, 3))
        with pytest.raises(ValueError):
            partial_trace(bad, [0])

    def test_keep_index_out_of_first_half_raises(self):
        t = np.eye(4).reshape(2, 2, 2, 2)
        with pytest.raises(ValueError):
            partial_trace(t, [2])

    def test_trace_over_second_qubit(self):
        rho = np.arange(16).reshape(4, 4).astype(complex)
        rho = rho @ rho.conj().T
        tensor = rho.reshape(2, 2, 2, 2)
        got = partial_trace(tensor, [0])
        manual = np.einsum("ibjb->ij", tensor)
        np.testing.assert_allclose(got, manual)

    def test_keep_both_gives_full_matrix(self):
        rho = np.random.rand(4, 4) + 1j * np.random.rand(4, 4)
        rho = rho @ rho.conj().T
        tensor = rho.reshape(2, 2, 2, 2)
        got = partial_trace(tensor, [0, 1])
        np.testing.assert_allclose(got.reshape(4, 4), rho)

    def test_product_state_reduces_correctly(self):
        a = np.array([1.0, 1j]) / np.sqrt(2)
        b = np.array([1.0, 0.0])
        psi = np.kron(a, b).reshape(2, 2)
        rho = np.outer(psi, psi.conj()).reshape(2, 2, 2, 2)
        got = partial_trace(rho, [0])
        expected = np.outer(a, a.conj())
        np.testing.assert_allclose(got, expected, atol=1e-12)

    def test_keep_indices_order_is_honored(self):
        tensor = np.arange(16.0).reshape(2, 2, 2, 2)
        got01 = partial_trace(tensor, [0, 1])
        np.testing.assert_allclose(got01, tensor)
        got10 = partial_trace(tensor, [1, 0])
        np.testing.assert_allclose(got10, np.transpose(tensor, [1, 0, 3, 2]))


# ---------------------------------------------------------------------------
# EntangledStateError
# ---------------------------------------------------------------------------
def test_entangled_state_error_is_value_error():
    assert issubclass(EntangledStateError, ValueError)
    with pytest.raises(ValueError):
        raise EntangledStateError("x")


# ---------------------------------------------------------------------------
# partial_trace_of_state_vector_as_mixture
# ---------------------------------------------------------------------------
class TestPartialTraceOfStateVectorAsMixture:
    def test_bad_1d_size_raises(self):
        with pytest.raises(ValueError):
            partial_trace_of_state_vector_as_mixture(np.arange(3.0), [0])

    def test_product_state_returns_single_component(self):
        psi = np.kron([1.0, 0.0], [0.0, 1.0])
        mixture = partial_trace_of_state_vector_as_mixture(psi, [0])
        assert len(mixture) == 1
        prob, state = mixture[0]
        assert prob == pytest.approx(1.0)
        np.testing.assert_allclose(np.abs(state), [1.0, 0.0], atol=1e-8)

    def test_mixture_probabilities_sum_to_one(self):
        bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
        mixture = partial_trace_of_state_vector_as_mixture(bell, [0])
        total = sum(p for p, _ in mixture)
        assert total == pytest.approx(1.0, abs=1e-8)

    def test_mixture_reconstructs_reduced_density_matrix(self):
        bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
        mixture = partial_trace_of_state_vector_as_mixture(bell, [0])
        recon = np.zeros((2, 2), dtype=complex)
        for p, v in mixture:
            recon += p * np.outer(v, v.conj())
        expected = np.diag([0.5, 0.5])
        np.testing.assert_allclose(recon, expected, atol=1e-8)

    def test_multidimensional_input_keeps_shape(self):
        psi = (np.kron([1.0, 0.0], [0.0, 1.0])).reshape(2, 2)
        mixture = partial_trace_of_state_vector_as_mixture(psi, [1])
        prob, state = mixture[0]
        assert state.shape == (2,)
        np.testing.assert_allclose(np.abs(state), [0.0, 1.0], atol=1e-8)


# ---------------------------------------------------------------------------
# sub_state_vector
# ---------------------------------------------------------------------------
class TestSubStateVector:
    def test_non_power_of_two_size_raises(self):
        with pytest.raises(ValueError):
            sub_state_vector(np.arange(3.0), [0])

    def test_bad_shape_raises(self):
        with pytest.raises(ValueError):
            sub_state_vector(np.ones((2, 4)) / np.sqrt(8), [0])

    def test_unnormalized_raises(self):
        with pytest.raises(ValueError):
            sub_state_vector(np.array([1.0, 0.0, 0.0, 0.0]) * 2, [0])

    def test_duplicate_keep_indices_raises(self):
        psi = np.array([1.0, 0.0, 0.0, 0.0])
        with pytest.raises(ValueError):
            sub_state_vector(psi, [0, 0])

    def test_out_of_range_keep_indices_raises(self):
        psi = np.array([1.0, 0.0, 0.0, 0.0])
        with pytest.raises(ValueError):
            sub_state_vector(psi, [2])

    def test_negative_keep_index_raises(self):
        psi = np.array([1.0, 0.0, 0.0, 0.0])
        with pytest.raises(ValueError):
            sub_state_vector(psi, [-1])

    def test_entangled_without_default_raises(self):
        bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
        with pytest.raises(EntangledStateError):
            sub_state_vector(bell, [0])

    def test_entangled_with_default_returns_default(self):
        bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
        sentinel = np.array([9.0, 9.0])
        got = sub_state_vector(bell, [0], default=sentinel)
        assert got is sentinel

    def test_default_none_returned(self):
        bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
        assert sub_state_vector(bell, [0], default=None) is None

    def test_product_state_factored_flat(self):
        plus_zero = np.kron([1.0, 1.0], [1.0, 0.0]) / np.sqrt(2)
        got = sub_state_vector(plus_zero, [0])
        assert got.shape == (2,)
        np.testing.assert_allclose(np.abs(got), [1.0, 1.0] / np.sqrt(2), atol=1e-7)
        assert np.linalg.norm(got) == pytest.approx(1.0, abs=1e-12)

    def test_product_state_factored_multidim_shape(self):
        plus_zero = (np.kron([1.0, 1.0], [1.0, 0.0]) / np.sqrt(2)).reshape(2, 2)
        got = sub_state_vector(plus_zero, [1])
        assert got.shape == (2,)
        np.testing.assert_allclose(np.abs(got), [1.0, 0.0], atol=1e-7)

    def test_random_phase_does_not_change_magnitudes(self):
        plus_zero = np.kron([1.0, 1.0], [1.0, 0.0]) / np.sqrt(2)
        a = sub_state_vector(plus_zero, [0])
        b = sub_state_vector(plus_zero, [0])
        np.testing.assert_allclose(np.abs(a), np.abs(b), atol=1e-12)


# ---------------------------------------------------------------------------
# to_special
# ---------------------------------------------------------------------------
class TestToSpecial:
    def test_determinant_becomes_one(self):
        u = cirq.unitary(cirq.X)
        s = to_special(u)
        assert np.linalg.det(s) == pytest.approx(1.0, abs=1e-12)

    def test_already_special_unchanged(self):
        u = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=complex)
        assert np.linalg.det(u) == pytest.approx(1.0)
        s = to_special(u)
        np.testing.assert_allclose(s, u, atol=1e-12)

    def test_scalar_multiple_normalized(self):
        u = cirq.unitary(cirq.S)
        scaled = u * np.exp(0.3j)
        s_scaled = to_special(scaled)
        s_plain = to_special(u)
        np.testing.assert_allclose(s_scaled, s_plain, atol=1e-12)

    def test_idempotent(self):
        u = cirq.unitary(cirq.X)
        once = to_special(u)
        twice = to_special(once)
        np.testing.assert_allclose(twice, once, atol=1e-12)


# ---------------------------------------------------------------------------
# Kronecker products
# ---------------------------------------------------------------------------
class TestKroneckerProducts:
    def test_state_vector_shape_and_values(self):
        t1 = np.array([1.0, 2.0])
        t2 = np.array([3.0, 4.0, 5.0])
        got = state_vector_kronecker_product(t1, t2)
        assert got.shape == (2, 3)
        np.testing.assert_allclose(got, np.outer(t1, t2).reshape(2, 3))

    def test_state_vector_non_flat_shapes(self):
        t1 = np.arange(4.0).reshape(2, 2)
        t2 = np.arange(4.0).reshape(2, 2)
        got = state_vector_kronecker_product(t1, t2)
        assert got.shape == (2, 2, 2, 2)

    def test_density_matrix_shape(self):
        r1 = np.eye(2)
        r2 = np.eye(2)
        got = density_matrix_kronecker_product(r1, r2)
        assert got.shape == (2, 2, 2, 2)

    def test_density_matrix_matches_outer(self):
        r1 = np.array([[1.0, 0.0], [0.0, 0.0]])
        r2 = np.array([[0.0, 0.0], [0.0, 1.0]])
        got = density_matrix_kronecker_product(r1, r2).reshape(4, 4)
        expected = np.kron(r1, r2)
        np.testing.assert_allclose(got, expected)

    def test_density_matrix_roundtrip_with_factor(self):
        r1 = np.array([[1.0, 0.0], [0.0, 0.0]])
        r2 = np.array([[0.5, 0.5], [0.5, 0.5]])
        combined = density_matrix_kronecker_product(r1, r2).reshape(4, 4)
        ext, rem = factor_density_matrix(combined.reshape(2, 2, 2, 2), [0])
        np.testing.assert_allclose(ext, r1, atol=1e-8)
        np.testing.assert_allclose(rem.reshape(2, 2), r2, atol=1e-8)


# ---------------------------------------------------------------------------
# factor_state_vector
# ---------------------------------------------------------------------------
class TestFactorStateVector:
    def test_separable_factorization_product_matches(self):
        a = np.array([1.0, 1j]) / np.sqrt(2)
        b = np.array([1.0, -1.0]) / np.sqrt(2)
        psi = np.kron(a, b).reshape(2, 2)
        extracted, remainder = factor_state_vector(psi, [0])
        recon = state_vector_kronecker_product(extracted, remainder)
        np.testing.assert_allclose(recon, psi, atol=1e-7)

    def test_extracted_shape(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        psi = np.kron(a, b).reshape(2, 2)
        extracted, remainder = factor_state_vector(psi, [0])
        assert extracted.shape == (2,)
        assert remainder.shape == (2,)

    def test_entangled_raises(self):
        bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
        with pytest.raises(EntangledStateError):
            factor_state_vector(bell.reshape(2, 2), [0])

    def test_validate_false_does_not_raise(self):
        bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
        extracted, remainder = factor_state_vector(bell.reshape(2, 2), [0], validate=False)
        assert extracted.shape == (2,)

    def test_unnormalized_entangled_raises_value_error(self):
        t = np.array([[1.0, 0.0], [0.0, 1.0]])
        with pytest.raises(ValueError):
            factor_state_vector(t, [0])

    def test_axes_order_matches_request(self):
        c = np.array([1.0, 1.0]) / np.sqrt(2)
        psi = np.kron(np.kron([1.0, 0.0], [0.0, 1.0]), c).reshape(2, 2, 2)
        extracted, _ = factor_state_vector(psi, [1])
        np.testing.assert_allclose(np.abs(extracted), [0.0, 1.0], atol=1e-7)


# ---------------------------------------------------------------------------
# factor_density_matrix
# ---------------------------------------------------------------------------
class TestFactorDensityMatrix:
    def test_separable_density_matrix(self):
        r1 = np.array([[1.0, 0.0], [0.0, 0.0]])
        r2 = np.array([[0.0, 0.0], [0.0, 1.0]])
        combined = np.kron(r1, r2)
        ext, rem = factor_density_matrix(combined.reshape(2, 2, 2, 2), [0])
        np.testing.assert_allclose(ext, r1, atol=1e-8)
        np.testing.assert_allclose(rem.reshape(2, 2), r2, atol=1e-8)

    def test_entangled_raises(self):
        bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
        rho = np.outer(bell, bell.conj()).reshape(2, 2, 2, 2)
        with pytest.raises(ValueError):
            factor_density_matrix(rho, [0])

    def test_axes_pair(self):
        r1 = np.array([[1.0, 0.0], [0.0, 0.0]])
        r2 = np.array([[0.0, 0.0], [0.0, 1.0]])
        combined = np.kron(r1, r2)
        ext, rem = factor_density_matrix(combined.reshape(2, 2, 2, 2), [1])
        np.testing.assert_allclose(ext.reshape(2, 2), r2, atol=1e-8)
        np.testing.assert_allclose(rem.reshape(2, 2), r1, atol=1e-8)

    def test_validate_false_does_not_raise(self):
        bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
        rho = np.outer(bell, bell.conj()).reshape(2, 2, 2, 2)
        ext, rem = factor_density_matrix(rho, [0], validate=False)
        assert ext.shape == (2, 2)


# ---------------------------------------------------------------------------
# transpose_state_vector_to_axis_order
# ---------------------------------------------------------------------------
class TestTransposeStateVector:
    def test_matches_moveaxis(self):
        t = np.arange(24.0).reshape(2, 3, 4)
        got = transpose_state_vector_to_axis_order(t, [2, 0, 1])
        expected = np.moveaxis(t, [2, 0, 1], range(3))
        np.testing.assert_allclose(got, expected)

    def test_incomplete_axes_raises(self):
        t = np.arange(8.0).reshape(2, 2, 2)
        with pytest.raises(AssertionError):
            transpose_state_vector_to_axis_order(t, [0, 1])

    def test_duplicate_axes_raises(self):
        t = np.arange(8.0).reshape(2, 2, 2)
        with pytest.raises(AssertionError):
            transpose_state_vector_to_axis_order(t, [0, 0, 1])


# ---------------------------------------------------------------------------
# transpose_density_matrix_to_axis_order
# ---------------------------------------------------------------------------
class TestTransposeDensityMatrix:
    def test_matches_manual(self):
        t = np.arange(64.0).reshape(2, 2, 2, 2, 2, 2)
        got = transpose_density_matrix_to_axis_order(t, [2, 1, 0])
        extended = [2, 1, 0, 5, 4, 3]
        expected = np.moveaxis(t, extended, range(6))
        np.testing.assert_allclose(got, expected)


# ---------------------------------------------------------------------------
# _volumes / coordinate helpers
# ---------------------------------------------------------------------------
class TestVolumeHelpers:
    def test_volumes_values(self):
        assert _volumes([2, 3, 4]) == [12, 4, 1]

    def test_volumes_single_dim(self):
        assert _volumes([5]) == [1]

    def test_coordinates_round_trip(self):
        shape = [2, 3, 4]
        vol = _volumes(shape)
        for idx in range(int(np.prod(shape))):
            coords = _coordinates_from_index(idx, vol)
            assert _index_from_coordinates(coords, vol) == idx

    def test_coordinates_known(self):
        vol = _volumes([2, 3, 4])
        assert _coordinates_from_index(0, vol) == (0, 0, 0)
        assert _coordinates_from_index(13, vol) == (1, 0, 1)

    def test_index_known(self):
        vol = _volumes([2, 3, 4])
        assert _index_from_coordinates([0, 0, 0], vol) == 0
        assert _index_from_coordinates([1, 0, 1], vol) == 13


# ---------------------------------------------------------------------------
# transpose_flattened_array
# ---------------------------------------------------------------------------
class TestTransposeFlattenedArray:
    def test_matches_numpy_equivalent(self):
        shape = (2, 3, 4)
        t = np.arange(24.0)
        axes = [2, 0, 1]
        got = transpose_flattened_array(t, shape, axes)
        expected = np.transpose(t.reshape(shape), axes).reshape(-1)
        np.testing.assert_allclose(got, expected)

    def test_non_flat_input_is_reshaped(self):
        shape = (2, 3)
        t = np.arange(6.0).reshape(2, 3)
        got = transpose_flattened_array(t, shape, [1, 0])
        expected = np.transpose(t, [1, 0]).reshape(-1)
        np.testing.assert_allclose(got, expected)

    def test_identity_permutation(self):
        t = np.arange(6.0)
        got = transpose_flattened_array(t, (2, 3), [0, 1])
        np.testing.assert_allclose(got, t)


# ---------------------------------------------------------------------------
# can_numpy_support_shape / _can_numpy_support_dims
# ---------------------------------------------------------------------------
class TestCanNumpySupportShape:
    def test_normal_shape(self):
        assert can_numpy_support_shape([2, 3, 4]) is True

    def test_negative_dimension_false(self):
        assert can_numpy_support_shape([2, -1]) is False

    def test_empty_shape_true(self):
        assert can_numpy_support_shape([]) is True

    def test_scalar_shape_true(self):
        assert can_numpy_support_shape([1]) is True

    def test_can_numpy_support_dims_cached_true(self):
        assert _can_numpy_support_dims(3) is True
        assert _can_numpy_support_dims(3) is True


# ---------------------------------------------------------------------------
# phase_delta
# ---------------------------------------------------------------------------
class TestPhaseDelta:
    def test_phase_delta_recovers_phase(self):
        u1 = cirq.unitary(cirq.X)
        phase = np.exp(0.9j)
        u2 = u1 * phase
        delta = phase_delta(u1, u2)
        assert delta == pytest.approx(phase, abs=1e-12)
        np.testing.assert_allclose(u1 * delta, u2, atol=1e-12)

    def test_identity_gives_one(self):
        u = cirq.unitary(cirq.H)
        assert phase_delta(u, u) == pytest.approx(1.0 + 0.0j, abs=1e-12)

    def test_uses_largest_entry(self):
        u1 = np.array([[1e-6, 0.0], [0.0, 5.0]], dtype=complex)
        u2 = u1 * np.exp(1j * 0.5)
        delta = phase_delta(u1, u2)
        assert delta == pytest.approx(np.exp(1j * 0.5), abs=1e-12)

# ===========================================================================
# Additional edge-case refinements
# ===========================================================================
class TestMoreReflectionMatrixPow:
    def test_cnot_half_power_matches_cirq(self):
        r = cirq.unitary(cirq.CNOT)
        got = reflection_matrix_pow(r, 0.5)
        np.testing.assert_allclose(got, cirq.unitary(cirq.CNOT**0.5), atol=1e-12)

    def test_negative_exponent_multiplies_to_identity(self):
        r = cirq.unitary(cirq.X)
        np.testing.assert_allclose(
            reflection_matrix_pow(r, -0.4) @ reflection_matrix_pow(r, 0.4),
            np.eye(2),
            atol=1e-12,
        )


class TestMoreMatchGlobalPhase:
    def test_three_dimensional_arrays(self):
        a = np.arange(8, dtype=float).reshape(2, 2, 2) + 1.0
        b = a * np.exp(0.4j)
        ra, rb = match_global_phase(a, b)
        np.testing.assert_allclose(ra, rb, atol=1e-12)

    def test_returns_same_shape(self):
        a = np.arange(6, dtype=float).reshape(2, 3)
        b = a * np.exp(2j)
        ra, rb = match_global_phase(a, b)
        assert ra.shape == a.shape
        assert rb.shape == b.shape


class TestMoreTargetedLeftMultiply:
    def test_matrix_target_with_out_buffer(self):
        old = np.arange(4).reshape(2, 2).astype(complex)
        out = np.zeros((2, 2), dtype=complex)
        got = targeted_left_multiply(cirq.unitary(cirq.X), old, [1], out=out)
        assert got is out
        np.testing.assert_allclose(out, np.einsum("ab,ca->cb", cirq.unitary(cirq.X), old))

    def test_three_axis_operation_reference(self):
        state = (np.arange(64) + 1j).reshape(2, 2, 2, 2, 2, 2).astype(complex)
        op = cirq.unitary(cirq.CNOT).reshape(2, 2, 2, 2)
        got = targeted_left_multiply(op, state, [4, 1])
        expected = _reference_targeted_left_multiply(op, state, [4, 1])
        np.testing.assert_allclose(got, expected)


class TestMoreConjugateAbout:
    def test_conjugate_about_two_qubit_tensor(self):
        tensor = cirq.unitary(cirq.CNOT).reshape(2, 2, 2, 2)
        target = np.arange(16).reshape(2, 2, 2, 2).astype(complex)
        got = targeted_conjugate_about(tensor, target, [0, 1])
        moved = np.moveaxis(np.moveaxis(target, [0, 1], [0, 1]), [0, 1], [0, 1])
        a = tensor.reshape(4, 4)
        expected_flat = a @ moved.reshape(4, 4) @ a.conj().T
        np.testing.assert_allclose(got.reshape(4, 4), expected_flat, atol=1e-12)

    def test_buffer_argument_is_accepted(self):
        tensor = np.array([[1, 1j], [2, 0]], dtype=complex)
        target = np.array([[1, 0], [0, -1]], dtype=complex)
        buffer = np.zeros((2, 2), dtype=complex)
        got = targeted_conjugate_about(tensor, target, [0], buffer=buffer)
        np.testing.assert_allclose(got, tensor @ target @ tensor.conj().T, atol=1e-12)


class TestMorePartialTrace:
    def test_empty_keep_indices_gives_full_trace(self):
        t = np.eye(4).reshape(2, 2, 2, 2)
        got = partial_trace(t, [])
        assert np.ndim(got) == 0 or got.size == 1
        assert complex(np.asarray(got).reshape(())) == pytest.approx(4.0)

    def test_three_qubit_reduction_shape(self):
        psi = np.arange(8.0)
        psi = psi / np.linalg.norm(psi)
        rho = np.outer(psi, psi).reshape(2, 2, 2, 2, 2, 2)
        got = partial_trace(rho, [1])
        assert got.shape == (2, 2)

    def test_is_hermitian_preserving(self):
        psi = np.array([1, 1j, 0.5, -0.5], dtype=complex)
        psi = psi / np.linalg.norm(psi)
        rho = np.outer(psi, psi.conj()).reshape(2, 2, 2, 2)
        got = partial_trace(rho, [0])
        np.testing.assert_allclose(got, got.conj().T, atol=1e-12)


class TestMoreMixture:
    def test_mixed_reduced_state_has_multiple_components(self):
        ghz = np.zeros(8, dtype=complex)
        ghz[0] = ghz[7] = 1 / np.sqrt(2)
        mixture = partial_trace_of_state_vector_as_mixture(ghz, [0])
        assert len(mixture) == 2
        assert sum(p for p, _ in mixture) == pytest.approx(1.0, abs=1e-8)

    def test_keep_two_indices_reconstructs(self):
        ghz = np.zeros(8, dtype=complex)
        ghz[0] = ghz[7] = 1 / np.sqrt(2)
        mixture = partial_trace_of_state_vector_as_mixture(ghz, [0, 1])
        recon = np.zeros((4, 4), dtype=complex)
        for p, v in mixture:
            recon += p * np.outer(v, v.conj())
        rho = np.outer(ghz, ghz.conj()).reshape((2,) * 6)
        expected = partial_trace(rho, [0, 1]).reshape(4, 4)
        np.testing.assert_allclose(recon, expected, atol=1e-8)

    def test_component_vectors_are_normalized(self):
        ghz = np.zeros(8, dtype=complex)
        ghz[0] = ghz[7] = 1 / np.sqrt(2)
        for _, v in partial_trace_of_state_vector_as_mixture(ghz, [0, 1]):
            assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-8)


class TestMoreSubStateVector:
    def test_explicit_sentinel_default_still_raises(self):
        bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
        with pytest.raises(EntangledStateError):
            sub_state_vector(bell, [0], default=RaiseValueErrorIfNotProvided)

    def test_distinct_empty_array_default_is_returned(self):
        bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
        sentinel = np.array([])
        got = sub_state_vector(bell, [0], default=sentinel)
        assert got is sentinel

    def test_keep_all_indices_returns_input_magnitudes(self):
        psi = np.array([0.5, 0.5, 0.5, 0.5])
        got = sub_state_vector(psi, [0, 1])
        assert got.shape == (4,)
        np.testing.assert_allclose(np.abs(got), np.abs(psi), atol=1e-7)

    def test_custom_atol_allows_slightly_impure(self):
        # A nearly-product state with a tiny entangled perturbation.
        psi = np.array([1.0, 0.0, 0.0, 1e-4]) 
        psi = psi / np.linalg.norm(psi)
        # With a loose tolerance this should factor without raising.
        got = sub_state_vector(psi, [0], default=None, atol=1.0)
        assert got is not None
        assert got.shape == (2,)


class TestMoreToSpecial:
    def test_cnot_becomes_special(self):
        u = cirq.unitary(cirq.CNOT)
        s = to_special(u)
        assert np.linalg.det(s) == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(s @ s.conj().T, np.eye(4), atol=1e-12)

    def test_special_and_gives_special(self):
        s = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
        got = to_special(s)
        np.testing.assert_allclose(got, s, atol=1e-12)


class TestMoreVolumes:
    def test_volumes_empty(self):
        assert _volumes([]) == []

    def test_index_from_coordinates_with_array(self):
        vol = _volumes([2, 3, 4])
        assert _index_from_coordinates(np.array([1, 2, 3]), vol) == 1 * 12 + 2 * 4 + 3 * 1


class TestMoreCanNumpySupport:
    def test_zero_dims_true(self):
        assert _can_numpy_support_dims(0) is True

    def test_sixty_four_dims_true(self):
        assert _can_numpy_support_dims(64) is True

    def test_several_dims_supported(self):
        assert can_numpy_support_shape([2] * 10) is True


class TestMorePhaseDelta:
    def test_phase_delta_with_three_by_three(self):
        u1 = cirq.unitary(cirq.CNOT)
        phase = np.exp(-0.3j)
        u2 = u1 * phase
        assert phase_delta(u1, u2) == pytest.approx(phase, abs=1e-12)

    def test_delta_times_u1_equals_u2_entries(self):
        u1 = cirq.unitary(cirq.SWAP)
        u2 = u1 * np.exp(1.7j)
        d = phase_delta(u1, u2)
        np.testing.assert_allclose(u1 * d, u2, atol=1e-12)


class TestMoreFactorDensityMatrix:
    def test_three_qubit_factor(self):
        r1 = np.array([[1.0, 0.0], [0.0, 0.0]])
        r2 = np.array([[0.0, 0.0], [0.0, 1.0]])
        r3 = np.array([[0.5, 0.5], [0.5, 0.5]])
        combined = np.kron(np.kron(r1, r2), r3).reshape(2, 2, 2, 2, 2, 2)
        ext, rem = factor_density_matrix(combined, [0, 2])
        assert ext.shape == (2, 2, 2, 2)
        assert rem.shape == (2, 2)


class TestMoreBuildFromSlices:
    def test_multiple_args_accumulate(self):
        source = np.ones((2, 2))
        out = np.zeros((2, 2), dtype=complex)
        args = [
            _BuildFromSlicesArgs((_SliceConfig(0, 0, 1), _SliceConfig(1, 0, 1)), 1),
            _BuildFromSlicesArgs((_SliceConfig(0, 0, 1), _SliceConfig(1, 0, 1)), 3j),
        ]
        _build_from_slices(args, source, out)
        expected = np.zeros((2, 2), dtype=complex)
        expected[1, 1] = 1 + 3j
        np.testing.assert_allclose(out, expected)

    def test_output_is_zeroed_first(self):
        source = np.ones((2, 2))
        out = np.full((2, 2), 99.0)
        _build_from_slices([], source, out)
        np.testing.assert_allclose(out, np.zeros((2, 2)))

class TestFinalEdgeCases:
    def test_sub_state_vector_accepts_atol_kwarg(self):
        psi = np.kron([1.0, 1.0], [0.0, 1.0]) / np.sqrt(2)
        got = sub_state_vector(psi, [0], atol=1e-9)
        np.testing.assert_allclose(np.abs(got), [1.0, 1.0] / np.sqrt(2), atol=1e-7)

    def test_mixture_accepts_atol_kwarg(self):
        bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
        mixture = partial_trace_of_state_vector_as_mixture(bell, [0], atol=1e-10)
        assert sum(p for p, _ in mixture) == pytest.approx(1.0, abs=1e-8)

    def test_apply_matrix_to_slices_preserves_dtype(self):
        target = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        got = apply_matrix_to_slices(target, np.eye(2, dtype=np.float32), [0, 3])
        assert got.dtype == np.float32

    def test_transpose_flattened_array_1d_shape(self):
        t = np.arange(6.0)
        got = transpose_flattened_array(t, (6,), [0])
        np.testing.assert_allclose(got, t)

    def test_can_numpy_support_shape_accepts_numpy_array(self):
        assert can_numpy_support_shape(np.array([2, 3])) is True

    def test_phase_delta_returns_scalar_complex(self):
        u = cirq.unitary(cirq.X)
        d = phase_delta(u, u * np.exp(1j))
        assert isinstance(d, (complex, np.complexfloating))

    def test_factor_state_vector_axes_reversed_order(self):
        # Product state over 3 qubits; request axes in reversed order.
        c = np.array([1.0, 1.0]) / np.sqrt(2)
        psi = np.kron(np.kron([0.0, 1.0], c), [1.0, 0.0]).reshape(2, 2, 2)
        ext, rem = factor_state_vector(psi, [1, 0])
        recon = state_vector_kronecker_product(ext, rem)
        moved = np.moveaxis(psi, [1, 0], [0, 1])
        np.testing.assert_allclose(moved.reshape(4, 2), recon.reshape(4, 2), atol=1e-7)

    def test_partial_trace_integer_dtype_preserved(self):
        t = np.arange(16).reshape(2, 2, 2, 2)
        got = partial_trace(t, [0])
        assert got.shape == (2, 2)
        assert np.issubdtype(got.dtype, np.number)

    def test_entangled_error_message_mentions_indices(self):
        bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
        with pytest.raises(EntangledStateError) as excinfo:
            sub_state_vector(bell, [0])
        assert "[0]" in str(excinfo.value)

    def test_build_from_slices_returns_same_object(self):
        source = np.ones((2, 2, 2))
        out = np.zeros((2, 2, 2))
        got = _build_from_slices([], source, out)
        assert got is out
