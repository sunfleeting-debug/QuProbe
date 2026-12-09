"""Deterministic pytest suite for the installed ``cirq.linalg.transformations``.

All symbols are imported from the real installed package (never from the
read-only reference source in this directory).
"""

from __future__ import annotations

import numpy as np
import pytest

from cirq.linalg.transformations import (
    EntangledStateError,
    RaiseValueErrorIfNotProvided,
    _build_from_slices,
    _BuildFromSlicesArgs,
    _coordinates_from_index,
    _index_from_coordinates,
    _SliceConfig,
    _volumes,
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


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def random_unitary(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(a)
    diag = np.diagonal(r)
    q = q * (diag / np.abs(diag))
    return q


def bell_state() -> np.ndarray:
    return np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)


def bell_density() -> np.ndarray:
    psi = bell_state()
    return np.outer(psi, psi.conj()).reshape(2, 2, 2, 2)


# --------------------------------------------------------------------------- #
# reflection_matrix_pow
# --------------------------------------------------------------------------- #
class TestReflectionMatrixPow:
    @pytest.mark.parametrize("exponent", [0, 1, 2, -1, 0.5, 1.5])
    def test_power_of_identity_like_reflection(self, exponent):
        # X is a reflection whose eigenvalues are +1 and -1.
        x = np.array([[0, 1], [1, 0]], dtype=complex)
        result = reflection_matrix_pow(x, exponent)
        expected = np.linalg.matrix_power(x, round(exponent)) if float(exponent).is_integer() else None
        if expected is not None:
            np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_exponent_one_is_identity_operation(self):
        for seed in range(4):
            u = random_unitary(2, seed)
            r = (u + u.conj().T) / 2  # Hermitian unitary == reflection
            np.testing.assert_allclose(reflection_matrix_pow(r, 1), r, atol=1e-10)

    def test_hadamard_squared_is_identity(self):
        h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
        np.testing.assert_allclose(reflection_matrix_pow(h, 2), np.eye(2), atol=1e-10)

    def test_hadamard_square_root_squares_back_to_h(self):
        h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
        root = reflection_matrix_pow(h, 0.5)
        np.testing.assert_allclose(root @ root, h, atol=1e-10)
        # A square root selects one of the two branches; it need not equal h.
        np.testing.assert_allclose(root.conj().T @ root, np.eye(2), atol=1e-10)

    def test_power_additivity(self):
        h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
        combined = reflection_matrix_pow(h, 0.25) @ reflection_matrix_pow(h, 0.5)
        np.testing.assert_allclose(combined, reflection_matrix_pow(h, 0.75), atol=1e-10)

    def test_complex_phase_reflection(self):
        r = np.array([[0, 1j], [1j, 0]], dtype=complex)
        np.testing.assert_allclose(reflection_matrix_pow(r, 1), r, atol=1e-10)
        np.testing.assert_allclose(reflection_matrix_pow(r, 2), -np.eye(2), atol=1e-10)

    def test_result_is_unitary_for_unitary_input(self):
        x = np.array([[0, 1], [1, 0]], dtype=complex)
        for exponent in [0.1, 0.5, 1.3, 2.7]:
            result = reflection_matrix_pow(x, exponent)
            np.testing.assert_allclose(result @ result.conj().T, np.eye(2), atol=1e-10)


# --------------------------------------------------------------------------- #
# match_global_phase
# --------------------------------------------------------------------------- #
class TestMatchGlobalPhase:
    def test_identical_matrices_stay_matched(self):
        a = random_unitary(2, 1)
        a2, b2 = match_global_phase(a, a)
        # Both matrices get the same dephasing, so they remain equal to one
        # another (but may be globally phased relative to the input).
        np.testing.assert_allclose(a2, b2, atol=1e-12)
        np.testing.assert_allclose(np.abs(a2), np.abs(a), atol=1e-12)

    def test_matching_global_phase(self):
        a = random_unitary(3, 2)
        phase = np.exp(0.7j)
        b = a * phase
        a2, b2 = match_global_phase(a, b)
        np.testing.assert_allclose(a2, b2, atol=1e-10)

    def test_returns_copies(self):
        a = np.eye(2)
        a2, b2 = match_global_phase(a, a)
        assert a2 is not a
        assert b2 is not a
        a2[0, 0] = 123.0
        assert a[0, 0] == 1.0

    def test_different_shapes_return_copies(self):
        a = np.eye(2)
        b = np.eye(3)
        a2, b2 = match_global_phase(a, b)
        np.testing.assert_array_equal(a2, a)
        np.testing.assert_array_equal(b2, b)

    def test_empty_arrays(self):
        a = np.array([])
        b = np.array([])
        a2, b2 = match_global_phase(a, b)
        assert a2.size == 0 and b2.size == 0

    def test_axis_aligned_negative_real(self):
        a = np.array([1.0, -2.0])
        b = np.array([-1.0, 2.0])
        a2, b2 = match_global_phase(a, b)
        np.testing.assert_allclose(a2, b2)

    def test_axis_aligned_pure_imaginary(self):
        a = np.array([2.0j, 1.0])
        b = a * 1j  # [-2, 1j]
        a2, b2 = match_global_phase(a, b)
        np.testing.assert_allclose(a2, b2)

    def test_axis_aligned_negative_real_scaled(self):
        a = np.array([-4.0, 2.0])
        b = a * -1
        a2, b2 = match_global_phase(a, b)
        np.testing.assert_allclose(a2, b2)
        assert np.isrealobj(a2)

    def test_uses_largest_entry_of_b(self):
        a = np.array([1.0, 3.0, 1.0])
        b = a * 1j  # [1j, 3j, 1j]
        a2, b2 = match_global_phase(a, b)
        # The largest magnitude entry of b should become real positive.
        assert b2[1].imag == pytest.approx(0.0, abs=1e-12)
        assert b2[1].real > 0
        np.testing.assert_allclose(a2, b2)


# --------------------------------------------------------------------------- #
# targeted_left_multiply
# --------------------------------------------------------------------------- #
class TestTargetedLeftMultiply:
    def test_single_qubit_on_first_axis(self):
        x = np.array([[0, 1], [1, 0]], dtype=complex)
        state = np.zeros((2, 2), dtype=complex)
        state[1, 0] = 1  # |10>
        result = targeted_left_multiply(x, state, [0])
        expected = np.zeros((2, 2), dtype=complex)
        expected[0, 0] = 1  # |00>
        np.testing.assert_allclose(result, expected)

    def test_single_qubit_on_second_axis(self):
        x = np.array([[0, 1], [1, 0]], dtype=complex)
        state = np.zeros((2, 2), dtype=complex)
        state[1, 0] = 1  # |10>
        result = targeted_left_multiply(x, state, [1])
        expected = np.zeros((2, 2), dtype=complex)
        expected[1, 1] = 1  # |11>
        np.testing.assert_allclose(result, expected)

    def test_matches_dense_kron_application(self):
        u = random_unitary(4, 5).reshape(2, 2, 2, 2)
        state = np.arange(16).reshape(2, 2, 2, 2).astype(complex)
        result = targeted_left_multiply(u, state, [1, 2])
        # Build the full 16x16 unitary for a 4-qubit-ish space manually.
        full = np.kron(np.eye(2), np.kron(u.reshape(4, 4), np.eye(2)))
        expected = (full @ state.reshape(-1)).reshape(2, 2, 2, 2)
        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_axis_order_matters(self):
        u = random_unitary(4, 6).reshape(2, 2, 2, 2)
        state = np.arange(16).reshape(2, 2, 2, 2).astype(complex)
        a = targeted_left_multiply(u, state, [0, 1])
        b = targeted_left_multiply(u, state, [1, 0])
        assert not np.allclose(a, b)

    def test_out_buffer_is_returned_and_filled(self):
        x = np.array([[0, 1], [1, 0]], dtype=complex)
        state = np.arange(4).reshape(2, 2).astype(complex)
        out = np.zeros_like(state)
        result = targeted_left_multiply(x, state, [0], out=out)
        assert result is out
        np.testing.assert_allclose(result, x @ state)

    def test_out_is_right_target_raises(self):
        state = np.eye(2, dtype=complex)
        with pytest.raises(ValueError, match="out is right_target"):
            targeted_left_multiply(np.eye(2), state, [0], out=state)

    def test_out_is_left_matrix_raises(self):
        m = np.eye(2, dtype=complex)
        state = np.eye(2, dtype=complex)
        with pytest.raises(ValueError, match="out is right_target"):
            targeted_left_multiply(m, state, [0], out=m)

    def test_identity_preserves_state(self):
        state = np.arange(8).reshape(2, 2, 2).astype(complex)
        result = targeted_left_multiply(np.eye(2), state, [1])
        np.testing.assert_allclose(result, state)


# --------------------------------------------------------------------------- #
# targeted_conjugate_about
# --------------------------------------------------------------------------- #
class TestTargetedConjugateAbout:
    def test_conjugation_of_density_matrix(self):
        u = random_unitary(2, 7)
        rho = np.array([[0.7, 0.1j], [-0.1j, 0.3]], dtype=complex)
        result = targeted_conjugate_about(u, rho, [0])
        np.testing.assert_allclose(result, u @ rho @ u.conj().T, atol=1e-10)

    def test_two_qubit_conjugation_matches_dense(self):
        u = random_unitary(4, 8).reshape(2, 2, 2, 2)
        rho = np.eye(4, dtype=complex) / 4
        rho = rho.reshape(2, 2, 2, 2)
        result = targeted_conjugate_about(u, rho, [0, 1])
        full = u.reshape(4, 4)
        expected = (full @ rho.reshape(4, 4) @ full.conj().T).reshape(2, 2, 2, 2)
        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_explicit_conj_indices(self):
        u = random_unitary(2, 9)
        rho = np.eye(2, dtype=complex) / 2
        result = targeted_conjugate_about(u, rho, [0], conj_indices=[1])
        np.testing.assert_allclose(result, u @ rho @ u.conj().T, atol=1e-10)
        # Explicitly supplying the default is equivalent to omitting it.
        default_result = targeted_conjugate_about(u, rho, [0])
        np.testing.assert_allclose(result, default_result, atol=1e-12)

    def test_buffer_and_out_are_used(self):
        u = random_unitary(2, 10)
        rho = np.eye(2, dtype=complex) / 2
        buffer = np.zeros_like(rho)
        out = np.zeros_like(rho)
        result = targeted_conjugate_about(u, rho, [0], buffer=buffer, out=out)
        assert result is out
        np.testing.assert_allclose(result, u @ rho @ u.conj().T, atol=1e-10)
        assert not np.allclose(buffer, 0)

    def test_trace_preserved(self):
        u = random_unitary(4, 11).reshape(2, 2, 2, 2)
        rho = random_unitary(4, 12)
        rho = rho @ rho.conj().T
        rho = rho / np.trace(rho)
        rho = rho.reshape(2, 2, 2, 2)
        result = targeted_conjugate_about(u, rho, [0, 1])
        assert np.trace(result.reshape(4, 4)) == pytest.approx(1.0, abs=1e-10)


# --------------------------------------------------------------------------- #
# apply_matrix_to_slices
# --------------------------------------------------------------------------- #
class TestApplyMatrixToSlices:
    def test_swap_two_entries(self):
        target = np.arange(4, dtype=complex)
        matrix = np.array([[0, 1], [1, 0]], dtype=complex)
        result = apply_matrix_to_slices(target, matrix, [0, 3])
        np.testing.assert_allclose(result, [3, 1, 2, 0])

    def test_identity_matrix_returns_copy(self):
        target = np.arange(4, dtype=complex)
        result = apply_matrix_to_slices(target, np.eye(2), [1, 2])
        np.testing.assert_allclose(result, target)
        assert result is not target

    def test_out_buffer(self):
        target = np.arange(4, dtype=complex)
        matrix = np.array([[0, 1], [1, 0]], dtype=complex)
        out = np.empty_like(target)
        result = apply_matrix_to_slices(target, matrix, [0, 3], out=out)
        assert result is out
        np.testing.assert_allclose(out, [3, 1, 2, 0])

    def test_out_is_target_raises(self):
        target = np.arange(4, dtype=complex)
        with pytest.raises(ValueError, match="write output over the input"):
            apply_matrix_to_slices(target, np.eye(2), [0, 1], out=target)

    def test_wrong_matrix_shape_raises(self):
        target = np.arange(4, dtype=complex)
        with pytest.raises(ValueError, match="matrix.shape"):
            apply_matrix_to_slices(target, np.eye(3), [0, 1])

    def test_multidimensional_slice_operands(self):
        target = np.arange(4, dtype=complex).reshape(2, 2)
        matrix = np.array([[0, 1], [1, 0]], dtype=complex)
        slices = [(0, slice(None)), (1, slice(None))]
        result = apply_matrix_to_slices(target, matrix, slices)
        expected = target.copy()
        expected[0, :], expected[1, :] = target[1, :].copy(), target[0, :].copy()
        np.testing.assert_allclose(result, expected)

    def test_matches_manual_linear_combination(self):
        target = np.arange(6, dtype=complex)
        matrix = np.array([[1, 2], [3, 4]], dtype=complex)
        slices = [2, 4]
        result = apply_matrix_to_slices(target, matrix, slices)
        expected = target.copy()
        for i, si in enumerate(slices):
            expected[si] = matrix[i, 0] * target[slices[0]] + matrix[i, 1] * target[slices[1]]
        np.testing.assert_allclose(result, expected)


# --------------------------------------------------------------------------- #
# partial_trace
# --------------------------------------------------------------------------- #
class TestPartialTrace:
    def test_bell_state_reduces_to_maximally_mixed(self):
        result = partial_trace(bell_density(), [0])
        np.testing.assert_allclose(result, np.eye(2) / 2, atol=1e-12)

    def test_keep_all_is_identity_map(self):
        rho = bell_density()
        np.testing.assert_allclose(partial_trace(rho, [0, 1]), rho, atol=1e-12)

    def test_keep_none_is_scalar_one(self):
        result = partial_trace(bell_density(), [])
        assert result.shape == ()
        assert result == pytest.approx(1.0)

    def test_partial_trace_of_product_state(self):
        psi = np.kron(np.array([1, 0]), np.array([0, 1]))  # |01>
        rho = np.outer(psi, psi.conj()).reshape(2, 2, 2, 2)
        np.testing.assert_allclose(partial_trace(rho, [0]), np.diag([1, 0]), atol=1e-12)
        np.testing.assert_allclose(partial_trace(rho, [1]), np.diag([0, 1]), atol=1e-12)

    def test_keep_indices_order_affects_axis_order(self):
        rho = bell_density()
        p01 = partial_trace(rho, [0, 1])
        p10 = partial_trace(rho, [1, 0])
        assert p01.shape == p10.shape
        np.testing.assert_allclose(p10, p01.transpose(1, 0, 3, 2), atol=1e-12)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="Tensors must have shape"):
            partial_trace(np.zeros((2, 3, 2, 2)), [0])

    def test_index_out_of_first_half_raises(self):
        with pytest.raises(ValueError, match="first half"):
            partial_trace(np.zeros((2, 2, 2, 2)), [2])

    def test_3q_partial_trace_shape(self):
        psi = np.arange(8, dtype=complex)
        psi /= np.linalg.norm(psi)
        rho = np.outer(psi, psi.conj()).reshape(2, 2, 2, 2, 2, 2)
        result = partial_trace(rho, [1])
        assert result.shape == (2, 2)
        assert np.trace(result) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# state_vector_kronecker_product / density_matrix_kronecker_product
# --------------------------------------------------------------------------- #
class TestKroneckerProducts:
    def test_state_vector_product_matches_outer(self):
        a = np.array([1, 2], dtype=complex)
        b = np.array([3, 4, 5], dtype=complex)
        result = state_vector_kronecker_product(a, b)
        assert result.shape == a.shape + b.shape
        np.testing.assert_allclose(result.reshape(-1), np.kron(a, b))

    def test_state_vector_product_multi_dim(self):
        a = np.arange(4, dtype=complex).reshape(2, 2)
        b = np.arange(2, dtype=complex)
        result = state_vector_kronecker_product(a, b)
        assert result.shape == (2, 2, 2)

    def test_density_matrix_product_qubits(self):
        rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
        rho2 = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
        result = density_matrix_kronecker_product(rho1, rho2)
        assert result.shape == (2, 2, 2, 2)
        np.testing.assert_allclose(result.reshape(4, 4), np.kron(rho1, rho2))

    def test_density_matrix_product_two_qubit(self):
        rho1 = random_unitary(4, 13)
        rho1 = rho1 @ rho1.conj().T
        rho2 = random_unitary(4, 14)
        rho2 = rho2 @ rho2.conj().T
        result = density_matrix_kronecker_product(
            rho1.reshape(2, 2, 2, 2), rho2.reshape(2, 2, 2, 2)
        )
        assert result.shape == (2, 2, 2, 2, 2, 2, 2, 2)
        np.testing.assert_allclose(result.reshape(16, 16), np.kron(rho1, rho2), atol=1e-10)


# --------------------------------------------------------------------------- #
# transpose helpers
# --------------------------------------------------------------------------- #
class TestTransposeHelpers:
    def test_transpose_state_vector(self):
        t = np.arange(24).reshape(2, 3, 4)
        result = transpose_state_vector_to_axis_order(t, [2, 0, 1])
        np.testing.assert_array_equal(result, np.transpose(t, [2, 0, 1]))

    def test_transpose_state_vector_asserts_all_axes(self):
        t = np.arange(6).reshape(2, 3)
        with pytest.raises(AssertionError):
            transpose_state_vector_to_axis_order(t, [0])

    def test_transpose_density_matrix(self):
        t = np.arange(2 * 3 * 2 * 3).reshape(2, 3, 2, 3)
        result = transpose_density_matrix_to_axis_order(t, [1, 0])
        assert result.shape == (3, 2, 3, 2)
        np.testing.assert_array_equal(result, np.transpose(t, [1, 0, 3, 2]))

    def test_transpose_flattened_matches_numpy(self):
        shape = (2, 3, 4)
        t = np.arange(int(np.prod(shape)))
        for axes in ([0, 1, 2], [2, 1, 0], [1, 2, 0]):
            result = transpose_flattened_array(t, shape, axes)
            expected = np.transpose(t.reshape(shape), axes).reshape(-1)
            np.testing.assert_array_equal(result, expected)

    def test_transpose_flattened_accepts_already_flat(self):
        shape = (2, 2)
        t = np.arange(4)
        result = transpose_flattened_array(t, shape, [1, 0])
        np.testing.assert_array_equal(result, [0, 2, 1, 3])

    def test_transpose_flattened_reshapes_non_flat_input(self):
        t = np.arange(4).reshape(1, 4)
        result = transpose_flattened_array(t, (2, 2), [1, 0])
        np.testing.assert_array_equal(result, [0, 2, 1, 3])


# --------------------------------------------------------------------------- #
# internal volume/index helpers
# --------------------------------------------------------------------------- #
class TestIndexHelpers:
    def test_volumes(self):
        assert _volumes([2, 3, 4]) == [12, 4, 1]

    def test_volumes_scalar(self):
        assert _volumes([]) == []

    def test_coordinates_from_index(self):
        volume = _volumes([2, 3, 4])
        assert _coordinates_from_index(0, volume) == (0, 0, 0)
        assert _coordinates_from_index(13, volume) == (1, 0, 1)
        assert _coordinates_from_index(23, volume) == (1, 2, 3)

    def test_coordinates_index_round_trip(self):
        shape = [2, 3, 4]
        volume = _volumes(shape)
        for idx in range(int(np.prod(shape))):
            coords = _coordinates_from_index(idx, volume)
            assert _index_from_coordinates(coords, volume) == idx

    def test_index_from_coordinates(self):
        volume = _volumes([2, 3, 4])
        assert _index_from_coordinates((1, 0, 1), volume) == 13


# --------------------------------------------------------------------------- #
# can_numpy_support_shape
# --------------------------------------------------------------------------- #
class TestCanNumpySupportShape:
    def test_typical_shapes(self):
        assert can_numpy_support_shape([2, 3])
        assert can_numpy_support_shape([1])
        assert can_numpy_support_shape([])

    def test_negative_dimension(self):
        assert not can_numpy_support_shape([2, -1])
        assert not can_numpy_support_shape([-5])


# --------------------------------------------------------------------------- #
# to_special
# --------------------------------------------------------------------------- #
class TestToSpecial:
    @pytest.mark.parametrize("n", [1, 2, 3, 4])
    def test_determinant_is_one(self, n):
        u = random_unitary(n, 100 + n)
        s = to_special(u)
        assert np.linalg.det(s) == pytest.approx(1.0, abs=1e-9)
        assert s.shape == u.shape

    def test_rescales_by_det_factor(self):
        u = random_unitary(2, 20)
        s = to_special(u)
        det = np.linalg.det(u)
        np.testing.assert_allclose(s, u * det ** (-1 / 2), atol=1e-10)

    def test_already_special_unchanged(self):
        s = np.array([[0, 1], [1, 0]], dtype=complex)  # det == -1
        s = s * (-1) ** (-1 / 2)
        result = to_special(s)
        np.testing.assert_allclose(result, s, atol=1e-10)

    def test_identity(self):
        np.testing.assert_allclose(to_special(np.eye(3)), np.eye(3), atol=1e-12)


# --------------------------------------------------------------------------- #
# factor_state_vector
# --------------------------------------------------------------------------- #
class TestFactorStateVector:
    def test_factors_product_state(self):
        a = np.array([1, 1], dtype=complex) / np.sqrt(2)
        b = np.array([1, -1], dtype=complex) / np.sqrt(2)
        t = np.kron(a, b).reshape(2, 2)
        extracted, remainder = factor_state_vector(t, [0])
        assert extracted.shape == (2,)
        assert remainder.shape == (2,)
        np.testing.assert_allclose(np.abs(extracted), np.abs(a), atol=1e-10)
        np.testing.assert_allclose(np.abs(remainder), np.abs(b), atol=1e-10)

    def test_axis_order_reconstruction(self):
        a = np.array([1, 1], dtype=complex) / np.sqrt(2)
        b = np.array([1, -1], dtype=complex) / np.sqrt(2)
        t = np.kron(a, b).reshape(2, 2)
        extracted, remainder = factor_state_vector(t, [0])
        np.testing.assert_allclose(
            state_vector_kronecker_product(extracted, remainder), t, atol=1e-10
        )

    def test_extract_second_axis(self):
        a = np.array([1, 2j], dtype=complex) / np.sqrt(5)
        b = np.array([3, -1], dtype=complex) / np.sqrt(10)
        t = np.kron(a, b).reshape(2, 2)
        extracted, remainder = factor_state_vector(t, [1])
        np.testing.assert_allclose(np.abs(extracted), np.abs(b), atol=1e-10)
        np.testing.assert_allclose(np.abs(remainder), np.abs(a), atol=1e-10)

    def test_reconstruction(self):
        a = random_unitary(2, 21)[:, 0]
        b = random_unitary(2, 22)[:, 0]
        t = np.kron(a, b).reshape(2, 2)
        extracted, remainder = factor_state_vector(t, [0])
        np.testing.assert_allclose(
            state_vector_kronecker_product(extracted, remainder), t, atol=1e-10
        )

    def test_entangled_raises(self):
        with pytest.raises(EntangledStateError):
            factor_state_vector(bell_state().reshape(2, 2), [0])

    def test_entangled_no_validate_does_not_raise(self):
        extracted, remainder = factor_state_vector(
            bell_state().reshape(2, 2), [0], validate=False
        )
        assert extracted.shape == (2,)
        assert remainder.shape == (2,)

    def test_unnormalized_raises_value_error(self):
        t = np.array([[2.0, 0.0], [0.0, 0.0]])
        with pytest.raises(ValueError, match="normalized"):
            factor_state_vector(t, [0])

    def test_smaller_atol_allows_approximate_factorization(self):
        a = np.array([1, 1], dtype=complex) / np.sqrt(2)
        b = np.array([1, -1], dtype=complex) / np.sqrt(2)
        product = np.kron(a, b)
        perturbed = product + 1e-2 * bell_state()
        perturbed /= np.linalg.norm(perturbed)
        extracted, remainder = factor_state_vector(perturbed.reshape(2, 2), [0], atol=1e-1)
        assert extracted.shape == (2,)
        assert remainder.shape == (2,)
        # The extracted factor should be close to the intended product factor.
        assert abs(np.vdot(a, extracted)) == pytest.approx(1.0, abs=1e-2)


# --------------------------------------------------------------------------- #
# factor_density_matrix
# --------------------------------------------------------------------------- #
class TestFactorDensityMatrix:
    def test_factors_product_density_matrix(self):
        psi = np.kron(np.array([1, 0]), np.array([0, 1]))
        t = np.outer(psi, psi.conj()).reshape(2, 2, 2, 2)
        extracted, remainder = factor_density_matrix(t, [0])
        np.testing.assert_allclose(extracted, np.diag([1, 0]), atol=1e-12)
        np.testing.assert_allclose(remainder, np.diag([0, 1]), atol=1e-12)

    def test_bell_state_cannot_be_factored(self):
        with pytest.raises(ValueError, match="cannot be factored"):
            factor_density_matrix(bell_density(), [0])

    def test_validate_false_returns_traces(self):
        extracted, remainder = factor_density_matrix(bell_density(), [0], validate=False)
        np.testing.assert_allclose(extracted, np.eye(2) / 2, atol=1e-12)
        np.testing.assert_allclose(remainder, np.eye(2) / 2, atol=1e-12)

    def test_axis_order_preserved(self):
        rho0 = np.diag([1, 0]).astype(complex)
        rho1 = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
        t = density_matrix_kronecker_product(rho0, rho1)
        extracted, remainder = factor_density_matrix(t, [0])
        np.testing.assert_allclose(extracted, rho0, atol=1e-10)
        np.testing.assert_allclose(remainder, rho1, atol=1e-10)

    def test_three_qubit_factor(self):
        a = np.diag([1, 0]).astype(complex)
        b = np.diag([1, 0]).astype(complex)
        c = np.diag([0, 1]).astype(complex)
        t = density_matrix_kronecker_product(density_matrix_kronecker_product(a, b), c)
        extracted, remainder = factor_density_matrix(t, [0, 1])
        np.testing.assert_allclose(extracted, density_matrix_kronecker_product(a, b), atol=1e-10)
        np.testing.assert_allclose(remainder, c, atol=1e-10)


# --------------------------------------------------------------------------- #
# sub_state_vector
# --------------------------------------------------------------------------- #
class TestSubStateVector:
    def test_product_state_1d_input(self):
        np.random.seed(0)
        a = np.array([1, 1], dtype=complex) / np.sqrt(2)
        t = np.kron(a, np.array([1, 0], dtype=complex))
        result = sub_state_vector(t, [0])
        assert result.shape == (2,)
        assert abs(np.vdot(a, result)) == pytest.approx(1.0, abs=1e-9)

    def test_product_state_tensor_input(self):
        np.random.seed(1)
        a = np.array([1, 1], dtype=complex) / np.sqrt(2)
        t = np.kron(a, np.array([1, 0], dtype=complex)).reshape(2, 2)
        result = sub_state_vector(t, [0])
        assert result.shape == (2,)
        assert abs(np.vdot(a, result)) == pytest.approx(1.0, abs=1e-9)

    def test_keep_two_indices(self):
        np.random.seed(2)
        a = np.array([1, 0], dtype=complex)
        b = np.array([0, 1], dtype=complex)
        t = np.kron(a, b)
        result = sub_state_vector(t, [0, 1])
        # A flat input returns a flat output of size 2**len(keep_indices).
        assert result.shape == (4,)
        expected = np.kron(a, b)
        assert abs(np.vdot(expected, result)) == pytest.approx(1.0, abs=1e-9)

    def test_tensor_input_keep_two_returns_tensor(self):
        np.random.seed(3)
        a = np.array([1, 0], dtype=complex)
        b = np.array([0, 1], dtype=complex)
        t = np.kron(a, b).reshape(2, 2)
        result = sub_state_vector(t, [0, 1])
        assert result.shape == (2, 2)
        assert abs(np.vdot(np.kron(a, b), result.reshape(-1))) == pytest.approx(1.0, abs=1e-9)

    def test_entangled_without_default_raises(self):
        with pytest.raises(EntangledStateError):
            sub_state_vector(bell_state(), [0])

    def test_entangled_with_default_returns_default(self):
        sentinel = np.array([1, 2, 3], dtype=complex)
        result = sub_state_vector(bell_state(), [0], default=sentinel)
        assert result is sentinel

    def test_non_power_of_two_size_raises(self):
        with pytest.raises(ValueError, match="does not represent a state over qubits"):
            sub_state_vector(np.ones(3), [0])

    def test_bad_shape_raises(self):
        with pytest.raises(ValueError, match="shaped like"):
            sub_state_vector(np.ones((4, 2)) / np.sqrt(8), [0])

    def test_unnormalized_raises(self):
        with pytest.raises(ValueError, match="normalized"):
            sub_state_vector(np.array([1.0, 0.0, 0.0, 1.0]), [0])

    def test_duplicate_keep_indices_raises(self):
        t = np.kron(np.array([1, 0]), np.array([1, 0])).astype(complex)
        with pytest.raises(ValueError):
            sub_state_vector(t, [0, 0])

    def test_out_of_range_keep_indices_raises(self):
        t = np.kron(np.array([1, 0]), np.array([1, 0])).astype(complex)
        with pytest.raises(ValueError, match="invalid subset"):
            sub_state_vector(t, [5])

    def test_negative_keep_index_raises(self):
        t = np.kron(np.array([1, 0]), np.array([1, 0])).astype(complex)
        with pytest.raises(ValueError, match="invalid subset"):
            sub_state_vector(t, [-1])

    def test_global_phase_is_randomized_but_state_valid(self):
        a = np.array([1, 1], dtype=complex) / np.sqrt(2)
        t = np.kron(a, np.array([1, 0], dtype=complex))
        np.random.seed(1234)
        r1 = sub_state_vector(t, [0])
        np.random.seed(4321)
        r2 = sub_state_vector(t, [0])
        assert abs(np.vdot(r1, r2)) == pytest.approx(1.0, abs=1e-9)
        assert abs(np.vdot(a, r1)) == pytest.approx(1.0, abs=1e-9)

    def test_default_constant_is_an_array(self):
        assert isinstance(RaiseValueErrorIfNotProvided, np.ndarray)
        assert RaiseValueErrorIfNotProvided.size == 0

    def test_three_qubit_keep_middle(self):
        np.random.seed(7)
        a = np.array([1, 0], dtype=complex)
        b = np.array([1, -1], dtype=complex) / np.sqrt(2)
        c = np.array([0, 1], dtype=complex)
        t = np.kron(np.kron(a, b), c)
        result = sub_state_vector(t, [1])
        assert abs(np.vdot(b, result)) == pytest.approx(1.0, abs=1e-9)


# --------------------------------------------------------------------------- #
# partial_trace_of_state_vector_as_mixture
# --------------------------------------------------------------------------- #
class TestPartialTraceOfStateVectorAsMixture:
    def test_product_state_returns_single_component(self):
        a = np.array([1, 1], dtype=complex) / np.sqrt(2)
        t = np.kron(a, np.array([1, 0], dtype=complex))
        mixture = partial_trace_of_state_vector_as_mixture(t, [0])
        assert len(mixture) == 1
        prob, vec = mixture[0]
        assert prob == pytest.approx(1.0)
        assert vec.shape == (2,)
        assert abs(np.vdot(a, vec)) == pytest.approx(1.0, abs=1e-9)

    def test_bell_state_returns_valid_mixture(self):
        mixture = partial_trace_of_state_vector_as_mixture(bell_state(), [0])
        probs = np.array([p for p, _ in mixture])
        np.testing.assert_allclose(probs.sum(), 1.0, atol=1e-10)
        rho = np.zeros((2, 2), dtype=complex)
        for p, vec in mixture:
            rho += p * np.outer(vec, vec.conj())
        np.testing.assert_allclose(rho, np.eye(2) / 2, atol=1e-10)

    def test_non_power_of_two_1d_raises(self):
        with pytest.raises(ValueError, match="Cannot infer underlying shape"):
            partial_trace_of_state_vector_as_mixture(np.ones(3), [0])

    def test_out_of_range_index_raises(self):
        with pytest.raises((IndexError, ValueError)):
            partial_trace_of_state_vector_as_mixture(bell_state(), [5])

    def test_tensor_input_retains_shape(self):
        psi = bell_state().reshape(2, 2)
        mixture = partial_trace_of_state_vector_as_mixture(psi, [0])
        probs = sum(p for p, _ in mixture)
        assert probs == pytest.approx(1.0, abs=1e-10)
        for _, vec in mixture:
            assert vec.shape == (2,)

    def test_three_qubit_keep_subset(self):
        rng = np.random.default_rng(42)
        psi = rng.standard_normal(8) + 1j * rng.standard_normal(8)
        psi /= np.linalg.norm(psi)
        mixture = partial_trace_of_state_vector_as_mixture(psi.reshape(2, 2, 2), [0, 2])
        probs = np.array([p for p, _ in mixture])
        np.testing.assert_allclose(probs.sum(), 1.0, atol=1e-10)
        rho = np.zeros((4, 4), dtype=complex)
        for p, vec in mixture:
            rho += p * np.outer(vec.reshape(-1), vec.reshape(-1).conj())
        assert np.trace(rho).real == pytest.approx(1.0, abs=1e-10)


# --------------------------------------------------------------------------- #
# phase_delta
# --------------------------------------------------------------------------- #
class TestPhaseDelta:
    def test_phase_delta_recovers_phase(self):
        u1 = random_unitary(2, 30)
        theta = 0.37
        u2 = u1 * np.exp(1j * theta)
        assert phase_delta(u1, u2) == pytest.approx(np.exp(1j * theta), abs=1e-10)

    def test_phase_delta_identity_when_equal(self):
        u = random_unitary(3, 31)
        assert phase_delta(u, u) == pytest.approx(1.0, abs=1e-12)

    def test_phase_delta_uses_largest_entry(self):
        u1 = np.array([[1e-6, 0], [0, 5.0]], dtype=complex)
        u2 = np.array([[1e-6j, 0], [0, 5.0j]], dtype=complex)
        assert phase_delta(u1, u2) == pytest.approx(1j, abs=1e-10)


# --------------------------------------------------------------------------- #
# _build_from_slices and dataclasses
# --------------------------------------------------------------------------- #
class TestBuildFromSlices:
    def test_single_slice_move(self):
        source = np.arange(9).reshape(3, 3)
        out = np.zeros_like(source)
        args = [_BuildFromSlicesArgs((_SliceConfig(axis=1, source_index=0, target_index=2),), 1)]
        result = _build_from_slices(args, source, out)
        assert result is out
        expected = np.zeros_like(source)
        expected[:, 2] = source[:, 0]
        np.testing.assert_array_equal(result, expected)

    def test_sum_of_slices(self):
        source = np.arange(9).reshape(3, 3)
        out = np.zeros_like(source)
        args = [
            _BuildFromSlicesArgs((_SliceConfig(axis=1, source_index=1, target_index=2),), 1),
            _BuildFromSlicesArgs((_SliceConfig(axis=1, source_index=2, target_index=2),), 2),
        ]
        result = _build_from_slices(args, source, out)
        expected = np.zeros_like(source)
        expected[:, 2] = source[:, 1] + 2 * source[:, 2]
        np.testing.assert_array_equal(result, expected)

    def test_intersection_of_slices(self):
        source = np.arange(27).reshape(3, 3, 3)
        out = np.zeros_like(source)
        args = [
            _BuildFromSlicesArgs(
                (
                    _SliceConfig(axis=1, source_index=0, target_index=2),
                    _SliceConfig(axis=2, source_index=0, target_index=2),
                ),
                1,
            )
        ]
        result = _build_from_slices(args, source, out)
        expected = np.zeros_like(source)
        expected[:, 2, 2] = source[:, 0, 0]
        np.testing.assert_array_equal(result, expected)

    def test_out_cleared_first(self):
        source = np.ones((2, 2))
        out = np.full((2, 2), 7.0)
        result = _build_from_slices([], source, out)
        np.testing.assert_array_equal(result, np.zeros((2, 2)))

    def test_complex_scale(self):
        source = np.ones((2, 2), dtype=complex)
        out = np.zeros_like(source)
        args = [_BuildFromSlicesArgs((_SliceConfig(axis=0, source_index=0, target_index=1),), 1j)]
        result = _build_from_slices(args, source, out)
        expected = np.zeros_like(source)
        expected[1, :] = 1j
        np.testing.assert_allclose(result, expected)

    def test_dataclasses_hold_fields(self):
        s = _SliceConfig(axis=1, source_index=2, target_index=3)
        assert (s.axis, s.source_index, s.target_index) == (1, 2, 3)
        a = _BuildFromSlicesArgs((s,), 2.5)
        assert a.slices == (s,)
        assert a.scale == 2.5


# --------------------------------------------------------------------------- #
# EntangledStateError
# --------------------------------------------------------------------------- #
def test_entangled_state_error_is_value_error():
    assert issubclass(EntangledStateError, ValueError)


# --------------------------------------------------------------------------- #
# Additional refinement coverage
# --------------------------------------------------------------------------- #
class TestMoreTargetedLeftMultiply:
    def test_out_with_multiple_axes(self):
        u = random_unitary(4, 40).reshape(2, 2, 2, 2)
        state = np.arange(16).reshape(2, 2, 2, 2).astype(complex)
        out = np.zeros_like(state)
        result = targeted_left_multiply(u, state, [1, 2], out=out)
        assert result is out
        reference = targeted_left_multiply(u, state, [1, 2])
        np.testing.assert_allclose(result, reference, atol=1e-12)

    def test_dtype_is_preserved_for_real_input(self):
        state = np.arange(4, dtype=float).reshape(2, 2)
        result = targeted_left_multiply(np.eye(2), state, [1])
        assert result.dtype == state.dtype

    def test_three_qubit_axes(self):
        state = np.zeros((2, 2, 2), dtype=complex)
        state[0, 0, 0] = 1  # |000>
        x = np.array([[0, 1], [1, 0]], dtype=complex)
        result = targeted_left_multiply(x, state, [2])
        expected = np.zeros((2, 2, 2), dtype=complex)
        expected[0, 0, 1] = 1  # |001>
        np.testing.assert_allclose(result, expected)


class TestMorePartialTrace:
    def test_keep_indices_order_selects_axis_order(self):
        # Non-uniform dimensions make the axis ordering visible.
        t = np.arange(2 * 3 * 2 * 3).reshape(2, 3, 2, 3)
        p01 = partial_trace(t, [0, 1])
        p10 = partial_trace(t, [1, 0])
        assert p01.shape == (2, 3, 2, 3)
        assert p10.shape == (3, 2, 3, 2)
        np.testing.assert_array_equal(p10, p01.transpose(1, 0, 3, 2))

    def test_partial_trace_linearity(self):
        rho1 = np.eye(4).reshape(2, 2, 2, 2) / 4
        rho2 = bell_density()
        combined = partial_trace(2 * rho1 + 3 * rho2, [0])
        expected = 2 * partial_trace(rho1, [0]) + 3 * partial_trace(rho2, [0])
        np.testing.assert_allclose(combined, expected, atol=1e-12)

    def test_bell_state_keep_second_qubit(self):
        np.testing.assert_allclose(partial_trace(bell_density(), [1]), np.eye(2) / 2, atol=1e-12)


class TestMoreFactor:
    def test_factor_state_vector_tight_atol_rejects_perturbation(self):
        a = np.array([1, 1], dtype=complex) / np.sqrt(2)
        b = np.array([1, -1], dtype=complex) / np.sqrt(2)
        product = np.kron(a, b)
        perturbed = product + 1e-2 * bell_state()
        perturbed /= np.linalg.norm(perturbed)
        with pytest.raises(EntangledStateError):
            factor_state_vector(perturbed.reshape(2, 2), [0], atol=1e-9)

    def test_factor_state_vector_unnormalized_entangled_prefers_value_error(self):
        # The entangled input is also unnormalized; the normalization check wins.
        t = bell_state().reshape(2, 2) * 3
        with pytest.raises(ValueError, match="normalized"):
            factor_state_vector(t, [0])

    def test_factor_density_matrix_invalid_axis_raises(self):
        with pytest.raises((ValueError, IndexError)):
            factor_density_matrix(bell_density(), [5])

    def test_factor_density_matrix_axis_order(self):
        rho0 = np.diag([1, 0]).astype(complex)
        rho1 = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
        t = density_matrix_kronecker_product(rho0, rho1)
        extracted, remainder = factor_density_matrix(t, [1])
        np.testing.assert_allclose(extracted, rho1, atol=1e-10)
        np.testing.assert_allclose(remainder, rho0, atol=1e-10)

    def test_factor_density_matrix_reconstruction(self):
        rho0 = random_unitary(2, 50)[:, 0]
        rho0 = np.outer(rho0, rho0.conj())
        rho1 = random_unitary(2, 51)[:, 0]
        rho1 = np.outer(rho1, rho1.conj())
        t = density_matrix_kronecker_product(rho0, rho1)
        extracted, remainder = factor_density_matrix(t, [0])
        np.testing.assert_allclose(
            density_matrix_kronecker_product(extracted, remainder), t, atol=1e-10
        )


class TestMoreSubStateVector:
    def test_output_is_normalized(self):
        np.random.seed(11)
        a = np.array([1, 1j], dtype=complex) / np.sqrt(2)
        t = np.kron(a, np.array([1, 0], dtype=complex))
        result = sub_state_vector(t, [0])
        assert np.linalg.norm(result) == pytest.approx(1.0, abs=1e-9)

    def test_tensor_three_qubit_keep_two(self):
        np.random.seed(12)
        a = np.array([1, 0], dtype=complex)
        b = np.array([1, 1], dtype=complex) / np.sqrt(2)
        c = np.array([0, 1], dtype=complex)
        t = np.kron(np.kron(a, b), c).reshape(2, 2, 2)
        result = sub_state_vector(t, [0, 1])
        assert result.shape == (2, 2)
        expected = np.kron(a, b).reshape(2, 2)
        assert abs(np.vdot(expected.reshape(-1), result.reshape(-1))) == pytest.approx(
            1.0, abs=1e-9
        )

    def test_single_qubit_input(self):
        np.random.seed(13)
        state = np.array([1, 1], dtype=complex) / np.sqrt(2)
        result = sub_state_vector(state, [0])
        assert result.shape == (2,)
        assert abs(np.vdot(state, result)) == pytest.approx(1.0, abs=1e-9)

    def test_unnormalized_tensor_shape_raises(self):
        with pytest.raises(ValueError, match="normalized"):
            sub_state_vector(np.ones((2, 2)), [0])

    def test_default_of_zero_is_respected(self):
        result = sub_state_vector(bell_state(), [0], default=0)
        assert result == 0


class TestMoreMixture:
    def test_product_state_probability_is_one(self):
        a = np.array([1, 1], dtype=complex) / np.sqrt(2)
        t = np.kron(a, np.array([1, 0], dtype=complex))
        mixture = partial_trace_of_state_vector_as_mixture(t, [0])
        assert len(mixture) == 1
        assert mixture[0][0] == pytest.approx(1.0)

    def test_mixture_components_orthonormal(self):
        mixture = partial_trace_of_state_vector_as_mixture(bell_state(), [0])
        vecs = [v for _, v in mixture]
        gram = np.array([[np.vdot(u, v) for v in vecs] for u in vecs])
        np.testing.assert_allclose(gram, np.eye(len(vecs)), atol=1e-10)

    def test_keep_all_indices(self):
        np.random.seed(14)
        psi = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
        mixture = partial_trace_of_state_vector_as_mixture(psi, [0, 1])
        probs = np.array([p for p, _ in mixture])
        np.testing.assert_allclose(probs.sum(), 1.0, atol=1e-10)

    def test_zero_probability_components_dropped(self):
        mixture = partial_trace_of_state_vector_as_mixture(bell_state(), [0])
        for prob, _ in mixture:
            assert prob > 0

    def test_three_qubit_entangled_mixture_trace(self):
        rng = np.random.default_rng(77)
        psi = rng.standard_normal(8) + 1j * rng.standard_normal(8)
        psi /= np.linalg.norm(psi)
        mixture = partial_trace_of_state_vector_as_mixture(psi, [1])
        probs = np.array([p for p, _ in mixture])
        np.testing.assert_allclose(probs.sum(), 1.0, atol=1e-10)
        for _, vec in mixture:
            assert vec.shape == (2,)


class TestMoreTranspose:
    @pytest.mark.parametrize(
        "axes",
        [
            (0, 1, 2),
            (0, 2, 1),
            (1, 0, 2),
            (1, 2, 0),
            (2, 0, 1),
            (2, 1, 0),
        ],
    )
    def test_all_3d_permutations(self, axes):
        shape = (2, 3, 4)
        t = np.arange(int(np.prod(shape)))
        result = transpose_flattened_array(t, shape, list(axes))
        expected = np.transpose(t.reshape(shape), axes).reshape(-1)
        np.testing.assert_array_equal(result, expected)

    def test_single_axis_is_noop(self):
        t = np.arange(5)
        np.testing.assert_array_equal(transpose_flattened_array(t, (5,), [0]), t)

    def test_density_matrix_round_trip(self):
        t = np.arange(2 * 3 * 2 * 3).reshape(2, 3, 2, 3)
        moved = transpose_density_matrix_to_axis_order(t, [1, 0])
        back = transpose_density_matrix_to_axis_order(moved, [1, 0])
        np.testing.assert_array_equal(back, t)


class TestMoreKronecker:
    def test_trace_multiplicative(self):
        rho1 = np.diag([1, 0]).astype(complex)
        rho2 = np.diag([0.25, 0.75]).astype(complex)
        combined = density_matrix_kronecker_product(rho1, rho2)
        assert np.trace(combined.reshape(4, 4)).real == pytest.approx(1.0, abs=1e-12)
        assert combined.reshape(4, 4)[0, 0] == pytest.approx(0.25)

    def test_state_vector_product_is_outer(self):
        a = np.array([[1, 2], [3, 4]], dtype=complex)
        b = np.array([1j, 2j], dtype=complex)
        result = state_vector_kronecker_product(a, b)
        assert result.shape == (2, 2, 2)
        assert result[0, 0, 0] == pytest.approx(1j)
        assert result[1, 1, 1] == pytest.approx(8j)


class TestMoreMisc:
    def test_phase_delta_three_by_three(self):
        u1 = random_unitary(3, 60)
        theta = -1.234
        u2 = u1 * np.exp(1j * theta)
        assert phase_delta(u1, u2) == pytest.approx(np.exp(1j * theta), abs=1e-10)

    def test_apply_matrix_fractional_swap_style(self):
        # Swap entries 1 and 2 while leaving the rest untouched.
        target = np.array([10, 20, 30, 40], dtype=complex)
        matrix = np.array([[0, 1], [1, 0]], dtype=complex)
        result = apply_matrix_to_slices(target, matrix, [1, 2])
        np.testing.assert_allclose(result, [10, 30, 20, 40])

    def test_apply_matrix_multidim_integer_slices(self):
        target = np.arange(4, dtype=float).reshape(2, 2)
        matrix = np.array([[1, 2], [3, 4]], dtype=float)
        slices = [(0, 0), (1, 1)]
        result = apply_matrix_to_slices(target, matrix, slices)
        expected = target.copy()
        expected[0, 0] = target[0, 0] + 2 * target[1, 1]
        expected[1, 1] = 3 * target[0, 0] + 4 * target[1, 1]
        np.testing.assert_allclose(result, expected)

    def test_to_special_preserves_unitarity(self):
        u = random_unitary(4, 61)
        s = to_special(u)
        np.testing.assert_allclose(s @ s.conj().T, np.eye(4), atol=1e-10)

    def test_to_special_one_by_one(self):
        # A 1x1 unitary is a phase; its special form has determinant 1.
        u = np.array([[1j]])
        result = to_special(u)
        np.testing.assert_allclose(result, [[1.0]], atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(result), 1.0, atol=1e-12)

    def test_can_numpy_support_shape_zero_dimension(self):
        assert can_numpy_support_shape([0, 3])

    def test_can_numpy_support_shape_many_dims(self):
        assert can_numpy_support_shape([1] * 10)


class TestFinalBranches:
    def test_build_from_slices_docstring_sum_into_top(self):
        source = np.arange(27).reshape(3, 3, 3)
        out = np.zeros_like(source)
        args = [
            _BuildFromSlicesArgs((_SliceConfig(axis=1, source_index=i, target_index=2),), 1)
            for i in range(3)
        ]
        result = _build_from_slices(args, source, out)
        expected = np.zeros_like(source)
        expected[:, 2, :] = source.sum(axis=1)
        np.testing.assert_array_equal(result, expected)

    def test_sub_state_vector_large_atol_accepts_mixed_state(self):
        # With a very loose tolerance the dominant eigenvector is accepted.
        np.random.seed(21)
        result = sub_state_vector(bell_state(), [0], atol=2.0)
        assert result.shape == (2,)
        assert np.linalg.norm(result) == pytest.approx(1.0, abs=1e-9)

    def test_mixture_large_atol_treats_entangled_as_pure(self):
        mixture = partial_trace_of_state_vector_as_mixture(bell_state(), [0], atol=2.0)
        assert len(mixture) == 1
        assert mixture[0][0] == pytest.approx(1.0)

    def test_match_global_phase_three_by_three(self):
        a = random_unitary(3, 70)
        b = a * np.exp(2.5j)
        a2, b2 = match_global_phase(a, b)
        np.testing.assert_allclose(a2, b2, atol=1e-10)

    def test_can_numpy_support_dims_direct(self):
        from cirq.linalg.transformations import _can_numpy_support_dims

        assert _can_numpy_support_dims(3)
        assert _can_numpy_support_dims(0)

    def test_phase_delta_returns_complex(self):
        u1 = random_unitary(2, 71)
        u2 = u1 * np.exp(0.9j)
        assert isinstance(phase_delta(u1, u2), complex)

    def test_build_from_slices_real_dtype(self):
        source = np.arange(4.0).reshape(2, 2)
        out = np.zeros((2, 2))
        result = _build_from_slices(
            [_BuildFromSlicesArgs((_SliceConfig(axis=0, source_index=0, target_index=1),), 2.0)],
            source,
            out,
        )
        expected = np.zeros((2, 2))
        expected[1, :] = 2.0 * source[0, :]
        np.testing.assert_array_equal(result, expected)

