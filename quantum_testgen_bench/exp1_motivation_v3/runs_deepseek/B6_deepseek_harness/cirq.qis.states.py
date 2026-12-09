"""Deterministic unit tests for the installed ``cirq.qis.states`` module.

All symbols are imported from the real installed package.
"""

from __future__ import annotations

import numpy as np
import pytest

import cirq
from cirq import value
from cirq.qis import states
from cirq.qis.states import (
    DEFAULT_COMPLEX_DTYPE,
    QuantumState,
    _infer_qid_shape_from_dimension,
    _intersection_explicit_with_min_qudit_dims_qid_shapes,
    _intersection_explicit_with_unfactorized_qid_shapes,
    _intersection_min_qudit_dims_qid_shapes,
    _potential_qid_shapes,
    _qid_shape_from_args,
    _QidShapeSet,
    _qudit_values_to_state_tensor,
    bloch_vector_from_state_vector,
    density_matrix,
    density_matrix_from_state_vector,
    dirac_notation,
    eye_tensor,
    infer_qid_shape,
    one_hot,
    quantum_state,
    to_valid_density_matrix,
    to_valid_state_vector,
    validate_density_matrix,
    validate_indices,
    validate_normalized_state_vector,
    validate_qid_shape,
)


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

COMPLEX64 = np.complex64
COMPLEX128 = np.complex128


def ket(index: int, dim: int, dtype=COMPLEX128) -> np.ndarray:
    """Return a computational basis vector of the given dimension."""
    v = np.zeros(dim, dtype=dtype)
    v[index] = 1
    return v


@pytest.fixture
def bell_vector() -> np.ndarray:
    return np.array([1, 0, 0, 1], dtype=COMPLEX128) / np.sqrt(2)


@pytest.fixture
def bell_density_matrix() -> np.ndarray:
    rho = np.zeros((4, 4), dtype=COMPLEX128)
    psi = np.array([1, 0, 0, 1], dtype=COMPLEX128) / np.sqrt(2)
    rho[:] = np.outer(psi, np.conj(psi))
    return rho


# ---------------------------------------------------------------------------
# Module constants and type aliases
# ---------------------------------------------------------------------------


def test_default_complex_dtype_is_complex64():
    assert DEFAULT_COMPLEX_DTYPE == np.complex64
    assert states.DEFAULT_COMPLEX_DTYPE == np.complex64


def test_state_like_aliases_exist():
    # The typing aliases are part of the public surface; just ensure they are
    # usable in annotations without error.
    assert states.STATE_VECTOR_LIKE is not None
    assert states.QUANTUM_STATE_LIKE is not None
    assert states._NON_INT_STATE_LIKE is not None


# ---------------------------------------------------------------------------
# QuantumState
# ---------------------------------------------------------------------------


class TestQuantumState:
    def test_from_state_vector_properties(self):
        data = ket(1, 2)
        qs = QuantumState(data, (2,))
        assert qs.data is data
        assert qs.qid_shape == (2,)
        assert qs.dtype == COMPLEX128

    def test_infers_qid_shape_when_none(self):
        data = np.array([1, 0, 0, 0], dtype=COMPLEX64)
        qs = QuantumState(data)
        assert qs.qid_shape == (2, 2)

    def test_state_vector_reshapes_flat_data(self):
        data = np.arange(4, dtype=COMPLEX128)
        data = data / np.linalg.norm(data)
        qs = QuantumState(data, (2, 2))
        np.testing.assert_array_equal(qs.state_vector(), data.reshape(4))

    def test_state_tensor_reshapes_to_qid_shape(self):
        data = np.arange(6, dtype=COMPLEX128)
        data = data / np.linalg.norm(data)
        qs = QuantumState(data, (2, 3))
        tensor = qs.state_tensor()
        assert tensor.shape == (2, 3)
        np.testing.assert_array_equal(tensor.reshape(6), data)

    def test_state_tensor_from_tensor_data(self):
        tensor = np.zeros((2, 2), dtype=COMPLEX128)
        tensor[1, 0] = 1
        qs = QuantumState(tensor, (2, 2))
        assert qs.state_tensor().shape == (2, 2)
        np.testing.assert_array_equal(qs.state_vector(), ket(2, 4))

    def test_density_matrix_from_pure_state(self):
        psi = np.array([1, 1j], dtype=COMPLEX128) / np.sqrt(2)
        qs = QuantumState(psi, (2,))
        expected = np.outer(psi, np.conj(psi))
        np.testing.assert_allclose(qs.density_matrix(), expected)

    def test_density_matrix_data_returned_as_is(self, bell_density_matrix):
        qs = QuantumState(bell_density_matrix, (2, 2))
        assert qs._is_density_matrix()
        assert qs.density_matrix() is bell_density_matrix

    def test_state_vector_and_tensor_none_for_density_matrix(self, bell_density_matrix):
        qs = QuantumState(bell_density_matrix, (2, 2))
        assert qs.state_vector() is None
        assert qs.state_tensor() is None

    def test_state_vector_or_density_matrix(self, bell_density_matrix):
        pure = QuantumState(ket(0, 2), (2,))
        np.testing.assert_array_equal(pure.state_vector_or_density_matrix(), ket(0, 2))
        mixed = QuantumState(bell_density_matrix, (2, 2))
        assert mixed.state_vector_or_density_matrix() is bell_density_matrix

    def test_validate_object_method_accepts_dtype(self):
        qs = QuantumState(ket(0, 2, dtype=COMPLEX64), (2,))
        qs.validate(dtype=COMPLEX64)  # should not raise
        with pytest.raises(ValueError, match='invalid dtype'):
            qs.validate(dtype=COMPLEX128)

    def test_validate_rejects_incompatible_shape(self):
        qs = QuantumState(np.zeros((3, 3), dtype=COMPLEX128), (2,), validate=False)
        with pytest.raises(ValueError, match='Invalid quantum state'):
            qs.validate()

    def test_validate_rejects_unnormalized_state(self):
        with pytest.raises(ValueError, match='not normalized'):
            QuantumState(np.array([1, 1], dtype=COMPLEX128), (2,))

    def test_validate_false_skips_checks(self):
        qs = QuantumState(np.array([1, 1], dtype=COMPLEX128), (2,), validate=False)
        assert qs.qid_shape == (2,)

    def test_atol_controls_normalization_tolerance(self):
        almost = np.array([1, 0.1], dtype=COMPLEX128)
        with pytest.raises(ValueError, match='not normalized'):
            QuantumState(almost, (2,))
        QuantumState(almost, (2,), atol=1e-1)  # should not raise

    def test_dim_computed_from_qid_shape(self):
        qs = QuantumState(np.zeros(6, dtype=COMPLEX128) + ket(0, 6), (2, 3))
        assert qs._dim == 6


# ---------------------------------------------------------------------------
# quantum_state
# ---------------------------------------------------------------------------


class TestQuantumStateFunction:
    def test_int_basis_state(self):
        qs = quantum_state(2, (2, 2))
        np.testing.assert_array_equal(qs.state_vector(), ket(2, 4))
        assert qs.qid_shape == (2, 2)
        assert qs.dtype == DEFAULT_COMPLEX_DTYPE

    def test_int_basis_state_with_qudits(self):
        qs = quantum_state(4, (3, 2))
        np.testing.assert_array_equal(qs.state_vector(), ket(4, 6))

    def test_int_without_qid_shape_raises(self):
        with pytest.raises(ValueError, match='ambiguous'):
            quantum_state(3)

    @pytest.mark.parametrize('bad', [-1, 4, 100])
    def test_int_out_of_range_raises(self, bad):
        with pytest.raises(ValueError, match='out of range'):
            quantum_state(bad, (2, 2))

    @pytest.mark.parametrize('idx', [0, 1, 2, 5])
    def test_int_in_range(self, idx):
        qs = quantum_state(idx, (2, 3))
        np.testing.assert_array_equal(qs.state_vector(), ket(idx, 6))

    def test_explicit_complex_state_vector(self):
        psi = np.array([0, 1, 0, 0], dtype=COMPLEX128)
        qs = quantum_state(psi)
        assert qs.qid_shape == (2, 2)

    def test_per_qudit_computational_basis_values(self):
        qs = quantum_state(np.array([0, 1]), (2, 2))
        assert qs.state_tensor().shape == (2, 2)
        np.testing.assert_array_equal(qs.state_vector(), ket(1, 4))

    def test_qudit_values_from_list(self):
        qs = quantum_state([1, 0], (2, 2))
        np.testing.assert_array_equal(qs.state_vector(), ket(2, 4))

    def test_ambiguous_non_complex_vector_raises(self):
        # len(qid_shape) == prod(qid_shape) == 1, and data is non-complex.
        with pytest.raises(ValueError, match='ambiguous'):
            quantum_state(np.array([0]), (1,))

    def test_copy_false_shares_memory_for_ndarray(self):
        psi = ket(0, 2)
        qs = quantum_state(psi, (2,))
        assert qs.data is psi

    def test_copy_true_does_not_share_memory(self):
        psi = ket(0, 2)
        qs = quantum_state(psi, (2,), copy=True)
        assert qs.data is not psi
        np.testing.assert_array_equal(qs.data, psi)

    def test_dtype_casts_and_copies(self):
        psi = ket(0, 2, dtype=COMPLEX128)
        qs = quantum_state(psi, (2,), dtype=COMPLEX64)
        assert qs.dtype == COMPLEX64
        assert qs.data is not psi

    def test_validate_false_allows_unnormalized(self):
        psi = np.array([1, 1], dtype=COMPLEX128)
        qs = quantum_state(psi, (2,), validate=False)
        np.testing.assert_array_equal(qs.state_vector(), psi)

    def test_validate_true_rejects_unnormalized(self):
        with pytest.raises(ValueError, match='not normalized'):
            quantum_state(np.array([1, 1], dtype=COMPLEX128), (2,))

    def test_quantum_state_passthrough_is_identity(self):
        qs = quantum_state(ket(0, 2), (2,))
        assert quantum_state(qs, (2,)) is qs

    def test_quantum_state_qid_shape_mismatch_raises(self):
        qs = quantum_state(ket(0, 4), (2, 2))
        with pytest.raises(ValueError, match='must be the same'):
            quantum_state(qs, (4,))

    def test_quantum_state_copy_creates_new_object(self):
        qs = quantum_state(ket(0, 2), (2,))
        copied = quantum_state(qs, (2,), copy=True)
        assert copied is not qs
        assert copied.data is not qs.data
        assert copied.qid_shape == qs.qid_shape

    def test_quantum_state_dtype_conversion(self):
        qs = quantum_state(ket(0, 2, dtype=COMPLEX128), (2,))
        converted = quantum_state(qs, (2,), dtype=COMPLEX64)
        assert converted is not qs
        assert converted.dtype == COMPLEX64

    def test_quantum_state_validates_after_copy(self):
        qs = quantum_state(ket(0, 2), (2,), validate=False)
        # validate=False on the inner call, validate=True here forces check.
        assert quantum_state(qs, (2,), validate=True) is qs

    def test_quantum_state_same_dtype_returns_identity(self):
        qs = quantum_state(ket(0, 2, dtype=COMPLEX64), (2,))
        assert quantum_state(qs, (2,), dtype=COMPLEX64) is qs

    def test_quantum_state_dtype_conversion_is_new_object(self):
        qs = quantum_state(ket(0, 2, dtype=COMPLEX128), (2,))
        converted = quantum_state(qs, (2,), dtype=COMPLEX64)
        assert converted is not qs
        assert converted.dtype == COMPLEX64
        assert converted.qid_shape == (2,)

    def test_copy_and_dtype_together(self):
        psi = ket(0, 2, dtype=COMPLEX128)
        qs = quantum_state(psi, (2,), copy=True, dtype=COMPLEX64)
        assert qs.data is not psi
        assert qs.dtype == COMPLEX64

    def test_per_qudit_values_explicit_dtype(self):
        qs = quantum_state(np.array([0, 1]), (2, 2), dtype=COMPLEX128)
        assert qs.dtype == COMPLEX128
        np.testing.assert_array_equal(qs.state_vector(), ket(1, 4))

    def test_product_state(self):
        q0, q1 = cirq.LineQubit.range(2)
        ps = value.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
        qs = quantum_state(ps)
        assert qs.qid_shape == (2, 2)
        assert qs.dtype == DEFAULT_COMPLEX_DTYPE
        np.testing.assert_array_equal(qs.state_vector(), ket(1, 4))

    def test_product_state_explicit_dtype(self):
        q0 = cirq.LineQubit(0)
        ps = value.ProductState({q0: cirq.KET_ZERO})
        qs = quantum_state(ps, dtype=COMPLEX128)
        assert qs.dtype == COMPLEX128

    def test_product_state_qid_shape_mismatch_raises(self):
        q0 = cirq.LineQubit(0)
        ps = value.ProductState({q0: cirq.KET_ZERO})
        with pytest.raises(ValueError, match='must be the same'):
            quantum_state(ps, (3, 3))

    def test_tensor_data_validated(self):
        tensor = np.zeros((2, 3), dtype=COMPLEX128)
        tensor[1, 2] = 1
        qs = quantum_state(tensor, (2, 3))
        assert qs.qid_shape == (2, 3)

    def test_non_square_tensor_infers_shape(self):
        tensor = np.zeros((2, 2, 2), dtype=COMPLEX128)
        tensor[0, 0, 0] = 1
        qs = quantum_state(tensor)
        assert qs.qid_shape == (2, 2, 2)

    def test_non_complex_vector_not_matching_shape_validates(self):
        # Length mismatch with qid_shape prevents per-qudit interpretation, so
        # the integer vector is validated as amplitudes and fails normalization.
        with pytest.raises(ValueError, match='not normalized'):
            quantum_state(np.array([0, 1, 2]), (3,))

    def test_out_of_range_int_raises_even_without_validation(self):
        with pytest.raises(ValueError, match='out of range'):
            quantum_state(5, (2,), validate=False)

    def test_int_dtype_is_respected(self):
        qs = quantum_state(1, (2,), dtype=COMPLEX128)
        assert qs.dtype == COMPLEX128

    def test_quantum_state_validates_existing_state_on_request(self):
        qs = QuantumState(np.array([1, 1], dtype=COMPLEX128), (2,), validate=False)
        with pytest.raises(ValueError, match='not normalized'):
            quantum_state(qs, (2,))


# ---------------------------------------------------------------------------
# density_matrix
# ---------------------------------------------------------------------------


class TestDensityMatrixFunction:
    def test_non_square_raises(self):
        with pytest.raises(ValueError, match='square matrix'):
            density_matrix(np.zeros((2, 3), dtype=COMPLEX128))

    def test_non_2d_raises(self):
        with pytest.raises(ValueError, match='square matrix'):
            density_matrix(np.zeros(4, dtype=COMPLEX128))

    def test_infers_qid_shape_power_of_two(self):
        qs = density_matrix(np.eye(4, dtype=COMPLEX128) / 4)
        assert qs.qid_shape == (2, 2)

    def test_infers_single_qudit_for_non_power_of_two(self):
        qs = density_matrix(np.eye(3, dtype=COMPLEX128) / 3)
        assert qs.qid_shape == (3,)

    def test_explicit_qid_shape(self):
        qs = density_matrix(np.eye(4, dtype=COMPLEX128) / 4, (2, 2))
        assert qs.qid_shape == (2, 2)

    def test_copy_false_shares_memory(self):
        rho = np.eye(2, dtype=COMPLEX128) / 2
        qs = density_matrix(rho, (2,))
        assert qs.data is rho

    def test_copy_true_does_not_share_memory(self):
        rho = np.eye(2, dtype=COMPLEX128) / 2
        qs = density_matrix(rho, (2,), copy=True)
        assert qs.data is not rho
        np.testing.assert_array_equal(qs.data, rho)

    def test_validation_rejects_bad_trace(self):
        with pytest.raises(ValueError, match='trace 1'):
            density_matrix(np.eye(2, dtype=COMPLEX128), (2,))

    def test_validate_false_skips(self):
        qs = density_matrix(np.eye(2, dtype=COMPLEX128), (2,), validate=False)
        assert qs.qid_shape == (2,)


# ---------------------------------------------------------------------------
# shape inference helpers
# ---------------------------------------------------------------------------


class TestInferQidShapeFromDimension:
    @pytest.mark.parametrize(
        'dim,expected',
        [
            (0, (0,)),
            (1, ()),
            (2, (2,)),
            (3, (3,)),
            (4, (2, 2)),
            (5, (5,)),
            (8, (2, 2, 2)),
            (9, (9,)),
            (16, (2, 2, 2, 2)),
        ],
    )
    def test_values(self, dim, expected):
        assert _infer_qid_shape_from_dimension(dim) == expected


class TestPotentialQidShapes:
    def test_quantum_state(self):
        qs = QuantumState(ket(0, 4), (2, 2))
        result = _potential_qid_shapes(qs)
        assert result.explicit_qid_shapes == {(2, 2)}
        assert result.unfactorized_total_dimension is None
        assert result.min_qudit_dimensions is None

    def test_product_state(self):
        q0, q1 = cirq.LineQubit.range(2)
        ps = value.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
        result = _potential_qid_shapes(ps)
        assert result.explicit_qid_shapes == {(2, 2)}

    def test_single_qudit_complex_vector(self):
        result = _potential_qid_shapes(np.array([1, 0, 0], dtype=COMPLEX128))
        assert result.unfactorized_total_dimension == 3
        assert result.min_qudit_dimensions is None

    def test_integer_vector_gives_min_qudit_dimensions(self):
        result = _potential_qid_shapes(np.array([0, 1, 2]))
        assert result.min_qudit_dimensions == (1, 2, 3)
        assert result.unfactorized_total_dimension == 3

    def test_sequence_is_converted(self):
        result = _potential_qid_shapes([0, 1])
        assert result.min_qudit_dimensions == (1, 2)

    def test_density_matrix_shape(self):
        result = _potential_qid_shapes(np.eye(2, dtype=COMPLEX128))
        assert result.explicit_qid_shapes == {(2, 2)}
        assert result.unfactorized_total_dimension == 2

    def test_state_tensor(self):
        result = _potential_qid_shapes(np.zeros((2, 2, 2), dtype=COMPLEX128))
        assert result.explicit_qid_shapes == {(2, 2, 2)}
        assert result.unfactorized_total_dimension is None

    def test_bool_vector_is_integer_like(self):
        result = _potential_qid_shapes(np.array([True, False]))
        assert result.min_qudit_dimensions == (2, 1)


class TestInferQidShape:
    def test_no_states_raises(self):
        with pytest.raises(ValueError, match='No states'):
            infer_qid_shape()

    def test_all_integers_uses_minimal_dimension(self):
        assert infer_qid_shape(0) == (1,)
        assert infer_qid_shape(3) == (4,)
        assert infer_qid_shape(0, 5, 2) == (6,)

    def test_complex_vector_power_of_two(self):
        assert infer_qid_shape(np.array([1, 0, 0, 0], dtype=COMPLEX128)) == (2, 2)

    def test_complex_vector_single_qudit(self):
        assert infer_qid_shape(np.array([1, 0, 0], dtype=COMPLEX128)) == (3,)

    def test_quantum_state_uses_explicit_shape(self):
        qs = QuantumState(ket(0, 6), (2, 3))
        assert infer_qid_shape(qs) == (2, 3)

    def test_product_state(self):
        q0, q1 = cirq.LineQubit.range(2)
        ps = value.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
        assert infer_qid_shape(ps) == (2, 2)

    def test_state_tensor(self):
        assert infer_qid_shape(np.zeros((2, 3, 2), dtype=COMPLEX128)) == (2, 3, 2)

    def test_density_matrix_shape_is_ambiguous(self):
        with pytest.raises(ValueError, match='ambiguous'):
            infer_qid_shape(np.eye(2, dtype=COMPLEX128))

    def test_non_complex_vector_is_ambiguous(self):
        with pytest.raises(ValueError, match='ambiguous'):
            infer_qid_shape(np.array([1, 0]))

    def test_multiple_complex_vectors_intersect(self):
        a = np.array([1, 0, 0, 0], dtype=COMPLEX128)
        b = np.array([0, 0, 0, 1], dtype=COMPLEX128)
        assert infer_qid_shape(a, b) == (2, 2)

    def test_disjoint_shapes_fail(self):
        a = QuantumState(ket(0, 4), (2, 2))
        b = QuantumState(ket(0, 3), (3,))
        with pytest.raises(ValueError, match='Failed to infer'):
            infer_qid_shape(a, b)

    def test_integer_too_high_for_inferred_shape(self):
        a = np.array([1, 0, 0, 0], dtype=COMPLEX128)
        with pytest.raises(ValueError, match='too high'):
            infer_qid_shape(5, a)

    def test_integer_within_inferred_shape(self):
        a = np.array([1, 0, 0, 0], dtype=COMPLEX128)
        assert infer_qid_shape(3, a) == (2, 2)

    def test_quantum_state_and_compatible_integer(self):
        qs = QuantumState(ket(0, 4), (2, 2))
        assert infer_qid_shape(qs, 2) == (2, 2)

    def test_min_qudit_dimensions_intersection(self):
        # Two per-qudit-value vectors agree on a minimum shape, but the
        # resulting shape still has ambiguity in the dimensions.
        with pytest.raises(ValueError, match='ambiguous'):
            infer_qid_shape(np.array([0, 1]), np.array([1, 0]))

    def test_explicit_shape_intersected_with_min_qudit_dims(self):
        qs = QuantumState(ket(0, 4), (2, 2))
        vals = np.array([0, 0])
        assert infer_qid_shape(qs, vals) == (2, 2)

    def test_explicit_shape_intersected_with_unfactorized_dim(self):
        qs = QuantumState(ket(0, 4), (2, 2))
        vec = np.array([1, 0, 0, 0], dtype=COMPLEX128)
        assert infer_qid_shape(qs, vec) == (2, 2)

    def test_complex_list_is_accepted(self):
        assert infer_qid_shape([1j, 0]) == (2,)

    def test_single_amplitude_vector(self):
        assert infer_qid_shape(np.array([1j], dtype=COMPLEX128)) == ()

    def test_bool_vector_is_ambiguous(self):
        with pytest.raises(ValueError, match='ambiguous'):
            infer_qid_shape(np.array([True, False]))


# ---------------------------------------------------------------------------
# _QidShapeSet and intersection helpers
# ---------------------------------------------------------------------------


class TestQidShapeSet:
    def test_empty_set_infers_none(self):
        assert _QidShapeSet().infer_qid_shape() is None

    def test_defaults(self):
        s = _QidShapeSet()
        assert s.explicit_qid_shapes == set()
        assert s.unfactorized_total_dimension is None
        assert s.min_qudit_dimensions is None

    def test_single_explicit_shape(self):
        assert _QidShapeSet(explicit_qid_shapes={(2, 3)}).infer_qid_shape() == (2, 3)

    def test_unfactorized_infers_from_dimension(self):
        assert _QidShapeSet(unfactorized_total_dimension=4).infer_qid_shape() == (2, 2)

    def test_min_qudit_dimensions_is_ambiguous(self):
        with pytest.raises(ValueError, match='ambiguous'):
            _QidShapeSet(min_qudit_dimensions=(2, 3)).infer_qid_shape()

    def test_multiple_explicit_shapes_is_ambiguous(self):
        with pytest.raises(ValueError, match='ambiguous'):
            _QidShapeSet(explicit_qid_shapes={(2,), (3,)}).infer_qid_shape()

    def test_explicit_plus_unfactorized_is_ambiguous(self):
        with pytest.raises(ValueError, match='ambiguous'):
            _QidShapeSet(
                explicit_qid_shapes={(2, 2)}, unfactorized_total_dimension=4
            ).infer_qid_shape()

    def test_infer_pops_explicit_shape(self):
        s = _QidShapeSet(explicit_qid_shapes={(2, 2)})
        assert s.infer_qid_shape() == (2, 2)
        assert s.explicit_qid_shapes == set()
        assert s.infer_qid_shape() is None

    def test_intersection_explicit_with_explicit(self):
        a = _QidShapeSet(explicit_qid_shapes={(2, 2), (2,)})
        b = _QidShapeSet(explicit_qid_shapes={(2,)})
        result = a.intersection_subset(b)
        assert result.explicit_qid_shapes == {(2,)}

    def test_intersection_explicit_with_unfactorized(self):
        a = _QidShapeSet(explicit_qid_shapes={(2, 2), (3,)})
        b = _QidShapeSet(unfactorized_total_dimension=4)
        result = a.intersection_subset(b)
        assert result.explicit_qid_shapes == {(2, 2)}

    def test_intersection_unfactorized_with_explicit(self):
        a = _QidShapeSet(unfactorized_total_dimension=4)
        b = _QidShapeSet(explicit_qid_shapes={(2, 2), (3,)})
        result = a.intersection_subset(b)
        assert result.explicit_qid_shapes == {(2, 2)}
        assert result.unfactorized_total_dimension is None

    def test_intersection_explicit_with_min_qudit_dims(self):
        a = _QidShapeSet(explicit_qid_shapes={(2, 2), (3, 3)})
        b = _QidShapeSet(min_qudit_dimensions=(2, 3))
        result = a.intersection_subset(b)
        assert result.explicit_qid_shapes == {(3, 3)}

    def test_intersection_min_qudit_dims_with_explicit(self):
        a = _QidShapeSet(min_qudit_dimensions=(2, 3))
        b = _QidShapeSet(explicit_qid_shapes={(2, 2), (3, 3)})
        result = a.intersection_subset(b)
        assert result.explicit_qid_shapes == {(3, 3)}
        assert result.min_qudit_dimensions is None

    def test_intersection_min_qudit_dims_with_min_qudit_dims(self):
        a = _QidShapeSet(min_qudit_dimensions=(2, 3))
        b = _QidShapeSet(min_qudit_dimensions=(3, 1))
        result = a.intersection_subset(b)
        assert result.min_qudit_dimensions == (3, 3)

    def test_intersection_min_qudit_dims_different_length_is_none(self):
        a = _QidShapeSet(min_qudit_dimensions=(2, 3))
        b = _QidShapeSet(min_qudit_dimensions=(3,))
        result = a.intersection_subset(b)
        assert result.min_qudit_dimensions is None

    def test_intersection_matching_unfactorized_dimensions_preserved(self):
        a = _QidShapeSet(unfactorized_total_dimension=4)
        b = _QidShapeSet(unfactorized_total_dimension=4)
        result = a.intersection_subset(b)
        assert result.unfactorized_total_dimension == 4

    def test_intersection_mismatched_unfactorized_dimensions_dropped(self):
        a = _QidShapeSet(unfactorized_total_dimension=4)
        b = _QidShapeSet(unfactorized_total_dimension=6)
        result = a.intersection_subset(b)
        assert result.unfactorized_total_dimension is None


class TestIntersectionHelpers:
    def test_explicit_with_unfactorized(self):
        result = _intersection_explicit_with_unfactorized_qid_shapes({(2, 2), (3,)}, 4)
        assert result == {(2, 2)}

    def test_explicit_with_unfactorized_empty(self):
        result = _intersection_explicit_with_unfactorized_qid_shapes({(3,)}, 4)
        assert result == set()

    def test_explicit_with_min_qudit_dims(self):
        result = _intersection_explicit_with_min_qudit_dims_qid_shapes(
            {(2, 2), (3, 3), (2,)}, (2, 3)
        )
        assert result == {(3, 3)}

    def test_explicit_with_min_qudit_dims_length_mismatch(self):
        result = _intersection_explicit_with_min_qudit_dims_qid_shapes({(2, 2)}, (2, 3, 4))
        assert result == set()

    def test_min_qudit_dims_same_length(self):
        assert _intersection_min_qudit_dims_qid_shapes((2, 3), (4, 1)) == (4, 3)

    def test_min_qudit_dims_different_length(self):
        assert _intersection_min_qudit_dims_qid_shapes((2, 3), (4,)) is None


# ---------------------------------------------------------------------------
# bloch_vector_from_state_vector
# ---------------------------------------------------------------------------


class TestBlochVector:
    def test_basis_states(self):
        np.testing.assert_allclose(bloch_vector_from_state_vector(ket(0, 2), 0), [0, 0, 1])
        np.testing.assert_allclose(bloch_vector_from_state_vector(ket(1, 2), 0), [0, 0, -1])

    def test_plus_state(self):
        plus = np.array([1, 1], dtype=COMPLEX128) / np.sqrt(2)
        np.testing.assert_allclose(bloch_vector_from_state_vector(plus, 0), [1, 0, 0])

    def test_imaginary_state(self):
        psi = np.array([1, 1j], dtype=COMPLEX128) / np.sqrt(2)
        np.testing.assert_allclose(bloch_vector_from_state_vector(psi, 0), [0, 1, 0])

    def test_second_qubit_index(self, bell_vector):
        # Bell state: each qubit's reduced state is maximally mixed.
        np.testing.assert_allclose(bloch_vector_from_state_vector(bell_vector, 0), [0, 0, 0])
        np.testing.assert_allclose(bloch_vector_from_state_vector(bell_vector, 1), [0, 0, 0])

    def test_product_state_second_qubit(self):
        psi = np.kron(ket(0, 2), ket(1, 2))
        np.testing.assert_allclose(bloch_vector_from_state_vector(psi, 1), [0, 0, -1])

    def test_out_of_range_raises(self):
        with pytest.raises(IndexError):
            bloch_vector_from_state_vector(ket(0, 2), 1)

    def test_returns_length_three_float_array(self):
        v = bloch_vector_from_state_vector(ket(0, 2), 0)
        assert v.shape == (3,)
        assert v.dtype == np.float32

    def test_qudit_qid_shape(self):
        psi = np.zeros(6, dtype=COMPLEX128)
        psi[0] = 1
        np.testing.assert_allclose(
            bloch_vector_from_state_vector(psi, 0, qid_shape=(2, 3)), [0, 0, 1]
        )

    def test_qid_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            bloch_vector_from_state_vector(ket(0, 2), 0, qid_shape=(2, 2))


# ---------------------------------------------------------------------------
# density_matrix_from_state_vector
# ---------------------------------------------------------------------------


class TestDensityMatrixFromStateVector:
    def test_indices_none_is_outer_product(self):
        psi = np.array([1, 1j], dtype=COMPLEX128) / np.sqrt(2)
        result = density_matrix_from_state_vector(psi)
        np.testing.assert_allclose(result, np.outer(psi, np.conj(psi)))

    def test_full_bell_density_matrix(self, bell_vector):
        result = density_matrix_from_state_vector(bell_vector, [0, 1])
        assert result.shape == (4, 4)
        np.testing.assert_allclose(np.trace(result), 1)

    def test_partial_trace_gives_maximally_mixed(self, bell_vector):
        for idx in ([0], [1]):
            result = density_matrix_from_state_vector(bell_vector, idx)
            np.testing.assert_allclose(result, np.eye(2) / 2)

    def test_empty_indices_gives_scalar_one(self, bell_vector):
        result = density_matrix_from_state_vector(bell_vector, [])
        np.testing.assert_allclose(result, np.array([[1.0 + 0j]]))

    def test_product_state_partial_trace(self):
        psi = np.kron(ket(0, 2), ket(1, 2))
        np.testing.assert_allclose(
            density_matrix_from_state_vector(psi, [1]), np.array([[0, 0], [0, 1]], dtype=complex)
        )

    def test_qid_shape_single_qudit(self):
        psi = np.array([1, 0, 0], dtype=COMPLEX128)
        np.testing.assert_allclose(density_matrix_from_state_vector(psi, [0], qid_shape=(3,)),
                                   np.diag([1, 0, 0]))

    def test_list_input_is_not_supported(self):
        # The function expects an ndarray and accesses ``.size`` directly.
        with pytest.raises(AttributeError):
            density_matrix_from_state_vector([1, 0], [0])

    def test_invalid_size_without_shape_raises(self):
        with pytest.raises(ValueError):
            density_matrix_from_state_vector(np.zeros(3, dtype=COMPLEX128))

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            density_matrix_from_state_vector(np.zeros(3, dtype=COMPLEX128), [0], qid_shape=(2,))

    def test_negative_index_raises(self):
        with pytest.raises(IndexError, match='Negative'):
            density_matrix_from_state_vector(ket(0, 2), [-1])

    def test_out_of_range_index_raises(self):
        with pytest.raises(IndexError, match='Out of range'):
            density_matrix_from_state_vector(ket(0, 2), [5])

    def test_traced_density_matrix_is_hermitian_trace_one(self, bell_vector):
        result = density_matrix_from_state_vector(bell_vector, [0])
        np.testing.assert_allclose(result, result.conj().T)
        np.testing.assert_allclose(np.trace(result), 1)

    def test_duplicate_indices_raise(self, bell_vector):
        with pytest.raises(ValueError):
            density_matrix_from_state_vector(bell_vector, [0, 0])

    def test_multi_qudit_partial_trace(self):
        # |0> on qudit 0 (dim 2) + |1> on qudit 1 (dim 3), tensor shape (2, 3).
        psi = np.zeros(6, dtype=COMPLEX128)
        psi[0 * 3 + 1] = 1  # qudit0=0, qudit1=1
        result = density_matrix_from_state_vector(psi, [1], qid_shape=(2, 3))
        np.testing.assert_allclose(result, np.diag([0, 1, 0]))


# ---------------------------------------------------------------------------
# dirac_notation
# ---------------------------------------------------------------------------


class TestDiracNotation:
    def test_basis_states(self):
        assert dirac_notation(ket(0, 2)) == '|0⟩'
        assert dirac_notation(ket(1, 2)) == '|1⟩'

    def test_superposition_and_negative_sign(self):
        psi = np.array([1, -1], dtype=COMPLEX128) / np.sqrt(2)
        assert dirac_notation(psi) == '0.71|0⟩ - 0.71|1⟩'

    def test_plus_separator(self):
        psi = np.array([1, 1], dtype=COMPLEX128) / np.sqrt(2)
        assert dirac_notation(psi) == '0.71|0⟩ + 0.71|1⟩'

    def test_zero_state_returns_zero(self):
        assert dirac_notation(np.zeros(2, dtype=COMPLEX128)) == '0'

    def test_imaginary_component(self):
        assert dirac_notation(np.array([1j, 0], dtype=COMPLEX128)) == '1j|0⟩'
        assert dirac_notation(np.array([0, -1j], dtype=COMPLEX128)) == '-1j|1⟩'

    def test_decimals_parameter(self):
        psi = np.array([0.123456, 0], dtype=COMPLEX128)
        assert dirac_notation(psi, decimals=3) == '0.123|0⟩'

    def test_drop_rounds_to_zero(self):
        psi = np.array([1, 1e-6], dtype=COMPLEX128)
        assert dirac_notation(psi) == '|0⟩'

    def test_multi_qubit_labels(self):
        assert dirac_notation(ket(0, 4)) == '|00⟩'
        assert dirac_notation(ket(3, 4)) == '|11⟩'
        assert dirac_notation(ket(2, 4)) == '|10⟩'

    def test_single_qudit_with_shape(self):
        assert dirac_notation(ket(0, 3), qid_shape=(3,)) == '|0⟩'

    def test_digit_separator_for_large_dimension(self):
        # Dimensions >= 10 use a comma separator inside the ket label.
        psi = ket(0, 10)
        assert dirac_notation(psi, qid_shape=(10,)) == '|0⟩'
        psi2 = np.zeros(20, dtype=COMPLEX128)
        psi2[11] = 1
        assert dirac_notation(psi2, qid_shape=(10, 2)) == '|5,1⟩'

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match='incorrect size'):
            dirac_notation(ket(0, 4), qid_shape=(2,))

    def test_complex_coefficient(self):
        psi = np.array([(1 + 1j) / np.sqrt(2), 0], dtype=COMPLEX128)
        assert dirac_notation(psi) == '(0.71+0.71j)|0⟩'

    def test_decimals_zero(self):
        assert dirac_notation(np.array([0.99999, 0], dtype=COMPLEX128), decimals=0) == '|0⟩'

    def test_non_power_of_two_default_shape_raises(self):
        with pytest.raises(ValueError, match='incorrect size'):
            dirac_notation(np.zeros(3, dtype=COMPLEX128))


# ---------------------------------------------------------------------------
# to_valid_state_vector
# ---------------------------------------------------------------------------


class TestToValidStateVector:
    def test_int_representation(self):
        result = to_valid_state_vector(2, 2)
        np.testing.assert_array_equal(result, ket(2, 4))

    def test_int_with_qid_shape(self):
        result = to_valid_state_vector(1, qid_shape=(2, 2))
        np.testing.assert_array_equal(result, ket(1, 4))

    def test_ndarray_representation_is_copied(self):
        psi = ket(0, 2)
        result = to_valid_state_vector(psi, 1)
        np.testing.assert_array_equal(result, psi)
        result[0] = 5
        assert psi[0] == 1  # input untouched

    def test_per_qudit_values(self):
        result = to_valid_state_vector(np.array([0, 1]), qid_shape=(2, 2))
        np.testing.assert_array_equal(result, ket(1, 4))

    def test_qid_shape_single_qudit(self):
        result = to_valid_state_vector(np.array([1, 0, 0], dtype=COMPLEX128), qid_shape=(3,))
        np.testing.assert_array_equal(result, ket(0, 3))

    def test_num_qubits_qid_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match='num_qubits != len'):
            to_valid_state_vector(ket(0, 4), 3, qid_shape=(2, 2))

    def test_cannot_infer_raises(self):
        with pytest.raises(ValueError, match='Failed to infer'):
            to_valid_state_vector([1, 0])

    def test_unnormalized_raises(self):
        with pytest.raises(ValueError, match='not normalized'):
            to_valid_state_vector(np.array([1, 1], dtype=COMPLEX128), 1)

    def test_dtype_is_cast(self):
        result = to_valid_state_vector(ket(0, 2, dtype=COMPLEX128), 1, dtype=COMPLEX64)
        assert result.dtype == COMPLEX64
        np.testing.assert_array_equal(result, ket(0, 2))

    def test_atol(self):
        psi = np.array([1, 0.1], dtype=COMPLEX128)
        with pytest.raises(ValueError, match='not normalized'):
            to_valid_state_vector(psi, 1)
        to_valid_state_vector(psi, 1, atol=1e-1)

    def test_product_state(self):
        q0, q1 = cirq.LineQubit.range(2)
        ps = value.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
        result = to_valid_state_vector(ps)
        np.testing.assert_array_equal(result, ket(1, 4))

    def test_product_state_num_qubits_overridden(self):
        q0 = cirq.LineQubit(0)
        ps = value.ProductState({q0: cirq.KET_ZERO})
        # num_qubits is ignored / overwritten by len(ProductState).
        result = to_valid_state_vector(ps)
        np.testing.assert_array_equal(result, ket(0, 2))

    def test_out_of_range_int_raises(self):
        with pytest.raises(ValueError, match='out of range'):
            to_valid_state_vector(4, 2)


# ---------------------------------------------------------------------------
# _qudit_values_to_state_tensor
# ---------------------------------------------------------------------------


class TestQuditValuesToStateTensor:
    def test_basic(self):
        result = _qudit_values_to_state_tensor(
            state_vector=np.array([0, 1]), qid_shape=(2, 2), dtype=None
        )
        assert result.shape == (2, 2)
        assert result.dtype == DEFAULT_COMPLEX_DTYPE
        assert result[0, 1] == 1

    def test_explicit_dtype(self):
        result = _qudit_values_to_state_tensor(
            state_vector=np.array([1, 0]), qid_shape=(2, 3), dtype=COMPLEX128
        )
        assert result.dtype == COMPLEX128
        assert result[1, 0] == 1

    def test_out_of_bounds_raises(self):
        with pytest.raises(ValueError, match='out of bounds'):
            _qudit_values_to_state_tensor(
                state_vector=np.array([0, 2]), qid_shape=(2, 2), dtype=None
            )

    def test_negative_value_raises(self):
        with pytest.raises(ValueError, match='out of bounds'):
            _qudit_values_to_state_tensor(
                state_vector=np.array([-1, 0]), qid_shape=(2, 2), dtype=None
            )


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


class TestValidateNormalizedStateVector:
    def test_valid(self):
        validate_normalized_state_vector(ket(0, 2), qid_shape=(2,))

    def test_dtype_mismatch_raises(self):
        with pytest.raises(ValueError, match='invalid dtype'):
            validate_normalized_state_vector(ket(0, 2), qid_shape=(2,), dtype=COMPLEX64)

    def test_wrong_size_raises(self):
        with pytest.raises(ValueError, match='incorrect size'):
            validate_normalized_state_vector(ket(0, 2), qid_shape=(2, 2))

    def test_not_normalized_raises(self):
        with pytest.raises(ValueError, match='not normalized'):
            validate_normalized_state_vector(
                np.array([1, 1], dtype=COMPLEX128), qid_shape=(2,)
            )

    def test_atol_permits_small_deviation(self):
        psi = np.array([1, 0.1], dtype=COMPLEX128)
        with pytest.raises(ValueError):
            validate_normalized_state_vector(psi, qid_shape=(2,))
        validate_normalized_state_vector(psi, qid_shape=(2,), atol=1e-1)


class TestValidateQidShape:
    def test_none_infers_power_of_two(self):
        assert validate_qid_shape(np.zeros(4, dtype=COMPLEX128), None) == (2, 2)

    def test_none_with_single_qudit_size_raises(self):
        # Without an explicit qid_shape, qubits are assumed, so size 3 fails.
        with pytest.raises(ValueError):
            validate_qid_shape(np.zeros(3, dtype=COMPLEX128), None)

    def test_none_invalid_size_raises(self):
        with pytest.raises(ValueError):
            validate_qid_shape(np.zeros(6, dtype=COMPLEX128), None)

    def test_explicit_matching(self):
        assert validate_qid_shape(np.zeros(6, dtype=COMPLEX128), (2, 3)) == (2, 3)

    def test_explicit_mismatch_raises(self):
        with pytest.raises(ValueError):
            validate_qid_shape(np.zeros(4, dtype=COMPLEX128), (3, 3))

    def test_single_amplitude_size_one_none(self):
        assert validate_qid_shape(np.zeros(1, dtype=COMPLEX128), None) == ()

    def test_zero_size_raises(self):
        with pytest.raises(ValueError):
            validate_qid_shape(np.zeros(0, dtype=COMPLEX128), None)


class TestValidateIndices:
    def test_valid(self):
        validate_indices(3, [0, 2])

    def test_empty(self):
        validate_indices(3, [])

    def test_negative_raises(self):
        with pytest.raises(IndexError, match='Negative'):
            validate_indices(3, [0, -1])

    def test_out_of_range_raises(self):
        with pytest.raises(IndexError, match='Out of range'):
            validate_indices(3, [3])

    def test_boundary(self):
        validate_indices(3, [2])


# ---------------------------------------------------------------------------
# to_valid_density_matrix / validate_density_matrix
# ---------------------------------------------------------------------------


class TestToValidDensityMatrix:
    def test_matrix_representation(self, bell_density_matrix):
        result = to_valid_density_matrix(bell_density_matrix, 2)
        assert result.shape == (4, 4)
        np.testing.assert_allclose(result, bell_density_matrix)

    def test_state_vector_representation(self):
        result = to_valid_density_matrix(np.array([1, 0, 0, 1], dtype=COMPLEX128) / np.sqrt(2), 2)
        assert result.shape == (4, 4)
        np.testing.assert_allclose(np.trace(result), 1)

    def test_int_representation(self):
        result = to_valid_density_matrix(1, 2)
        assert result.shape == (4, 4)
        assert result[1, 1] == 1

    def test_qid_shape_representation(self):
        result = to_valid_density_matrix(ket(0, 3), qid_shape=(3,))
        assert result.shape == (3, 3)

    def test_tensor_matrix_is_reshaped(self):
        tensor = np.eye(4, dtype=COMPLEX128).reshape((2, 2, 2, 2)) / 4
        result = to_valid_density_matrix(tensor, qid_shape=(2, 2))
        assert result.shape == (4, 4)

    def test_num_qubits_qid_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match='num_qubits != len'):
            to_valid_density_matrix(np.eye(2, dtype=COMPLEX128) / 2, 2, qid_shape=(2,))

    def test_both_args_none_raises(self):
        with pytest.raises(ValueError, match='Either the num_qubits or qid_shape'):
            to_valid_density_matrix(np.eye(2, dtype=COMPLEX128) / 2)

    def test_invalid_matrix_shape_falls_back_and_raises(self):
        with pytest.raises(ValueError, match='Invalid quantum state'):
            to_valid_density_matrix(np.eye(3, dtype=COMPLEX128) / 3, 1)

    def test_non_hermitian_raises(self):
        bad = np.array([[0, 1], [0, 0]], dtype=COMPLEX128)
        with pytest.raises(ValueError, match='Hermitian'):
            to_valid_density_matrix(bad, 1)

    def test_dtype_mismatch_raises(self):
        with pytest.raises(ValueError, match='dtype'):
            to_valid_density_matrix(np.eye(2, dtype=COMPLEX128) / 2, 1, dtype=COMPLEX64)

    def test_dtype_valid(self):
        rho = np.eye(2, dtype=COMPLEX64) / 2
        result = to_valid_density_matrix(rho, 1, dtype=COMPLEX64)
        np.testing.assert_allclose(result, rho)

    def test_unnormalized_state_vector_raises(self):
        with pytest.raises(ValueError, match='not normalized'):
            to_valid_density_matrix(np.array([1, 1], dtype=COMPLEX128), 1)

    def test_matrix_may_share_memory(self):
        rho = np.eye(2, dtype=COMPLEX128) / 2
        result = to_valid_density_matrix(rho, 1)
        assert result is rho

    def test_rank_two_tensor_for_two_qubits_becomes_density_matrix(self):
        # A rank-2 complex array for 2 qubits is interpreted as a state tensor.
        psi = np.zeros((2, 2), dtype=COMPLEX128)
        psi[0, 0] = 1
        result = to_valid_density_matrix(psi, qid_shape=(2, 2))
        assert result.shape == (4, 4)
        np.testing.assert_allclose(result[0, 0], 1)


class TestValidateDensityMatrix:
    def test_valid_pure(self):
        validate_density_matrix(np.array([[1, 0], [0, 0]], dtype=COMPLEX128), qid_shape=(2,))

    def test_valid_mixed(self):
        validate_density_matrix(np.eye(2, dtype=COMPLEX128) / 2, qid_shape=(2,))

    def test_dtype_mismatch_raises(self):
        with pytest.raises(ValueError, match='dtype'):
            validate_density_matrix(
                np.eye(2, dtype=COMPLEX64) / 2, qid_shape=(2,), dtype=COMPLEX128
            )

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match='Incorrect shape'):
            validate_density_matrix(np.eye(3, dtype=COMPLEX128) / 3, qid_shape=(2,))

    def test_non_hermitian_raises(self):
        with pytest.raises(ValueError, match='Hermitian'):
            validate_density_matrix(
                np.array([[0, 1], [0, 0]], dtype=COMPLEX128), qid_shape=(2,)
            )

    def test_bad_trace_raises(self):
        with pytest.raises(ValueError, match='trace 1'):
            validate_density_matrix(np.eye(4, dtype=COMPLEX128) / 2, qid_shape=(2, 2))

    def test_non_psd_raises(self):
        with pytest.raises(ValueError, match='positive semidefinite'):
            validate_density_matrix(
                np.array([[2, 0], [0, -1]], dtype=COMPLEX128), qid_shape=(2,)
            )

    def test_atol_allows_small_negative_eigenvalue(self):
        m = np.array([[1 + 1e-9, 0], [0, -1e-9]], dtype=COMPLEX128)
        validate_density_matrix(m, qid_shape=(2,), atol=1e-7)

    def test_matching_dtype_passes(self):
        rho = np.eye(2, dtype=COMPLEX64) / 2
        validate_density_matrix(rho, qid_shape=(2,), dtype=COMPLEX64)


# ---------------------------------------------------------------------------
# _qid_shape_from_args
# ---------------------------------------------------------------------------


class TestQidShapeFromArgs:
    def test_both_none_raises(self):
        with pytest.raises(ValueError, match='Both were None'):
            _qid_shape_from_args(None, None)

    def test_num_qubits_only(self):
        assert _qid_shape_from_args(3, None) == (2, 2, 2)

    def test_qid_shape_only(self):
        assert _qid_shape_from_args(None, (2, 3)) == (2, 3)

    def test_agreeing(self):
        assert _qid_shape_from_args(2, (2, 3)) == (2, 3)

    def test_mismatch_raises(self):
        with pytest.raises(ValueError, match='num_qubits != len'):
            _qid_shape_from_args(2, (2, 2, 2))


# ---------------------------------------------------------------------------
# one_hot
# ---------------------------------------------------------------------------


class TestOneHot:
    def test_default_index_scalar_shape(self):
        result = one_hot(shape=3, dtype=COMPLEX64)
        np.testing.assert_array_equal(result, np.array([1, 0, 0], dtype=COMPLEX64))

    def test_default_index_sequence_shape(self):
        result = one_hot(shape=(2, 3), dtype=int)
        assert result.shape == (2, 3)
        assert result[0, 0] == 1
        assert result.sum() == 1

    def test_explicit_scalar_index(self):
        result = one_hot(index=2, shape=3, dtype=int)
        np.testing.assert_array_equal(result, np.array([0, 0, 1]))

    def test_explicit_tuple_index(self):
        result = one_hot(index=(1, 2), shape=(2, 3), dtype=int)
        assert result[1, 2] == 1
        assert result.sum() == 1

    def test_custom_value(self):
        result = one_hot(index=1, shape=3, value=7, dtype=int)
        np.testing.assert_array_equal(result, np.array([0, 7, 0]))

    def test_returns_ndarray_with_dtype(self):
        result = one_hot(shape=2, dtype=COMPLEX128)
        assert isinstance(result, np.ndarray)
        assert result.dtype == COMPLEX128


# ---------------------------------------------------------------------------
# eye_tensor
# ---------------------------------------------------------------------------


class TestEyeTensor:
    def test_shape_is_doubled(self):
        result = eye_tensor((2, 2), dtype=COMPLEX128)
        assert result.shape == (2, 2, 2, 2)

    def test_values_match_identity(self):
        result = eye_tensor((2, 2), dtype=COMPLEX128)
        expected = np.eye(4, dtype=COMPLEX128).reshape((2, 2, 2, 2))
        np.testing.assert_array_equal(result, expected)

    def test_single_qubit(self):
        result = eye_tensor((2,), dtype=int)
        np.testing.assert_array_equal(result, np.eye(2, dtype=int))

    def test_qudit(self):
        result = eye_tensor((3, 4), dtype=COMPLEX128)
        assert result.shape == (3, 4, 3, 4)
        np.testing.assert_array_equal(result.reshape(12, 12), np.eye(12, dtype=COMPLEX128))

    def test_dtype_preserved(self):
        assert eye_tensor((2,), dtype=COMPLEX64).dtype == COMPLEX64

    def test_dtype_is_required_keyword(self):
        with pytest.raises(TypeError):
            eye_tensor((2,))
