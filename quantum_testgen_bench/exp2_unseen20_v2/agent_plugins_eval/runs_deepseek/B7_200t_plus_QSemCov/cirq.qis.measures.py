# === Segment 0 ===
"""Comprehensive deterministic tests for ``cirq.qis.measures``."""

import math

import cirq
import numpy as np
import pytest

from cirq.qis import measures
from cirq.qis.measures import entanglement_fidelity, fidelity, von_neumann_entropy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def ket(index: int, dim: int) -> np.ndarray:
    v = np.zeros(dim, dtype=np.complex128)
    v[index] = 1.0
    return v


def dm_from_ket(v: np.ndarray) -> np.ndarray:
    return np.outer(v, v.conj())


def normalized(v):
    v = np.asarray(v, dtype=np.complex128)
    return v / np.linalg.norm(v)


def binary_entropy(p: float) -> float:
    return -sum(x * math.log2(x) for x in (p, 1 - p) if x > 0)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


class TestSqrtPositiveSemidefiniteMatrix:
    def test_diagonal(self):
        mat = np.diag([4.0, 1.0, 0.0]).astype(np.complex128)
        root = measures._sqrt_positive_semidefinite_matrix(mat)
        np.testing.assert_allclose(root, np.diag([2.0, 1.0, 0.0]), atol=1e-10)

    def test_non_diagonal_squares_to_original(self):
        mat = np.array([[2.0, 0.5], [0.5, 1.0]], dtype=np.complex128)
        root = measures._sqrt_positive_semidefinite_matrix(mat)
        np.testing.assert_allclose(root @ root, mat, atol=1e-10)
        np.testing.assert_allclose(root, root.conj().T, atol=1e-10)

    def test_zero_matrix(self):
        root = measures._sqrt_positive_semidefinite_matrix(np.zeros((2, 2), dtype=np.complex128))
        np.testing.assert_allclose(root, np.zeros((2, 2)), atol=1e-12)


class TestValidateIntState:
    def test_valid_no_shape(self):
        measures._validate_int_state(0, None)
        measures._validate_int_state(123, None)

    def test_valid_with_shape(self):
        measures._validate_int_state(0, (2, 2))
        measures._validate_int_state(3, (2, 2))

    def test_negative(self):
        with pytest.raises(ValueError, match='must be non-negative'):
            measures._validate_int_state(-1, None)

    def test_out_of_range(self):
        with pytest.raises(ValueError, match='maximum computational basis state'):
            measures._validate_int_state(4, (2, 2))


class TestValidateProductState:
    def test_none_shape_always_ok(self):
        q = cirq.LineQubit(0)
        state = cirq.ProductState({q: cirq.KET_ZERO})
        measures._validate_product_state(state, None)

    def test_matching_shape(self):
        q0, q1 = cirq.LineQubit.range(2)
        state = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
        measures._validate_product_state(state, (2, 2))

    def test_mismatched_shape(self):
        q0, q1 = cirq.LineQubit.range(2)
        state = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
        with pytest.raises(ValueError, match='Specified shape'):
            measures._validate_product_state(state, (2, 2, 2))

    def test_mismatched_qudit_dimension(self):
        q = cirq.LineQubit(0)
        state = cirq.ProductState({q: cirq.KET_ZERO})
        with pytest.raises(ValueError, match='Specified shape'):
            measures._validate_product_state(state, (3,))


# ---------------------------------------------------------------------------
# fidelity: integer states
# ---------------------------------------------------------------------------


class TestFidelityInts:
    def test_equal_ints(self):
        assert fidelity(0, 0) == 1.0
        assert fidelity(5, 5) == 1.0
        assert isinstance(fidelity(0, 0), float)

    def test_unequal_ints(self):
        assert fidelity(0, 1) == 0.0
        assert fidelity(1, 0) == 0.0

    def test_with_valid_qid_shape(self):
        assert fidelity(2, 2, qid_shape=(3,)) == 1.0
        assert fidelity(1, 2, qid_shape=(3,)) == 0.0

    def test_negative_raises(self):
        with pytest.raises(ValueError, match='must be non-negative'):
            fidelity(-1, 0)
        with pytest.raises(ValueError, match='must be non-negative'):
            fidelity(0, -2)

    def test_out_of_range_raises(self):
        with pytest.raises(ValueError, match='maximum computational basis state'):
            fidelity(2, 2, qid_shape=(2,))
        with pytest.raises(ValueError, match='maximum computational basis state'):
            fidelity(0, 4, qid_shape=(2, 2))

    def test_validate_false_skips_range_check(self):
        assert fidelity(2, 2, qid_shape=(2,), validate=False) == 1.0
        assert fidelity(2, 3, qid_shape=(2,), validate=False) == 0.0

    def test_validate_false_still_accepts_valid(self):
        assert fidelity(1, 1, qid_shape=(2,), validate=False) == 1.0


# ---------------------------------------------------------------------------
# fidelity: ProductState
# ---------------------------------------------------------------------------


class TestFidelityProductStates:
    def test_identical(self):
        q0, q1 = cirq.LineQubit.range(2)
        p = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
        assert fidelity(p, p) == pytest.approx(1.0)

    def test_orthogonal(self):
        q0, q1 = cirq.LineQubit.range(2)
        p0 = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
        p1 = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
        assert fidelity(p0, p1) == pytest.approx(0.0)

    def test_superposition_overlap(self):
        q = cirq.LineQubit(0)
        plus = cirq.ProductState({q: cirq.KET_PLUS})
        minus = cirq.ProductState({q: cirq.KET_MINUS})
        zero = cirq.ProductState({q: cirq.KET_ZERO})
        assert fidelity(plus, zero) == pytest.approx(0.5)
        assert fidelity(plus, plus) == pytest.approx(1.0)
        assert fidelity(plus, minus) == pytest.approx(0.0)

    def test_two_qubit_overlap_multiplies(self):
        q0, q1 = cirq.LineQubit.range(2)
        a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
        b = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_PLUS})
        # Overlap 1 on q0, 1/2 on q1 -> fidelity 1/2.
        assert fidelity(a, b) == pytest.approx(0.5)

    def test_is_symmetric(self):
        q = cirq.LineQubit(0)
        a = cirq.ProductState({q: cirq.KET_PLUS})
        b = cirq.ProductState({q: cirq.KET_ZERO})
        assert fidelity(a, b) == pytest.approx(fidelity(b, a))

    def test_mismatched_number_of_qubits(self):
        q0, q1 = cirq.LineQubit.range(2)
        p1 = cirq.ProductState({q0: cirq.KET_ZERO})
        p2 = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
        with pytest.raises(ValueError, match='Mismatched number of qubits'):
            fidelity(p1, p2)

    def test_mismatched_qid_shape(self):
        q = cirq.LineQubit(0)
        p = cirq.ProductState({q: cirq.KET_ZERO})
        with pytest.raises(ValueError, match='Invalid state for given qid shape'):
            fidelity(p, p, qid_shape=(2, 2))
        with pytest.raises(ValueError, match='Invalid state for given qid shape'):
            fidelity(p, p, qid_shape=(3,))

    def test_matching_qid_shape(self):
        q0, q1 = cirq.LineQubit.range(2)
        p = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
        assert fidelity(p, p, qid_shape=(2, 2)) == pytest.approx(1.0)

    def test_validate_false_skips_qid_shape_check(self):
        q = cirq.LineQubit(0)
        p = cirq.ProductState({q: cirq.KET_ZERO})
        assert fidelity(p, p, qid_shape=(2, 2), validate=False) == pytest.approx(1.0)

    def test_different_qubit_keys_raises(self):
        q0, q1 = cirq.LineQubit.range(2)
        p0 = cirq.ProductState({q0: cirq.KET_ZERO})
        p1 = cirq.ProductState({q1: cirq.KET_ZERO})
        with pytest.raises(KeyError):
            fidelity(p0, p1)

    def test_empty_product_state(self):
        empty = cirq.ProductState({})
        assert fidelity(empty, empty) == pytest.approx(1.0)
        assert fidelity(empty, empty, qid_shape=()) == pytest.approx(1.0)

    def test_subclass_product_state(self):
        q = cirq.LineQubit(0)
        # KET_ZERO is a ProductState containing a single qubit.
        a = cirq.KET_ZERO(q)
        b = cirq.KET_ZERO(q)
        assert isinstance(a, cirq.ProductState)
        assert fidelity(a, b, qid_shape=(2,)) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# fidelity: numpy arrays (state vectors / tensors / density matrices)
# ---------------------------------------------------------------------------


class TestFidelityNumpyStateVectors:
    def test_same_vector(self):
        v = ket(0, 2)
        assert fidelity(v, v) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        assert fidelity(ket(0, 2), ket(1, 2)) == pytest.approx(0.0)

    def test_superposition_overlap(self):
        plus = normalized([1, 1])
        zero = ket(0, 2)
        assert fidelity(plus, zero) == pytest.approx(0.5)

    def test_phase_does_not_matter(self):
        v = ket(0, 2)
        phase = np.array([1j, 0], dtype=np.complex128)
        assert fidelity(v, phase) == pytest.approx(1.0)

    def test_qutrit_vectors(self):
        assert fidelity(ket(2, 3), ket(2, 3)) == pytest.approx(1.0)
        assert fidelity(ket(2, 3), ket(0, 3)) == pytest.approx(0.0)

    def test_symmetric(self):
        a = normalized([1, 1j])
        b = normalized([1, -1j])
        assert fidelity(a, b) == pytest.approx(fidelity(b, a))

    def test_unnormalized_raises_when_validating(self):
        with pytest.raises(ValueError, match='not normalized'):
            fidelity(np.array([2, 0], dtype=np.complex128), ket(0, 2))

    def test_unnormalized_validate_false(self):
        # Overlap is |vdot([2,0],[1,0])|^2 = 4.
        assert fidelity(
            np.array([2, 0], dtype=np.complex128), ket(0, 2), validate=False
        ) == pytest.approx(4.0)

    def test_atol_accepts_slightly_unnormalized(self):
        scale = 1.001
        v = ket(0, 2) * scale
        assert fidelity(v, ket(0, 2), atol=1e-2) == pytest.approx(
            scale**2, rel=1e-5
        )
        with pytest.raises(ValueError, match='not normalized'):
            fidelity(v, ket(0, 2), atol=1e-7)

    def test_mismatched_dimensions(self):
        with pytest.raises(ValueError, match='Mismatched dimensions'):
            fidelity(ket(0, 2), ket(0, 3))

    def test_wrong_qid_shape_dimension(self):
        with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
            fidelity(ket(0, 2), ket(0, 2), qid_shape=(3,))

    def test_explicit_qid_shape_ok(self):
        assert fidelity(ket(0, 4), ket(0, 4), qid_shape=(2, 2)) == pytest.approx(1.0)
        assert fidelity(ket(0, 4), ket(0, 4), qid_shape=(4,)) == pytest.approx(1.0)


class TestFidelityStateTensors:
    def test_three_dimensional_tensor_reshaped(self):
        t = np.zeros((2, 2, 2), dtype=np.complex128)
        t[0, 0, 0] = 1.0
        v = ket(0, 8)
        assert fidelity(t, v, qid_shape=(2, 2, 2)) == pytest.approx(1.0)
        assert fidelity(v, t, qid_shape=(2, 2, 2)) == pytest.approx(1.0)

    def test_non_square_matrix_reshaped_to_vector(self):
        t = np.ones((2, 3), dtype=np.complex128) / np.sqrt(6)
        v = np.ones(6, dtype=np.complex128) / np.sqrt(6)
        assert fidelity(t, v) == pytest.approx(1.0)

    def test_square_tensor_with_qid_shape_reshape(self):
        t1 = np.zeros((2, 2), dtype=np.complex128)
        t1[0, 0] = 1.0
        t2 = np.zeros((2, 2), dtype=np.complex128)
        t2[1, 1] = 1.0
        # With qid_shape matching the 2x2 shape, treated as state tensors.
        assert fidelity(t1, t1, qid_shape=(2, 2)) == pytest.approx(1.0)
        assert fidelity(t1, t2, qid_shape=(2, 2)) == pytest.approx(0.0)

    def test_square_tensor_without_qid_shape_ambiguous(self):
        t = np.zeros((2, 2), dtype=np.complex128)
        t[0, 0] = 1.0
        with pytest.raises(ValueError, match='ambiguous'):
            fidelity(t, t)
        with pytest.raises(ValueError, match='ambiguous'):
            fidelity(t, t, validate=False)

    def test_square_matrices_with_qid_shape_mismatch(self):
        t = np.zeros((2, 2), dtype=np.complex128)
        t[0, 0] = 1.0
        with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
            fidelity(t, t, qid_shape=(4,))

    def test_tensor_vs_density_matrix_converts_tensor(self):
        t = np.zeros((2, 2), dtype=np.complex128)
        t[0, 0] = 1.0
        mixed = np.eye(4, dtype=np.complex128) / 4
        assert fidelity(t, mixed) == pytest.approx(0.25)
        assert fidelity(mixed, t) == pytest.approx(0.25)

    def test_tensor_vs_density_matrix_with_qid_shape(self):
        t = np.zeros((2, 2), dtype=np.complex128)
        t[0, 0] = 1.0
        mixed = np.eye(4, dtype=np.complex128) / 4
        assert fidelity(t, mixed, qid_shape=(2, 2)) == pytest.approx(0.25)

    def test_partial_tensor_2x2_vs_vector_4(self):
        t = np.zeros((2, 2), dtype=np.complex128)
        t[0, 0] = 1.0
        v = ket(0, 4)
        assert fidelity(t, v, qid_shape=(2, 2)) == pytest.approx(1.0)
        assert fidelity(v, t, qid_shape=(2, 2)) == pytest.approx(1.0)

    def test_matrix_vs_vector_matching_products_no_qid(self):
        t = np.zeros((2, 2), dtype=np.complex128)
        t[0, 0] = 1.0
        assert fidelity(t, ket(0, 4)) == pytest.approx(1.0)
        assert fidelity(ket(0, 4), t) == pytest.approx(1.0)


class TestFidelityDensityMatrices:
    def test_identical_density_matrices(self):
        rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
        assert fidelity(rho, rho, qid_shape=(2,)) == pytest.approx(1.0)

    def test_pure_dm_orthogonal(self):
        rho0 = dm_from_ket(ket(0, 2))
        rho1 = dm_from_ket(ket(1, 2))
        assert fidelity(rho0, rho1, qid_shape=(2,)) == pytest.approx(0.0)

    def test_mixed_vs_maximally_mixed(self):
        rho_pure = dm_from_ket(ket(0, 2))
        rho_max = np.eye(2, dtype=np.complex128) / 2
        assert fidelity(rho_pure, rho_max, qid_shape=(2,)) == pytest.approx(0.5)
        assert fidelity(rho_max, rho_pure, qid_shape=(2,)) == pytest.approx(0.5)

    def test_diagonal_mixed_matches_classical_formula(self):
        rho1 = np.diag([0.7, 0.3]).astype(np.complex128)
        rho2 = np.diag([0.2, 0.8]).astype(np.complex128)
        expected = (math.sqrt(0.7 * 0.2) + math.sqrt(0.3 * 0.8)) ** 2
        assert fidelity(rho1, rho2, qid_shape=(2,)) == pytest.approx(expected)
        assert fidelity(rho2, rho1, qid_shape=(2,)) == pytest.approx(expected)

    def test_fully_mixed_4x4(self):
        rho = np.eye(4, dtype=np.complex128) / 4
        assert fidelity(rho, rho, qid_shape=(2, 2)) == pytest.approx(1.0)

    def test_unnormalized_dm_rejected(self):
        with pytest.raises(ValueError, match='trace'):
            fidelity(
                np.diag([0.9, 0.2]).astype(np.complex128),
                np.eye(2, dtype=np.complex128) / 2,
                qid_shape=(2,),
            )

    def test_non_hermitian_dm_rejected(self):
        bad = np.array([[0.5, 0.5], [0.0, 0.5]], dtype=np.complex128)
        with pytest.raises(ValueError):
            fidelity(bad, np.eye(2, dtype=np.complex128) / 2, qid_shape=(2,))

    def test_negative_dm_rejected(self):
        bad = np.diag([1.2, -0.2]).astype(np.complex128)
        with pytest.raises(ValueError, match='positive semidefinite'):
            fidelity(bad, np.eye(2, dtype=np.complex128) / 2, qid_shape=(2,))

    def test_validate_false_skips_dm_validation(self):
        bad = np.diag([2.0, 0.0]).astype(np.complex128)
        # Fidelity of 2|0><0| with itself is 4 under the sqrtm formula.
        assert fidelity(bad, bad, qid_shape=(2,), validate=False) == pytest.approx(4.0)

    def test_mixed_dm_validate_false(self):
        rho1 = np.diag([1.2, -0.2]).astype(np.complex128)
        rho2 = np.diag([1.0, 0.0]).astype(np.complex128)
        val = fidelity(rho1, rho2, qid_shape=(2,), validate=False)
        assert np.isfinite(val)

    def test_bounded_between_zero_and_one(self):
        rho1 = np.diag([0.6, 0.4]).astype(np.complex128)
        rho2 = np.diag([0.1, 0.9]).astype(np.complex128)
        val = fidelity(rho1, rho2, qid_shape=(2,))
        assert 0.0 - 1e-9 <= val <= 1.0 + 1e-9

    def test_vector_dm_direction_symmetry(self):
        vec = normalized([1, 1])
        rho = np.diag([0.7, 0.3]).astype(np.complex128)
        expected = 0.7 * 0.5 + 0.3 * 0.5  # <+|rho|+>
        assert fidelity(vec, rho) == pytest.approx(expected)
        assert fidelity(rho, vec) == pytest.approx(expected)

    def test_pure_vector_vs_pure_dm(self):
        vec = normalized([1, 1j])
        rho = dm_from_ket(ket(0, 2))
        assert fidelity(vec, rho) == pytest.approx(0.5)

    def test_qutrit_density_matrices(self):
        rho1 = np.diag([0.5, 0.25, 0.25]).astype(np.complex128)
        rho2 = np.diag([0.2, 0.3, 0.5]).astype(np.complex128)
        expected = sum(np.sqrt(a * b) for a, b in zip([0.5, 0.25, 0.25], [0.2, 0.3, 0.5])) ** 2
        assert fidelity(rho1, rho1, qid_shape=(3,)) == pytest.approx(1.0)
        assert fidelity(rho1, rho2, qid_shape=(3,)) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# fidelity: general quantum-state machinery
# ---------------------------------------------------------------------------


class TestFidelityGeneralPath:
    def test_real_vectors_inferred(self):
        real = np.array([1.0, 0.0], dtype=np.float64)
        assert fidelity(real, real) == pytest.approx(1.0)
        assert fidelity(real, np.array([0.0, 1.0])) == pytest.approx(0.0)

    def test_real_square_matrices_without_qid_shape_fail_inference(self):
        real = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
        with pytest.raises(ValueError, match='Failed to infer the qid shape'):
            fidelity(real, real)

    def test_real_arrays_with_qid_shape(self):
        real = np.array([1.0, 0.0], dtype=np.float64)
        assert fidelity(real, real, qid_shape=(2,)) == pytest.approx(1.0)
        assert fidelity(np.array([1, 0]), np.array([0, 1]), qid_shape=(2,)) == pytest.approx(0.0)
        mat = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
        assert fidelity(mat, mat, qid_shape=(2,)) == pytest.approx(1.0)

    def test_lists_tuples_with_qid_shape(self):
        s = 1.0 / math.sqrt(2)
        assert fidelity([1, 0], [1, 0], qid_shape=(2,)) == pytest.approx(1.0)
        assert fidelity((1, 0), (0, 1), qid_shape=(2,)) == pytest.approx(0.0)
        assert fidelity([s, s], [1, 0], qid_shape=(2,)) == pytest.approx(0.5)

    def test_lists_without_qid_shape_fail(self):
        with pytest.raises(ValueError, match='Failed to infer the qid shape'):
            fidelity([1, 0], [1, 0])

    def test_quantum_state_objects_inferred(self):
        qs0 = cirq.quantum_state(ket(0, 2), qid_shape=(2,))
        qs1 = cirq.quantum_state(ket(1, 2), qid_shape=(2,))
        assert fidelity(qs0, qs0) == pytest.approx(1.0)
        assert fidelity(qs0, qs1) == pytest.approx(0.0)

    def test_quantum_state_mixed(self):
        qs_dm = cirq.quantum_state(np.eye(2, dtype=np.complex128) / 2, qid_shape=(2,))
        qs_vec = cirq.quantum_state(ket(0, 2), qid_shape=(2,))
        assert fidelity(qs_dm, qs_dm) == pytest.approx(1.0)
        assert fidelity(qs_dm, qs_vec) == pytest.approx(0.5)

    def test_quantum_state_dimension_mismatch(self):
        qs2 = cirq.quantum_state(ket(0, 2), qid_shape=(2,))
        qs3 = cirq.quantum_state(ket(0, 3), qid_shape=(3,))
        with pytest.raises(ValueError, match='Failed to infer the qid shape'):
            fidelity(qs2, qs3)

    def test_quantum_state_explicit_qid_shape_mismatch(self):
        qs = cirq.quantum_state(ket(0, 2), qid_shape=(2,))
        with pytest.raises(ValueError, match='specified qid shape must be the same'):
            fidelity(qs, qs, qid_shape=(3,))

    def test_density_matrix_wrapper(self):
        rho = np.eye(2, dtype=np.complex128) / 2
        dm_a = cirq.density_matrix(rho)
        dm_b = cirq.density_matrix(rho)
        assert fidelity(dm_a, dm_b) == pytest.approx(1.0)

    def test_density_matrix_wrapper_vs_quantum_state(self):
        dm = cirq.density_matrix(np.eye(2, dtype=np.complex128) / 2)
        qs = cirq.quantum_state(ket(0, 2), qid_shape=(2,))
        assert fidelity(dm, qs) == pytest.approx(0.5)

    def test_product_state_vs_array(self):
        q = cirq.LineQubit(0)
        p = cirq.ProductState({q: cirq.KET_ZERO})
        assert fidelity(p, ket(0, 2)) == pytest.approx(1.0)
        assert fidelity(p, ket(1, 2)) == pytest.approx(0.0)
        assert fidelity(p, ket(0, 2), qid_shape=(2,)) == pytest.approx(1.0)

    def test_int_vs_array_general_path(self):
        # A single int does not hit the int/int special case and goes through
        # the general state machinery.
        assert fidelity(0, ket(0, 2)) == pytest.approx(1.0)
        assert fidelity(ket(1, 2), 0) == pytest.approx(0.0)

    def test_int_vs_quantum_state(self):
        qs = cirq.quantum_state(ket(0, 2), qid_shape=(2,))
        assert fidelity(0, qs) == pytest.approx(1.0)

    def test_incompatible_list_lengths_with_explicit_shape(self):
        with pytest.raises(ValueError):
            fidelity([1, 0], [1, 0, 0], qid_shape=(2,))


# ---------------------------------------------------------------------------
# fidelity: private array-conversion helpers
# ---------------------------------------------------------------------------


class TestNumpyArrayConversionHelpers:
    def test_both_vectors_valid(self):
        a = ket(0, 2)
        b = ket(0, 2)
        out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(
            a, b, qid_shape=None, validate=True, atol=1e-7
        )
        np.testing.assert_allclose(out_a, a)
        np.testing.assert_allclose(out_b, b)

    def test_validate_skipped_accepts_bad_vectors(self):
        a = np.array([2, 0], dtype=np.complex128)
        b = np.array([1, 0], dtype=np.complex128)
        out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(
            a, b, qid_shape=None, validate=False, atol=1e-7
        )
        assert out_a.shape == (2,)
        assert out_b.shape == (2,)

    def test_ambiguous_square_matrices_no_qid(self):
        t = np.zeros((2, 2), dtype=np.complex128)
        t[0, 0] = 1.0
        with pytest.raises(ValueError, match='ambiguous'):
            measures._numpy_arrays_to_state_vectors_or_density_matrices(
                t, t, qid_shape=None, validate=True, atol=1e-7
            )

    def test_mismatched_dims_validation(self):
        a = ket(0, 2)
        b = ket(0, 3)
        with pytest.raises(ValueError, match='Mismatched dimensions'):
            measures._numpy_arrays_to_state_vectors_or_density_matrices(
                a, b, qid_shape=None, validate=True, atol=1e-7
            )

    def test_qid_shape_dimension_validation(self):
        a = ket(0, 2)
        with pytest.raises(ValueError, match='Invalid state dimension'):
            measures._numpy_arrays_to_state_vectors_or_density_matrices(
                a, a, qid_shape=(3,), validate=True, atol=1e-7
            )

    def test_tensor_vs_longer_matrix_reshapes_first(self):
        t = np.zeros((2, 2), dtype=np.complex128)
        t[0, 0] = 1.0
        dm = np.eye(4, dtype=np.complex128) / 4
        out_t, out_dm = measures._numpy_arrays_to_state_vectors_or_density_matrices(
            t, dm, qid_shape=None, validate=True, atol=1e-7
        )
        assert out_t.shape == (4,)
        assert out_dm.shape == (4, 4)

    def test_density_matrix_vs_shorter_matrix_reshapes_second(self):
        t = np.zeros((2, 2), dtype=np.complex128)
        t[0, 0] = 1.0
        dm = np.eye(4, dtype=np.complex128) / 4
        out_dm, out_t = measures._numpy_arrays_to_state_vectors_or_density_matrices(
            dm, t, qid_shape=None, validate=True, atol=1e-7
        )
        assert out_dm.shape == (4, 4)
        assert out_t.shape == (4,)

    def test_high_dim_array_reshaped_to_vector(self):
        t = np.zeros((2, 2, 2), dtype=np.complex128)
        t[0, 0, 0] = 1.0
        v = ket(0, 8)
        out_t, out_v = measures._numpy_arrays_to_state_vectors_or_density_matrices(
            t, v, qid_shape=(2, 2, 2), validate=True, atol=1e-7
        )
        assert out_t.shape == (8,)
        assert out_v.shape == (8,)

    def test_matrix_vs_vector_matching_product_reshapes_matrix(self):
        t = np.zeros((2, 2), dtype=np.complex128)
        t[0, 0] = 1.0
        v = ket(0, 4)
        out_t, out_v = measures._numpy_arrays_to_state_vectors_or_density_matrices(
            t, v, qid_shape=None, validate=True, atol=1e-7
        )
        assert out_t.shape == (4,)
        assert out_v.shape == (4,)

    def test_vector_vs_matrix_matching_product_reshapes_matrix(self):
        t = np.zeros((2, 2), dtype=np.complex128)
        t[0, 0] = 1.0
        v = ket(0, 4)
        out_v, out_t = measures._numpy_arrays_to_state_vectors_or_density_matrices(
            v, t, qid_shape=None, validate=True, atol=1e-7
        )
        assert out_v.shape == (4,)
        assert out_t.shape == (4,)


class TestFidelityStateVectorsOrDensityMatricesHelper:
    def test_vector_vector(self):
        a = normalized([1, 1j])
        b = normalized([1, 0])
        expected = abs(np.vdot(a, b)) ** 2
        assert measures._fidelity_state_vectors_or_density_matrices(a, b) == pytest.approx(
            expected
        )

    def test_vector_density(self):
        v = normalized([1, 1])
        rho = np.diag([0.7, 0.3]).astype(np.complex128)
        assert measures._fidelity_state_vectors_or_density_matrices(
            v, rho
        ) == pytest.approx(0.5)

    def test_density_vector(self):
        v = normalized([1, 1])
        rho = np.diag([0.7, 0.3]).astype(np.complex128)
        assert measures._fidelity_state_vectors_or_density_matrices(
            rho, v
        ) == pytest.approx(0.5)

    def test_density_density_identical(self):
        rho = np.diag([0.7, 0.3]).astype(np.complex128)
        assert measures._fidelity_state_vectors_or_density_matrices(
            rho, rho
        ) == pytest.approx(1.0)

    def test_three_dimensional_arrays_raise(self):
        a = np.ones((2, 2, 2))
        with pytest.raises(ValueError, match='must be one- or two-dimensional'):
            measures._fidelity_state_vectors_or_density_matrices(a, a)


# ---------------------------------------------------------------------------
# von_neumann_entropy
# ---------------------------------------------------------------------------


class TestVonNeumannEntropy:
    def test_pure_state_vector_is_zero(self):
        assert von_neumann_entropy(ket(0, 2)) == 0.0
        assert von_neumann_entropy(ket(2, 3)) == 0.0
        assert von_neumann_entropy(normalized([1, 1])) == pytest.approx(0.0, abs=1e-9)

    def test_pure_density_matrix_is_zero(self):
        rho = dm_from_ket(ket(0, 2))
        assert von_neumann_entropy(rho) == pytest.approx(0.0, abs=1e-9)

    def test_maximally_mixed_qubit(self):
        assert von_neumann_entropy(np.eye(2, dtype=np.complex128) / 2) == pytest.approx(1.0)

    def test_maximally_mixed_qubits(self):
        assert von_neumann_entropy(np.eye(4, dtype=np.complex128) / 4) == pytest.approx(2.0)
        assert von_neumann_entropy(np.eye(8, dtype=np.complex128) / 8) == pytest.approx(3.0)

    def test_maximally_mixed_qutrit(self):
        expected = math.log2(3)
        assert von_neumann_entropy(np.eye(3, dtype=np.complex128) / 3) == pytest.approx(
            expected
        )

    def test_diagonal_mixture(self):
        rho = np.diag([0.7, 0.3]).astype(np.complex128)
        assert von_neumann_entropy(rho) == pytest.approx(binary_entropy(0.7))

    def test_three_outcome_mixture(self):
        rho = np.diag([0.25, 0.25, 0.5]).astype(np.complex128)
        expected = 1.5
        assert von_neumann_entropy(rho) == pytest.approx(expected)

    def test_real_density_matrix(self):
        rho = np.diag([0.7, 0.3]).astype(np.float64)
        assert von_neumann_entropy(rho) == pytest.approx(binary_entropy(0.7))

    def test_qid_shape_does_not_change_entropy(self):
        rho = np.eye(4, dtype=np.complex128) / 4
        assert von_neumann_entropy(rho, qid_shape=(2, 2)) == pytest.approx(2.0)
        assert von_neumann_entropy(rho, qid_shape=(4,)) == pytest.approx(2.0)

    def test_wrong_qid_shape_for_density_matrix(self):
        rho = np.eye(2, dtype=np.complex128) / 2
        with pytest.raises(ValueError, match='Incorrect shape for density matrix'):
            von_neumann_entropy(rho, qid_shape=(2, 2))
        rho4 = np.eye(4, dtype=np.complex128) / 4
        with pytest.raises(ValueError, match='Incorrect shape for density matrix'):
            von_neumann_entropy(rho4, qid_shape=(2,))

    def test_invalid_density_matrix_trace(self):
        bad = np.diag([2.0, 0.0]).astype(np.complex128)
        with pytest.raises(ValueError, match='trace'):
            von_neumann_entropy(bad)

    def test_invalid_density_matrix_non_hermitian(self):
        bad = np.array([[0.5, 0.5], [0.0, 0.5]], dtype=np.complex128)
        with pytest.raises(ValueError, match='Hermitian'):
            von_neumann_entropy(bad)

    def test_invalid_density_matrix_not_psd(self):
        bad = np.diag([1.2, -0.2]).astype(np.complex128)
        with pytest.raises(ValueError, match='positive semidefinite'):
            von_neumann_entropy(bad)

    def test_validate_false_on_bad_dm(self):
        bad = np.diag([2.0, 0.0]).astype(np.complex128)
        assert von_neumann_entropy(bad, validate=False) == pytest.approx(0.0)

    def test_invalid_state_vector_rejected(self):
        bad = np.array([2.0, 0.0], dtype=np.complex128)
        with pytest.raises(ValueError, match='not normalized'):
            von_neumann_entropy(bad)

    def test_validate_false_on_bad_vector(self):
        bad = np.array([2.0, 0.0], dtype=np.complex128)
        assert von_neumann_entropy(bad, validate=False) == 0.0

    def test_square_matrix_assumed_density_matrix(self):
        # A 2x2 pure state tensor is interpreted as a density matrix, so
        # specifying a compatible qid shape (2,2) conflicts with its 2x2 shape.
        t = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
        with pytest.raises(ValueError, match='Incorrect shape for density matrix'):
            von_neumann_entropy(t, qid_shape=(2, 2))
        # Without qid_shape, it is treated as a 2-dimensional density matrix.
        assert von_neumann_entropy(t) == pytest.approx(0.0)

    def test_rectangular_matrix_not_treated_as_density_matrix(self):
        rect = np.zeros((2, 3), dtype=np.complex128)
        with pytest.raises(ValueError):
            von_neumann_entropy(rect)

    def test_quantum_state_density_matrix(self):
        qs = cirq.quantum_state(np.eye(2, dtype=np.complex128) / 2, qid_shape=(2,))
        assert von_neumann_entropy(qs) == pytest.approx(1.0)

    def test_quantum_state_density_matrix_no_qid_shape(self):
        # cirq.density_matrix can infer the shape from the matrix data.
        qs = cirq.density_matrix(np.eye(2, dtype=np.complex128) / 2)
        assert von_neumann_entropy(qs) == pytest.approx(1.0)

    def test_quantum_state_ambiguous_qid_shape(self):
        with pytest.raises(ValueError, match='ambiguous'):
            von_neumann_entropy(cirq.quantum_state(np.eye(2, dtype=np.complex128) / 2))

    def test_quantum_state_vector(self):
        qs = cirq.quantum_state(ket(0, 2), qid_shape=(2,))
        assert von_neumann_entropy(qs) == 0.0

    def test_product_state_is_pure(self):
        q = cirq.LineQubit(0)
        p = cirq.ProductState({q: cirq.KET_PLUS})
        assert von_neumann_entropy(p) == 0.0
        assert von_neumann_entropy(p, qid_shape=(2,)) == 0.0

    def test_product_state_bad_qid_shape(self):
        q = cirq.LineQubit(0)
        p = cirq.ProductState({q: cirq.KET_ZERO})
        with pytest.raises(ValueError, match='qid shape'):
            von_neumann_entropy(p, qid_shape=(3,))

    def test_list_with_qid_shape(self):
        assert von_neumann_entropy([1, 0], qid_shape=(2,)) == 0.0
        assert von_neumann_entropy([1, 0], qid_shape=(2,)) == pytest.approx(0.0)

    def test_list_without_qid_shape_ambiguous(self):
        with pytest.raises(ValueError, match='ambiguous'):
            von_neumann_entropy([1, 0])

    def test_int_state(self):
        assert von_neumann_entropy(0, qid_shape=(2,)) == 0.0
        with pytest.raises(ValueError, match='ambiguous'):
            von_neumann_entropy(0)

    def test_int_state_validate_false(self):
        assert von_neumann_entropy(0, validate=False) == 0.0

    def test_vector_with_incompatible_qid_shape(self):
        with pytest.raises(ValueError):
            von_neumann_entropy(ket(0, 4), qid_shape=(2,))

    def test_entropy_bounded_for_valid_states(self):
        rho = np.diag([0.1, 0.2, 0.3, 0.4]).astype(np.complex128)
        ent = von_neumann_entropy(rho)
        assert 0.0 <= ent <= math.log2(4)


# ---------------------------------------------------------------------------
# entanglement_fidelity
# ---------------------------------------------------------------------------


class TestEntanglementFidelity:
    def test_identity_channel_single_qubit(self):
        assert entanglement_fidelity(cirq.I) == pytest.approx(1.0)
        assert isinstance(entanglement_fidelity(cirq.I), float)

    def test_identity_channel_two_qubits(self):
        assert entanglement_fidelity(cirq.IdentityGate(2)) == pytest.approx(1.0)
        assert entanglement_fidelity(cirq.IdentityGate(3)) == pytest.approx(1.0)

    def test_depolarizing_channel(self):
        # Cirq's depolarize(p) has entanglement fidelity 1 - p for one qubit.
        for p in (0.0, 0.1, 0.25, 0.5, 0.9, 1.0):
            assert entanglement_fidelity(cirq.depolarize(p)) == pytest.approx(1.0 - p)

    def test_depolarizing_two_qubits(self):
        # depolarize(p, 2) has entanglement fidelity 1 - p.
        for p in (0.0, 0.1, 0.7, 1.0):
            assert entanglement_fidelity(cirq.depolarize(p, 2)) == pytest.approx(1.0 - p)

    def test_bit_flip_channel(self):
        for p in (0.0, 0.3, 1.0):
            assert entanglement_fidelity(cirq.bit_flip(p)) == pytest.approx(1.0 - p)

    def test_phase_flip_channel(self):
        for p in (0.0, 0.2, 1.0):
            assert entanglement_fidelity(cirq.phase_flip(p)) == pytest.approx(1.0 - p)

    def test_amplitude_damping_channel(self):
        for p in (0.0, 0.25, 0.5, 1.0):
            expected = ((1.0 + math.sqrt(1.0 - p)) ** 2) / 4.0
            assert entanglement_fidelity(cirq.amplitude_damp(p)) == pytest.approx(
                expected
            )

    def test_reset_channel(self):
        q = cirq.LineQubit(0)
        assert entanglement_fidelity(cirq.reset(q)) == pytest.approx(0.25)

    def test_measurement_channel(self):
        q = cirq.LineQubit(0)
        assert entanglement_fidelity(cirq.measure(q)) == pytest.approx(0.5)

    def test_x_gate_channel(self):
        assert entanglement_fidelity(cirq.X) == pytest.approx(0.0)

    def test_swap_gate_channel(self):
        # SWAP has a single Kraus operator with trace 2 and 2 qubits.
        assert entanglement_fidelity(cirq.SWAP) == pytest.approx(2**2 / 4**2)

    def test_cnot_channel(self):
        assert entanglement_fidelity(cirq.CNOT) == pytest.approx(0.25)

    def test_custom_kraus_channel(self):
        class MyChannel(cirq.SupportsKraus):
            def _num_qubits_(self):
                return 1

            def _kraus_(self):
                return (
                    np.sqrt(0.5) * np.eye(2, dtype=np.complex128),
                    np.sqrt(0.5) * np.array([[0, 1], [1, 0]], dtype=np.complex128),
                )

        # |tr I|^2 * 0.5 + |tr X|^2 * 0.5 = 4 * 0.5 = 2 -> /4 = 0.5
        assert entanglement_fidelity(MyChannel()) == pytest.approx(0.5)

    def test_matches_manual_kraus_formula(self):
        channel = cirq.depolarize(0.3)
        expected = (
            sum(np.abs(np.trace(k)) ** 2 for k in cirq.kraus(channel))
            / 4 ** cirq.num_qubits(channel)
        )
        assert entanglement_fidelity(channel) == pytest.approx(expected)

    def test_result_is_float(self):
        val = entanglement_fidelity(cirq.depolarize(0.5))
        assert isinstance(val, float)

    def test_bounds_for_qubit_channels(self):
        for channel in (
            cirq.depolarize(0.2),
            cirq.bit_flip(0.4),
            cirq.amplitude_damp(0.6),
            cirq.reset(cirq.LineQubit(0)),
        ):
            val = entanglement_fidelity(channel)
            assert 0.0 <= val <= 1.0


# ---------------------------------------------------------------------------
# Additional edge cases and invariants (refinement pass)
# ---------------------------------------------------------------------------


class TestFidelityAdditionalEdgeCases:
    def test_zero_dimensional_arrays_raise(self):
        with pytest.raises(ValueError, match='must be one- or two-dimensional'):
            fidelity(np.array(1.0, dtype=np.complex128), np.array(1.0, dtype=np.complex128))

    def test_three_dimensional_tensors_both_sides(self):
        t = np.ones((2, 2, 2), dtype=np.complex128) / np.sqrt(8)
        assert fidelity(t, t, qid_shape=(2, 2, 2)) == pytest.approx(1.0)

    def test_tensor_equals_its_own_density_matrix_embedding(self):
        t = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
        dm = np.diag([1.0, 0.0, 0.0, 0.0]).astype(np.complex128)
        assert fidelity(t, dm) == pytest.approx(1.0)

    def test_qutrit_superposition_overlap(self):
        plus = normalized([1, 1, 1])
        assert fidelity(plus, ket(0, 3)) == pytest.approx(1.0 / 3.0)

    def test_density_matrix_vs_vector_matches_expectation(self):
        rho = np.diag([0.5, 0.5]).astype(np.complex128)
        v = ket(0, 2)
        assert fidelity(rho, v, qid_shape=(2,)) == pytest.approx(0.5)
        assert fidelity(v, rho, qid_shape=(2,)) == pytest.approx(0.5)

    def test_pure_state_vector_equals_its_density_matrix(self):
        psi = normalized([1, 1j])
        rho = dm_from_ket(psi)
        assert fidelity(psi, rho) == pytest.approx(1.0)
        assert fidelity(rho, psi) == pytest.approx(1.0)

    def test_non_commuting_mixed_states_are_symmetric(self):
        rho1 = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
        rho2 = np.diag([0.5, 0.5]).astype(np.complex128)
        assert fidelity(rho1, rho2, qid_shape=(2,)) == pytest.approx(
            fidelity(rho2, rho1, qid_shape=(2,))
        )
        assert fidelity(rho1, rho2, qid_shape=(2,)) == pytest.approx(0.5)

    def test_identity_property_density_matrix(self):
        rho = np.diag([0.7, 0.3]).astype(np.complex128)
        assert fidelity(rho, rho, qid_shape=(2,)) == pytest.approx(1.0)

    def test_vector_against_normalized_superposition(self):
        a = normalized([1, 1])
        b = normalized([1, 1j])
        assert fidelity(a, b) == pytest.approx(0.5)

    def test_validate_false_skips_dimension_mismatch_check_complex(self):
        # With validation off, differing vector sizes fail inside the numpy
        # reshape/vdot rather than the validation branch.
        with pytest.raises(ValueError):
            fidelity(ket(0, 2), ket(0, 3), validate=False)

    def test_single_dimension_qid_shape(self):
        assert fidelity(
            np.array([1.0], dtype=np.complex128),
            np.array([1.0], dtype=np.complex128),
            qid_shape=(1,),
        ) == pytest.approx(1.0)

    def test_product_state_overlap_with_phase_superposition(self):
        q0, q1 = cirq.LineQubit.range(2)
        a = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
        b = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
        # 1/2 from q0, 1 from q1.
        assert fidelity(a, b) == pytest.approx(0.5)

    def test_int_validate_false_negative_allowed(self):
        assert fidelity(-1, -1, validate=False) == 1.0
        assert fidelity(-1, 0, validate=False) == 0.0


class TestVonNeumannEntropyAdditionalEdgeCases:
    def test_rotated_mixed_state(self):
        bloch_x = 0.3
        rho = (0.5 * np.eye(2) + bloch_x * np.array([[0, 1], [1, 0]])).astype(np.complex128)
        eigenvalues = [0.5 + bloch_x, 0.5 - bloch_x]
        expected = -sum(e * math.log2(e) for e in eigenvalues)
        assert von_neumann_entropy(rho) == pytest.approx(expected)

    def test_pure_product_state_entropy_zero(self):
        q0, q1 = cirq.LineQubit.range(2)
        p = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
        assert von_neumann_entropy(p) == 0.0

    def test_bell_state_global_entropy_zero(self):
        q0, q1 = cirq.LineQubit.range(2)
        bell = np.zeros(4, dtype=np.complex128)
        bell[0] = bell[3] = 1.0 / math.sqrt(2)
        assert von_neumann_entropy(dm_from_ket(bell)) == pytest.approx(0.0, abs=1e-9)

    def test_reduced_density_matrix_entropy_one(self):
        q0, q1 = cirq.LineQubit.range(2)
        bell = np.zeros(4, dtype=np.complex128)
        bell[0] = bell[3] = 1.0 / math.sqrt(2)
        rho_full = dm_from_ket(bell).reshape(2, 2, 2, 2)
        rho_q0 = np.trace(rho_full, axis1=1, axis2=3)
        assert von_neumann_entropy(rho_q0) == pytest.approx(1.0, abs=1e-9)

    def test_entropy_invariant_under_unitary_rotation(self):
        theta = 0.37
        u = np.array(
            [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
            dtype=np.complex128,
        )
        rho = np.diag([0.8, 0.2]).astype(np.complex128)
        rotated = u @ rho @ u.conj().T
        assert von_neumann_entropy(rotated) == pytest.approx(von_neumann_entropy(rho))

    def test_density_matrix_wrapper_with_qid_shape(self):
        qs = cirq.density_matrix(np.eye(4, dtype=np.complex128) / 4, qid_shape=(2, 2))
        assert von_neumann_entropy(qs) == pytest.approx(2.0)

    def test_quantum_state_density_matrix_with_explicit_qid_shape(self):
        qs = cirq.density_matrix(np.eye(4, dtype=np.complex128) / 4)
        assert von_neumann_entropy(qs, qid_shape=(2, 2)) == pytest.approx(2.0)

    def test_validate_false_skips_product_state_shape_check(self):
        q = cirq.LineQubit(0)
        p = cirq.ProductState({q: cirq.KET_ZERO})
        assert von_neumann_entropy(p, qid_shape=(2, 2), validate=False) == 0.0

    def test_high_dimensional_tensor_reshape_pure_state(self):
        t = np.ones((2, 2, 2), dtype=np.complex128) / np.sqrt(8)
        assert von_neumann_entropy(t, qid_shape=(2, 2, 2)) == 0.0

    def test_entropy_result_finite_and_nonnegative(self):
        rng = np.random.default_rng(1234)
        for dim in (2, 3, 4):
            a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
            rho = a @ a.conj().T
            rho = rho / np.trace(rho)
            h = von_neumann_entropy(rho)
            assert h >= -1e-9
            assert h <= math.log2(dim) + 1e-9


class TestFinalCoverageEdgeCases:
    def test_product_state_mismatch_raises_even_without_validation(self):
        q0, q1 = cirq.LineQubit.range(2)
        p1 = cirq.ProductState({q0: cirq.KET_ZERO})
        p2 = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
        with pytest.raises(ValueError, match='Mismatched number of qubits'):
            fidelity(p1, p2, validate=False)

    def test_int_state_boundary_single_dimension_shape(self):
        measures._validate_int_state(0, (1,))
        with pytest.raises(ValueError, match='maximum computational basis state'):
            measures._validate_int_state(1, (1,))

    def test_complex64_vectors_are_supported(self):
        a = np.array([1, 0], dtype=np.complex64)
        b = np.array([1, 0], dtype=np.complex64)
        assert fidelity(a, b) == pytest.approx(1.0, abs=1e-6)

    def test_fidelity_returns_numeric_for_general_path(self):
        val = fidelity([1.0, 0.0], [1.0, 0.0], qid_shape=(2,))
        assert float(val) == pytest.approx(1.0)

    def test_fidelity_channel_content_becomes_mixed(self):
        # Applying a depolarizing channel to one half of a Bell pair.
        q0, q1 = cirq.LineQubit.range(2)
        bell = np.zeros(4, dtype=np.complex128)
        bell[0] = bell[3] = 1.0 / math.sqrt(2)
        rho_bell = dm_from_ket(bell)

        channel = cirq.depolarize(0.5)
        kraus_ops = [np.kron(k, np.eye(2)) for k in cirq.kraus(channel)]
        rho_out = sum(k @ rho_bell @ k.conj().T for k in kraus_ops)
        assert fidelity(rho_bell, rho_out, qid_shape=(2, 2)) == pytest.approx(
            0.5, abs=1e-6
        )

    def test_entanglement_fidelity_identity_equals_one_for_any_qubit_count(self):
        for n in (1, 2, 3):
            assert entanglement_fidelity(cirq.IdentityGate(n)) == pytest.approx(1.0)

    def test_entanglement_fidelity_kraus_invariant_under_unitary_mixing(self):
        # Mixing Kraus operators with a unitary does not change the sum of
        # |trace(k)|^2 for a single-qubit unitary channel.
        u = cirq.unitary(cirq.H)
        kraus = (u,)
        expected = sum(np.abs(np.trace(k)) ** 2 for k in kraus) / 4
        assert entanglement_fidelity(cirq.H) == pytest.approx(expected)

# === Segment 1 ===
import math
import cirq
import numpy as np
import pytest
from scipy import linalg as scipy_linalg
from cirq.qis import measures
from cirq.qis.measures import _sqrt_positive_semidefinite_matrix, entanglement_fidelity, fidelity, von_neumann_entropy

def _random_complex_density_matrix(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _random_complex_unitary(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _random_complex_statevector(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def test_qsc_r1_sqrt_psd_matrix_complex_non_diagonal_s1_1():
    """L44: `vecs @ (np.sqrt(np.abs(eigs)) * vecs).T.conj()` must be exercised
    on a genuinely complex, non-diagonal, non-symmetric PSD matrix so the
    conjugation and eigenvector rotation are non-trivial."""
    d = 3
    rho = _random_complex_density_matrix(d, seed=7)
    assert np.max(np.abs(rho.imag)) > 0.001
    assert np.max(np.abs(rho - np.diag(np.diag(rho)))) > 0.001
    sqrt_rho = _sqrt_positive_semidefinite_matrix(rho)
    np.testing.assert_allclose(sqrt_rho @ sqrt_rho, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sqrt_rho, sqrt_rho.conj().T, rtol=1e-06, atol=1e-07)
    eigs = np.linalg.eigvalsh(sqrt_rho)
    assert np.all(eigs > -1e-07)
    assert np.max(np.abs(sqrt_rho.imag)) > 0.001
    np.testing.assert_allclose(sqrt_rho, scipy_linalg.sqrtm(rho), rtol=1e-06, atol=1e-07)

def test_qsc_r1_sqrt_psd_matrix_rank_deficient_complex_s1_2():
    """Rank-deficient complex PSD matrix: zero eigenvalues must be handled
    (abs(eigs) prevents NaN) while non-zero complex eigenvectors still rotate."""
    d = 3
    rng = np.random.default_rng(11)
    A = rng.normal(size=(d, 2)) + 1j * rng.normal(size=(d, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    assert np.sum(np.linalg.eigvalsh(rho) > 1e-09) == 2
    sqrt_rho = _sqrt_positive_semidefinite_matrix(rho)
    np.testing.assert_allclose(sqrt_rho @ sqrt_rho, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sqrt_rho, sqrt_rho.conj().T, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(sqrt_rho.imag)) > 0.001

def test_qsc_r1_fidelity_statevector_complex_phase_s1_3():
    """Complex-phase statevectors: fidelity must be |<psi|phi>|^2 with
    non-trivial relative phase."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    expected = np.abs(np.vdot(psi, phi)) ** 2
    got = fidelity(psi, phi)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(psi, psi), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(psi, np.exp(1j * 0.7) * phi), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_statevector_vs_density_matrix_s1_4():
    """Mixed state-vector / density-matrix fidelity paths."""
    psi = _random_complex_statevector(3, seed=5)
    rho = _random_complex_density_matrix(3, seed=6)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    np.testing.assert_allclose(fidelity(psi, rho), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(rho, psi), expected, rtol=1e-06, atol=1e-07)
    proj = np.outer(psi, psi.conj())
    np.testing.assert_allclose(fidelity(psi, proj), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_int_states_and_validation_s1_5():
    """Integer-state fidelity path and validation errors."""
    assert fidelity(0, 0) == 1.0
    assert fidelity(0, 1) == 0.0
    assert fidelity(2, 2, qid_shape=(2, 2)) == 1.0
    with pytest.raises(ValueError, match='non-negative'):
        fidelity(-1, 0)
    with pytest.raises(ValueError, match='maximum computational basis state'):
        fidelity(4, 0, qid_shape=(2, 2))

def test_qsc_r1_fidelity_numpy_array_reshaping_and_errors_s1_6():
    """Numpy array reshaping paths and dimension-mismatch errors."""
    psi = _random_complex_statevector(4, seed=8)
    psi_mat = psi.reshape(2, 2)
    np.testing.assert_allclose(fidelity(psi_mat, psi), 1.0, rtol=1e-06, atol=1e-07)
    rho = _random_complex_density_matrix(2, seed=9)
    with pytest.raises(ValueError, match='ambiguous'):
        fidelity(rho, rho)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        fidelity(_random_complex_statevector(2, seed=1), _random_complex_statevector(3, seed=2))

def test_qsc_r1_von_neumann_entropy_complex_density_matrix_s1_7():
    """Entropy of a complex non-diagonal density matrix matches eigenvalue oracle."""
    rho = _random_complex_density_matrix(3, seed=12)
    eigs = np.linalg.eigvalsh(rho)
    expected = -np.sum(eigs * np.log2(np.clip(eigs, 1e-15, None)))
    got = von_neumann_entropy(rho)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    psi = _random_complex_statevector(3, seed=13)
    proj = np.outer(psi, psi.conj())
    np.testing.assert_allclose(von_neumann_entropy(proj), 0.0, atol=1e-07)
    np.testing.assert_allclose(von_neumann_entropy(np.eye(3, dtype=complex) / 3), math.log2(3), rtol=1e-06, atol=1e-07)

def test_qsc_r1_entanglement_fidelity_general_kraus_s1_8():
    """Entanglement fidelity computed from explicit Kraus operators."""
    rng = np.random.default_rng(17)
    Ks = []
    for _ in range(2):
        A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        Ks.append(A)
    S = sum((K.conj().T @ K for K in Ks))
    S_inv_sqrt = scipy_linalg.sqrtm(np.linalg.inv(S))
    Ks = [K @ S_inv_sqrt for K in Ks]
    ch = cirq.KrausChannel(Ks)
    expected = sum((np.abs(np.trace(K)) ** 2 for K in Ks)) / 4.0
    np.testing.assert_allclose(entanglement_fidelity(ch), expected, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import math
import cirq
import numpy as np
import pytest
from scipy import linalg as scipy_linalg
from cirq.qis import measures
from cirq.qis.measures import _sqrt_positive_semidefinite_matrix, entanglement_fidelity, fidelity, von_neumann_entropy

def _random_complex_density_matrix_s2(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _random_complex_unitary_s2(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _random_complex_statevector_s2(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def test_qsc_r1_fidelity_density_matrix_complex_s2_1():
    """Density-matrix fidelity via sqrtm/SVD path on complex non-diagonal rho."""
    rho1 = _random_complex_density_matrix_s2(3, seed=3)
    rho2 = _random_complex_density_matrix_s2(3, seed=4)
    r1s = scipy_linalg.sqrtm(rho1)
    r2s = scipy_linalg.sqrtm(rho2)
    expected = np.sum(scipy_linalg.svdvals(r1s @ r2s)) ** 2
    qs1 = cirq.quantum_state(rho1, qid_shape=(3,))
    qs2 = cirq.quantum_state(rho2, qid_shape=(3,))
    got = fidelity(qs1, qs2)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(qs1, qs1), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import math
import cirq
import numpy as np
import pytest
from cirq.qis import measures
from cirq.qis.measures import _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, entanglement_fidelity, fidelity, von_neumann_entropy

def _rand_density(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _rand_state(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def _rand_unitary(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def test_qsc_r2_fidelity_complex_ndarray_fast_path_statevectors_s3_1():
    psi1 = _rand_state(4, 11)
    psi2 = _rand_state(4, 12)
    assert psi1.dtype.kind == 'c' and psi2.dtype.kind == 'c'
    expected = float(np.abs(np.vdot(psi1, psi2)) ** 2)
    got = fidelity(psi1, psi2)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(psi2, psi1), got, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(psi1, psi1), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_fast_path_mixed_vector_density_s3_2():
    psi = _rand_state(3, 31)
    rho = _rand_density(3, 32)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    got = fidelity(psi, rho)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(rho, psi), got, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_fast_path_rectangular_reshape_s3_3():
    psi1 = _rand_state(6, 51).reshape(2, 3)
    psi2 = _rand_state(6, 52).reshape(3, 2)
    expected = float(np.abs(np.vdot(psi1.reshape(-1), psi2.reshape(-1))) ** 2)
    got = fidelity(psi1, psi2)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_fast_path_mismatched_dims_raises_s3_4():
    psi1 = _rand_state(2, 61)
    psi2 = _rand_state(3, 62)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        fidelity(psi1, psi2)

def test_qsc_r2_fidelity_complex_ndarray_fast_path_qid_shape_mismatch_raises_s3_5():
    psi1 = _rand_state(4, 71)
    psi2 = _rand_state(4, 72)
    with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
        fidelity(psi1, psi2, qid_shape=(2, 3))

def test_qsc_r2_fidelity_complex_ndarray_fast_path_validate_false_skips_checks_s3_6():
    psi1 = np.array([1.0 + 0j, 0.0 + 0j])
    psi2 = np.array([0.0 + 0j, 1.0 + 0j])
    got = fidelity(psi1, psi2, validate=False)
    np.testing.assert_allclose(got, 0.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_numpy_arrays_2d_and_1d_same_prod_reshapes_state1_s3_7():
    rho = _rand_density(2, 81)
    psi = _rand_state(4, 82)
    assert rho.ndim == 2 and psi.ndim == 1
    assert np.prod(rho.shape) == np.prod(psi.shape) == 4
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho, psi, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1
    np.testing.assert_allclose(s1, rho.reshape(-1), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(s2, psi, rtol=1e-06, atol=1e-07)

def test_qsc_r2_numpy_arrays_1d_and_2d_same_prod_reshapes_state2_s3_8():
    psi = _rand_state(4, 91)
    rho = _rand_density(2, 92)
    assert psi.ndim == 1 and rho.ndim == 2
    assert np.prod(psi.shape) == np.prod(rho.shape) == 4
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(psi, rho, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1
    np.testing.assert_allclose(s1, psi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(s2, rho.reshape(-1), rtol=1e-06, atol=1e-07)

def test_qsc_r2_numpy_arrays_2d_and_1d_different_prod_not_reshaped_s3_9():
    rho = _rand_density(2, 121)
    psi = _rand_state(3, 122)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho, psi, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 2
    assert s2.ndim == 1
    np.testing.assert_allclose(s1, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(s2, psi, rtol=1e-06, atol=1e-07)

def test_qsc_r2_numpy_arrays_1d_and_2d_different_prod_not_reshaped_s3_10():
    psi = _rand_state(3, 131)
    rho = _rand_density(2, 132)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(psi, rho, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 2
    np.testing.assert_allclose(s1, psi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(s2, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_numpy_arrays_both_2d_same_shape_ambiguous_raises_s3_11():
    rho1 = _rand_density(3, 141)
    rho2 = _rand_density(3, 142)
    with pytest.raises(ValueError, match='ambiguous'):
        _numpy_arrays_to_state_vectors_or_density_matrices(rho1, rho2, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_r2_numpy_arrays_both_2d_different_shapes_smaller_reshaped_s3_12():
    rho1 = _rand_density(2, 161)
    rho2 = _rand_density(3, 162)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho1, rho2, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 2
    np.testing.assert_allclose(s1, rho1.reshape(-1), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(s2, rho2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_numpy_arrays_both_2d_different_shapes_larger_reshaped_s3_13():
    rho1 = _rand_density(3, 171)
    rho2 = _rand_density(2, 172)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho1, rho2, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 2
    assert s2.ndim == 1
    np.testing.assert_allclose(s1, rho1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(s2, rho2.reshape(-1), rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_ndarray_fast_path_pure_state_phase_invariance_s3_14():
    psi1 = _rand_state(3, 201)
    psi2 = _rand_state(3, 202)
    phase = np.exp(1j * np.pi / 3)
    base = fidelity(psi1, psi2)
    phased = fidelity(phase * psi1, np.exp(-1j * 0.7) * psi2)
    np.testing.assert_allclose(base, phased, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_int_states_equal_and_unequal_s3_15():
    np.testing.assert_allclose(fidelity(0, 0), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(1, 2), 0.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(3, 3, qid_shape=(2, 2)), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_int_state_out_of_range_raises_s3_16():
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(4, 0, qid_shape=(2, 2))

def test_qsc_r2_fidelity_product_states_quantitative_s3_17():
    q0, q1 = cirq.LineQubit.range(2)
    s1 = cirq.KET_PLUS(q0) * cirq.KET_ZERO(q1)
    s2 = cirq.KET_PLUS(q0) * cirq.KET_ONE(q1)
    np.testing.assert_allclose(fidelity(s1, s2), 0.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(s1, s1), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_product_states_mismatched_length_raises_s3_18():
    q0, q1 = cirq.LineQubit.range(2)
    s1 = cirq.KET_ZERO(q0)
    s2 = cirq.KET_ZERO(q0) * cirq.KET_ZERO(q1)
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        fidelity(s1, s2)

def test_qsc_r2_fidelity_product_state_invalid_qid_shape_raises_s3_19():
    q0 = cirq.LineQubit(0)
    s = cirq.KET_ZERO(q0)
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(s, s, qid_shape=(3,))

def test_qsc_r2_von_neumann_entropy_pure_and_maximally_mixed_s3_20():
    psi = _rand_state(4, 211)
    np.testing.assert_allclose(von_neumann_entropy(psi), 0.0, rtol=1e-06, atol=1e-07)
    rho = np.eye(4, dtype=complex) / 4
    np.testing.assert_allclose(von_neumann_entropy(rho), 2.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_von_neumann_entropy_matches_eigenvalue_formula_s3_21():
    rho = _rand_density(3, 221)
    eigs = np.linalg.eigvalsh(rho)
    eigs = np.abs(eigs)
    expected = float(-np.sum(eigs * np.log2(np.where(eigs > 0, eigs, 1.0))))
    got = von_neumann_entropy(rho)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_von_neumann_entropy_unitary_invariance_s3_22():
    rho = _rand_density(3, 231)
    u = _rand_unitary(3, 232)
    base = von_neumann_entropy(rho)
    transformed = von_neumann_entropy(u @ rho @ u.conj().T)
    np.testing.assert_allclose(base, transformed, rtol=1e-06, atol=1e-07)

def test_qsc_r2_entanglement_fidelity_identity_channel_is_one_s3_23():
    q = cirq.LineQubit(0)
    op = cirq.IdentityGate(1).on(q)
    np.testing.assert_allclose(entanglement_fidelity(op), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_entanglement_fidelity_unitary_channel_matches_trace_formula_s3_24():
    u = _rand_unitary(2, 241)
    q = cirq.LineQubit(0)
    op = cirq.MatrixGate(u).on(q)
    expected = float(np.abs(np.trace(u)) ** 2 / 4)
    got = entanglement_fidelity(op)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sqrt_psd_matrix_squares_back_to_input_s3_25():
    rho = _rand_density(3, 251)
    root = _sqrt_positive_semidefinite_matrix(rho)
    np.testing.assert_allclose(root @ root, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(root, root.conj().T, rtol=1e-06, atol=1e-07)
    eigs = np.linalg.eigvalsh(root)
    assert np.all(eigs >= -1e-07)

def test_qsc_r2_validate_int_state_accepts_valid_and_rejects_negative_s3_26():
    _validate_int_state(0, None)
    _validate_int_state(3, (2, 2))
    with pytest.raises(ValueError, match='must be non-negative'):
        _validate_int_state(-1, None)

def test_qsc_r2_validate_product_state_accepts_and_rejects_shape_s3_27():
    q0 = cirq.LineQubit(0)
    s = cirq.KET_ZERO(q0)
    _validate_product_state(s, None)
    _validate_product_state(s, (2,))
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_product_state(s, (3,))

def test_qsc_r2_fidelity_helper_all_four_ndim_combinations_s3_28():
    psi1 = _rand_state(3, 261)
    psi2 = _rand_state(3, 262)
    rho1 = _rand_density(3, 263)
    rho2 = _rand_density(3, 264)
    np.testing.assert_allclose(_fidelity_state_vectors_or_density_matrices(psi1, psi2), float(np.abs(np.vdot(psi1, psi2)) ** 2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_fidelity_state_vectors_or_density_matrices(psi1, rho1), float(np.real(np.conjugate(psi1) @ rho1 @ psi1)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_fidelity_state_vectors_or_density_matrices(rho1, psi1), float(np.real(np.conjugate(psi1) @ rho1 @ psi1)), rtol=1e-06, atol=1e-07)
    s1 = _sqrt_positive_semidefinite_matrix(rho1)
    s2 = _sqrt_positive_semidefinite_matrix(rho2)
    expected = float(np.sum(np.linalg.svd(s1 @ s2, compute_uv=False)) ** 2)
    np.testing.assert_allclose(_fidelity_state_vectors_or_density_matrices(rho1, rho2), expected, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import math
import cirq
import numpy as np
import pytest
from cirq.qis import measures
from cirq.qis.measures import _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, entanglement_fidelity, fidelity, von_neumann_entropy

def _rand_density_s4(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _rand_state_s4(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def _rand_unitary_s4(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def test_qsc_r2_numpy_arrays_both_2d_same_shape_with_qid_shape_reshapes_s4_1():
    rho1 = _rand_density_s4(3, 151)
    rho2 = _rand_density_s4(3, 152)
    with pytest.raises(ValueError, match='ambiguous'):
        _numpy_arrays_to_state_vectors_or_density_matrices(rho1, rho2, qid_shape=None, validate=False, atol=1e-07)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho1, rho2, qid_shape=(3,), validate=False, atol=1e-07)
    assert s1.ndim == 2 and s2.ndim == 2
    np.testing.assert_allclose(s1, rho1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(s2, rho2, rtol=1e-06, atol=1e-07)
