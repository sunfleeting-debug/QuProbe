"""Deterministic unit tests for the installed ``cirq.qis.measures`` module.

The tests exercise the public API (``fidelity``, ``von_neumann_entropy`` and
``entanglement_fidelity``) as well as the private numeric helpers that back
them.  Every test imports from the real installed ``cirq`` package; nothing is
imported from ``target_source_readonly``.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import linalg as scipy_linalg

import cirq
from cirq.qis import measures
from cirq.qis.measures import (
    _fidelity_state_vectors_or_density_matrices,
    _numpy_arrays_to_state_vectors_or_density_matrices,
    _sqrt_positive_semidefinite_matrix,
    _validate_int_state,
    _validate_product_state,
    entanglement_fidelity,
    fidelity,
    von_neumann_entropy,
)

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

ATOL = 1e-7


def assert_close(actual: float, expected: float, atol: float = 1e-8) -> None:
    """Assert two floats are close, with a helpful message."""
    assert np.isclose(actual, expected, atol=atol), f'{actual!r} != {expected!r}'


@pytest.fixture
def q0() -> cirq.LineQubit:
    return cirq.LineQubit(0)


@pytest.fixture
def q1() -> cirq.LineQubit:
    return cirq.LineQubit(1)


@pytest.fixture
def ket0() -> np.ndarray:
    return np.array([1, 0], dtype=np.complex128)


@pytest.fixture
def ket1() -> np.ndarray:
    return np.array([0, 1], dtype=np.complex128)


@pytest.fixture
def ket_plus() -> np.ndarray:
    return np.array([1, 1], dtype=np.complex128) / np.sqrt(2)


@pytest.fixture
def dm0(ket0: np.ndarray) -> np.ndarray:
    return np.outer(ket0, ket0.conj())


@pytest.fixture
def dm_plus(ket_plus: np.ndarray) -> np.ndarray:
    return np.outer(ket_plus, ket_plus.conj())


def bell_state() -> np.ndarray:
    """The two-qubit Bell state (|00> + |11>) / sqrt(2)."""
    state = np.zeros(4, dtype=np.complex128)
    state[0] = state[3] = 1 / np.sqrt(2)
    return state


# ---------------------------------------------------------------------------
# fidelity: integer computational basis states
# ---------------------------------------------------------------------------


class TestFidelityIntegers:
    def test_same_integer_is_one(self):
        assert fidelity(0, 0) == 1.0
        assert fidelity(3, 3) == 1.0

    def test_different_integers_is_zero(self):
        assert fidelity(0, 1) == 0.0
        assert fidelity(2, 5, qid_shape=(4, 4)) == 0.0

    def test_returns_builtin_float(self):
        result = fidelity(1, 1)
        assert isinstance(result, float)

    def test_negative_state_raises(self):
        with pytest.raises(ValueError, match='must be non-negative'):
            fidelity(-1, 0)
        with pytest.raises(ValueError, match='must be non-negative'):
            fidelity(0, -3)

    def test_state_out_of_range_for_qid_shape_raises(self):
        with pytest.raises(ValueError, match='maximum computational basis state'):
            fidelity(4, 0, qid_shape=(2, 2))
        with pytest.raises(ValueError, match='maximum computational basis state'):
            fidelity(0, 5, qid_shape=(2, 2))

    def test_largest_valid_state_for_qid_shape(self):
        assert fidelity(3, 3, qid_shape=(2, 2)) == 1.0

    def test_qutrit_shape(self):
        assert fidelity(8, 8, qid_shape=(3, 3)) == 1.0
        with pytest.raises(ValueError):
            fidelity(9, 9, qid_shape=(3, 3))

    def test_no_qid_shape_has_no_upper_bound(self):
        # Without a qid shape only non-negativity is checked.
        assert fidelity(10**9, 10**9) == 1.0

    def test_validate_false_skips_checks(self):
        assert fidelity(-5, -5, validate=False) == 1.0
        assert fidelity(100, 0, qid_shape=(2,), validate=False) == 0.0


# ---------------------------------------------------------------------------
# fidelity: ProductState
# ---------------------------------------------------------------------------


class TestFidelityProductStates:
    def test_identical_product_state(self, q0, q1):
        a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
        assert_close(fidelity(a, a), 1.0)

    def test_orthogonal_product_state(self, q0, q1):
        a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
        b = cirq.ProductState({q0: cirq.KET_ONE, q1: cirq.KET_ZERO})
        assert_close(fidelity(a, b), 0.0)

    def test_partial_overlap(self, q0):
        a = cirq.ProductState({q0: cirq.KET_PLUS})
        b = cirq.ProductState({q0: cirq.KET_ZERO})
        assert_close(fidelity(a, b), 0.5)

    def test_plus_minus_orthogonal(self, q0):
        a = cirq.ProductState({q0: cirq.KET_PLUS})
        b = cirq.ProductState({q0: cirq.KET_MINUS})
        assert_close(fidelity(a, b), 0.0)

    def test_two_qubit_partial_overlap(self, q0, q1):
        a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
        b = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_PLUS})
        assert_close(fidelity(a, b), 0.5)

    def test_fidelity_is_symmetric(self, q0, q1):
        a = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ONE})
        b = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_PLUS})
        assert_close(fidelity(a, b), fidelity(b, a))

    def test_mismatched_number_of_qubits_raises(self, q0, q1):
        a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
        b = cirq.ProductState({q0: cirq.KET_ZERO})
        with pytest.raises(ValueError, match='Mismatched number of qubits'):
            fidelity(a, b)

    def test_qid_shape_mismatch_raises(self, q0, q1):
        a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
        with pytest.raises(ValueError, match='Invalid state for given qid shape'):
            fidelity(a, a, qid_shape=(2, 2, 2))

    def test_matching_qid_shape_is_accepted(self, q0, q1):
        a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
        assert_close(fidelity(a, a, qid_shape=(2, 2)), 1.0)

    def test_qid_shape_validated_only_once(self, q0, q1):
        a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
        b = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
        with pytest.raises(ValueError):
            fidelity(a, b, qid_shape=(3, 3))

    def test_validate_false_skips_shape_check(self, q0, q1):
        a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
        assert_close(fidelity(a, a, qid_shape=(2, 2, 2), validate=False), 1.0)

    def test_different_qubit_objects_raise_key_error(self):
        a = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
        b = cirq.ProductState({cirq.LineQubit(7): cirq.KET_ZERO})
        with pytest.raises(KeyError):
            fidelity(a, b)


# ---------------------------------------------------------------------------
# fidelity: numpy arrays (state vectors, tensors, density matrices)
# ---------------------------------------------------------------------------


class TestFidelityStateVectors:
    def test_identical_state_vectors(self, ket0):
        assert_close(fidelity(ket0, ket0), 1.0)

    def test_orthogonal_state_vectors(self, ket0, ket1):
        assert_close(fidelity(ket0, ket1), 0.0)

    def test_partial_overlap(self, ket0, ket_plus):
        assert_close(fidelity(ket0, ket_plus), 0.5)

    def test_global_phase_irrelevant(self, ket0):
        phased = np.exp(1.3j) * ket0
        assert_close(fidelity(ket0, phased), 1.0)

    def test_symmetric(self, ket0, ket_plus):
        assert_close(fidelity(ket0, ket_plus), fidelity(ket_plus, ket0))

    def test_bell_state_self_fidelity(self):
        bell = bell_state()
        assert_close(fidelity(bell, bell), 1.0)

    def test_different_amplitude_vectors(self):
        a = np.array([1, 1j], dtype=np.complex128) / np.sqrt(2)
        b = np.array([1, -1j], dtype=np.complex128) / np.sqrt(2)
        assert_close(fidelity(a, b), 0.0)

    def test_unnormalized_state_vector_raises(self):
        a = np.array([1, 1], dtype=np.complex128)
        b = np.array([1, 0], dtype=np.complex128)
        with pytest.raises(ValueError, match='not normalized'):
            fidelity(a, b)

    def test_atol_allows_small_unnormalization(self):
        a = np.array([1.0, 1e-9], dtype=np.complex128)
        a = a / np.linalg.norm(a)
        b = np.array([1.0, 0.0], dtype=np.complex128)
        assert_close(fidelity(a, b, atol=1e-7), 1.0)

    def test_negative_atol_edge_is_still_close(self):
        # A tiny rescaling beyond the default tolerance is rejected...
        a = np.array([1.0, 0.0], dtype=np.complex128)
        with pytest.raises(ValueError):
            fidelity(a * 1.01, a)
        # ...but accepted when validation is disabled.
        assert_close(fidelity(a * 1.01, a, validate=False), 1.0201)


class TestFidelityDensityMatrices:
    def test_identical_density_matrix(self, dm0):
        assert_close(fidelity(dm0, dm0, qid_shape=(2,)), 1.0)

    def test_orthogonal_density_matrices(self, dm0):
        dm1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)
        assert_close(fidelity(dm0, dm1, qid_shape=(2,)), 0.0)

    def test_maximally_mixed_vs_pure_is_half(self, dm0):
        mixed = np.eye(2, dtype=np.complex128) / 2
        assert_close(fidelity(dm0, mixed, qid_shape=(2,)), 0.5)
        assert_close(fidelity(mixed, dm0, qid_shape=(2,)), 0.5)

    def test_non_commuting_density_matrices(self, dm_plus):
        mixed = np.eye(2, dtype=np.complex128) / 2
        assert_close(fidelity(dm_plus, mixed, qid_shape=(2,)), 0.5)

    def test_pure_density_matrices_match_state_vector_fidelity(self, dm0, dm_plus):
        assert_close(fidelity(dm0, dm_plus, qid_shape=(2,)), 0.5)

    def test_density_matrix_is_symmetric(self, dm0, dm_plus):
        a = fidelity(dm0, dm_plus, qid_shape=(2,))
        b = fidelity(dm_plus, dm0, qid_shape=(2,))
        assert_close(a, b)

    def test_two_qubit_bell_vs_maximally_mixed(self):
        bell = np.outer(bell_state(), bell_state().conj())
        mixed = np.eye(4, dtype=np.complex128) / 4
        assert_close(fidelity(bell, mixed, qid_shape=(2, 2)), 0.25)
        assert_close(fidelity(mixed, bell, qid_shape=(2, 2)), 0.25)

    def test_mixed_two_qubit_density_matrices(self):
        rng = np.random.default_rng(1234)
        a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        rho = a @ a.conj().T
        rho = rho / np.trace(rho)
        sigma = np.eye(4, dtype=np.complex128) / 4
        expected = float(np.real(np.trace(scipy_linalg.sqrtm(rho)))) ** 2 / 4
        assert_close(fidelity(rho, sigma, qid_shape=(2, 2)), expected, atol=1e-6)

    def test_rank_deficient_density_matrices(self, dm0):
        # Exercises the SVD-based path where a matrix is singular.
        assert_close(fidelity(dm0, dm0, qid_shape=(2,)), 1.0)

    def test_random_mixed_state_self_fidelity_is_one(self):
        rng = np.random.default_rng(3)
        a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        rho = a @ a.conj().T
        rho = rho / np.trace(rho)
        assert_close(fidelity(rho, rho, qid_shape=(3,)), 1.0, atol=1e-6)

    def test_random_density_matrix_fidelity_is_symmetric(self):
        rng = np.random.default_rng(17)

        def random_density_matrix() -> np.ndarray:
            a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
            rho = a @ a.conj().T
            return rho / np.trace(rho)

        rho, sigma = random_density_matrix(), random_density_matrix()
        assert_close(
            fidelity(rho, sigma, qid_shape=(2, 2)),
            fidelity(sigma, rho, qid_shape=(2, 2)),
            atol=1e-6,
        )

    def test_invalid_density_matrix_raises(self):
        bad = np.array([[1, 0], [0, 1]], dtype=np.complex128)
        good = np.eye(2, dtype=np.complex128) / 2
        with pytest.raises(ValueError, match='trace'):
            fidelity(bad, good, qid_shape=(2,))

    def test_non_psd_density_matrix_raises(self):
        bad = np.array([[1, 2], [2, 1]], dtype=np.complex128) / 2
        good = np.eye(2, dtype=np.complex128) / 2
        with pytest.raises(ValueError):
            fidelity(bad, good, qid_shape=(2,))


class TestFidelityMixedArrayForms:
    def test_vector_and_density_matrix(self, ket0, dm0):
        assert_close(fidelity(ket0, dm0, qid_shape=(2,)), 1.0)
        assert_close(fidelity(dm0, ket0, qid_shape=(2,)), 1.0)

    def test_bell_vector_and_density_matrix(self):
        bell = bell_state()
        dm = np.outer(bell, bell.conj())
        assert_close(fidelity(bell, dm, qid_shape=(2, 2)), 1.0)
        assert_close(fidelity(dm, bell, qid_shape=(2, 2)), 1.0)

    def test_square_matrices_without_qid_shape_are_ambiguous(self, dm0):
        with pytest.raises(ValueError, match='ambiguous'):
            fidelity(dm0, dm0)

    def test_ambiguity_raised_even_without_validation(self, dm0):
        with pytest.raises(ValueError, match='ambiguous'):
            fidelity(dm0, dm0, validate=False)

    def test_two_by_two_state_tensor_with_qid_shape(self):
        # With qid_shape == (2, 2) a 2x2 array is a two-qubit state tensor.
        tensor = np.zeros((2, 2), dtype=np.complex128)
        tensor[0, 0] = 1
        vector = np.array([1, 0, 0, 0], dtype=np.complex128)
        assert_close(fidelity(tensor, vector, qid_shape=(2, 2)), 1.0)
        assert_close(fidelity(vector, tensor, qid_shape=(2, 2)), 1.0)

    def test_three_dimensional_state_tensor(self):
        tensor = np.zeros((2, 2, 2), dtype=np.complex128)
        tensor[1, 0, 1] = 1
        vector = np.zeros(8, dtype=np.complex128)
        vector[5] = 1
        assert_close(fidelity(tensor, vector, qid_shape=(2, 2, 2)), 1.0)

    def test_mismatched_dims_raise(self, ket0):
        other = np.ones(3, dtype=np.complex128) / np.sqrt(3)
        with pytest.raises(ValueError, match='Mismatched dimensions'):
            fidelity(ket0, other)

    def test_qid_shape_dimension_mismatch_raises(self, ket0):
        with pytest.raises(ValueError, match='Invalid state dimension'):
            fidelity(ket0, ket0, qid_shape=(3,))

    def test_float_arrays_fall_back_to_quantum_state_path(self):
        # Non-complex arrays skip the numpy fast path but still work.
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert_close(fidelity(a, b), 0.0)
        assert_close(fidelity(a, a), 1.0)

    def test_mixed_dtype_arrays(self, ket0, dm0):
        # One array complex, the other float: the general path is used.
        float_dm = np.array([[1.0, 0.0], [0.0, 0.0]])
        assert_close(fidelity(ket0, float_dm, qid_shape=(2,)), 1.0)

    def test_complex_array_with_non_array(self, ket0):
        # The numpy fast path requires *both* inputs to be complex arrays.
        assert_close(fidelity(ket0, 0), 1.0)
        assert_close(fidelity(ket0, 1), 0.0)

    def test_non_square_matrix_is_treated_as_state_tensor(self):
        tensor = np.zeros((2, 3), dtype=np.complex128)
        tensor[1, 2] = 1
        vector = np.zeros(6, dtype=np.complex128)
        vector[5] = 1
        assert_close(fidelity(tensor, vector, qid_shape=(2, 3)), 1.0)
        assert_close(fidelity(vector, tensor, qid_shape=(2, 3)), 1.0)
        assert_close(fidelity(tensor, tensor, qid_shape=(2, 3)), 1.0)

    def test_vector_and_three_dimensional_tensor(self):
        tensor = np.zeros((2, 2, 2), dtype=np.complex128)
        tensor[1, 1, 1] = 1
        vector = np.zeros(8, dtype=np.complex128)
        vector[7] = 1
        assert_close(fidelity(vector, tensor, qid_shape=(2, 2, 2)), 1.0)

    def test_fidelity_invariant_under_unitary(self):
        rng = np.random.default_rng(99)
        mat = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        q, r = np.linalg.qr(mat)
        unitary = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))

        def random_density_matrix() -> np.ndarray:
            a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
            rho = a @ a.conj().T
            return rho / np.trace(rho)

        rho, sigma = random_density_matrix(), random_density_matrix()
        rotated_rho = unitary @ rho @ unitary.conj().T
        rotated_sigma = unitary @ sigma @ unitary.conj().T
        expected = fidelity(rho, sigma, qid_shape=(2,))
        actual = fidelity(rotated_rho, rotated_sigma, qid_shape=(2,))
        assert_close(actual, expected, atol=1e-6)

    def test_state_vector_and_density_matrix_with_mismatched_elements(self, ket0, dm0):
        # prod(shape) differs, but the leading dimensions agree, so the pair is
        # interpreted as (state vector, density matrix).
        assert_close(fidelity(ket0, dm0), 1.0)
        assert_close(fidelity(dm0, ket0), 1.0)

    def test_qid_shape_none_inferred_from_arrays(self):
        v = np.ones(4, dtype=np.complex128) / 2
        assert_close(fidelity(v, v), 1.0)

    def test_qid_shape_none_inference_failure_raises(self):
        with pytest.raises(ValueError, match='Failed to infer the qid shape'):
            fidelity([1, 0], [1, 0])

    def test_qutrit_state_vectors(self):
        a = np.array([1, 0, 0], dtype=np.complex128)
        b = np.array([0, 0, 1], dtype=np.complex128)
        assert_close(fidelity(a, b, qid_shape=(3,)), 0.0)
        assert_close(fidelity(a, a, qid_shape=(3,)), 1.0)

    def test_fidelity_is_within_unit_interval(self):
        rng = np.random.default_rng(7)
        for _ in range(5):
            a = rng.normal(size=4) + 1j * rng.normal(size=4)
            b = rng.normal(size=4) + 1j * rng.normal(size=4)
            a = a / np.linalg.norm(a)
            b = b / np.linalg.norm(b)
            value = fidelity(a, b)
            assert 0.0 - ATOL <= value <= 1.0 + ATOL


class TestFidelityQuantumStateWrappers:
    def test_quantum_state_wrappers(self, ket0):
        a = cirq.quantum_state(ket0)
        b = cirq.quantum_state(ket0)
        assert_close(fidelity(a, b), 1.0)

    def test_density_matrix_wrappers(self, dm0):
        a = cirq.density_matrix(dm0)
        b = cirq.density_matrix(dm0)
        assert_close(fidelity(a, b, qid_shape=(2,)), 1.0)

    def test_quantum_state_and_density_matrix_mix(self, ket0, dm0):
        assert_close(fidelity(cirq.quantum_state(ket0), cirq.density_matrix(dm0), qid_shape=(2,)), 1.0)

    def test_integer_and_array_uses_general_path(self, ket0):
        assert_close(fidelity(0, ket0), 1.0)
        assert_close(fidelity(1, ket0), 0.0)

    def test_eigen_state_and_array_inference_failure(self, ket0):
        # ``cirq.KET_ZERO`` is a bare eigen-state, not a full state wrapper, so
        # the qid shape cannot be inferred and the explicit error is raised.
        with pytest.raises(ValueError, match='Failed to infer the qid shape'):
            fidelity(cirq.KET_ZERO, ket0)

    def test_product_state_and_array(self, ket0, q0):
        product = cirq.ProductState({q0: cirq.KET_ZERO})
        assert_close(fidelity(product, ket0), 1.0)
        assert_close(fidelity(ket0, product), 1.0)


# ---------------------------------------------------------------------------
# von_neumann_entropy
# ---------------------------------------------------------------------------


class TestVonNeumannEntropy:
    def test_pure_density_matrix_has_zero_entropy(self, dm0):
        assert_close(von_neumann_entropy(dm0), 0.0)

    def test_maximally_mixed_one_qubit(self):
        assert_close(von_neumann_entropy(np.eye(2, dtype=np.complex128) / 2), 1.0)

    def test_maximally_mixed_two_qubits(self):
        assert_close(von_neumann_entropy(np.eye(4, dtype=np.complex128) / 4), 2.0)

    def test_maximally_mixed_three_qubits(self):
        assert_close(von_neumann_entropy(np.eye(8, dtype=np.complex128) / 8), 3.0)

    def test_maximally_mixed_qutrit(self):
        assert_close(von_neumann_entropy(np.eye(3, dtype=np.complex128) / 3), np.log2(3))

    def test_bell_density_matrix(self):
        dm = np.outer(bell_state(), bell_state().conj())
        assert_close(von_neumann_entropy(dm), 0.0)

    def test_partially_mixed_density_matrix(self):
        dm = np.diag([0.25, 0.75]).astype(np.complex128)
        expected = -0.25 * np.log2(0.25) - 0.75 * np.log2(0.75)
        assert_close(von_neumann_entropy(dm), expected)

    def test_product_mixed_state(self):
        # |0><0| (x) I/2 has entropy 1 bit.
        dm = np.kron(np.array([[1, 0], [0, 0]]), np.eye(2) / 2).astype(np.complex128)
        assert_close(von_neumann_entropy(dm), 1.0)

    def test_two_qubit_density_matrix_with_explicit_shape(self):
        dm = np.kron(np.array([[1, 0], [0, 0]]), np.eye(2) / 2).astype(np.complex128)
        assert_close(von_neumann_entropy(dm, qid_shape=(2, 2)), 1.0)

    def test_state_vector_has_zero_entropy(self, ket_plus):
        assert_close(von_neumann_entropy(ket_plus), 0.0)

    def test_bell_state_vector_has_zero_entropy(self):
        assert_close(von_neumann_entropy(bell_state()), 0.0)

    def test_quantum_state_density_matrix_uses_data(self):
        qs = cirq.quantum_state(np.eye(2, dtype=np.complex128) / 2, qid_shape=(2,))
        assert qs._is_density_matrix()
        assert_close(von_neumann_entropy(qs), 1.0)

    def test_density_matrix_wrapper(self, dm0):
        assert_close(von_neumann_entropy(cirq.density_matrix(dm0)), 0.0)

    def test_quantum_state_vector_wrapper(self, ket0):
        assert_close(von_neumann_entropy(cirq.quantum_state(ket0)), 0.0)

    def test_product_state_has_zero_entropy(self, q0):
        product = cirq.ProductState({q0: cirq.KET_ZERO})
        assert_close(von_neumann_entropy(product), 0.0)

    def test_qid_shape_is_used_for_validation(self):
        dm = np.diag([0.5, 0.5]).astype(np.complex128)
        assert_close(von_neumann_entropy(dm, qid_shape=(2,)), 1.0)

    def test_qutrit_with_explicit_qid_shape(self):
        dm = np.eye(3, dtype=np.complex128) / 3
        assert_close(von_neumann_entropy(dm, qid_shape=(3,)), np.log2(3))

    def test_entropy_is_bounded_by_log2_dimension(self):
        rng = np.random.default_rng(5)
        for dim in (2, 3, 4, 5):
            a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
            rho = a @ a.conj().T
            rho = rho / np.trace(rho)
            entropy = von_neumann_entropy(rho)
            assert -ATOL <= entropy <= np.log2(dim) + ATOL

    def test_entropy_invariant_under_unitary(self):
        rng = np.random.default_rng(13)
        a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        rho = a @ a.conj().T
        rho = rho / np.trace(rho)
        mat = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        q, r = np.linalg.qr(mat)
        unitary = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
        rotated = unitary @ rho @ unitary.conj().T
        assert_close(von_neumann_entropy(rotated), von_neumann_entropy(rho), atol=1e-8)

    def test_wrong_qid_shape_raises(self, dm0):
        with pytest.raises(ValueError):
            von_neumann_entropy(dm0, qid_shape=(3,))

    def test_invalid_density_matrix_raises(self):
        with pytest.raises(ValueError, match='trace'):
            von_neumann_entropy(np.eye(2, dtype=np.complex128) * 2)

    def test_non_square_2d_array_raises(self):
        with pytest.raises(ValueError):
            von_neumann_entropy(np.array([[1, 0, 0], [0, 1, 0]], dtype=np.complex128))

    def test_invalid_state_vector_raises(self):
        with pytest.raises(ValueError, match='not normalized'):
            von_neumann_entropy(np.array([1, 1], dtype=np.complex128))

    def test_validate_false_skips_checks(self):
        # A non-square, non-state array is accepted and treated as pure.
        arr = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.complex128)
        assert von_neumann_entropy(arr, validate=False) == 0.0

    def test_validate_false_uses_absolute_eigenvalues(self):
        # Non-PSD matrices are not rejected when validation is off; the
        # eigenvalues are rectified with abs before the entropy is computed.
        non_psd = np.array([[0.5, 1.0], [1.0, 0.5]], dtype=np.complex128)
        eigs = np.abs(np.linalg.eigvalsh(non_psd))
        eigs = eigs / eigs.sum()
        expected = -np.sum(eigs * np.log2(eigs))
        assert_close(von_neumann_entropy(non_psd, validate=False), expected)

    def test_atol_parameter_is_forwarded(self):
        dm = np.diag([0.5, 0.5]).astype(np.complex128)
        assert_close(von_neumann_entropy(dm, atol=1e-3), 1.0)

    def test_entropy_is_non_negative(self):
        for diag in ([1, 0], [0.5, 0.5], [0.9, 0.1], [0.25, 0.75]):
            dm = np.diag(diag).astype(np.complex128)
            assert von_neumann_entropy(dm) >= -ATOL


# ---------------------------------------------------------------------------
# entanglement_fidelity
# ---------------------------------------------------------------------------


class TestEntanglementFidelity:
    def test_identity_one_qubit(self):
        assert_close(entanglement_fidelity(cirq.I), 1.0)

    def test_identity_two_qubits(self, q0, q1):
        op = cirq.IdentityGate(2).on(q0, q1)
        assert_close(entanglement_fidelity(op), 1.0)

    def test_bit_flip_channel(self):
        for p in (0.0, 0.25, 0.5, 1.0):
            assert_close(entanglement_fidelity(cirq.bit_flip(p)), 1 - p)

    def test_phase_flip_channel(self):
        for p in (0.0, 0.3, 1.0):
            assert_close(entanglement_fidelity(cirq.phase_flip(p)), 1 - p)

    def test_depolarizing_channel_one_qubit(self):
        assert_close(entanglement_fidelity(cirq.depolarize(0.25)), 0.75)

    def test_depolarizing_channel_two_qubits(self):
        assert_close(entanglement_fidelity(cirq.depolarize(0.25, 2)), 0.75)

    def test_amplitude_damping_channel(self):
        for p in (0.0, 0.25, 0.7, 1.0):
            expected = (1 + np.sqrt(1 - p)) ** 2 / 4
            assert_close(entanglement_fidelity(cirq.amplitude_damp(p)), expected)

    def test_unitary_with_zero_trace(self):
        # The implementation uses sum_i |Tr K_i|^2 / d^2; for traceless
        # unitaries this is exactly zero.
        assert_close(entanglement_fidelity(cirq.X), 0.0)
        assert_close(entanglement_fidelity(cirq.Z), 0.0)
        assert_close(entanglement_fidelity(cirq.H), 0.0)

    def test_traceless_pauli_channels_are_zero(self):
        for gate in (cirq.X, cirq.Y, cirq.Z):
            assert_close(entanglement_fidelity(gate), 0.0)

    def test_matches_general_kraus_formula(self):
        rng = np.random.default_rng(2024)
        for p in np.linspace(0.0, 1.0, 5):
            channel = cirq.depolarize(float(p))
            kraus = list(cirq.kraus(channel))
            n = cirq.num_qubits(channel)
            expected = sum(abs(np.trace(k)) ** 2 for k in kraus) / 4**n
            assert_close(entanglement_fidelity(channel), expected)

    def test_random_unitary_matches_trace_formula(self):
        rng = np.random.default_rng(11)
        mat = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        q, r = np.linalg.qr(mat)
        q = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
        gate = cirq.MatrixGate(q)
        op = gate.on(cirq.LineQubit(0))
        expected = abs(np.trace(q)) ** 2 / 4
        assert_close(entanglement_fidelity(op), expected)

    def test_kraus_channel_object(self):
        kraus_ops = [np.sqrt(0.75) * np.eye(2), np.sqrt(0.25) * cirq.unitary(cirq.X)]
        channel = cirq.KrausChannel(kraus_ops)
        assert_close(entanglement_fidelity(channel), 0.75)

    def test_returns_float(self):
        assert isinstance(entanglement_fidelity(cirq.I), float)

    def test_result_is_non_negative(self):
        for channel in (cirq.I, cirq.X, cirq.depolarize(0.4), cirq.amplitude_damp(0.4)):
            assert entanglement_fidelity(channel) >= 0.0

    def test_depolarizing_fidelity_decreases_with_noise(self):
        values = [entanglement_fidelity(cirq.depolarize(p)) for p in (0.0, 0.25, 0.5, 0.75, 1.0)]
        assert values == sorted(values, reverse=True)
        assert_close(values[0], 1.0)
        assert_close(values[-1], 0.0)

    def test_gate_and_operation_agree(self, q0):
        gate = cirq.DepolarizingChannel(0.2)
        op = gate.on(q0)
        assert_close(entanglement_fidelity(gate), entanglement_fidelity(op))

    def test_qutrit_gate_uses_num_qubits_denominator(self):
        # ``protocols.num_qubits`` counts one qubit for a single qutrit, so the
        # denominator is 4 while Tr(I_3) = 3.
        op = cirq.IdentityGate(qid_shape=(3,)).on(cirq.LineQid(0, dimension=3))
        assert_close(entanglement_fidelity(op), 9 / 4)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


class TestSqrtPositiveSemidefiniteMatrix:
    def test_square_is_identity_matrix(self):
        mat = np.array([[2.0, 0.0], [0.0, 0.5]])
        root = _sqrt_positive_semidefinite_matrix(mat)
        assert np.allclose(root @ root, mat, atol=1e-12)

    def test_non_diagonal_positive_definite(self):
        mat = np.array([[2.0, 0.5], [0.5, 1.0]])
        root = _sqrt_positive_semidefinite_matrix(mat)
        assert np.allclose(root @ root, mat, atol=1e-12)

    def test_result_is_hermitian(self):
        mat = np.array([[2.0, 0.5j], [-0.5j, 1.0]])
        root = _sqrt_positive_semidefinite_matrix(mat)
        assert np.allclose(root, root.conj().T, atol=1e-12)

    def test_negative_eigenvalues_are_rectified(self):
        # abs() is applied to the eigenvalues, so an indefinite input yields
        # the square root of its absolute eigenvalue matrix.
        mat = np.array([[1.0, 0.0], [0.0, -0.25]])
        root = _sqrt_positive_semidefinite_matrix(mat)
        assert np.allclose(root, np.diag([1.0, 0.5]), atol=1e-12)

    def test_rank_deficient_matrix(self):
        mat = np.array([[1.0, 0.0], [0.0, 0.0]])
        root = _sqrt_positive_semidefinite_matrix(mat)
        assert np.allclose(root @ root, mat, atol=1e-12)


class TestValidateIntState:
    def test_valid_state_without_qid_shape(self):
        _validate_int_state(0, None)
        _validate_int_state(1000, None)

    def test_valid_state_with_qid_shape(self):
        _validate_int_state(3, (2, 2))
        _validate_int_state(0, (2, 2))

    def test_negative_state(self):
        with pytest.raises(ValueError, match='must be non-negative'):
            _validate_int_state(-1, None)

    def test_too_large_state(self):
        with pytest.raises(ValueError, match='maximum computational basis state'):
            _validate_int_state(4, (2, 2))

    def test_qutrit_shape_boundary(self):
        _validate_int_state(8, (3, 3))
        with pytest.raises(ValueError):
            _validate_int_state(9, (3, 3))

    def test_error_messages_contain_state(self):
        with pytest.raises(ValueError, match='-7'):
            _validate_int_state(-7, None)
        with pytest.raises(ValueError, match='4'):
            _validate_int_state(4, (2, 2))


class TestValidateProductState:
    def test_matching_shape(self):
        state = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
        _validate_product_state(state, (2,))

    def test_two_qubit_matching_shape(self):
        state = cirq.ProductState(
            {cirq.LineQubit(0): cirq.KET_ZERO, cirq.LineQubit(1): cirq.KET_ONE}
        )
        _validate_product_state(state, (2, 2))

    def test_none_qid_shape_skips_validation(self):
        state = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
        _validate_product_state(state, None)

    def test_mismatched_shape(self):
        state = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
        with pytest.raises(ValueError, match='Invalid state for given qid shape'):
            _validate_product_state(state, (2, 2))

    def test_qutrit_shape_is_rejected(self):
        state = cirq.ProductState({cirq.LineQubit(0): cirq.KET_ZERO})
        with pytest.raises(ValueError):
            _validate_product_state(state, (3,))


class TestNumpyArraysToStateVectorsOrDensityMatrices:
    def test_ambiguous_square_matrices(self):
        dm = np.eye(2, dtype=np.complex128) / 2
        with pytest.raises(ValueError, match='ambiguous'):
            _numpy_arrays_to_state_vectors_or_density_matrices(
                dm, dm, qid_shape=None, validate=True, atol=ATOL
            )

    def test_square_matrices_as_state_tensors(self):
        tensor = np.zeros((2, 2), dtype=np.complex128)
        tensor[0, 0] = 1
        a, b = _numpy_arrays_to_state_vectors_or_density_matrices(
            tensor, tensor, qid_shape=(2, 2), validate=True, atol=ATOL
        )
        assert a.shape == (4,)
        assert b.shape == (4,)

    def test_square_matrices_as_density_matrices(self):
        dm = np.eye(2, dtype=np.complex128) / 2
        a, b = _numpy_arrays_to_state_vectors_or_density_matrices(
            dm, dm, qid_shape=(2,), validate=True, atol=ATOL
        )
        assert a.shape == (2, 2)
        assert b.shape == (2, 2)

    def test_higher_dimensional_tensors_are_reshaped(self):
        tensor = np.zeros((2, 2, 2), dtype=np.complex128)
        tensor[0, 0, 0] = 1
        vector = np.zeros(8, dtype=np.complex128)
        vector[0] = 1
        a, b = _numpy_arrays_to_state_vectors_or_density_matrices(
            tensor, vector, qid_shape=(2, 2, 2), validate=True, atol=ATOL
        )
        assert a.shape == (8,)
        assert b.shape == (8,)

    def test_dimension_mismatch(self):
        a = np.array([1, 0], dtype=np.complex128)
        b = np.ones(3, dtype=np.complex128) / np.sqrt(3)
        with pytest.raises(ValueError, match='Mismatched dimensions'):
            _numpy_arrays_to_state_vectors_or_density_matrices(
                a, b, qid_shape=None, validate=True, atol=ATOL
            )

    def test_qid_shape_dimension_mismatch(self):
        a = np.array([1, 0], dtype=np.complex128)
        with pytest.raises(ValueError, match='Invalid state dimension'):
            _numpy_arrays_to_state_vectors_or_density_matrices(
                a, a, qid_shape=(3,), validate=True, atol=ATOL
            )

    def test_validate_false_returns_inputs(self):
        a = np.array([2, 0], dtype=np.complex128)  # not normalized
        b = np.array([1, 0], dtype=np.complex128)
        out_a, out_b = _numpy_arrays_to_state_vectors_or_density_matrices(
            a, b, qid_shape=None, validate=False, atol=ATOL
        )
        assert np.array_equal(out_a, a)
        assert np.array_equal(out_b, b)

    def test_larger_matrix_is_density_matrix(self):
        tensor = np.zeros((2, 2), dtype=np.complex128)
        tensor[0, 0] = 1
        dm = np.eye(4, dtype=np.complex128) / 4
        a, b = _numpy_arrays_to_state_vectors_or_density_matrices(
            tensor, dm, qid_shape=(2, 2), validate=True, atol=ATOL
        )
        assert a.shape == (4,)
        assert b.shape == (4, 4)

    def test_smaller_matrix_is_density_matrix(self):
        tensor = np.zeros((2, 2), dtype=np.complex128)
        tensor[0, 0] = 1
        dm = np.eye(4, dtype=np.complex128) / 4
        a, b = _numpy_arrays_to_state_vectors_or_density_matrices(
            dm, tensor, qid_shape=(2, 2), validate=True, atol=ATOL
        )
        assert a.shape == (4, 4)
        assert b.shape == (4,)


class TestFidelityStateVectorsOrDensityMatrices:
    def test_vector_vector(self):
        a = np.array([1, 0], dtype=np.complex128)
        b = np.array([0, 1], dtype=np.complex128)
        assert_close(_fidelity_state_vectors_or_density_matrices(a, b), 0.0)

    def test_vector_density_matrix(self, ket0, dm0):
        assert_close(_fidelity_state_vectors_or_density_matrices(ket0, dm0), 1.0)

    def test_density_matrix_vector(self, ket0, dm0):
        assert_close(_fidelity_state_vectors_or_density_matrices(dm0, ket0), 1.0)

    def test_density_matrix_density_matrix(self, dm0):
        assert_close(_fidelity_state_vectors_or_density_matrices(dm0, dm0), 1.0)

    def test_vector_vs_mixed_density_matrix(self, ket0):
        mixed = np.eye(2, dtype=np.complex128) / 2
        assert_close(_fidelity_state_vectors_or_density_matrices(ket0, mixed), 0.5)

    def test_invalid_dimensionality_raises(self):
        with pytest.raises(ValueError, match='one- or two-dimensional'):
            _fidelity_state_vectors_or_density_matrices(
                np.zeros((2, 2, 2), dtype=np.complex128),
                np.zeros(2, dtype=np.complex128),
            )


# ---------------------------------------------------------------------------
# Module level details
# ---------------------------------------------------------------------------


class TestModuleAttributes:
    def test_lazy_loaders_resolve(self):
        assert measures.stats.entropy([0.5, 0.5], base=2) == pytest.approx(1.0)
        assert measures.linalg.sqrtm(np.eye(2)).shape == (2, 2)

    def test_public_names_are_exported(self):
        for name in ('fidelity', 'von_neumann_entropy', 'entanglement_fidelity'):
            assert hasattr(measures, name)
            assert callable(getattr(measures, name))

    def test_cirq_reexports_functions(self):
        assert cirq.fidelity is measures.fidelity
        assert cirq.von_neumann_entropy is measures.von_neumann_entropy
        assert cirq.entanglement_fidelity is measures.entanglement_fidelity
