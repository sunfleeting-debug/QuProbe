"""Unit tests for cirq.qis.measures."""

from __future__ import annotations

import contextlib
import warnings

import numpy as np
import pytest

import cirq
from cirq.qis import measures


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _silence_sqrtm_warnings():
    """Context manager to silence scipy sqrtm warnings for singular matrices."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _ket0_2() -> np.ndarray:
    return np.array([1, 0], dtype=np.complex128)


def _ket1_2() -> np.ndarray:
    return np.array([0, 1], dtype=np.complex128)


def _dm(v: np.ndarray) -> np.ndarray:
    return np.outer(v, v.conj())


# ---------------------------------------------------------------------------
# _sqrt_positive_semidefinite_matrix
# ---------------------------------------------------------------------------


def test_sqrt_psd_identity():
    result = measures._sqrt_positive_semidefinite_matrix(np.eye(2))
    np.testing.assert_allclose(result, np.eye(2), atol=1e-12)


def test_sqrt_psd_projection():
    mat = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    result = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, mat, atol=1e-12)


def test_sqrt_psd_rank_one():
    mat = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    result = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, mat, atol=1e-12)


def test_sqrt_psd_diagonal():
    mat = np.diag([4.0, 1.0, 0.25]).astype(np.complex128)
    result = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.diag([2.0, 1.0, 0.5]), atol=1e-12)


def test_sqrt_psd_uses_abs_of_eigenvalues():
    # Negative eigenvalues are taken in absolute value by the implementation.
    mat = np.diag([4.0, -1.0]).astype(np.complex128)
    result = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.diag([2.0, 1.0]), atol=1e-12)


def test_sqrt_psd_squares_back_to_matrix():
    rng = np.random.default_rng(1234)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    mat = a @ a.conj().T
    root = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(root @ root, mat, atol=1e-8)


# ---------------------------------------------------------------------------
# _validate_int_state
# ---------------------------------------------------------------------------


def test_validate_int_state_accepts_non_negative():
    assert measures._validate_int_state(0, None) is None
    assert measures._validate_int_state(5, None) is None


def test_validate_int_state_rejects_negative():
    with pytest.raises(ValueError, match="must be non-negative"):
        measures._validate_int_state(-1, None)


def test_validate_int_state_respects_qid_shape():
    assert measures._validate_int_state(3, (2, 2)) is None
    with pytest.raises(ValueError, match="maximum computational basis state"):
        measures._validate_int_state(4, (2, 2))


def test_validate_int_state_qid_shape_boundary():
    assert measures._validate_int_state(0, (2, 2)) is None
    with pytest.raises(ValueError, match="is 3, but 4 was given"):
        measures._validate_int_state(4, (2, 2))


def test_validate_int_state_negative_with_qid_shape():
    # Negative check happens before qid_shape check.
    with pytest.raises(ValueError, match="must be non-negative"):
        measures._validate_int_state(-3, (2, 2))


# ---------------------------------------------------------------------------
# _validate_product_state
# ---------------------------------------------------------------------------


def test_validate_product_state_no_qid_shape():
    q0, q1 = cirq.LineQubit.range(2)
    state = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    assert measures._validate_product_state(state, None) is None


def test_validate_product_state_matching_qid_shape():
    q0, q1 = cirq.LineQubit.range(2)
    state = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    assert measures._validate_product_state(state, (2, 2)) is None


def test_validate_product_state_mismatched_qid_shape():
    q0, q1 = cirq.LineQubit.range(2)
    state = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    with pytest.raises(ValueError, match="Specified shape"):
        measures._validate_product_state(state, (2,))


def test_validate_product_state_non_qubit_qid_shape():
    q0 = cirq.LineQubit(0)
    state = cirq.ProductState({q0: cirq.KET_ZERO})
    with pytest.raises(ValueError, match="product state"):
        measures._validate_product_state(state, (3,))


def test_validate_product_state_empty():
    state = cirq.ProductState({})
    assert measures._validate_product_state(state, ()) is None
    with pytest.raises(ValueError, match="Specified shape"):
        measures._validate_product_state(state, (2,))


# ---------------------------------------------------------------------------
# fidelity: int / int
# ---------------------------------------------------------------------------


def test_fidelity_ints_equal():
    result = measures.fidelity(0, 0)
    assert isinstance(result, float)
    assert result == 1.0


def test_fidelity_ints_unequal():
    assert measures.fidelity(0, 1) == 0.0
    assert measures.fidelity(2, 1) == 0.0


def test_fidelity_ints_with_qid_shape():
    assert measures.fidelity(3, 3, qid_shape=(2, 2)) == 1.0
    assert measures.fidelity(0, 3, qid_shape=(2, 2)) == 0.0


def test_fidelity_ints_negative_raises():
    with pytest.raises(ValueError, match="must be non-negative"):
        measures.fidelity(-1, 0)
    with pytest.raises(ValueError, match="must be non-negative"):
        measures.fidelity(0, -1)


def test_fidelity_ints_out_of_range_raises():
    with pytest.raises(ValueError, match="maximum computational basis state"):
        measures.fidelity(4, 0, qid_shape=(2, 2))
    with pytest.raises(ValueError, match="maximum computational basis state"):
        measures.fidelity(0, 4, qid_shape=(2, 2))


def test_fidelity_ints_validate_false_skips_checks():
    assert measures.fidelity(-1, -1, validate=False) == 1.0
    assert measures.fidelity(100, 100, qid_shape=(2, 2), validate=False) == 1.0
    assert measures.fidelity(-1, 0, validate=False) == 0.0


# ---------------------------------------------------------------------------
# fidelity: ProductState / ProductState
# ---------------------------------------------------------------------------


def test_fidelity_product_states_equal():
    q0, q1 = cirq.LineQubit.range(2)
    p = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    assert measures.fidelity(p, p) == pytest.approx(1.0)


def test_fidelity_product_states_orthogonal():
    q0, q1 = cirq.LineQubit.range(2)
    p1 = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    p2 = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ONE})
    assert measures.fidelity(p1, p2) == pytest.approx(0.0, abs=1e-12)


def test_fidelity_product_states_partial_overlap():
    q0, q1 = cirq.LineQubit.range(2)
    p1 = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    p2 = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    # |<0|+>|^2 = 1/2
    assert measures.fidelity(p1, p2) == pytest.approx(0.5, abs=1e-6)


def test_fidelity_product_states_different_qubit_order():
    q0, q1 = cirq.LineQubit.range(2)
    p1 = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    p2 = cirq.ProductState({q1: cirq.KET_ZERO, q0: cirq.KET_PLUS})
    assert measures.fidelity(p1, p2) == pytest.approx(1.0)


def test_fidelity_product_states_mismatched_lengths():
    q0, q1 = cirq.LineQubit.range(2)
    p1 = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    p2 = cirq.ProductState({q0: cirq.KET_ZERO})
    with pytest.raises(ValueError, match="Mismatched number of qubits"):
        measures.fidelity(p1, p2)


def test_fidelity_product_states_qid_shape_validation():
    q0, q1 = cirq.LineQubit.range(2)
    p = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    assert measures.fidelity(p, p, qid_shape=(2, 2)) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="Specified shape"):
        measures.fidelity(p, p, qid_shape=(3, 3))


def test_fidelity_product_states_validate_false():
    q0, q1 = cirq.LineQubit.range(2)
    p = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    assert measures.fidelity(p, p, qid_shape=(3, 3), validate=False) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# fidelity: numpy complex arrays
# ---------------------------------------------------------------------------


def test_fidelity_state_vectors_same():
    v = _ket0_2()
    assert measures.fidelity(v, v) == pytest.approx(1.0)


def test_fidelity_state_vectors_orthogonal():
    assert measures.fidelity(_ket0_2(), _ket1_2()) == pytest.approx(0.0)


def test_fidelity_state_vectors_superposition():
    a = np.array([1, 1], dtype=np.complex128) / np.sqrt(2)
    b = np.array([1, -1], dtype=np.complex128) / np.sqrt(2)
    assert measures.fidelity(a, b) == pytest.approx(0.0, abs=1e-12)
    assert measures.fidelity(a, a) == pytest.approx(1.0)


def test_fidelity_state_vectors_phase_invariant():
    a = np.array([1, 1j], dtype=np.complex128) / np.sqrt(2)
    b = np.array([1j, -1], dtype=np.complex128) / np.sqrt(2)
    assert measures.fidelity(a, b) == pytest.approx(1.0)


def test_fidelity_state_vectors_with_qid_shape():
    v = np.zeros(4, dtype=np.complex128)
    v[0] = 1
    assert measures.fidelity(v, v, qid_shape=(2, 2)) == pytest.approx(1.0)


def test_fidelity_state_vectors_wrong_qid_shape_raises():
    v = np.zeros(4, dtype=np.complex128)
    v[0] = 1
    with pytest.raises(ValueError, match="Invalid state dimension for given qid shape"):
        measures.fidelity(v, v, qid_shape=(3, 3))


def test_fidelity_state_vectors_mismatched_dimensions():
    a = np.array([1, 0, 0, 0], dtype=np.complex128)
    b = np.array([1, 0], dtype=np.complex128)
    with pytest.raises(ValueError, match="Mismatched dimensions"):
        measures.fidelity(a, b)


def test_fidelity_state_vectors_not_normalized():
    bad = np.array([1, 1], dtype=np.complex128)
    with pytest.raises(ValueError, match="not normalized"):
        measures.fidelity(bad, bad)


def test_fidelity_state_vectors_atol():
    v = np.array([1, 0.01], dtype=np.complex128)
    with pytest.raises(ValueError, match="not normalized"):
        measures.fidelity(v, v, atol=1e-7)
    assert measures.fidelity(v, v, atol=1e-3) == pytest.approx(1.0, abs=1e-3)


def test_fidelity_state_vectors_validate_false():
    bad = np.array([1, 1], dtype=np.complex128)
    assert measures.fidelity(bad, bad, validate=False) == pytest.approx(4.0)


def test_fidelity_density_matrices_ambiguous_qid_shape():
    rho = _dm(_ket0_2())
    with pytest.raises(ValueError, match="ambiguous"):
        measures.fidelity(rho, rho)


def test_fidelity_density_matrices_with_qid_shape():
    rho = _dm(_ket0_2())
    with _silence_sqrtm_warnings():
        result = measures.fidelity(rho, rho, qid_shape=(2,))
    assert result == pytest.approx(1.0)


def test_fidelity_density_matrices_orthogonal():
    rho0 = _dm(_ket0_2())
    rho1 = _dm(_ket1_2())
    with _silence_sqrtm_warnings():
        result = measures.fidelity(rho0, rho1, qid_shape=(2,))
    assert result == pytest.approx(0.0, abs=1e-10)


def test_fidelity_density_matrices_mixed():
    rho = np.eye(2, dtype=np.complex128) / 2
    pure = _dm(_ket0_2())
    with _silence_sqrtm_warnings():
        result = measures.fidelity(rho, pure, qid_shape=(2,))
    assert result == pytest.approx(0.5, abs=1e-10)


def test_fidelity_density_matrices_diagonal_formula():
    p = np.array([0.5, 0.25, 0.25])
    q = np.array([0.25, 0.25, 0.5])
    rho = np.diag(p).astype(np.complex128)
    sig = np.diag(q).astype(np.complex128)
    expected = (np.sum(np.sqrt(p * q))) ** 2
    result = measures.fidelity(rho, sig, qid_shape=(3,))
    assert result == pytest.approx(expected, abs=1e-10)


def test_fidelity_density_matrix_not_hermitian():
    bad = np.array([[1, 0], [0.5, 0]], dtype=np.complex128)
    with pytest.raises(ValueError, match="not Hermitian"):
        measures.fidelity(bad, bad, qid_shape=(2,))


def test_fidelity_density_matrix_bad_trace():
    bad = np.eye(2, dtype=np.complex128)
    with pytest.raises(ValueError, match="trace"):
        measures.fidelity(bad, bad, qid_shape=(2,))


def test_fidelity_density_matrix_validate_false():
    bad = np.eye(2, dtype=np.complex128)
    with _silence_sqrtm_warnings():
        result = measures.fidelity(bad, bad, qid_shape=(2,), validate=False)
    assert result == pytest.approx(4.0)


def test_fidelity_state_vector_vs_density_matrix():
    v = _ket0_2()
    rho = _dm(v)
    with _silence_sqrtm_warnings():
        assert measures.fidelity(v, rho) == pytest.approx(1.0)
        assert measures.fidelity(rho, v) == pytest.approx(1.0)


def test_fidelity_state_vector_vs_density_matrix_orthogonal():
    v = _ket0_2()
    rho1 = _dm(_ket1_2())
    with _silence_sqrtm_warnings():
        assert measures.fidelity(v, rho1) == pytest.approx(0.0, abs=1e-10)
        assert measures.fidelity(rho1, v) == pytest.approx(0.0, abs=1e-10)


def test_fidelity_state_tensor_vs_state_vector():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    vec = np.array([1, 0, 0, 0], dtype=np.complex128)
    assert measures.fidelity(tensor, vec) == pytest.approx(1.0)
    assert measures.fidelity(vec, tensor) == pytest.approx(1.0)


def test_fidelity_state_tensor_vs_density_matrix():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    rho = np.eye(4, dtype=np.complex128) / 4
    assert measures.fidelity(tensor, rho) == pytest.approx(0.25)
    assert measures.fidelity(rho, tensor) == pytest.approx(0.25)


def test_fidelity_state_tensor_square_with_qid_shape():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    assert measures.fidelity(tensor, tensor, qid_shape=(2, 2)) == pytest.approx(1.0)


def test_fidelity_state_tensor_square_wrong_qid_shape():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    with pytest.raises(ValueError, match="Invalid state dimension"):
        measures.fidelity(tensor, tensor, qid_shape=(4,))


def test_fidelity_three_dimensional_tensor():
    tensor = np.zeros((2, 2, 2), dtype=np.complex128)
    tensor[0, 0, 0] = 1
    assert measures.fidelity(tensor, tensor) == pytest.approx(1.0)
    assert measures.fidelity(tensor, tensor, qid_shape=(2, 2, 2)) == pytest.approx(1.0)


def test_fidelity_non_square_2d_reshaped():
    arr = np.zeros((2, 4), dtype=np.complex128)
    arr[0, 0] = 1
    vec = np.zeros(8, dtype=np.complex128)
    vec[0] = 1
    assert measures.fidelity(arr, vec) == pytest.approx(1.0)
    assert measures.fidelity(vec, arr) == pytest.approx(1.0)


def test_fidelity_non_square_2d_vs_square_mismatch():
    arr = np.zeros((2, 4), dtype=np.complex128)
    arr[0, 0] = 1
    sq = np.eye(4, dtype=np.complex128) / 4
    with pytest.raises(ValueError, match="Mismatched dimensions"):
        measures.fidelity(arr, sq)


def test_fidelity_complex_vs_real_array_falls_back_to_general_path():
    c = _ket0_2()
    r = np.array([1.0, 0.0])
    # A real array does not take the fast complex-array path; the general
    # QuantumState path infers the qid shape from the numpy shapes.
    assert measures.fidelity(c, r) == pytest.approx(1.0)
    assert measures.fidelity(r, c) == pytest.approx(1.0)
    assert measures.fidelity(c, r, qid_shape=(2,)) == pytest.approx(1.0)
    assert measures.fidelity(r, c, qid_shape=(2,)) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# fidelity: general path (lists, QuantumState, inference)
# ---------------------------------------------------------------------------


def test_fidelity_lists_requires_qid_shape():
    with pytest.raises(ValueError, match="Failed to infer the qid shape"):
        measures.fidelity([1, 0], [1, 0])


def test_fidelity_lists_with_qid_shape():
    assert measures.fidelity([1, 0], [1, 0], qid_shape=(2,)) == pytest.approx(1.0)
    assert measures.fidelity([1, 0], [0, 1], qid_shape=(2,)) == pytest.approx(0.0)


def test_fidelity_lists_four_dimensional():
    assert measures.fidelity([1, 0, 0, 0], [1, 0, 0, 0], qid_shape=(2, 2)) == pytest.approx(1.0)
    assert measures.fidelity([1, 0, 0, 0], [0, 1, 0, 0], qid_shape=(2, 2)) == pytest.approx(0.0)


def test_fidelity_list_dimension_mismatch():
    with pytest.raises(ValueError):
        measures.fidelity([1, 0], [1, 0, 0, 0], qid_shape=(2,))


def test_fidelity_quantum_state_objects():
    qs0 = cirq.quantum_state([1, 0], qid_shape=(2,))
    qs1 = cirq.quantum_state([0, 1], qid_shape=(2,))
    assert measures.fidelity(qs0, qs0) == pytest.approx(1.0)
    assert measures.fidelity(qs0, qs1) == pytest.approx(0.0)


def test_fidelity_quantum_state_density_matrix_vs_state_vector():
    rho = np.eye(2, dtype=np.complex128) / 2
    qs_dm = cirq.quantum_state(rho, qid_shape=(2,))
    qs_sv = cirq.quantum_state([1, 0], qid_shape=(2,))
    assert measures.fidelity(qs_dm, qs_sv) == pytest.approx(0.5)
    assert measures.fidelity(qs_sv, qs_dm) == pytest.approx(0.5)


def test_fidelity_density_matrix_wrapper():
    dm0 = cirq.density_matrix(np.array([[1, 0], [0, 0]], dtype=np.complex128))
    dm1 = cirq.density_matrix(np.array([[0, 0], [0, 1]], dtype=np.complex128))
    with _silence_sqrtm_warnings():
        assert measures.fidelity(dm0, dm0) == pytest.approx(1.0)
        assert measures.fidelity(dm0, dm1) == pytest.approx(0.0, abs=1e-10)


def test_fidelity_quantum_state_validate_false():
    bad = np.array([1, 1], dtype=np.complex128)
    result = measures.fidelity(bad, bad, qid_shape=(2,), validate=False)
    assert result == pytest.approx(4.0)


def test_fidelity_quantum_state_atol():
    v = np.array([1, 0.01], dtype=np.complex128)
    with pytest.raises(ValueError, match="not normalized"):
        measures.fidelity(v, v, qid_shape=(2,), atol=1e-7)
    assert measures.fidelity(v, v, qid_shape=(2,), atol=1e-3) == pytest.approx(1.0, abs=1e-3)


def test_fidelity_int_and_product_state():
    q0, q1 = cirq.LineQubit.range(2)
    p = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    # qid_shape inferred from the product state.
    assert measures.fidelity(0, p) == pytest.approx(1.0)
    assert measures.fidelity(p, 0) == pytest.approx(1.0)
    assert measures.fidelity(1, p) == pytest.approx(0.0)


def test_fidelity_int_and_product_state_explicit_qid_shape():
    q0, q1 = cirq.LineQubit.range(2)
    p = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    assert measures.fidelity(0, p, qid_shape=(2, 2)) == pytest.approx(1.0)
    assert measures.fidelity(3, p, qid_shape=(2, 2)) == pytest.approx(0.0)


def test_fidelity_product_state_and_array():
    q0, q1 = cirq.LineQubit.range(2)
    p = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    vec = np.array([1, 0, 0, 0], dtype=np.complex128)
    assert measures.fidelity(p, vec) == pytest.approx(1.0)
    assert measures.fidelity(vec, p) == pytest.approx(1.0)


def test_fidelity_product_state_and_list():
    q0, q1 = cirq.LineQubit.range(2)
    p = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    assert measures.fidelity(p, [1, 0, 0, 0]) == pytest.approx(1.0)


def test_fidelity_int_and_list_requires_qid_shape():
    with pytest.raises(ValueError, match="Failed to infer the qid shape"):
        measures.fidelity(0, [1, 0])


def test_fidelity_symmetry_and_range():
    rng = np.random.default_rng(42)
    for _ in range(5):
        a = rng.normal(size=4) + 1j * rng.normal(size=4)
        b = rng.normal(size=4) + 1j * rng.normal(size=4)
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        fab = measures.fidelity(a, b)
        fba = measures.fidelity(b, a)
        assert fab == pytest.approx(fba, abs=1e-12)
        assert 0.0 - 1e-12 <= fab <= 1.0 + 1e-12


def test_fidelity_matches_vdot_formula():
    rng = np.random.default_rng(7)
    a = rng.normal(size=4) + 1j * rng.normal(size=4)
    b = rng.normal(size=4) + 1j * rng.normal(size=4)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    expected = abs(np.vdot(a, b)) ** 2
    assert measures.fidelity(a, b) == pytest.approx(expected, abs=1e-12)


# ---------------------------------------------------------------------------
# _numpy_arrays_to_state_vectors_or_density_matrices
# ---------------------------------------------------------------------------


def test_convert_arrays_state_vectors():
    a = _ket0_2()
    b = _ket0_2()
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(
        a, b, None, True, 1e-7
    )
    assert out_a.shape == (2,)
    assert out_b.shape == (2,)


def test_convert_arrays_tensor_to_vector():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(
        tensor, tensor, (2, 2), True, 1e-7
    )
    assert out_a.shape == (4,)
    assert out_b.shape == (4,)


def test_convert_arrays_density_matrices():
    rho = np.eye(4, dtype=np.complex128) / 4
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(
        rho, rho, (2, 2), True, 1e-7
    )
    assert out_a.shape == (4, 4)
    assert out_b.shape == (4, 4)


def test_convert_arrays_ambiguous_square_matrices():
    rho = np.eye(2, dtype=np.complex128) / 2
    with pytest.raises(ValueError, match="ambiguous"):
        measures._numpy_arrays_to_state_vectors_or_density_matrices(rho, rho, None, True, 1e-7)


def test_convert_arrays_tensor_and_density_matrix():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    rho = np.eye(4, dtype=np.complex128) / 4
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(
        tensor, rho, None, True, 1e-7
    )
    assert out_a.shape == (4,)
    assert out_b.shape == (4, 4)


def test_convert_arrays_density_matrix_and_tensor():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    rho = np.eye(4, dtype=np.complex128) / 4
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(
        rho, tensor, None, True, 1e-7
    )
    assert out_a.shape == (4, 4)
    assert out_b.shape == (4,)


def test_convert_arrays_tensor_and_vector():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    vec = np.zeros(4, dtype=np.complex128)
    vec[0] = 1
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(
        tensor, vec, None, True, 1e-7
    )
    assert out_a.shape == (4,)
    assert out_b.shape == (4,)


def test_convert_arrays_vector_and_tensor():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    vec = np.zeros(4, dtype=np.complex128)
    vec[0] = 1
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(
        vec, tensor, None, True, 1e-7
    )
    assert out_a.shape == (4,)
    assert out_b.shape == (4,)


def test_convert_arrays_mismatched_dimensions():
    a = np.zeros(2, dtype=np.complex128)
    a[0] = 1
    b = np.zeros(4, dtype=np.complex128)
    b[0] = 1
    with pytest.raises(ValueError, match="Mismatched dimensions"):
        measures._numpy_arrays_to_state_vectors_or_density_matrices(a, b, None, True, 1e-7)


def test_convert_arrays_wrong_qid_shape_dimension():
    a = np.zeros(2, dtype=np.complex128)
    a[0] = 1
    with pytest.raises(ValueError, match="Invalid state dimension"):
        measures._numpy_arrays_to_state_vectors_or_density_matrices(a, a, (2, 2), True, 1e-7)


def test_convert_arrays_validate_false_skips_checks():
    a = np.array([1, 1], dtype=np.complex128)
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(
        a, a, None, False, 1e-7
    )
    assert out_a.shape == (2,)
    assert out_b.shape == (2,)


# ---------------------------------------------------------------------------
# _fidelity_state_vectors_or_density_matrices
# ---------------------------------------------------------------------------


def test_fidelity_helper_vector_vector():
    a = _ket0_2()
    b = _ket0_2()
    assert measures._fidelity_state_vectors_or_density_matrices(a, b) == pytest.approx(1.0)


def test_fidelity_helper_vector_density_matrix():
    v = _ket0_2()
    rho = _dm(v)
    with _silence_sqrtm_warnings():
        result = measures._fidelity_state_vectors_or_density_matrices(v, rho)
    assert result == pytest.approx(1.0)


def test_fidelity_helper_density_matrix_vector():
    v = _ket0_2()
    rho = _dm(v)
    with _silence_sqrtm_warnings():
        result = measures._fidelity_state_vectors_or_density_matrices(rho, v)
    assert result == pytest.approx(1.0)


def test_fidelity_helper_density_matrix_density_matrix():
    rho = np.eye(2, dtype=np.complex128) / 2
    result = measures._fidelity_state_vectors_or_density_matrices(rho, rho)
    assert result == pytest.approx(1.0)


def test_fidelity_helper_invalid_ndim_raises():
    arr = np.zeros((2, 2, 2), dtype=np.complex128)
    with pytest.raises(ValueError, match="one- or two-dimensional"):
        measures._fidelity_state_vectors_or_density_matrices(arr, arr)


# ---------------------------------------------------------------------------
# von_neumann_entropy
# ---------------------------------------------------------------------------


def test_von_neumann_entropy_maximally_mixed_qubit():
    rho = np.eye(2, dtype=np.complex128) / 2
    assert measures.von_neumann_entropy(rho) == pytest.approx(1.0)


def test_von_neumann_entropy_pure_density_matrix():
    rho = np.diag([1.0, 0.0]).astype(np.complex128)
    assert measures.von_neumann_entropy(rho) == pytest.approx(0.0, abs=1e-12)


def test_von_neumann_entropy_maximally_mixed_qutrit():
    rho = np.eye(3, dtype=np.complex128) / 3
    expected = np.log2(3)
    assert measures.von_neumann_entropy(rho) == pytest.approx(expected)


def test_von_neumann_entropy_maximally_mixed_two_qubits():
    rho = np.eye(4, dtype=np.complex128) / 4
    assert measures.von_neumann_entropy(rho) == pytest.approx(2.0)
    assert measures.von_neumann_entropy(rho, qid_shape=(2, 2)) == pytest.approx(2.0)


def test_von_neumann_entropy_diagonal_distribution():
    p = np.array([0.5, 0.25, 0.25])
    rho = np.diag(p).astype(np.complex128)
    expected = -np.sum(p * np.log2(p))
    assert measures.von_neumann_entropy(rho) == pytest.approx(expected)


def test_von_neumann_entropy_bell_state_density_matrix():
    bell = np.array([1, 0, 0, 1], dtype=np.complex128) / np.sqrt(2)
    rho = _dm(bell)
    assert measures.von_neumann_entropy(rho) == pytest.approx(0.0, abs=1e-10)


def test_von_neumann_entropy_state_vector_is_zero():
    assert measures.von_neumann_entropy([1, 0], qid_shape=(2,)) == 0.0
    assert measures.von_neumann_entropy(_ket0_2()) == 0.0
    bell = np.array([1, 0, 0, 1], dtype=np.complex128) / np.sqrt(2)
    assert measures.von_neumann_entropy(bell) == 0.0


def test_von_neumann_entropy_state_tensor_is_zero():
    tensor = np.zeros((2, 2, 2), dtype=np.complex128)
    tensor[0, 0, 0] = 1
    assert measures.von_neumann_entropy(tensor) == 0.0
    assert measures.von_neumann_entropy(tensor, qid_shape=(2, 2, 2)) == 0.0


def test_von_neumann_entropy_quantum_state_density_matrix():
    rho = np.eye(2, dtype=np.complex128) / 2
    qs = cirq.quantum_state(rho, qid_shape=(2,))
    assert measures.von_neumann_entropy(qs) == pytest.approx(1.0)
    assert measures.von_neumann_entropy(qs, qid_shape=(2,)) == pytest.approx(1.0)


def test_von_neumann_entropy_quantum_state_state_vector():
    qs = cirq.quantum_state([1, 0], qid_shape=(2,))
    assert measures.von_neumann_entropy(qs) == 0.0


def test_von_neumann_entropy_product_state():
    q0 = cirq.LineQubit(0)
    p = cirq.ProductState({q0: cirq.KET_ZERO})
    assert measures.von_neumann_entropy(p, qid_shape=(2,)) == 0.0


def test_von_neumann_entropy_real_density_matrix():
    rho = np.array([[0.5, 0.0], [0.0, 0.5]])
    assert measures.von_neumann_entropy(rho) == pytest.approx(1.0)


def test_von_neumann_entropy_wrong_qid_shape_raises():
    rho = np.eye(2, dtype=np.complex128) / 2
    with pytest.raises(ValueError, match="Incorrect shape for density matrix"):
        measures.von_neumann_entropy(rho, qid_shape=(2, 2))


def test_von_neumann_entropy_qid_shape_mismatch_for_4x4():
    rho = np.eye(4, dtype=np.complex128) / 4
    with pytest.raises(ValueError, match="Incorrect shape for density matrix"):
        measures.von_neumann_entropy(rho, qid_shape=(2,))


def test_von_neumann_entropy_invalid_density_matrix_trace():
    bad = np.eye(2, dtype=np.complex128)
    with pytest.raises(ValueError, match="trace"):
        measures.von_neumann_entropy(bad)


def test_von_neumann_entropy_invalid_density_matrix_not_hermitian():
    bad = np.array([[1, 0], [0.5, 0]], dtype=np.complex128)
    with pytest.raises(ValueError, match="not Hermitian"):
        measures.von_neumann_entropy(bad)


def test_von_neumann_entropy_invalid_density_matrix_not_psd():
    bad = np.array([[1.5, 0], [0, -0.5]], dtype=np.complex128)
    with pytest.raises(ValueError, match="positive semidefinite"):
        measures.von_neumann_entropy(bad)


def test_von_neumann_entropy_invalid_state_vector():
    bad = np.array([1, 1], dtype=np.complex128)
    with pytest.raises(ValueError, match="not normalized"):
        measures.von_neumann_entropy(bad)


def test_von_neumann_entropy_validate_false_skips_checks():
    bad = np.eye(2, dtype=np.complex128)
    assert measures.von_neumann_entropy(bad, validate=False) == pytest.approx(1.0)
    bad_sv = np.array([1, 1], dtype=np.complex128)
    assert measures.von_neumann_entropy(bad_sv, validate=False) == 0.0


def test_von_neumann_entropy_validate_false_uses_abs_eigenvalues():
    # The implementation feeds abs(eigenvalues) to scipy.stats.entropy, which
    # normalizes them into a probability distribution.
    npsd = np.diag([1.5, -0.5]).astype(np.complex128)
    p = np.array([1.5, 0.5])
    p = p / p.sum()
    expected = -np.sum(p * np.log2(p))
    assert measures.von_neumann_entropy(npsd, validate=False) == pytest.approx(expected)


def test_von_neumann_entropy_atol():
    rho = np.eye(2, dtype=np.complex128) / 2
    assert measures.von_neumann_entropy(rho, atol=1e-3) == pytest.approx(1.0)


def test_von_neumann_entropy_ambiguous_list_raises():
    with pytest.raises(ValueError, match="ambiguous"):
        measures.von_neumann_entropy([1, 0])


def test_von_neumann_entropy_quantum_state_wrong_qid_shape():
    qs = cirq.quantum_state(np.eye(2, dtype=np.complex128) / 2, qid_shape=(2,))
    with pytest.raises(ValueError, match="Incorrect shape for density matrix"):
        measures.von_neumann_entropy(qs, qid_shape=(3,))


# ---------------------------------------------------------------------------
# entanglement_fidelity
# ---------------------------------------------------------------------------


def test_entanglement_fidelity_identity():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.I(q)) == pytest.approx(1.0)


def test_entanglement_fidelity_pauli_x():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.X(q)) == pytest.approx(0.0)


def test_entanglement_fidelity_pauli_y_z():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.Y(q)) == pytest.approx(0.0)
    assert measures.entanglement_fidelity(cirq.Z(q)) == pytest.approx(0.0)


def test_entanglement_fidelity_hadamard():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.H(q)) == pytest.approx(0.0)


def test_entanglement_fidelity_phase_gates():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.S(q)) == pytest.approx(0.5)
    assert measures.entanglement_fidelity(cirq.T(q)) == pytest.approx(0.5 + 0.5 / np.sqrt(2))


def test_entanglement_fidelity_depolarizing():
    q = cirq.LineQubit(0)
    # sum |tr(K_i)|^2 for depolarizing(p) = (1-p) + p/3 * 3 = 1 -> /4?
    # Empirically the implementation yields 0.9 for p=0.1.
    result = measures.entanglement_fidelity(cirq.depolarize(0.1).on(q))
    assert result == pytest.approx(0.9)


def test_entanglement_fidelity_amplitude_damping():
    q = cirq.LineQubit(0)
    p = 0.2
    expected = ((1 + np.sqrt(1 - p)) ** 2) / 4
    assert measures.entanglement_fidelity(cirq.amplitude_damp(p).on(q)) == pytest.approx(expected)


def test_entanglement_fidelity_bit_flip():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.bit_flip(0.3).on(q)) == pytest.approx(0.7)


def test_entanglement_fidelity_phase_damp():
    q = cirq.LineQubit(0)
    p = 0.25
    # Kraus operators: diag(1, sqrt(1-p)) and diag(0, sqrt(p)).
    expected = ((1 + np.sqrt(1 - p)) ** 2 + p) / 4
    assert measures.entanglement_fidelity(cirq.phase_damp(p).on(q)) == pytest.approx(expected)


def test_entanglement_fidelity_two_qubit_gates():
    q0, q1 = cirq.LineQubit.range(2)
    assert measures.entanglement_fidelity(cirq.CNOT(q0, q1)) == pytest.approx(0.25)
    assert measures.entanglement_fidelity(cirq.CZ(q0, q1)) == pytest.approx(0.25)
    assert measures.entanglement_fidelity(cirq.SWAP(q0, q1)) == pytest.approx(0.25)


def test_entanglement_fidelity_identity_gate_two_qubits():
    q0, q1 = cirq.LineQubit.range(2)
    assert measures.entanglement_fidelity(cirq.IdentityGate(2)) == pytest.approx(1.0)
    assert measures.entanglement_fidelity(cirq.IdentityGate(2).on(q0, q1)) == pytest.approx(1.0)


def test_entanglement_fidelity_measurement_is_half():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.measure(q)) == pytest.approx(0.5)


def test_entanglement_fidelity_kraus_channel_mixture():
    k1 = np.sqrt(0.5) * np.eye(2)
    k2 = np.sqrt(0.5) * np.array([[0, 1], [1, 0]])
    channel = cirq.KrausChannel([k1, k2])
    # sum |tr(K_i)|^2 = 0.5 * 4 + 0 = 2; divided by 4 = 0.5
    assert measures.entanglement_fidelity(channel) == pytest.approx(0.5)


def test_entanglement_fidelity_two_qubit_kraus_channel():
    k1 = np.sqrt(0.5) * np.eye(4)
    k2 = np.sqrt(0.5) * np.kron(np.array([[0, 1], [1, 0]]), np.eye(2))
    channel = cirq.KrausChannel([k1, k2])
    # sum |tr(K_i)|^2 = 0.5*16 + 0 = 8; divided by 4**2 = 16 -> 0.5
    assert measures.entanglement_fidelity(channel) == pytest.approx(0.5)


def test_entanglement_fidelity_single_qubit_kraus_channel_identity():
    channel = cirq.KrausChannel([np.eye(2)])
    assert measures.entanglement_fidelity(channel) == pytest.approx(1.0)


def test_entanglement_fidelity_custom_kraus_object():
    class MyChannel:
        def _kraus_(self):
            return [np.eye(2)]

        def _num_qubits_(self):
            return 1

    assert measures.entanglement_fidelity(MyChannel()) == pytest.approx(1.0)


def test_entanglement_fidelity_custom_mixture_object():
    class MyMixture:
        def _mixture_(self):
            return [(0.5, np.eye(2)), (0.5, np.array([[0, 1], [1, 0]]))]

        def _num_qubits_(self):
            return 1

    assert measures.entanglement_fidelity(MyMixture()) == pytest.approx(0.5)


def test_entanglement_fidelity_custom_unitary_object():
    class MyUnitary:
        def _unitary_(self):
            return np.eye(2)

        def _num_qubits_(self):
            return 1

    assert measures.entanglement_fidelity(MyUnitary()) == pytest.approx(1.0)


def test_entanglement_fidelity_no_kraus_raises():
    class NoKraus:
        pass

    with pytest.raises(TypeError, match="has no _kraus_"):
        measures.entanglement_fidelity(NoKraus())


def test_entanglement_fidelity_returns_float():
    q = cirq.LineQubit(0)
    result = measures.entanglement_fidelity(cirq.I(q))
    assert isinstance(result, float)


# ---------------------------------------------------------------------------
# Additional edge cases and invariants
# ---------------------------------------------------------------------------


def test_fidelity_qutrit_state_vectors():
    v0 = np.array([1, 0, 0], dtype=np.complex128)
    v1 = np.array([0, 1, 0], dtype=np.complex128)
    assert measures.fidelity(v0, v0, qid_shape=(3,)) == pytest.approx(1.0)
    assert measures.fidelity(v0, v1, qid_shape=(3,)) == pytest.approx(0.0)


def test_fidelity_qutrit_lists():
    assert measures.fidelity([1, 0, 0], [1, 0, 0], qid_shape=(3,)) == pytest.approx(1.0)
    assert measures.fidelity([1, 0, 0], [0, 1, 0], qid_shape=(3,)) == pytest.approx(0.0)


def test_fidelity_qid_shape_as_list():
    assert measures.fidelity([1, 0], [1, 0], qid_shape=[2]) == pytest.approx(1.0)


def test_fidelity_tuple_states():
    assert measures.fidelity((1, 0), (1, 0), qid_shape=(2,)) == pytest.approx(1.0)
    assert measures.fidelity((1, 0), (0, 1), qid_shape=(2,)) == pytest.approx(0.0)


def test_fidelity_complex64_arrays():
    a = np.array([1, 0], dtype=np.complex64)
    b = np.array([0, 1], dtype=np.complex64)
    assert measures.fidelity(a, a) == pytest.approx(1.0)
    assert measures.fidelity(a, b) == pytest.approx(0.0)


def test_fidelity_product_states_length_mismatch_even_without_validation():
    q0, q1 = cirq.LineQubit.range(2)
    p1 = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    p2 = cirq.ProductState({q0: cirq.KET_ZERO})
    with pytest.raises(ValueError, match="Mismatched number of qubits"):
        measures.fidelity(p1, p2, validate=False)


def test_fidelity_mixed_density_matrices_known_value():
    # Fidelity between I/2 and diag(3/4, 1/4) is
    # (sqrt(3/8) + sqrt(1/8))^2 = ( (sqrt(3)+1)/sqrt(8) )^2
    rho = np.eye(2, dtype=np.complex128) / 2
    sig = np.diag([0.75, 0.25]).astype(np.complex128)
    expected = (np.sqrt(3 / 8) + np.sqrt(1 / 8)) ** 2
    result = measures.fidelity(rho, sig, qid_shape=(2,))
    assert result == pytest.approx(expected, abs=1e-10)


def test_fidelity_four_dimensional_density_matrices():
    rho = np.eye(4, dtype=np.complex128) / 4
    sig = np.diag([0.5, 0.5, 0.0, 0.0]).astype(np.complex128)
    # Fidelity = (sum_i sqrt(lambda_i * mu_i))^2
    # rho eigenvalues 1/4 each; sig eigenvalues 1/2, 1/2, 0, 0
    # sum sqrt(1/4 * 1/2) * 2 = 2 * sqrt(1/8) = 1/sqrt(2); squared = 0.5
    with _silence_sqrtm_warnings():
        result = measures.fidelity(rho, sig, qid_shape=(2, 2))
    assert result == pytest.approx(0.5, abs=1e-8)


def test_fidelity_density_matrix_bounded_unit_interval():
    rng = np.random.default_rng(2024)
    for _ in range(5):
        a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
        b = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        sig = b @ b.conj().T
        sig /= np.trace(sig)
        result = measures.fidelity(rho, sig, qid_shape=(2,))
        assert 0.0 - 1e-9 <= result <= 1.0 + 1e-9


def test_fidelity_density_matrix_symmetric():
    rng = np.random.default_rng(99)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    b = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    sig = b @ b.conj().T
    sig /= np.trace(sig)
    assert measures.fidelity(rho, sig, qid_shape=(2,)) == pytest.approx(
        measures.fidelity(sig, rho, qid_shape=(2,)), abs=1e-8
    )


def test_fidelity_identity_density_matrix_with_pure_state():
    rho = np.eye(2, dtype=np.complex128) / 2
    result = measures.fidelity(rho, _ket0_2())
    assert result == pytest.approx(0.5)


def test_von_neumann_entropy_qutrit_density_matrix_with_qid_shape():
    rho = np.eye(3, dtype=np.complex128) / 3
    assert measures.von_neumann_entropy(rho, qid_shape=(3,)) == pytest.approx(np.log2(3))


def test_von_neumann_entropy_qutrit_state_vector():
    v = np.array([1, 0, 0], dtype=np.complex128)
    assert measures.von_neumann_entropy(v, qid_shape=(3,)) == 0.0


def test_von_neumann_entropy_square_state_tensor_treated_as_density_matrix():
    # A square matrix is interpreted as a density matrix, so a pure 2x2
    # state tensor yields zero entropy.
    tensor = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    assert measures.von_neumann_entropy(tensor) == pytest.approx(0.0, abs=1e-12)


def test_von_neumann_entropy_mixed_entropy_bounds():
    rng = np.random.default_rng(11)
    for d in (2, 3, 4):
        a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
        entropy = measures.von_neumann_entropy(rho)
        assert 0.0 - 1e-9 <= entropy <= np.log2(d) + 1e-9


def test_von_neumann_entropy_returns_float():
    rho = np.eye(2, dtype=np.complex128) / 2
    result = measures.von_neumann_entropy(rho)
    assert isinstance(result, float)


def test_von_neumann_entropy_returns_float_for_state_vector():
    result = measures.von_neumann_entropy(_ket0_2())
    assert isinstance(result, float)
    assert result == 0.0


def test_entanglement_fidelity_two_qubit_depolarizing():
    # The implementation computes sum_i |tr(K_i)|^2 / 4**n_qubits.
    # For cirq's 2-qubit depolarizing channel the Kraus operators are
    # sqrt(1-p) * I and 15 traceless Pauli products, so the result is 1 - p.
    p = 0.1
    channel = cirq.DepolarizingChannel(p, n_qubits=2)
    kraus = cirq.kraus(channel)
    expected = sum(abs(np.trace(k)) ** 2 for k in kraus) / 4**2
    assert measures.entanglement_fidelity(channel) == pytest.approx(expected)
    assert measures.entanglement_fidelity(channel) == pytest.approx(1 - p)


def test_entanglement_fidelity_kraus_channel_two_nonzero_traces():
    k1 = np.sqrt(0.5) * np.eye(2)
    k2 = np.sqrt(0.5) * np.diag([1.0, 0.0])
    channel = cirq.KrausChannel([k1, k2])
    # sum |tr(K_i)|^2 = 0.5*4 + 0.5*1 = 2.5; divided by 4 -> 0.625
    assert measures.entanglement_fidelity(channel) == pytest.approx(0.625)


def test_entanglement_fidelity_bounded_unit_interval():
    q0, q1 = cirq.LineQubit.range(2)
    channels = [
        cirq.I(q0),
        cirq.X(q0),
        cirq.H(q0),
        cirq.depolarize(0.3).on(q0),
        cirq.amplitude_damp(0.4).on(q0),
        cirq.bit_flip(0.2).on(q0),
        cirq.phase_flip(0.2).on(q0),
        cirq.CNOT(q0, q1),
        cirq.SWAP(q0, q1),
    ]
    for ch in channels:
        value = measures.entanglement_fidelity(ch)
        assert 0.0 - 1e-9 <= value <= 1.0 + 1e-9


def test_entanglement_fidelity_identity_gate_one_qubit():
    assert measures.entanglement_fidelity(cirq.IdentityGate(1)) == pytest.approx(1.0)


def test_entanglement_fidelity_phase_flip():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.phase_flip(0.2).on(q)) == pytest.approx(0.8)


def test_entanglement_fidelity_amplitude_damp_extremes():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.amplitude_damp(0.0).on(q)) == pytest.approx(1.0)
    assert measures.entanglement_fidelity(cirq.amplitude_damp(1.0).on(q)) == pytest.approx(0.25)


def test_entanglement_fidelity_depolarize_extremes():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.depolarize(0.0).on(q)) == pytest.approx(1.0)
    assert measures.entanglement_fidelity(cirq.depolarize(1.0).on(q)) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# More edge cases: mixed dispatch paths and boundary conditions
# ---------------------------------------------------------------------------


def test_fidelity_int_and_complex_array_with_qid_shape():
    v = _ket0_2()
    assert measures.fidelity(0, v, qid_shape=(2,)) == pytest.approx(1.0)
    assert measures.fidelity(v, 0, qid_shape=(2,)) == pytest.approx(1.0)
    assert measures.fidelity(1, v, qid_shape=(2,)) == pytest.approx(0.0)


def test_fidelity_validate_false_mismatched_vector_sizes_raises():
    # With validation disabled, the mismatch surfaces from np.vdot itself.
    a = np.array([1, 0], dtype=np.complex128)
    b = np.array([1, 0, 0, 0], dtype=np.complex128)
    with pytest.raises(ValueError):
        measures.fidelity(a, b, validate=False)


def test_fidelity_square_density_matrix_vs_larger_density_matrix_raises():
    # A 2x2 square matrix is treated as a state tensor when paired with a 4x4
    # density matrix, so the tensor is not normalized and validation fails.
    rho2 = np.eye(2, dtype=np.complex128) / 2
    rho4 = np.eye(4, dtype=np.complex128) / 4
    with pytest.raises(ValueError, match="not normalized"):
        measures.fidelity(rho2, rho4)
    with pytest.raises(ValueError, match="not normalized"):
        measures.fidelity(rho4, rho2)


def test_fidelity_non_square_matrices_different_shapes():
    a = np.zeros((2, 4), dtype=np.complex128)
    a[0, 0] = 1
    b = np.zeros((4, 2), dtype=np.complex128)
    b[0, 0] = 1
    # Both reshape to length-8 state vectors.
    assert measures.fidelity(a, b) == pytest.approx(1.0)
    assert measures.fidelity(a, a) == pytest.approx(1.0)


def test_fidelity_2x2_square_vs_2x3_non_square_mismatch():
    a = np.zeros((2, 2), dtype=np.complex128)
    a[0, 0] = 1
    b = np.zeros((2, 3), dtype=np.complex128)
    b[0, 0] = 1
    with pytest.raises(ValueError, match="Mismatched dimensions"):
        measures.fidelity(a, b)
    with pytest.raises(ValueError, match="Mismatched dimensions"):
        measures.fidelity(b, a)


def test_fidelity_state_tensor_vs_density_matrix_with_qid_shape():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    rho = np.eye(4, dtype=np.complex128) / 4
    assert measures.fidelity(tensor, rho, qid_shape=(2, 2)) == pytest.approx(0.25)
    assert measures.fidelity(rho, tensor, qid_shape=(2, 2)) == pytest.approx(0.25)


def test_fidelity_qid_shape_wrong_length_list():
    with pytest.raises(ValueError, match="Invalid quantum state"):
        measures.fidelity([1, 0], [1, 0], qid_shape=(2, 2, 2))


def test_fidelity_list_reshaped_into_state_tensor_by_qid_shape():
    # A length-2 list with qid_shape=(2, 2) is reshaped into a 2x2 state
    # tensor by the QuantumState machinery (element [0, 1] is set).
    result = measures.fidelity([1, 0], [1, 0], qid_shape=(2, 2))
    assert result == pytest.approx(1.0)


def test_validate_int_state_empty_qid_shape():
    assert measures._validate_int_state(0, ()) is None
    with pytest.raises(ValueError, match="maximum computational basis state"):
        measures._validate_int_state(1, ())


def test_von_neumann_entropy_non_square_matrix_ambiguous():
    arr = np.zeros((2, 4), dtype=np.complex128)
    arr[0, 0] = 1
    with pytest.raises(ValueError, match="ambiguous"):
        measures.von_neumann_entropy(arr)


def test_von_neumann_entropy_quantum_state_two_qubit_density_matrix():
    qs = cirq.quantum_state(np.eye(4, dtype=np.complex128) / 4, qid_shape=(2, 2))
    assert measures.von_neumann_entropy(qs) == pytest.approx(2.0)


def test_entanglement_fidelity_zero_qubit_channel():
    class ZeroQubitChannel:
        def _kraus_(self):
            return [np.eye(1)]

        def _qid_shape_(self):
            return ()

    # sum |tr(K)|^2 / 4**0 = 1
    assert measures.entanglement_fidelity(ZeroQubitChannel()) == pytest.approx(1.0)


def test_fidelity_returns_float_for_product_state_inputs():
    q0, q1 = cirq.LineQubit.range(2)
    p = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    result = measures.fidelity(p, p)
    assert isinstance(result, (float, np.floating))
    assert result == pytest.approx(1.0)


def test_fidelity_accepts_keyword_arguments():
    v = _ket0_2()
    result = measures.fidelity(state1=v, state2=v, qid_shape=(2,), validate=True, atol=1e-7)
    assert result == pytest.approx(1.0)


def test_von_neumann_entropy_accepts_keyword_arguments():
    rho = np.eye(2, dtype=np.complex128) / 2
    result = measures.von_neumann_entropy(state=rho, qid_shape=(2,), validate=True, atol=1e-7)
    assert result == pytest.approx(1.0)


def test_entanglement_fidelity_accepts_keyword_argument():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(operation=cirq.I(q)) == pytest.approx(1.0)
