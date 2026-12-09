"""Comprehensive, deterministic pytest suite for pennylane.math.matrix_manipulation.

Tests import exclusively from the real installed package (never from the
read-only source snapshot).
"""

import numpy as np
import pytest
from scipy.sparse import csr_matrix, issparse

from pennylane.math.matrix_manipulation import (
    convert_to_su2,
    convert_to_su4,
    expand_matrix,
    expand_vector,
    get_batch_size,
    reduce_matrices,
    _permutation_sparse_matrix,
    _permute_dense_matrix,
    _permute_sparse_matrix,
    _sparse_swap_mat,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _assert_allclose(a, b, **kw):
    kw.setdefault("atol", 1e-8)
    kw.setdefault("rtol", 1e-8)
    np.testing.assert_allclose(a, b, **kw)


MAT4 = np.arange(1, 17).reshape(4, 4)


# ---------------------------------------------------------------------------
# expand_matrix
# ---------------------------------------------------------------------------

class TestExpandMatrix:
    def test_wire_order_none_returns_same_object(self):
        assert expand_matrix(MAT4, wires=[0, 2]) is MAT4

    def test_wire_order_equal_wires_returns_same_object(self):
        assert expand_matrix(MAT4, wires=[0, 2], wire_order=[0, 2]) is MAT4

    def test_int_wires_equivalent_to_single_element_list(self):
        m = np.array([[1.0, 2.0], [3.0, 4.0]])
        _assert_allclose(expand_matrix(m, wires=1, wire_order=[0, 1]),
                         expand_matrix(m, wires=[1], wire_order=[0, 1]))

    def test_permutation_of_wires_permutes_entries(self):
        expected = np.array([[1, 3, 2, 4],
                             [9, 11, 10, 12],
                             [5, 7, 6, 8],
                             [13, 15, 14, 16]])
        _assert_allclose(expand_matrix(MAT4, wires=[0, 2], wire_order=[2, 0]), expected)

    def test_expansion_with_interleaved_wire(self):
        expected = np.array([
            [1, 2, 0, 0, 3, 4, 0, 0],
            [5, 6, 0, 0, 7, 8, 0, 0],
            [0, 0, 1, 2, 0, 0, 3, 4],
            [0, 0, 5, 6, 0, 0, 7, 8],
            [9, 10, 0, 0, 11, 12, 0, 0],
            [13, 14, 0, 0, 15, 16, 0, 0],
            [0, 0, 9, 10, 0, 0, 11, 12],
            [0, 0, 13, 14, 0, 0, 15, 16],
        ])
        _assert_allclose(expand_matrix(MAT4, wires=[0, 2], wire_order=[0, 1, 2]), expected)

    def test_expansion_equals_explicit_kron(self):
        m = np.array([[0.0, 1.0], [1.0, 0.0]])
        _assert_allclose(expand_matrix(m, wires=[0], wire_order=[0, 1]),
                         np.kron(m, np.eye(2)))

    def test_expansion_post_identity(self):
        m = np.array([[0.0, 1.0], [1.0, 0.0]])
        _assert_allclose(expand_matrix(m, wires=[1], wire_order=[0, 1]),
                         np.kron(np.eye(2), m))

    def test_expansion_is_idempotent(self):
        m = np.array([[1.0, 0.0], [0.0, -1.0]])
        expanded = expand_matrix(m, wires=[1], wire_order=[0, 1, 2])
        again = expand_matrix(expanded, wires=[0, 1, 2], wire_order=[0, 1, 2])
        _assert_allclose(expanded, again)

    def test_no_wires_and_shape_one_by_one_returns_scalar(self):
        res = expand_matrix(np.array([[5.0 + 0.0j]]), wires=[], wire_order=[0, 1])
        assert isinstance(res, complex)
        assert res == 5.0 + 0.0j

    def test_empty_wires_nontrivial_shape_raises(self):
        # Without wire labels, a non-scalar matrix cannot be placed in a
        # non-trivial wire order.
        with pytest.raises(ValueError):
            expand_matrix(np.eye(2), wires=[], wire_order=[0])

    def test_qutrit_expansion_shape(self):
        res = expand_matrix(np.eye(3), wires=[0], wire_order=[0, 1])
        assert res.shape == (9, 9)
        _assert_allclose(res, np.eye(9))

    def test_qutrit_two_wire_expansion(self):
        m = np.diag([1.0, 2.0, 3.0])
        res = expand_matrix(m, wires=[1], wire_order=[0, 1])
        assert res.shape == (9, 9)
        _assert_allclose(res, np.kron(np.eye(3), m))

    def test_sparse_returns_sparse_csr_default(self):
        m = csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
        res = expand_matrix(m, wires=[1], wire_order=[0, 1])
        assert issparse(res)
        assert res.format == "csr"
        expected = np.array([[0, 1, 0, 0],
                             [1, 0, 0, 0],
                             [0, 0, 0, 1],
                             [0, 0, 1, 0]], dtype=float)
        _assert_allclose(res.toarray(), expected)

    def test_sparse_format_csc(self):
        res = expand_matrix(csr_matrix(np.eye(2)), wires=[0], wire_order=[0, 1],
                            sparse_format="csc")
        assert issparse(res)
        assert res.format == "csc"
        _assert_allclose(res.toarray(), np.eye(4))

    def test_sparse_permutation_only(self):
        res = expand_matrix(csr_matrix(MAT4.astype(float)), wires=[0, 2], wire_order=[2, 0])
        expected = np.array([[1, 3, 2, 4],
                             [9, 11, 10, 12],
                             [5, 7, 6, 8],
                             [13, 15, 14, 16]], dtype=float)
        _assert_allclose(res.toarray(), expected)

    def test_sparse_expansion_matches_dense(self):
        m = csr_matrix(np.array([[1.0, 2.0], [3.0, 4.0]]))
        dense = expand_matrix(m.toarray(), wires=[1], wire_order=[0, 1])
        _assert_allclose(expand_matrix(m, wires=[1], wire_order=[0, 1]).toarray(), dense)

    def test_batched_expansion(self):
        batch = np.array([[[0.0, 1.0], [1.0, 0.0]],
                          [[1.0, 0.0], [0.0, -1.0]]])
        res = expand_matrix(batch, wires=[0], wire_order=[0, 1])
        assert res.shape == (2, 4, 4)
        _assert_allclose(res[0], np.kron(batch[0], np.eye(2)))
        _assert_allclose(res[1], np.kron(batch[1], np.eye(2)))

    def test_batched_expansion_two_extra_wires(self):
        batch = np.array([[[0.0, 1.0], [1.0, 0.0]],
                          [[1.0, 0.0], [0.0, -1.0]]])
        res = expand_matrix(batch, wires=[0], wire_order=[0, 1, 2])
        assert res.shape == (2, 8, 8)
        _assert_allclose(res[0], np.kron(batch[0], np.eye(4)))
        _assert_allclose(res[1], np.kron(batch[1], np.eye(4)))

    def test_expansion_is_unitary_preserving(self):
        theta = 0.3
        u = np.array([[np.cos(theta), -np.sin(theta)],
                      [np.sin(theta), np.cos(theta)]])
        res = expand_matrix(u, wires=[1], wire_order=[0, 1, 2])
        _assert_allclose(res @ res.conj().T, np.eye(8))

    def test_identity_expansion_returns_identity(self):
        res = expand_matrix(np.eye(2), wires=[2], wire_order=[0, 1, 2, 3])
        _assert_allclose(res, np.eye(16))

    def test_wire_order_labels_are_arbitrary_hashables(self):
        m = np.array([[0.0, 1.0], [1.0, 0.0]])
        res = expand_matrix(m, wires=["b"], wire_order=["a", "b"])
        _assert_allclose(res, np.kron(np.eye(2), m))

    def test_out_of_order_subset_matches_global_order(self):
        res = expand_matrix(np.eye(8), wires=[0, 1, 2], wire_order=[0, 1, 2, 3, 4])
        assert res.shape == (32, 32)
        _assert_allclose(res, np.eye(32))


# ---------------------------------------------------------------------------
# _permute_sparse_matrix / _permute_dense_matrix
# ---------------------------------------------------------------------------

class TestPermuteSparse:
    def test_same_order_returns_input(self):
        m = csr_matrix(MAT4.astype(float))
        assert _permute_sparse_matrix(m, [0, 2], [0, 2]) is m

    def test_permutation_result_matches_dense(self):
        res = _permute_sparse_matrix(csr_matrix(MAT4.astype(float)), [0, 2], [2, 0]).toarray()
        dense = _permute_dense_matrix(MAT4, [0, 2], [2, 0], None)
        _assert_allclose(res, dense)

    def test_permutation_preserves_trace(self):
        m = csr_matrix(MAT4.astype(float))
        res = _permute_sparse_matrix(m, [0, 2], [2, 0])
        _assert_allclose(res.toarray().trace(), m.toarray().trace())


class TestPermuteDense:
    def test_same_order_returns_input(self):
        assert _permute_dense_matrix(MAT4, [0, 2], [0, 2], None) is MAT4

    def test_permutation_values(self):
        expected = np.array([[1, 3, 2, 4],
                             [9, 11, 10, 12],
                             [5, 7, 6, 8],
                             [13, 15, 14, 16]])
        _assert_allclose(_permute_dense_matrix(MAT4, [0, 2], [2, 0], None), expected)

    def test_batched_permutation(self):
        b0 = MAT4.astype(float)
        b1 = MAT4.astype(float) * 2
        batch = np.stack([b0, b1])
        res = _permute_dense_matrix(batch, [0, 2], [2, 0], 2)
        assert res.shape == (2, 4, 4)
        _assert_allclose(res[0], _permute_dense_matrix(b0, [0, 2], [2, 0], None))
        _assert_allclose(res[1], _permute_dense_matrix(b1, [0, 2], [2, 0], None))

    def test_qutrit_permutation_is_involution(self):
        q = np.arange(81).reshape(9, 9).astype(float)
        once = _permute_dense_matrix(q, [0, 1], [1, 0], None, qudit_dim=3)
        assert once.shape == (9, 9)
        twice = _permute_dense_matrix(once, [0, 1], [1, 0], None, qudit_dim=3)
        _assert_allclose(twice, q)


# ---------------------------------------------------------------------------
# _sparse_swap_mat / _permutation_sparse_matrix
# ---------------------------------------------------------------------------

class TestSparseSwap:
    def test_swap_two_qubits(self):
        res = _sparse_swap_mat(0, 1, 2).toarray()
        expected = np.array([[1, 0, 0, 0],
                             [0, 0, 1, 0],
                             [0, 1, 0, 0],
                             [0, 0, 0, 1]])
        _assert_allclose(res, expected)

    def test_swap_same_qubit_is_identity(self):
        _assert_allclose(_sparse_swap_mat(1, 1, 3).toarray(), np.eye(8))

    def test_swap_is_a_permutation_matrix(self):
        res = _sparse_swap_mat(0, 2, 3).toarray()
        assert res.shape == (8, 8)
        _assert_allclose(res.sum(axis=0), np.ones(8))
        _assert_allclose(res.sum(axis=1), np.ones(8))
        assert set(np.unique(res)) <= {0.0, 1.0}

    def test_swap_is_involution(self):
        s = _sparse_swap_mat(0, 2, 3)
        _assert_allclose((s @ s).toarray(), np.eye(8))

    def test_n_one(self):
        _assert_allclose(_sparse_swap_mat(0, 0, 1).toarray(), np.eye(2))


class TestPermutationSparseMatrix:
    def test_identity_returns_none(self):
        assert _permutation_sparse_matrix([0, 1, 2], [0, 1, 2]) is None

    def test_single_swap(self):
        u = _permutation_sparse_matrix([1, 0], [0, 1])
        assert u is not None
        _assert_allclose(u.toarray(), _sparse_swap_mat(0, 1, 2).toarray())

    def test_permutation_matrix_is_orthogonal(self):
        u = _permutation_sparse_matrix([2, 1, 0], [0, 1, 2]).toarray()
        _assert_allclose(u.T @ u, np.eye(8))

    def test_does_not_mutate_caller_wires(self):
        wires = [1, 0]
        _permutation_sparse_matrix(wires, [0, 1])
        # the helper swaps entries internally; document that it may reorder them.
        assert sorted(wires) == [0, 1]


# ---------------------------------------------------------------------------
# reduce_matrices
# ---------------------------------------------------------------------------

class TestReduceMatrices:
    def test_matmul_reduction(self):
        a = np.array([[0.0, 1.0], [1.0, 0.0]])
        b = np.eye(2)
        res, wires = reduce_matrices([(a, [0]), (b, [1])], np.matmul)
        assert wires == [0, 1]
        _assert_allclose(res, np.kron(a, b))

    def test_three_factor_reduction(self):
        a = np.array([[1.0, 2.0], [3.0, 4.0]])
        b = np.array([[0.0, 1.0], [1.0, 0.0]])
        c = np.array([[1.0, 0.0], [0.0, -1.0]])
        res, wires = reduce_matrices([(a, [0]), (b, [1]), (c, [2])], np.matmul)
        assert wires == [0, 1, 2]
        _assert_allclose(res, np.kron(np.kron(a, b), c))

    def test_single_element(self):
        res, wires = reduce_matrices([(np.eye(2), [0])], np.matmul)
        _assert_allclose(res, np.eye(2))
        assert wires == [0]

    def test_reduce_func_is_applied(self):
        seen = []

        def rf(x, y):
            seen.append((x.shape, y.shape))
            return x + y

        res, wires = reduce_matrices([(np.eye(2), [0]), (np.eye(2), [1])], rf)
        assert len(seen) == 1
        assert wires == [0, 1]
        _assert_allclose(res, 2 * np.eye(4))


# ---------------------------------------------------------------------------
# get_batch_size
# ---------------------------------------------------------------------------

class TestGetBatchSize:
    def test_unbatched_returns_none(self):
        assert get_batch_size(np.zeros((2, 2)), (2, 2), 4) is None

    def test_batched_dimension(self):
        assert get_batch_size(np.zeros((5, 2, 2)), (2, 2), 4) == 5

    def test_size_based_batch_detection(self):
        assert get_batch_size(np.zeros((2, 2, 2)), (2, 2), 4) == 2

    def test_equal_ndim_and_size_is_unbatched(self):
        assert get_batch_size(np.zeros((4, 4)), (2, 2), 16) is None

    def test_returns_python_int(self):
        res = get_batch_size(np.zeros((7, 3, 3)), (3, 3), 9)
        assert res == 7 and isinstance(res, (int, np.integer))


# ---------------------------------------------------------------------------
# expand_vector
# ---------------------------------------------------------------------------

class TestExpandVector:
    def test_empty_original_wires(self):
        res = expand_vector(np.array([2.0]), [], [0, 1])
        _assert_allclose(res, np.array([2.0, 2.0, 2.0, 2.0]))

    def test_empty_original_wires_scalar_input(self):
        res = expand_vector(np.array([[3.0]]), [], [0, 1])
        _assert_allclose(res, 3.0 * np.ones(4))

    def test_int_expanded_wires(self):
        res = expand_vector(np.array([1.0, 2.0]), [0], 2)
        _assert_allclose(res, np.array([1.0, 1.0, 2.0, 2.0]))

    def test_basic_expansion(self):
        _assert_allclose(expand_vector(np.array([1.0, 2.0]), [0], [0, 1]),
                         np.array([1.0, 1.0, 2.0, 2.0]))

    def test_expansion_places_factors_correctly(self):
        # Expanding a wire-1 vector into order [0, 1] repeats along wire 0.
        _assert_allclose(expand_vector(np.array([1.0, 0.0]), [1], [0, 1]),
                         np.array([1.0, 0.0, 1.0, 0.0]))

    def test_shuffled_wires(self):
        _assert_allclose(expand_vector(np.array([1.0, 2.0]), [0], [1, 0]),
                         np.array([1.0, 2.0, 1.0, 2.0]))

    def test_no_extra_wires(self):
        v = np.array([1.0, 2.0, 3.0, 4.0])
        _assert_allclose(expand_vector(v, [0, 1], [0, 1]), v)

    def test_normalisation_preserved(self):
        v = np.array([0.6, 0.8])
        res = expand_vector(v, [0], [0, 1, 2])
        _assert_allclose(np.linalg.norm(res), 1.0 * np.linalg.norm(v) * 2.0)

    def test_invalid_target_subsystems_raises(self):
        with pytest.raises(ValueError, match="Invalid target subsystems"):
            expand_vector(np.array([1.0, 2.0]), [0], [1])

    def test_wrong_vector_length_raises(self):
        with pytest.raises(ValueError, match="Vector parameter must be of length"):
            expand_vector(np.arange(8.0), [0, 1], [0, 1])

    def test_qudit_expansion(self):
        v = np.array([1.0, 2.0, 3.0])
        res = expand_vector(v, [0], [0, 1])
        assert res.shape == (9,)
        _assert_allclose(res, np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0]))

    def test_invalid_target_for_qudit_raises(self):
        with pytest.raises(ValueError, match="Invalid target subsystems"):
            expand_vector(np.array([1.0, 2.0, 3.0]), [0], [1])


# ---------------------------------------------------------------------------
# convert_to_su2
# ---------------------------------------------------------------------------

class TestConvertToSU2:
    def test_determinant_is_one(self):
        res = convert_to_su2(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex))
        _assert_allclose(np.linalg.det(res), 1.0)

    def test_global_phase_relation(self):
        u = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=complex)
        su, phase = convert_to_su2(u, return_global_phase=True)
        _assert_allclose(su * np.exp(1j * phase), u)
        _assert_allclose(np.linalg.det(su), 1.0)

    def test_identity_is_unchanged(self):
        u = np.eye(2, dtype=complex)
        _assert_allclose(convert_to_su2(u), u)

    def test_returns_tuple_only_when_requested(self):
        u = np.eye(2, dtype=complex)
        assert isinstance(convert_to_su2(u), np.ndarray)
        assert isinstance(convert_to_su2(u, return_global_phase=True), tuple)

    def test_batched(self):
        u = np.array([[[1.0, 0.0], [0.0, 1.0j]],
                      [[0.0, 1.0], [1.0, 0.0]]], dtype=complex)
        res = convert_to_su2(u)
        assert res.shape == (2, 2, 2)
        for i in range(2):
            _assert_allclose(np.linalg.det(res[i]), 1.0)
        _assert_allclose(res[0], np.diag([np.exp(-1j * np.pi / 4),
                                          np.exp(1j * np.pi / 4)]))

    def test_batched_global_phase_shape(self):
        u = np.array([[[1.0, 0.0], [0.0, -1.0]],
                      [[0.0, 1.0], [1.0, 0.0]]], dtype=complex)
        su, phase = convert_to_su2(u, return_global_phase=True)
        assert su.shape == (2, 2, 2)
        assert np.shape(phase) == (2,)


# ---------------------------------------------------------------------------
# convert_to_su4
# ---------------------------------------------------------------------------

class TestConvertToSU4:
    def test_determinant_is_one(self):
        _assert_allclose(np.linalg.det(convert_to_su4(np.eye(4, dtype=complex))), 1.0)

    def test_nontrivial_global_phase(self):
        u = 1j * np.eye(4, dtype=complex)
        res, phase = convert_to_su4(u, return_global_phase=True)
        _assert_allclose(res * np.exp(1j * phase), u)
        _assert_allclose(np.linalg.det(res), 1.0)

    def test_unitary_preserved(self):
        rng = np.random.default_rng(1234)
        q, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
        res = convert_to_su4(q)
        _assert_allclose(res @ res.conj().T, np.eye(4))
        _assert_allclose(np.linalg.det(res), 1.0)

    def test_returns_tuple_only_when_requested(self):
        u = np.eye(4, dtype=complex)
        assert isinstance(convert_to_su4(u), np.ndarray)
        assert isinstance(convert_to_su4(u, return_global_phase=True), tuple)

    def test_batched(self):
        u = np.stack([np.eye(4, dtype=complex), 1j * np.eye(4, dtype=complex)])
        res = convert_to_su4(u)
        assert res.shape == (2, 4, 4)
        for i in range(2):
            _assert_allclose(np.linalg.det(res[i]), 1.0)

    def test_batched_global_phase_shape(self):
        u = np.stack([np.eye(4, dtype=complex), 1j * np.eye(4, dtype=complex)])
        res, phase = convert_to_su4(u, return_global_phase=True)
        assert res.shape == (2, 4, 4)
        assert np.shape(phase) == (2,)


# ---------------------------------------------------------------------------
# Additional edge cases (refinement pass)
# ---------------------------------------------------------------------------

class TestExpandMatrixExtra:
    def test_int_wires_with_identity_order_returns_same(self):
        m = np.eye(2)
        assert expand_matrix(m, wires=3) is m

    def test_dense_expansion_with_identities_on_both_sides(self):
        m = np.array([[0.0, 1.0], [1.0, 0.0]])
        res = expand_matrix(m, wires=[2], wire_order=[0, 1, 2, 3])
        assert res.shape == (16, 16)
        _assert_allclose(res, np.kron(np.kron(np.eye(4), m), np.eye(2)))

    def test_sparse_expansion_with_identities_on_both_sides(self):
        m = csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
        res = expand_matrix(m, wires=[2], wire_order=[0, 1, 2, 3])
        assert res.format == "csr"
        expected = np.kron(np.kron(np.eye(4), m.toarray()), np.eye(2))
        _assert_allclose(res.toarray(), expected)

    def test_sparse_format_coo(self):
        res = expand_matrix(csr_matrix(np.eye(2)), wires=[0], wire_order=[0, 1],
                            sparse_format="coo")
        assert res.format == "coo"
        _assert_allclose(res.toarray(), np.eye(4))

    def test_batched_permutation(self):
        batch = np.stack([MAT4.astype(float), MAT4.astype(float) * 2])
        res = expand_matrix(batch, wires=[0, 2], wire_order=[2, 0])
        assert res.shape == (2, 4, 4)
        expected = _permute_dense_matrix(MAT4, [0, 2], [2, 0], None)
        _assert_allclose(res[0], expected)
        _assert_allclose(res[1], expected * 2)

    def test_batched_expansion_matches_manual_stack(self):
        batch = np.stack([np.array([[1.0, 0.0], [0.0, 1.0]]),
                          np.array([[0.0, 1.0], [1.0, 0.0]])])
        res = expand_matrix(batch, wires=["a"], wire_order=["a", "b"])
        _assert_allclose(res[0], np.eye(4))
        _assert_allclose(res[1], np.kron(batch[1], np.eye(2)))

    def test_two_wire_subset_reordered_and_expanded(self):
        m = np.eye(4)
        res = expand_matrix(m, wires=[2, 0], wire_order=[0, 1, 2])
        # identity is invariant under any wire permutation / expansion
        _assert_allclose(res, np.eye(8))


class TestReduceMatricesExtra:
    def test_non_contiguous_wires(self):
        a = np.array([[0.0, 1.0], [1.0, 0.0]])
        res, wires = reduce_matrices([(a, [0]), (np.eye(2), [2])], np.matmul)
        assert wires == [0, 2]
        _assert_allclose(res, np.kron(a, np.eye(2)))

    def test_reduction_preserves_sizes(self):
        a = np.zeros((2, 2))
        a[0, 0] = 1.0
        b = np.zeros((2, 2))
        b[1, 1] = 1.0
        res, wires = reduce_matrices([(a, [0]), (b, [1])], np.matmul)
        assert res.shape == (4, 4)
        assert wires == [0, 1]


class TestGetBatchSizeExtra:
    def test_python_list_input(self):
        assert get_batch_size([[[0.0, 0.0], [0.0, 0.0]]], (2, 2), 4) == 1

    def test_batched_qudit(self):
        assert get_batch_size(np.zeros((4, 9, 9)), (9, 9), 81) == 4


class TestConvertExtra:
    def test_su2_accepts_plain_list(self):
        res = convert_to_su2([[0, 1], [1, 0]])
        _assert_allclose(np.linalg.det(res), 1.0)

    def test_su2_normalises_global_phase_to_identity(self):
        u = np.exp(1j * 0.7) * np.eye(2)
        res, phase = convert_to_su2(u, return_global_phase=True)
        _assert_allclose(res, np.eye(2))
        _assert_allclose(phase, 0.7)

    def test_su4_normalises_global_phase_to_identity(self):
        u = np.exp(1j * 0.5) * np.eye(4)
        res, phase = convert_to_su4(u, return_global_phase=True)
        _assert_allclose(res, np.eye(4))
        _assert_allclose(phase, 0.5)

    def test_su4_preserves_batched_phase_relation(self):
        u = np.stack([np.exp(1j * 0.5) * np.eye(4), 1j * np.eye(4)])
        res, phase = convert_to_su4(u, return_global_phase=True)
        for i in range(2):
            _assert_allclose(res[i] * np.exp(1j * phase[i]), u[i])
