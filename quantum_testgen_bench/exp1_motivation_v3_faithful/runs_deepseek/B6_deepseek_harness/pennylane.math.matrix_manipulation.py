# Copyright 2018-2022 Xanadu Quantum Technologies Inc.
#
# High-quality deterministic pytest suite for
# ``pennylane.math.matrix_manipulation``.
#
# The tests always import the *installed* package; they never touch
# ``target_source_readonly``.

import itertools
from functools import reduce

import numpy as np
import pytest
from scipy import sparse

from pennylane.math import matrix_manipulation as mm


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
MAT4 = np.array(
    [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
        [13, 14, 15, 16],
    ]
)

X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S = np.array([[1, 0], [0, 1j]], dtype=complex)
I2 = np.eye(2, dtype=complex)


# ---------------------------------------------------------------------------
# expand_matrix: early-return / identity behaviour
# ---------------------------------------------------------------------------
class TestExpandMatrixEarlyReturn:
    def test_none_wire_order_returns_same_object(self):
        assert mm.expand_matrix(MAT4, wires=[0, 2], wire_order=None) is MAT4

    def test_equal_wire_order_returns_same_object(self):
        assert mm.expand_matrix(MAT4, wires=[0, 2], wire_order=[0, 2]) is MAT4

    def test_no_wires_none_wire_order_returns_input(self):
        mat = np.array([[3.0]])
        assert mm.expand_matrix(mat, wires=[], wire_order=None) is mat

    def test_no_wires_equal_wire_order_returns_input(self):
        mat = np.array([[3.0]])
        assert mm.expand_matrix(mat, wires=[], wire_order=[]) is mat

    def test_no_wires_scalar_expansion_returns_complex(self):
        res = mm.expand_matrix(np.array([[5.0 + 0.0j]]), wires=[], wire_order=[0])
        assert isinstance(res, complex)
        assert res == 5.0 + 0.0j

    def test_no_wires_scalar_expansion_over_many_wires(self):
        res = mm.expand_matrix(np.array([[2 - 1j]]), wires=[], wire_order=["a", "b", "c"])
        assert res == 2 - 1j

    def test_no_wires_non_scalar_matrix_raises(self):
        # no wires but a non-scalar matrix cannot be expanded (empty min())
        with pytest.raises(ValueError):
            mm.expand_matrix(I2, wires=[], wire_order=[0])


# ---------------------------------------------------------------------------
# expand_matrix: permutations
# ---------------------------------------------------------------------------
class TestExpandMatrixPermutation:
    def test_two_wire_permutation_matches_docstring(self):
        expected = np.array(
            [
                [1, 3, 2, 4],
                [9, 11, 10, 12],
                [5, 7, 6, 8],
                [13, 15, 14, 16],
            ]
        )
        assert np.array_equal(mm.expand_matrix(MAT4, wires=[0, 2], wire_order=[2, 0]), expected)

    def test_three_wire_permutation_is_a_similarity_transform(self):
        # expanding on the same wires in a different order permutes rows/cols
        m = np.arange(64).reshape(8, 8)
        res = mm.expand_matrix(m, wires=[0, 1, 2], wire_order=[2, 0, 1])
        assert res.shape == (8, 8)
        # the multiset of entries must be preserved by a permutation
        assert sorted(res.ravel().tolist()) == sorted(m.ravel().tolist())

    def test_permutation_twice_is_identity(self):
        wires = [0, 1, 2]
        other = [2, 0, 1]
        m = np.arange(64).reshape(8, 8).astype(complex)
        once = mm.expand_matrix(m, wires=wires, wire_order=other)
        back = mm.expand_matrix(once, wires=other, wire_order=wires)
        assert np.allclose(back, m)

    def test_tuple_wires_and_list_wire_order(self):
        # equality fails for (0, 1) == [0, 1] so the permute path runs, but it is a no-op
        assert np.array_equal(mm.expand_matrix(I2, wires=(0, 1), wire_order=[0, 1]), I2)

    def test_single_wire_swap_symmetry(self):
        # a symmetric matrix stays symmetric after a swap permutation
        sym = MAT4 + MAT4.T
        res = mm.expand_matrix(sym, wires=[0, 2], wire_order=[2, 0])
        assert np.array_equal(res, res.T)


# ---------------------------------------------------------------------------
# expand_matrix: expansion by extra wires
# ---------------------------------------------------------------------------
class TestExpandMatrixExpansion:
    def test_expand_two_wires_matches_docstring(self):
        expected = np.array(
            [
                [1, 2, 0, 0, 3, 4, 0, 0],
                [5, 6, 0, 0, 7, 8, 0, 0],
                [0, 0, 1, 2, 0, 0, 3, 4],
                [0, 0, 5, 6, 0, 0, 7, 8],
                [9, 10, 0, 0, 11, 12, 0, 0],
                [13, 14, 0, 0, 15, 16, 0, 0],
                [0, 0, 9, 10, 0, 0, 11, 12],
                [0, 0, 13, 14, 0, 0, 15, 16],
            ]
        )
        assert np.array_equal(mm.expand_matrix(MAT4, wires=[0, 2], wire_order=[0, 1, 2]), expected)

    def test_int_wires(self):
        res = mm.expand_matrix(X, wires=0, wire_order=[0, 1])
        assert np.array_equal(res, np.kron(X, I2))

    def test_expand_last_wire_is_left_kron(self):
        assert np.array_equal(mm.expand_matrix(X, wires=[2], wire_order=[0, 1, 2]), np.kron(np.eye(4), X))

    def test_expand_first_wire_is_right_kron(self):
        assert np.array_equal(mm.expand_matrix(X, wires=[0], wire_order=[0, 1, 2]), np.kron(X, np.eye(4)))

    def test_expand_middle_wire_is_sandwich_kron(self):
        res = mm.expand_matrix(X, wires=[1], wire_order=[0, 1, 2])
        assert np.array_equal(res, np.kron(np.kron(I2, X), I2))

    def test_expand_single_qubit_with_string_labels(self):
        res = mm.expand_matrix(X, wires=["b"], wire_order=["a", "b"])
        assert np.array_equal(res, np.kron(I2, X))

    def test_expand_preserves_trace_for_full_expansion(self):
        # embedding a unitary into a larger space keeps it unitary
        res = mm.expand_matrix(H, wires=[1], wire_order=[0, 1, 2])
        assert np.allclose(res @ res.conj().T, np.eye(8))

    def test_expand_matrix_is_hermitian_preserving(self):
        res = mm.expand_matrix(Z, wires=[0], wire_order=[0, 1])
        assert np.allclose(res, res.conj().T)

    def test_expand_complex_dtype_is_preserved(self):
        res = mm.expand_matrix(S, wires=[0], wire_order=[0, 1])
        assert np.issubdtype(res.dtype, np.complexfloating)

    def test_expand_with_only_pre_identities(self):
        m = np.eye(2) * 3
        res = mm.expand_matrix(m, wires=[3], wire_order=[0, 1, 2, 3])
        assert np.array_equal(res, np.kron(np.eye(8), m))

    def test_expand_with_only_post_identities(self):
        m = np.eye(2) * 3
        res = mm.expand_matrix(m, wires=[0], wire_order=[0, 1, 2, 3])
        assert np.array_equal(res, np.kron(m, np.eye(8)))

    def test_custom_labels_ordering(self):
        res = mm.expand_matrix(X, wires=["c"], wire_order=["a", "b", "c"])
        assert np.array_equal(res, np.kron(np.eye(4), X))


# ---------------------------------------------------------------------------
# expand_matrix: qudit dimension inference
# ---------------------------------------------------------------------------
class TestExpandMatrixQudit:
    def test_qutrit_dimension_inferred(self):
        qutrit = np.diag([1.0, 2.0, 3.0])
        res = mm.expand_matrix(qutrit, wires=[0], wire_order=[0, 1])
        assert res.shape == (9, 9)
        assert np.array_equal(res, np.kron(qutrit, np.eye(3)))

    def test_qutrit_two_wires_dimension(self):
        d3 = np.diag([1.0, 2.0, 3.0])
        q9 = np.kron(d3, np.diag([4.0, 5.0, 6.0]))
        res = mm.expand_matrix(q9, wires=[0, 1], wire_order=[1, 0])
        assert res.shape == (9, 9)
        # swapping two qutrit wires twice restores the original
        back = mm.expand_matrix(res, wires=[1, 0], wire_order=[0, 1])
        assert np.allclose(back, q9)

    def test_qutrit_expansion_matches_kron_ordering(self):
        a = np.arange(9).reshape(3, 3)
        res = mm.expand_matrix(a, wires=[1], wire_order=[0, 1])
        assert np.array_equal(res, np.kron(np.eye(3), a))


# ---------------------------------------------------------------------------
# expand_matrix: batching
# ---------------------------------------------------------------------------
class TestExpandMatrixBatched:
    def test_batch_expansion_shape(self):
        batch = np.arange(8, dtype=float).reshape(2, 2, 2)
        res = mm.expand_matrix(batch, wires=[0], wire_order=[0, 1])
        assert res.shape == (2, 4, 4)

    def test_batch_expansion_values(self):
        batch = np.arange(8, dtype=float).reshape(2, 2, 2)
        res = mm.expand_matrix(batch, wires=[0], wire_order=[0, 1])
        for i in range(2):
            assert np.array_equal(res[i], np.kron(batch[i], I2))

    def test_batch_expansion_with_leading_wire(self):
        batch = np.arange(8, dtype=float).reshape(2, 2, 2)
        res = mm.expand_matrix(batch, wires=[1], wire_order=[0, 1])
        assert res.shape == (2, 4, 4)
        for i in range(2):
            assert np.array_equal(res[i], np.kron(I2, batch[i]))

    def test_batch_expansion_with_many_extra_wires(self):
        batch = np.arange(8, dtype=float).reshape(2, 2, 2)
        res = mm.expand_matrix(batch, wires=[1], wire_order=[0, 1, 2])
        assert res.shape == (2, 8, 8)

    def test_batch_permutation_preserves_batch_dim(self):
        batch = np.arange(8, dtype=float).reshape(2, 2, 2)
        res = mm.expand_matrix(batch, wires=[0], wire_order=[1, 0])
        assert res.shape == (2, 4, 4)
        # wire 0 is placed after the identity wire, matching I2 kron batch
        for i in range(2):
            assert np.array_equal(res[i], np.kron(I2, batch[i]))

    def test_batch_of_three(self):
        batch = np.stack([np.eye(2), X, Z])
        res = mm.expand_matrix(batch, wires=[0], wire_order=[0, 1])
        assert res.shape == (3, 4, 4)
        assert np.allclose(res, np.stack([np.kron(np.eye(2), I2), np.kron(X, I2), np.kron(Z, I2)]))


# ---------------------------------------------------------------------------
# expand_matrix: sparse
# ---------------------------------------------------------------------------
class TestExpandMatrixSparse:
    def test_sparse_default_format_is_csr(self):
        mat = sparse.csr_matrix(X)
        res = mm.expand_matrix(mat, wires=[1], wire_order=[0, 1])
        assert sparse.issparse(res)
        assert res.format == "csr"

    def test_sparse_output_matches_docstring(self):
        mat = sparse.csr_matrix([[0, 1], [1, 0]])
        res = mm.expand_matrix(mat, wires=[1], wire_order=[0, 1]).toarray()
        expected = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        )
        assert np.array_equal(res, expected)

    def test_sparse_requested_format(self):
        mat = sparse.csr_matrix(X)
        res = mm.expand_matrix(mat, wires=[1], wire_order=[0, 1], sparse_format="csc")
        assert res.format == "csc"
        assert np.array_equal(res.toarray(), np.kron(I2, X))

    def test_sparse_invalid_format_raises(self):
        with pytest.raises(ValueError):
            mm.expand_matrix(
                sparse.csr_matrix(X), wires=[0], wire_order=[0, 1], sparse_format="not-a-format"
            )

    def test_sparse_coo_requested_format(self):
        mat = sparse.csr_matrix(X)
        res = mm.expand_matrix(mat, wires=[1], wire_order=[0, 1], sparse_format="coo")
        assert res.format == "coo"
        assert np.array_equal(res.toarray(), np.kron(I2, X))

    def test_sparse_permutation_matches_dense(self):
        dense = mm.expand_matrix(MAT4, wires=[0, 2], wire_order=[2, 0])
        sp = mm.expand_matrix(sparse.csr_matrix(MAT4), wires=[0, 2], wire_order=[2, 0])
        assert sparse.issparse(sp)
        assert np.array_equal(sp.toarray(), dense)

    def test_sparse_identity_expansion_has_no_explicit_zeros(self):
        mat = sparse.csr_matrix(X)
        res = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1])
        assert res.nnz == 4  # (X kron I2) has exactly four non-zero entries
        assert (res.data != 0).all()

    def test_sparse_complex_values(self):
        mat = sparse.csr_matrix(S)
        res = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1])
        assert np.allclose(res.toarray(), np.kron(S, I2))

    def test_sparse_fully_expanded_is_unitary(self):
        mat = sparse.csr_matrix(H)
        res = mm.expand_matrix(mat, wires=[1], wire_order=[0, 1, 2]).toarray()
        assert np.allclose(res @ res.conj().T, np.eye(8))

    def test_sparse_matches_dense_across_cases(self):
        cases = [
            (np.eye(2), [0], [0]),
            (X, [0], [0, 1]),
            (X, [1], [0, 1]),
            (X, [1], [0, 1, 2]),
            (MAT4, [1, 0], [0, 1]),
            (MAT4, [0, 1], [1, 0]),
            (MAT4, [0, 2], [2, 0]),
            (np.arange(16).reshape(4, 4), [0, 2], [0, 1, 2]),
            (np.arange(16).reshape(4, 4), [0, 1], [2, 1, 0]),
        ]
        for mat, wires, order in cases:
            dense = mm.expand_matrix(np.array(mat), wires=wires, wire_order=order)
            sp = mm.expand_matrix(sparse.csr_matrix(mat), wires=wires, wire_order=order).toarray()
            assert np.array_equal(sp, dense), (wires, order)


# ---------------------------------------------------------------------------
# _permute_dense_matrix
# ---------------------------------------------------------------------------
class TestPermuteDenseMatrix:
    def test_identity_when_wires_equal(self):
        assert mm._permute_dense_matrix(MAT4, [0, 2], [0, 2], None) is MAT4

    def test_swap_two_wires(self):
        swap = mm._sparse_swap_mat(0, 1, 2).toarray()
        res = mm._permute_dense_matrix(MAT4, [1, 0], [0, 1], None)
        assert np.array_equal(res, swap.T @ MAT4 @ swap)

    def test_batch_permutation(self):
        batch = np.arange(32).reshape(2, 4, 4)
        res = mm._permute_dense_matrix(batch, [1, 0], [0, 1], batch_dim=2)
        assert res.shape == (2, 4, 4)
        for i in range(2):
            assert np.array_equal(res[i], mm._permute_dense_matrix(batch[i], [1, 0], [0, 1], None))

    def test_qutrit_custom_dim(self):
        a = np.arange(81).reshape(9, 9)
        res = mm._permute_dense_matrix(a, [1, 0], [0, 1], None, qudit_dim=3)
        expected = a.reshape(3, 3, 3, 3).transpose(1, 0, 3, 2).reshape(9, 9)
        assert np.array_equal(res, expected)

    def test_three_wire_permutation(self):
        a = np.arange(64).reshape(8, 8)
        res = mm._permute_dense_matrix(a, [2, 0, 1], [0, 1, 2], None)
        # applying the inverse mapping restores the matrix
        back = mm._permute_dense_matrix(res, [0, 1, 2], [2, 0, 1], None)
        assert np.array_equal(back, a)


# ---------------------------------------------------------------------------
# _sparse_swap_mat and _permutation_sparse_matrix
# ---------------------------------------------------------------------------
class TestSparseSwap:
    def test_shape_and_format(self):
        sw = mm._sparse_swap_mat(0, 1, 2)
        assert sparse.issparse(sw)
        assert sw.shape == (4, 4)

    def test_swap_0_1_on_two_qubits(self):
        sw = mm._sparse_swap_mat(0, 1, 2).toarray()
        expected = np.array(
            [
                [1, 0, 0, 0],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 1],
            ]
        )
        assert np.array_equal(sw, expected)

    def test_swap_is_symmetric_and_involutory(self):
        sw = mm._sparse_swap_mat(1, 2, 3).toarray()
        assert np.array_equal(sw, sw.T)
        assert np.array_equal(sw @ sw, np.eye(8))

    def test_swap_same_index_is_identity(self):
        sw = mm._sparse_swap_mat(1, 1, 3).toarray()
        assert np.array_equal(sw, np.eye(8))

    def test_swap_is_a_permutation_matrix(self):
        for i, j, n in [(0, 1, 2), (0, 2, 3), (1, 2, 3)]:
            sw = mm._sparse_swap_mat(i, j, n).toarray()
            assert np.array_equal(sw.sum(axis=0), np.ones(2**n))
            assert np.array_equal(sw.sum(axis=1), np.ones(2**n))
            assert set(np.unique(sw)) <= {0, 1}

    def test_swap_out_of_range_raises(self):
        with pytest.raises(IndexError):
            mm._sparse_swap_mat(1, 3, 3)

    def test_swap_zero_indexing(self):
        sw = mm._sparse_swap_mat(0, 2, 3).toarray()
        # |100> (index 4) <-> |001> (index 1)
        assert sw[1, 4] == 1
        assert sw[4, 1] == 1
        assert np.array_equal(sw @ sw, np.eye(8))


class TestPermutationSparseMatrix:
    def test_none_when_already_ordered(self):
        assert mm._permutation_sparse_matrix([0, 1, 2], [0, 1, 2]) is None

    def test_permutation_matrix_structure(self):
        U = mm._permutation_sparse_matrix([1, 0], [0, 1])
        assert sparse.issparse(U)
        assert np.array_equal(U.toarray(), mm._sparse_swap_mat(0, 1, 2).toarray())

    def test_permutation_mutates_expanded_wires_to_match_order(self):
        expanded = [1, 0]
        mm._permutation_sparse_matrix(expanded, [0, 1])
        assert expanded == [0, 1]

    def test_permutation_conjugates_a_matrix_correctly(self):
        a = np.arange(16).reshape(4, 4).astype(complex)
        expanded = [2, 0]  # both wires live in a 2-wire subset
        U = mm._permutation_sparse_matrix(expanded, [0, 2])
        res = np.asarray(U.T @ a @ U)
        assert np.allclose(res, mm.expand_matrix(a, wires=[2, 0], wire_order=[0, 2]))

    def test_permutation_is_unitary(self):
        U = mm._permutation_sparse_matrix([2, 0, 1], [0, 1, 2]).toarray()
        assert np.allclose(U @ U.T, np.eye(8))

    def test_no_permutation_for_single_wire(self):
        assert mm._permutation_sparse_matrix([3], [3]) is None
        U = mm._permutation_sparse_matrix([3], [3])
        assert U is None


# ---------------------------------------------------------------------------
# _permute_sparse_matrix
# ---------------------------------------------------------------------------
class TestPermuteSparseMatrix:
    def test_noop_when_wires_equal_returns_same_object(self):
        mat = sparse.csr_matrix(MAT4)
        assert mm._permute_sparse_matrix(mat, [0, 1], [0, 1]) is mat

    def test_swap_matches_explicit_conjugation(self):
        mat = sparse.csr_matrix(MAT4)
        res = mm._permute_sparse_matrix(mat, [1, 0], [0, 1])
        swap = mm._sparse_swap_mat(0, 1, 2)
        assert np.array_equal(res.toarray(), np.asarray(swap.T @ MAT4 @ swap))

    def test_result_has_no_explicit_zeros(self):
        mat = sparse.csr_matrix(MAT4)
        res = mm._permute_sparse_matrix(mat, [1, 0], [0, 1])
        assert (res.data != 0).all()


# ---------------------------------------------------------------------------
# reduce_matrices
# ---------------------------------------------------------------------------
class TestReduceMatrices:
    def test_single_element_is_returned_unchanged(self):
        mat, wires = mm.reduce_matrices([(X, [0])], lambda a, b: a @ b)
        assert np.array_equal(mat, X)
        assert wires == [0]

    def test_two_disjoint_wires_kron_via_product(self):
        mat, wires = mm.reduce_matrices([(X, [0]), (Z, [1])], lambda a, b: a @ b)
        assert wires == [0, 1]
        assert np.allclose(mat, np.kron(X, Z))

    def test_two_disjoint_wires_sum(self):
        mat, wires = mm.reduce_matrices([(X, [0]), (Z, [1])], lambda a, b: a + b)
        assert wires == [0, 1]
        assert np.allclose(mat, np.kron(X, I2) + np.kron(I2, Z))

    def test_three_operators(self):
        mats = [(X, [0]), (Z, [1]), (X, [2])]
        mat, wires = mm.reduce_matrices(mats, lambda a, b: a @ b)
        assert wires == [0, 1, 2]
        assert np.allclose(mat, np.kron(np.kron(X, Z), X))

    def test_wires_accumulate_in_order(self):
        mat, wires = mm.reduce_matrices([(X, [5]), (Z, [7])], lambda a, b: a @ b)
        assert wires == [5, 7]
        assert mat.shape == (4, 4)

    def test_generator_input(self):
        gen = ((m, w) for m, w in [(X, [0]), (Z, [1])])
        mat, wires = mm.reduce_matrices(gen, lambda a, b: a @ b)
        assert wires == [0, 1]
        assert np.allclose(mat, np.kron(X, Z))

    def test_reduce_func_receives_expanded_matrices(self):
        seen = []

        def reducer(a, b):
            seen.append((a.shape, b.shape))
            return a @ b

        mm.reduce_matrices([(X, [0]), (Z, [1])], reducer)
        assert seen == [((4, 4), (4, 4))]


# ---------------------------------------------------------------------------
# get_batch_size
# ---------------------------------------------------------------------------
class TestGetBatchSize:
    def test_unbatched_returns_none(self):
        assert mm.get_batch_size(np.zeros((2, 2)), (2, 2), 4) is None

    def test_batched_by_ndim(self):
        assert mm.get_batch_size(np.zeros((3, 2, 2)), (2, 2), 4) == 3

    def test_batched_by_size(self):
        assert mm.get_batch_size(np.zeros((3, 4)), (4,), 4) == 3

    def test_batch_size_one(self):
        assert mm.get_batch_size(np.zeros((1, 2, 2)), (2, 2), 4) == 1

    def test_larger_batch(self):
        assert mm.get_batch_size(np.zeros((5, 2)), (2,), 2) == 5

    def test_size_growth_with_same_ndim(self):
        # total size grows although the rank matches expected_shape
        assert mm.get_batch_size(np.zeros((2, 3)), (2,), 2) == 3

    def test_extra_ndim_without_size_growth(self):
        # ndim exceeds expected even though the total size equals expected_size
        assert mm.get_batch_size(np.zeros((2, 2)), (2,), 4) == 1

    def test_abstract_tensor_returns_none_when_size_fails(self, monkeypatch):
        class BadTensor:
            pass

        bad = BadTensor()
        monkeypatch.setattr(mm.math, "size", lambda t: (_ for _ in ()).throw(ValueError("bad")))
        monkeypatch.setattr(mm.math, "is_abstract", lambda t: True)
        assert mm.get_batch_size(bad, (2, 2), 4) is None

    def test_non_abstract_error_is_reraised(self, monkeypatch):
        bad = object()
        monkeypatch.setattr(mm.math, "size", lambda t: (_ for _ in ()).throw(ValueError("boom")))
        monkeypatch.setattr(mm.math, "is_abstract", lambda t: False)
        with pytest.raises(ValueError, match="boom"):
            mm.get_batch_size(bad, (2, 2), 4)


# ---------------------------------------------------------------------------
# expand_vector
# ---------------------------------------------------------------------------
class TestExpandVector:
    def test_empty_original_wires_broadcasts(self):
        res = mm.expand_vector(np.array([2.0]), [], [0, 1])
        assert np.allclose(res, [2.0, 2.0, 2.0, 2.0])

    def test_empty_original_wires_with_int_raises(self):
        # the integer shorthand is only expanded after the empty-wires branch,
        # which calls len() on it and therefore raises TypeError
        with pytest.raises(TypeError):
            mm.expand_vector(np.array([3.0]), [], 3)

    def test_basic_expansion(self):
        res = mm.expand_vector(np.array([1.0, 0.0]), [0], [0, 1])
        assert np.allclose(res, [1.0, 1.0, 0.0, 0.0])

    def test_int_expanded_wires(self):
        res = mm.expand_vector(np.array([1.0, 0.0]), [0], 2)
        assert np.allclose(res, [1.0, 1.0, 0.0, 0.0])

    def test_expand_without_extra_wires_is_identity(self):
        vec = np.array([0.5, 0.5])
        res = mm.expand_vector(vec, [0], [0])
        assert np.allclose(res, vec)

    def test_shuffled_expanded_wires(self):
        res = mm.expand_vector(np.array([1.0, 2.0]), [1], [1, 0])
        assert np.allclose(res, [1.0, 1.0, 2.0, 2.0])

    def test_two_original_wires(self):
        vec = np.array([1.0, 2.0, 3.0, 4.0])
        res = mm.expand_vector(vec, [0, 1], [0, 1])
        assert np.allclose(res, vec)

    def test_qutrit_vector_expansion_shape(self):
        vec = np.arange(9, dtype=float)
        res = mm.expand_vector(vec, [0, 1], [0, 1, 2])
        assert res.shape == (27,)

    def test_superset_required_raises(self):
        with pytest.raises(ValueError, match="Invalid target subsystems"):
            mm.expand_vector(np.array([1.0, 0.0]), [0], [1])

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            mm.expand_vector(np.arange(6, dtype=float), [0, 1], [0, 1])

    def test_expansion_on_leading_wire_broadcasts_correctly(self):
        res = mm.expand_vector(np.array([1.0, 2.0]), [0], [0, 1])
        # new wire is appended, so entries are duplicated in blocks
        assert np.allclose(res, [1.0, 1.0, 2.0, 2.0])

    def test_numpy_integer_expanded_wires(self):
        res = mm.expand_vector(np.array([1.0, 0.0]), [0], np.int64(2))
        assert np.allclose(res, [1.0, 1.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# convert_to_su2 / convert_to_su4
# ---------------------------------------------------------------------------
def _random_unitary(size, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    q, r = np.linalg.qr(a)
    d = np.diagonal(r)
    return q * (d / np.abs(d))


class TestConvertToSU2:
    def test_determinant_is_one(self):
        for seed in range(4):
            u = _random_unitary(2, seed)
            res = mm.convert_to_su2(u)
            assert np.isclose(np.linalg.det(res), 1.0)

    def test_equivalent_up_to_global_phase(self):
        u = _random_unitary(2, 7)
        su2, phase = mm.convert_to_su2(u, return_global_phase=True)
        assert np.allclose(su2 * np.exp(1j * phase), u)

    def test_global_phase_value(self):
        u = _random_unitary(2, 3)
        _, phase = mm.convert_to_su2(u, return_global_phase=True)
        assert np.isclose(phase, np.angle(np.linalg.det(u)) / 2)

    def test_single_matrix_global_phase_is_scalar(self):
        _, phase = mm.convert_to_su2(_random_unitary(2, 1), return_global_phase=True)
        assert np.ndim(phase) == 0

    def test_dtype_is_complex128(self):
        res = mm.convert_to_su2(np.eye(2))
        assert res.dtype == np.complex128

    def test_integer_input_is_cast(self):
        res = mm.convert_to_su2(np.array([[0, 1], [1, 0]]))
        assert np.isclose(np.linalg.det(res), 1.0)

    def test_batched_shapes(self):
        batch = np.stack([_random_unitary(2, s) for s in range(3)])
        su2, phase = mm.convert_to_su2(batch, return_global_phase=True)
        assert su2.shape == (3, 2, 2)
        assert phase.shape == (3,)

    def test_batched_determinants(self):
        batch = np.stack([_random_unitary(2, s) for s in range(3)])
        su2 = mm.convert_to_su2(batch)
        for i in range(3):
            assert np.isclose(np.linalg.det(su2[i]), 1.0)

    def test_batched_reconstruction(self):
        batch = np.stack([_random_unitary(2, s) for s in range(4)])
        su2, phase = mm.convert_to_su2(batch, return_global_phase=True)
        for i in range(4):
            assert np.allclose(su2[i] * np.exp(1j * phase[i]), batch[i])

    def test_explicitly_batched_single(self):
        # a (1, 2, 2) tensor is recognised as batched
        u = _random_unitary(2, 9)[None]
        su2, phase = mm.convert_to_su2(u, return_global_phase=True)
        assert su2.shape == (1, 2, 2)
        assert phase.shape == (1,)

    def test_identity_stays_identity(self):
        assert np.allclose(mm.convert_to_su2(np.eye(2)), np.eye(2))

    def test_default_does_not_return_tuple(self):
        res = mm.convert_to_su2(np.eye(2))
        assert isinstance(res, np.ndarray)
        assert res.shape == (2, 2)

    def test_su2_matrix_is_unchanged(self):
        u = np.array([[0, 1], [-1, 0]], dtype=complex)
        assert np.isclose(np.linalg.det(u), 1.0)
        res = mm.convert_to_su2(u)
        assert np.allclose(res, u)

    def test_singular_matrix_does_not_raise(self):
        z = np.zeros((2, 2), dtype=complex)
        res = mm.convert_to_su2(z)
        assert np.allclose(res, z)

    def test_negative_determinant_phase(self):
        u = np.array([[0, 1], [1, 0]], dtype=complex)
        _, phase = mm.convert_to_su2(u, return_global_phase=True)
        assert np.isclose(phase, np.pi / 2)

    def test_result_is_unitary(self):
        for seed in range(4):
            u = _random_unitary(2, seed)
            res = mm.convert_to_su2(u)
            assert np.allclose(res @ res.conj().T, np.eye(2))


class TestConvertToSU4:
    def test_determinant_is_one(self):
        for seed in range(4):
            u = _random_unitary(4, seed)
            res = mm.convert_to_su4(u)
            assert np.isclose(np.linalg.det(res), 1.0)

    def test_equivalent_up_to_global_phase(self):
        u = _random_unitary(4, 11)
        su4, phase = mm.convert_to_su4(u, return_global_phase=True)
        assert np.allclose(su4 * np.exp(1j * phase), u)

    def test_global_phase_value(self):
        u = _random_unitary(4, 13)
        _, phase = mm.convert_to_su4(u, return_global_phase=True)
        assert np.isclose(phase, np.angle(np.linalg.det(u)) / 4)

    def test_dtype_is_complex128(self):
        assert mm.convert_to_su4(np.eye(4)).dtype == np.complex128

    def test_identity_stays_identity(self):
        assert np.allclose(mm.convert_to_su4(np.eye(4)), np.eye(4))

    def test_default_does_not_return_tuple(self):
        res = mm.convert_to_su4(np.eye(4))
        assert isinstance(res, np.ndarray)
        assert res.shape == (4, 4)

    def test_singular_matrix_does_not_raise(self):
        z = np.zeros((4, 4), dtype=complex)
        assert np.allclose(mm.convert_to_su4(z), z)

    def test_result_is_unitary(self):
        for seed in range(4):
            u = _random_unitary(4, seed)
            res = mm.convert_to_su4(u)
            assert np.allclose(res @ res.conj().T, np.eye(4))

    def test_batched_shapes_and_determinants(self):
        batch = np.stack([_random_unitary(4, s) for s in range(3)])
        su4, phase = mm.convert_to_su4(batch, return_global_phase=True)
        assert su4.shape == (3, 4, 4)
        assert phase.shape == (3,)
        for i in range(3):
            assert np.isclose(np.linalg.det(su4[i]), 1.0)

    def test_batched_reconstruction(self):
        batch = np.stack([_random_unitary(4, s) for s in range(2)])
        su4, phase = mm.convert_to_su4(batch, return_global_phase=True)
        for i in range(2):
            assert np.allclose(su4[i] * np.exp(1j * phase[i]), batch[i])

    def test_diagonal_phase_matrix(self):
        u = np.diag([1j, 1j, 1j, 1j])
        res = mm.convert_to_su4(u)
        assert np.isclose(np.linalg.det(res), 1.0)
        # determinant is already 1, so the global phase is zero
        assert np.allclose(res, u)


# ---------------------------------------------------------------------------
# optional framework coverage (skipped when the framework is absent)
# ---------------------------------------------------------------------------
class TestOptionalInterfaces:
    def test_torch_preserves_requires_grad_and_type(self):
        torch = pytest.importorskip("torch")
        mat = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        res = mm.expand_matrix(mat, wires=["b"], wire_order=["a", "b"])
        assert isinstance(res, torch.Tensor)
        assert res.requires_grad
        assert tuple(res.shape) == (4, 4)

    def test_jax_interface(self):
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp

        mat = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        res = mm.expand_matrix(mat, wires=[1], wire_order=[0, 1])
        assert np.allclose(np.asarray(res), np.kron(I2, np.array([[1, 2], [3, 4]])))


# ---------------------------------------------------------------------------
# cross-checks against independent kron constructions
# ---------------------------------------------------------------------------
class TestCrossChecks:
    def test_dense_expansion_matches_kron_for_boundaries(self):
        for wires, order in [
            ([0], [0, 1]),
            ([1], [0, 1]),
            ([0], [0, 1, 2]),
            ([1], [0, 1, 2]),
            ([2], [0, 1, 2]),
        ]:
            res = mm.expand_matrix(X, wires=wires, wire_order=order)
            # rebuild independently as a kron product of identities
            pieces = [X if w in wires else I2 for w in order]
            expected = reduce(np.kron, pieces)
            assert np.allclose(res, expected), (wires, order)

    def test_permutation_plus_expansion_matches_manual(self):
        # embed X on wire 2 of [0,1,2] and then swap wires 0 and 2
        res = mm.expand_matrix(X, wires=[2], wire_order=[2, 1, 0])
        # P is the permutation that swaps wires 0 and 2
        P = mm._sparse_swap_mat(0, 2, 3).toarray()
        expected = P.T @ np.kron(np.eye(4), X) @ P
        assert np.allclose(res, expected)

    def test_dense_and_sparse_agree_on_random_permutations(self):
        rng = np.random.default_rng(20240101)
        wires = [0, 1, 2]
        for _ in range(6):
            mat = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
            order = [int(w) for w in rng.permutation(wires)]
            dense = mm.expand_matrix(mat, wires=wires, wire_order=order)
            sp = mm.expand_matrix(sparse.csr_matrix(mat), wires=wires, wire_order=order).toarray()
            assert np.allclose(sp, dense), order

    def test_dense_and_sparse_agree_with_extra_wires(self):
        rng = np.random.default_rng(4242)
        mat = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        wires, order = [0, 2], [2, 3, 0, 1]
        dense = mm.expand_matrix(mat, wires=wires, wire_order=order)
        sp = mm.expand_matrix(sparse.csr_matrix(mat), wires=wires, wire_order=order).toarray()
        assert dense.shape == (16, 16)
        assert np.allclose(sp, dense)

    def test_expansion_of_unitary_stays_unitary(self):
        rng = np.random.default_rng(7)
        a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        q, _ = np.linalg.qr(a)
        for wires, order in [([0], [0, 1, 2]), ([2], [0, 1, 2]), ([1], [2, 0, 1])]:
            res = mm.expand_matrix(q, wires=wires, wire_order=order)
            assert np.allclose(res @ res.conj().T, np.eye(8))

    def test_dense_expansion_matches_kron_for_all_two_wire_orders(self):
        pieces = {0: X, 1: I2}
        for order in itertools.permutations([0, 1]):
            res = mm.expand_matrix(X, wires=[0], wire_order=list(order))
            expected = reduce(np.kron, [pieces[w] for w in order])
            assert np.allclose(res, expected), order
