"""Comprehensive, deterministic pytest suite for ``pennylane.math.matrix_manipulation``.

All symbols are imported from the real installed package.  The suite only uses
NumPy / SciPy / autograd (the frameworks available in this environment).
"""

import numpy as np
import pytest
from scipy import sparse

import pennylane as qp
from pennylane import math
from pennylane.math import matrix_manipulation as mm

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def random_unitary(dim, seed=0):
    """Return a deterministic dim x dim unitary matrix."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(z)
    ph = np.diagonal(r)
    ph = ph / np.abs(ph)
    return q * ph


X = np.array([[0.0, 1.0], [1.0, 0.0]])
Y = np.array([[0.0, -1j], [1j, 0.0]])
Z = np.array([[1.0, 0.0], [0.0, -1.0]])
I2 = np.eye(2)


# ---------------------------------------------------------------------------
# expand_matrix
# ---------------------------------------------------------------------------


class TestExpandMatrix:
    def test_wire_order_none_returns_input_unchanged(self):
        mat = np.arange(16).reshape(4, 4)
        res = mm.expand_matrix(mat, wires=[0, 2])
        assert res is mat

    def test_wire_order_equal_returns_input_unchanged(self):
        mat = np.arange(16).reshape(4, 4)
        res = mm.expand_matrix(mat, wires=[0, 2], wire_order=[0, 2])
        assert res is mat

    def test_wire_order_equal_tuple_same_result(self):
        mat = np.arange(16).reshape(4, 4)
        res = mm.expand_matrix(mat, wires=[0, 2], wire_order=(0, 2))
        assert np.array_equal(res, mat)

    def test_integer_wires_same_as_singleton_list(self):
        mat = X.copy()
        res_int = mm.expand_matrix(mat, wires=0, wire_order=[0, 1])
        res_list = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1])
        assert np.array_equal(res_int, res_list)

    def test_single_wire_expansion_matches_kron(self):
        mat = np.array([[1.0, 2.0], [3.0, 4.0]])
        res = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1])
        assert np.allclose(res, np.kron(mat, I2))

    def test_single_wire_expansion_post_identity(self):
        mat = np.array([[1.0, 2.0], [3.0, 4.0]])
        res = mm.expand_matrix(mat, wires=[1], wire_order=[0, 1])
        assert np.allclose(res, np.kron(I2, mat))

    def test_docstring_permutation(self):
        mat = np.arange(1, 17).reshape(4, 4)
        expected = np.array(
            [
                [1, 3, 2, 4],
                [9, 11, 10, 12],
                [5, 7, 6, 8],
                [13, 15, 14, 16],
            ]
        )
        assert np.array_equal(mm.expand_matrix(mat, wires=[0, 2], wire_order=[2, 0]), expected)

    def test_docstring_expansion(self):
        mat = np.arange(1, 17).reshape(4, 4)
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
        assert np.array_equal(mm.expand_matrix(mat, wires=[0, 2], wire_order=[0, 1, 2]), expected)

    def test_permutation_is_conjugation_by_swap_matrix(self):
        mat = np.arange(16.0).reshape(4, 4)
        swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
        res = mm.expand_matrix(mat, wires=[0, 1], wire_order=[1, 0])
        expected = swap.T @ mat @ swap
        assert np.allclose(res, expected)

    def test_expansion_matches_manual_kron_three_wires(self):
        mat = X.copy()
        res = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1, 2])
        assert np.allclose(res, np.kron(np.kron(mat, I2), I2))

    def test_expansion_post_identities_three_wires(self):
        mat = X.copy()
        res = mm.expand_matrix(mat, wires=[2], wire_order=[0, 1, 2])
        assert np.allclose(res, np.kron(np.kron(I2, I2), mat))

    def test_expansion_middle_wire(self):
        mat = Z.copy()
        res = mm.expand_matrix(mat, wires=[1], wire_order=[0, 1, 2])
        assert np.allclose(res, np.kron(np.kron(I2, mat), I2))

    def test_expansion_with_gap_and_permutation_keys_are_ordered(self):
        # wires act on a non-contiguous subset of the wire order
        mat = np.array([[1.0, 2.0], [3.0, 4.0]])
        res = mm.expand_matrix(mat, wires=[3], wire_order=[0, 1, 2, 3])
        assert np.allclose(res, np.kron(np.kron(np.kron(I2, I2), I2), mat))

    def test_result_is_square_and_correct_dimension(self):
        mat = np.arange(64).reshape(8, 8)
        res = mm.expand_matrix(mat, wires=[0, 1, 2], wire_order=[0, 1, 2, 3])
        assert res.shape == (16, 16)

    @pytest.mark.parametrize("wires", [[2, 0], [1, 2], [2, 0, 1]])
    def test_action_on_basis_states_matches_local_action(self, wires):
        # Independent behavioural check: expanding must apply ``mat`` to the
        # amplitudes of the selected wires and leave all others untouched.
        wire_order = [0, 1, 2]
        dim = 2 ** len(wires)
        rng = np.random.default_rng(100 + len(wires))
        mat = rng.standard_normal((dim, dim))
        expanded = mm.expand_matrix(mat, wires=wires, wire_order=wire_order)
        n = len(wires)

        def local_index(state, selected):
            val = 0
            for w in selected:
                pos = wire_order.index(w)
                val = val * 2 + ((state >> (len(wire_order) - 1 - pos)) & 1)
            return val

        def replace_bits(state, selected, new_local):
            bits = [(state >> (len(wire_order) - 1 - p)) & 1 for p in range(len(wire_order))]
            for k, w in enumerate(selected):
                pos = wire_order.index(w)
                bits[pos] = (new_local >> (n - 1 - k)) & 1
            out = 0
            for b in bits:
                out = out * 2 + b
            return out

        for state in range(2 ** len(wire_order)):
            col = local_index(state, wires)
            for new_local in range(dim):
                row = replace_bits(state, wires, new_local)
                assert np.isclose(expanded[row, state], mat[new_local, col])

    def test_empty_wires_one_by_one_returns_complex_scalar(self):
        res = mm.expand_matrix(np.array([[5.0]]), wires=[], wire_order=[0])
        assert res == complex(5.0)
        assert isinstance(res, complex)

    def test_string_wire_labels(self):
        res = mm.expand_matrix(X, wires=["b"], wire_order=["a", "b"])
        assert np.allclose(res, np.kron(I2, X))

    def test_tuple_wires_and_list_order_same_result(self):
        mat = np.arange(16).reshape(4, 4)
        res = mm.expand_matrix(mat, wires=(0, 2), wire_order=[0, 2])
        assert np.array_equal(res, mat)

    def test_unitary_is_preserved_by_expansion(self):
        res = mm.expand_matrix(Y, wires=[1], wire_order=[0, 1, 2])
        assert np.allclose(res @ np.conj(res).T, np.eye(8))

    def test_expansion_respects_wire_order_position(self):
        # wires appear first in the wire order -> identities appended after
        batch = np.stack([I2, X])
        res = mm.expand_matrix(batch, wires=[2], wire_order=[2, 0, 1])
        assert res.shape == (2, 8, 8)
        for i in range(2):
            assert np.allclose(res[i], np.kron(batch[i], np.eye(4)))

    def test_empty_wires_no_wire_order_is_identity(self):
        mat = np.array([[7.0]])
        assert mm.expand_matrix(mat, wires=[]) is mat

    def test_empty_wires_non_scalar_raises(self):
        with pytest.raises(ValueError):
            mm.expand_matrix(np.eye(2), wires=[], wire_order=[0])


class TestExpandMatrixBatch:
    def test_batch_no_expansion_returns_input(self):
        mat = np.arange(12.0).reshape(3, 2, 2)
        assert mm.expand_matrix(mat, wires=[0], wire_order=[0]) is mat

    def test_batch_expansion_matches_per_element(self):
        batch = np.stack([I2, X, Z])
        res = mm.expand_matrix(batch, wires=[1], wire_order=[0, 1])
        assert res.shape == (3, 4, 4)
        for i in range(3):
            assert np.allclose(res[i], mm.expand_matrix(batch[i], wires=[1], wire_order=[0, 1]))

    def test_batch_expansion_with_two_identities(self):
        batch = np.stack([I2, X])
        res = mm.expand_matrix(batch, wires=[0], wire_order=[0, 1, 2])
        assert res.shape == (2, 8, 8)
        for i in range(2):
            assert np.allclose(
                res[i], mm.expand_matrix(batch[i], wires=[0], wire_order=[0, 1, 2])
            )

    def test_batch_expansion_with_pre_identity(self):
        batch = np.stack([I2, X])
        res = mm.expand_matrix(batch, wires=[2], wire_order=[0, 1, 2])
        assert res.shape == (2, 8, 8)
        for i in range(2):
            assert np.allclose(
                res[i], mm.expand_matrix(batch[i], wires=[2], wire_order=[0, 1, 2])
            )

    def test_batch_permutation_matches_per_element(self):
        batch = np.stack(
            [np.arange(16.0).reshape(4, 4), np.eye(4), 2.0 * np.eye(4)]
        )
        res = mm.expand_matrix(batch, wires=[0, 1], wire_order=[1, 0])
        assert res.shape == (3, 4, 4)
        for i in range(3):
            assert np.allclose(res[i], mm.expand_matrix(batch[i], wires=[0, 1], wire_order=[1, 0]))


class TestExpandMatrixSparse:
    def test_docstring_sparse_example(self):
        mat = sparse.csr_matrix([[0.0, 1.0], [1.0, 0.0]])
        res = mm.expand_matrix(mat, wires=[1], wire_order=[0, 1])
        expected = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        )
        assert sparse.issparse(res)
        assert np.allclose(res.toarray(), expected)

    def test_sparse_default_format_is_csr(self):
        mat = sparse.csr_matrix(X)
        res = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1])
        assert res.format == "csr"

    @pytest.mark.parametrize("fmt", ["csr", "csc", "coo", "lil", "dok"])
    def test_sparse_custom_format(self, fmt):
        mat = sparse.csr_matrix(X)
        res = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1], sparse_format=fmt)
        assert res.format == fmt
        assert np.allclose(res.toarray(), np.kron(X, I2))

    def test_sparse_wire_order_none_returns_input(self):
        mat = sparse.csr_matrix(X)
        assert mm.expand_matrix(mat, wires=[0]) is mat

    def test_sparse_matches_dense_result(self):
        rng = np.random.default_rng(3)
        dense = rng.standard_normal((4, 4))
        res_sparse = mm.expand_matrix(
            sparse.csr_matrix(dense), wires=[0, 2], wire_order=[0, 1, 2]
        )
        res_dense = mm.expand_matrix(dense, wires=[0, 2], wire_order=[0, 1, 2])
        assert np.allclose(res_sparse.toarray(), res_dense)

    def test_sparse_permutation_matches_dense_result(self):
        rng = np.random.default_rng(4)
        dense = rng.standard_normal((4, 4))
        res_sparse = mm.expand_matrix(sparse.csr_matrix(dense), wires=[0, 2], wire_order=[2, 0])
        res_dense = mm.expand_matrix(dense, wires=[0, 2], wire_order=[2, 0])
        assert np.allclose(res_sparse.toarray(), res_dense)

    def test_sparse_non_square_result_is_square(self):
        mat = sparse.csr_matrix(np.arange(64.0).reshape(8, 8))
        res = mm.expand_matrix(mat, wires=[0, 1, 2], wire_order=[0, 1, 2, 3])
        assert res.shape == (16, 16)

    def test_sparse_stays_sparse(self):
        mat = sparse.csr_matrix(X)
        res = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1])
        assert sparse.issparse(res)
        # X has 2 non-zeros, the identity padding adds none
        assert res.nnz == 2

    def test_sparse_identity_padding_eliminates_zeros(self):
        mat = sparse.csr_matrix(np.zeros((2, 2)))
        res = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1])
        assert res.nnz == 0


# ---------------------------------------------------------------------------
# private permutation helpers
# ---------------------------------------------------------------------------


class TestPermuteDenseMatrix:
    def test_identity_when_wires_equal(self):
        mat = np.arange(16).reshape(4, 4)
        assert mm._permute_dense_matrix(mat, [0, 2], [0, 2], None, 2) is mat

    def test_permutation_matches_docstring_example(self):
        mat = np.arange(1, 17).reshape(4, 4)
        expected = np.array(
            [
                [1, 3, 2, 4],
                [9, 11, 10, 12],
                [5, 7, 6, 8],
                [13, 15, 14, 16],
            ]
        )
        res = mm._permute_dense_matrix(mat, [0, 2], [2, 0], None, 2)
        assert np.array_equal(res, expected)

    def test_batched_permutation_matches_unbatched(self):
        base = np.arange(1, 17).reshape(4, 4)
        batch = np.stack([base, base + 100])
        res = mm._permute_dense_matrix(batch, [0, 2], [2, 0], 2, 2)
        assert res.shape == (2, 4, 4)
        for i in range(2):
            assert np.array_equal(
                res[i], mm._permute_dense_matrix(batch[i], [0, 2], [2, 0], None, 2)
            )

    def test_qudit_dim_respected(self):
        mat = np.arange(9.0).reshape(3, 3)
        res = mm._permute_dense_matrix(mat, [0], [0], None, 3)
        assert np.array_equal(res, mat)


class TestPermuteSparseMatrix:
    def test_identity_when_wires_equal(self):
        mat = sparse.csr_matrix(np.arange(4.0).reshape(2, 2))
        res = mm._permute_sparse_matrix(mat, [0, 1], [0, 1])
        assert sparse.issparse(res)
        assert np.allclose(res.toarray(), mat.toarray())

    def test_permutation_result(self):
        mat = sparse.csr_matrix(np.arange(16.0).reshape(4, 4))
        res = mm._permute_sparse_matrix(mat, [0, 1], [1, 0])
        swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
        assert np.allclose(res.toarray(), swap.T @ mat.toarray() @ swap)

    def test_zeros_eliminated(self):
        mat = sparse.csr_matrix(np.eye(4))
        res = mm._permute_sparse_matrix(mat, [0, 1], [1, 0])
        assert res.nnz <= 4


class TestSparseSwapMat:
    @pytest.mark.parametrize(
        "n,i,j",
        [(2, 0, 1), (3, 0, 1), (3, 1, 2), (3, 0, 2), (4, 0, 3), (4, 1, 2), (4, 2, 3)],
    )
    def test_function_is_permutation(self, n, i, j):
        mat = mm._sparse_swap_mat(i, j, n)
        assert sparse.issparse(mat)
        assert mat.shape == (2**n, 2**n)
        dense = mat.toarray()
        # exactly one entry per row and column
        assert np.allclose(dense.sum(axis=0), np.ones(2**n))
        assert np.allclose(dense.sum(axis=1), np.ones(2**n))

    def test_two_qubit_swap_entries(self):
        mat = mm._sparse_swap_mat(0, 1, 2).toarray()
        expected = np.array(
            [
                [1, 0, 0, 0],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 1],
            ]
        )
        assert np.array_equal(mat, expected)

    def test_swap_is_symmetric_and_involutory(self):
        mat = mm._sparse_swap_mat(0, 2, 3).toarray()
        assert np.array_equal(mat, mat.T)
        assert np.array_equal(mat @ mat, np.eye(8))

    def test_swap_qubits_zero(self):
        mat = mm._sparse_swap_mat(0, 0, 2).toarray()
        assert np.array_equal(mat, np.eye(4))


class TestPermutationSparseMatrix:
    def test_returns_none_when_already_ordered(self):
        assert mm._permutation_sparse_matrix([0, 1, 2], [0, 1, 2]) is None

    def test_identity_shape_and_type(self):
        U = mm._permutation_sparse_matrix([1, 0], [0, 1])
        assert sparse.issparse(U)
        assert U.shape == (4, 4)

    def test_permutation_matrix_has_unit_row_and_column_sums(self):
        U = mm._permutation_sparse_matrix([2, 0, 1], [0, 1, 2]).toarray()
        assert np.allclose(U.sum(axis=0), np.ones(8))
        assert np.allclose(U.sum(axis=1), np.ones(8))

    def test_permutes_basis_states_correctly(self):
        # expanded_wires = [1, 0]; wire_order = [0, 1]
        U = mm._permutation_sparse_matrix([1, 0], [0, 1]).toarray()
        vec = np.array([0, 1, 0, 0])  # |01>
        assert np.allclose(U @ vec, np.array([0, 0, 1, 0]))  # |10>

    def test_mutates_expanded_wires_in_place(self):
        expanded = [1, 0, 2]
        mm._permutation_sparse_matrix(expanded, [0, 1, 2])
        assert expanded == [0, 1, 2]

    def test_three_wire_cycle(self):
        U = mm._permutation_sparse_matrix([2, 0, 1], [0, 1, 2]).toarray()
        assert np.allclose(U @ U @ U, np.eye(8))

    def test_leading_wire_already_correct(self):
        # first wire matches, so U is created only at the second position
        U = mm._permutation_sparse_matrix([0, 2, 1], [0, 1, 2])
        assert sparse.issparse(U)
        vec = np.array([0, 0, 1, 0, 0, 0, 0, 0])  # |010>
        assert np.allclose(U @ vec, np.array([0, 1, 0, 0, 0, 0, 0, 0]))  # |001>

    def test_multiple_swaps_are_composed(self):
        U = mm._permutation_sparse_matrix([2, 1, 0], [0, 1, 2]).toarray()
        # reversing 3 qubits is a permutation matrix of order 2
        assert np.allclose(U @ U, np.eye(8))
        assert np.allclose(U, U.T)


# ---------------------------------------------------------------------------
# reduce_matrices
# ---------------------------------------------------------------------------


class TestReduceMatrices:
    def test_single_pair_is_returned_untouched(self):
        mat = np.array([[1.0, 2.0], [3.0, 4.0]])
        res, wires = mm.reduce_matrices(iter([(mat, [0])]), np.matmul)
        assert np.array_equal(res, mat)
        assert wires == [0]

    def test_two_operators_tensor_product(self):
        res, wires = mm.reduce_matrices(
            iter([(I2, [0]), (X, [1])]), lambda a, b: a @ b
        )
        assert wires == [0, 1]
        assert np.allclose(res, np.kron(I2, X))

    def test_order_matters(self):
        res, wires = mm.reduce_matrices(
            iter([(X, [0]), (Z, [1])]), lambda a, b: a @ b
        )
        assert wires == [0, 1]
        assert np.allclose(res, np.kron(X, Z))

    def test_cumulative_reduction_three_operators(self):
        mats = [(X, [0]), (Z, [1]), (Y, [2])]
        res, wires = mm.reduce_matrices(iter(mats), lambda a, b: a @ b)
        assert wires == [0, 1, 2]
        expected = np.kron(np.kron(X, Z), Y)
        assert np.allclose(res, expected)

    def test_list_input_works(self):
        res, wires = mm.reduce_matrices([(X, [0]), (X, [0])], lambda a, b: a + b)
        assert wires == [0, 0]
        assert np.allclose(res, 2 * np.kron(X, I2))


# ---------------------------------------------------------------------------
# get_batch_size
# ---------------------------------------------------------------------------


class TestGetBatchSize:
    def test_unbatched_square_returns_none(self):
        assert mm.get_batch_size(np.zeros((2, 2)), (2, 2), 4) is None

    def test_unbatched_4x4_returns_none(self):
        assert mm.get_batch_size(np.zeros((4, 4)), (4, 4), 16) is None

    def test_batched_returns_batch_size(self):
        assert mm.get_batch_size(np.zeros((5, 2, 2)), (2, 2), 4) == 5

    def test_batched_4x4(self):
        assert mm.get_batch_size(np.zeros((3, 4, 4)), (4, 4), 16) == 3

    def test_higher_rank_tensor(self):
        assert mm.get_batch_size(np.zeros((2, 2, 2, 2)), (2, 2), 4) == 4

    def test_flat_overfull_tensor(self):
        assert mm.get_batch_size(np.zeros(8), (2, 2), 4) == 2

    def test_underfull_tensor_returns_none(self):
        assert mm.get_batch_size(np.zeros(3), (2, 2), 4) is None

    def test_single_batch_dim(self):
        assert mm.get_batch_size(np.zeros((1, 2, 2)), (2, 2), 4) == 1


# ---------------------------------------------------------------------------
# expand_vector
# ---------------------------------------------------------------------------


class TestExpandVector:
    def test_single_wire_expansion_duplicates_amplitudes(self):
        vec = np.array([1.0, 2.0])
        res = mm.expand_vector(vec, [0], [0, 1])
        assert np.allclose(res, np.array([1.0, 1.0, 2.0, 2.0]))

    def test_order_with_original_wire_second(self):
        vec = np.array([1.0, 2.0])
        res = mm.expand_vector(vec, [0], [1, 0])
        assert np.allclose(res, np.array([1.0, 2.0, 1.0, 2.0]))

    def test_expanded_wires_as_integer(self):
        vec = np.array([1.0, 2.0])
        res = mm.expand_vector(vec, [0], 3)
        assert np.allclose(res, np.array([1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]))
        assert np.allclose(res, mm.expand_vector(vec, [0], [0, 1, 2]))

    def test_expanded_wires_integer_without_original_wires_raises(self):
        # the empty-wires early branch calls len() on expanded_wires
        with pytest.raises(TypeError):
            mm.expand_vector(np.array([2.0]), [], 3)

    def test_two_original_wires_preserved(self):
        vec = np.array([1.0, 2.0, 3.0, 4.0])
        res = mm.expand_vector(vec, [0, 1], [0, 1, 2])
        assert np.allclose(res, np.repeat(vec, 2))

    def test_two_original_wires_reordered(self):
        vec = np.array([1.0, 2.0, 3.0, 4.0])
        res = mm.expand_vector(vec, [0, 1], [1, 0, 2])
        assert np.allclose(res, np.array([1.0, 1.0, 3.0, 3.0, 2.0, 2.0, 4.0, 4.0]))

    def test_pure_reorder_without_expansion(self):
        # D == 0 branch: same number of wires, shuffled order
        vec = np.array([1.0, 2.0, 3.0, 4.0])
        res = mm.expand_vector(vec, [0, 1], [1, 0])
        assert res.shape == (4,)
        assert np.allclose(res, vec.reshape(2, 2).T.reshape(4))

    def test_single_wire_two_identities(self):
        vec = np.array([1.0, 2.0])
        res = mm.expand_vector(vec, [0], [0, 1, 2])
        assert np.allclose(res, np.repeat(vec, 4))

    def test_empty_original_wires_with_sequence(self):
        res = mm.expand_vector(np.array([3.0]), [], [0, 1])
        assert np.allclose(res, 3.0 * np.ones(4))

    def test_empty_original_wires_squeezes(self):
        res = mm.expand_vector(np.array([[4.0]]), [], [0])
        assert res.shape == (2,)
        assert np.allclose(res, 4.0 * np.ones(2))

    def test_qudit_order_four_single_wire(self):
        vec = np.arange(1.0, 5.0)
        res = mm.expand_vector(vec, [0], [0, 1])
        assert np.allclose(res, np.repeat(vec, 4))

    def test_qutrit_order_two_wires(self):
        vec = np.arange(1.0, 10.0)  # 9 = 3**2
        res = mm.expand_vector(vec, [0, 1], [0, 1, 2])
        assert res.shape == (27,)
        assert np.allclose(res, np.repeat(vec, 3))

    def test_preserves_complex_values(self):
        vec = np.array([1 + 1j, 2 - 1j])
        res = mm.expand_vector(vec, [0], [0, 1])
        assert np.allclose(res, np.array([1 + 1j, 1 + 1j, 2 - 1j, 2 - 1j]))

    def test_expansion_replicates_amplitude_block(self):
        rng = np.random.default_rng(7)
        vec = rng.standard_normal(4) + 1j * rng.standard_normal(4)
        vec = vec / np.linalg.norm(vec)
        res = mm.expand_vector(vec, [0, 1], [0, 1, 2, 3])
        assert res.shape == (16,)
        # each amplitude is replicated qudit_dim**D == 4 times
        assert np.isclose(np.linalg.norm(res), 2.0)
        reconstructed = res.reshape(4, 4)[:, 0]
        assert np.allclose(reconstructed, vec)

    def test_invalid_target_subsystem_raises(self):
        with pytest.raises(ValueError, match="Invalid target subsystems"):
            mm.expand_vector(np.array([1.0, 0.0]), [0], [1])

    def test_wrong_vector_length_raises(self):
        with pytest.raises(ValueError, match="Vector parameter must be of length"):
            mm.expand_vector(np.array([1.0, 0.0]), [0, 1], [0, 1, 2])


# ---------------------------------------------------------------------------
# convert_to_su2
# ---------------------------------------------------------------------------


class TestConvertToSU2:
    def test_unbatched_determinant_is_one(self):
        U = random_unitary(2, seed=1)
        res = mm.convert_to_su2(U)
        assert res.shape == (2, 2)
        assert np.isclose(np.linalg.det(res), 1.0 + 0.0j)

    def test_unbatched_equivalent_up_to_global_phase(self):
        U = random_unitary(2, seed=2)
        res = mm.convert_to_su2(U)
        ratio = np.trace(res @ np.conj(U).T) / 2.0
        assert np.isclose(np.abs(ratio), 1.0)
        assert np.allclose(res, ratio * U)

    def test_return_global_phase(self):
        U = random_unitary(2, seed=3)
        res, phase = mm.convert_to_su2(U, return_global_phase=True)
        expected_phase = np.angle(np.linalg.det(U)) / 2
        assert np.isclose(phase, expected_phase)
        assert np.allclose(res, U * np.exp(-1j * phase))

    def test_simple_diagonal_case(self):
        U = np.array([[1j, 0.0], [0.0, 1.0]])
        res, phase = mm.convert_to_su2(U, return_global_phase=True)
        assert np.isclose(phase, np.pi / 4)
        expected = np.diag([np.exp(1j * np.pi / 4), np.exp(-1j * np.pi / 4)])
        assert np.allclose(res, expected)

    def test_real_determinant_one_untouched(self):
        res = mm.convert_to_su2(I2.copy())
        assert np.allclose(res, I2)

    def test_non_unitary_matrix(self):
        U = np.array([[2.0, 0.0], [0.0, 0.5]])  # det == 1
        res = mm.convert_to_su2(U)
        assert np.allclose(res, U)
        assert np.isclose(np.linalg.det(res), 1.0)

    def test_integer_input_cast_to_complex(self):
        res = mm.convert_to_su2(np.eye(2, dtype=int))
        assert np.iscomplexobj(res)

    def test_batched_determinants(self):
        batch = np.stack(
            [random_unitary(2, seed=s) for s in range(4)]
        )
        res = mm.convert_to_su2(batch)
        assert res.shape == (4, 2, 2)
        for i in range(4):
            assert np.isclose(np.linalg.det(res[i]), 1.0 + 0.0j)

    def test_batched_global_phase_shape(self):
        batch = np.stack([random_unitary(2, seed=s) for s in range(3)])
        res, phase = mm.convert_to_su2(batch, return_global_phase=True)
        assert phase.shape == (3,)
        assert res.shape == (3, 2, 2)
        for i in range(3):
            expected = np.angle(np.linalg.det(batch[i])) / 2
            assert np.isclose(phase[i], expected)
            assert np.allclose(res[i], batch[i] * np.exp(-1j * expected))

    def test_single_element_batch(self):
        batch = I2.reshape(1, 2, 2)
        res, phase = mm.convert_to_su2(batch, return_global_phase=True)
        assert res.shape == (1, 2, 2)
        assert phase.shape == (1,)

    def test_unbatched_returns_array_not_tuple(self):
        res = mm.convert_to_su2(I2)
        assert isinstance(res, np.ndarray)


# ---------------------------------------------------------------------------
# convert_to_su4
# ---------------------------------------------------------------------------


class TestConvertToSU4:
    def test_unbatched_determinant_is_one(self):
        U = random_unitary(4, seed=11)
        res = mm.convert_to_su4(U)
        assert res.shape == (4, 4)
        assert np.isclose(np.linalg.det(res), 1.0 + 0.0j)

    def test_unbatched_equivalent_up_to_global_phase(self):
        U = random_unitary(4, seed=12)
        res = mm.convert_to_su4(U)
        ratio = np.trace(res @ np.conj(U).T) / 4.0
        assert np.isclose(np.abs(ratio), 1.0)
        assert np.allclose(res, ratio * U)

    def test_return_global_phase(self):
        U = random_unitary(4, seed=13)
        res, phase = mm.convert_to_su4(U, return_global_phase=True)
        expected_phase = np.angle(np.linalg.det(U)) / 4
        assert np.isclose(phase, expected_phase)
        assert np.allclose(res, U * np.exp(-1j * phase))

    def test_simple_diagonal_case(self):
        U = np.array([[1j, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=complex)
        res, phase = mm.convert_to_su4(U, return_global_phase=True)
        assert np.isclose(phase, np.pi / 8)
        assert np.isclose(np.linalg.det(res), 1.0 + 0.0j)

    def test_identity_untouched(self):
        res = mm.convert_to_su4(np.eye(4, dtype=complex))
        assert np.allclose(res, np.eye(4))

    def test_batched_determinants(self):
        batch = np.stack([random_unitary(4, seed=s) for s in range(3)])
        res = mm.convert_to_su4(batch)
        assert res.shape == (3, 4, 4)
        for i in range(3):
            assert np.isclose(np.linalg.det(res[i]), 1.0 + 0.0j)

    def test_batched_global_phase(self):
        batch = np.stack([random_unitary(4, seed=s) for s in range(3)])
        res, phase = mm.convert_to_su4(batch, return_global_phase=True)
        assert phase.shape == (3,)
        for i in range(3):
            expected = np.angle(np.linalg.det(batch[i])) / 4
            assert np.isclose(phase[i], expected)
            assert np.allclose(res[i], batch[i] * np.exp(-1j * expected))

    def test_zero_determinant_does_not_raise(self):
        U = np.zeros((4, 4), dtype=complex)
        U[0, 0] = 1.0
        res = mm.convert_to_su4(U)
        assert res.shape == (4, 4)


# ---------------------------------------------------------------------------
# integration / interface coverage
# ---------------------------------------------------------------------------


class TestInterfacesAndIntegration:
    def test_autograd_interface_preserved(self):
        pnp = pytest.importorskip("pennylane.numpy")
        mat = pnp.array([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        res = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1])
        assert math.get_interface(res) == "autograd"
        assert math.shape(res) == (4, 4)
        assert np.allclose(np.asarray(res), np.kron(np.asarray(mat), I2))

    def test_expand_matrix_of_operator_matches_qp_expand(self):
        op = qp.PauliX(0)
        mat = qp.matrix(op)
        expanded = mm.expand_matrix(mat, wires=op.wires, wire_order=[0, 1])
        assert np.allclose(expanded, np.kron(X, I2))

    def test_expand_then_permute_round_trip(self):
        rng = np.random.default_rng(21)
        mat = rng.standard_normal((2, 2))
        expanded = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1])
        back = mm.expand_matrix(expanded, wires=[0, 1], wire_order=[0, 1])
        assert np.allclose(back, expanded)

    def test_convert_to_su2_output_is_unitary(self):
        U = random_unitary(2, seed=31)
        res = mm.convert_to_su2(U)
        assert np.allclose(res @ np.conj(res).T, np.eye(2))

    def test_convert_to_su4_output_is_unitary(self):
        U = random_unitary(4, seed=32)
        res = mm.convert_to_su4(U)
        assert np.allclose(res @ np.conj(res).T, np.eye(4))
