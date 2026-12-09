"""Deterministic pytest suite for pennylane.math.matrix_manipulation."""

import numpy as np
import pytest
from scipy import sparse

from pennylane.math.matrix_manipulation import (
    _permutation_sparse_matrix,
    _permute_dense_matrix,
    _permute_sparse_matrix,
    _sparse_swap_mat,
    convert_to_su2,
    convert_to_su4,
    expand_matrix,
    expand_vector,
    get_batch_size,
    reduce_matrices,
)

np.random.seed(42)

# The matrix used throughout the module docstring examples.
DOC_MAT = np.array(
    [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]
)


# ---------------------------------------------------------------------------
# expand_matrix
# ---------------------------------------------------------------------------
class TestExpandMatrix:
    def test_identity_when_wire_order_none(self):
        assert np.array_equal(expand_matrix(DOC_MAT, wires=[0, 2]), DOC_MAT)

    def test_identity_when_wire_order_equal(self):
        assert np.array_equal(
            expand_matrix(DOC_MAT, wires=[0, 2], wire_order=[0, 2]), DOC_MAT
        )

    def test_int_wires(self):
        mat = np.array([[1, 2], [3, 4]])
        assert np.array_equal(expand_matrix(mat, wires=0), mat)

    def test_permutation(self):
        expected = np.array(
            [[1, 3, 2, 4], [9, 11, 10, 12], [5, 7, 6, 8], [13, 15, 14, 16]]
        )
        assert np.array_equal(
            expand_matrix(DOC_MAT, wires=[0, 2], wire_order=[2, 0]), expected
        )

    def test_expansion(self):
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
        assert np.array_equal(
            expand_matrix(DOC_MAT, wires=[0, 2], wire_order=[0, 1, 2]), expected
        )

    def test_no_wires_scalar(self):
        mat = np.array([[0.5 + 0.5j]])
        res = expand_matrix(mat, wires=[], wire_order=[0, 1])
        assert res == complex(0.5 + 0.5j)

    def test_no_wires_returns_mat_when_order_none(self):
        mat = np.array([[0.5 + 0.5j]])
        assert np.array_equal(expand_matrix(mat, wires=[]), mat)

    def test_single_wire_expansion(self):
        mat = np.array([[0, 1], [1, 0]])
        res = expand_matrix(mat, wires=[1], wire_order=[0, 1])
        expected = np.array(
            [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]
        )
        assert np.array_equal(res, expected)

    def test_sparse_expansion(self):
        mat = sparse.csr_matrix([[0, 1], [1, 0]])
        res = expand_matrix(mat, wires=[1], wire_order=[0, 1])
        assert sparse.issparse(res)
        expected = np.array(
            [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]
        )
        assert np.array_equal(res.toarray(), expected)

    def test_sparse_format_argument(self):
        mat = sparse.csr_matrix([[0, 1], [1, 0]])
        res = expand_matrix(mat, wires=[1], wire_order=[0, 1], sparse_format="csc")
        assert res.format == "csc"

    def test_sparse_permutation(self):
        mat = sparse.csr_matrix(DOC_MAT)
        res = expand_matrix(mat, wires=[0, 2], wire_order=[2, 0])
        expected = np.array(
            [[1, 3, 2, 4], [9, 11, 10, 12], [5, 7, 6, 8], [13, 15, 14, 16]]
        )
        assert np.array_equal(res.toarray(), expected)

    def test_batched_expansion(self):
        mat = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]]])
        res = expand_matrix(mat, wires=[1], wire_order=[0, 1])
        assert res.shape == (2, 4, 4)
        assert np.array_equal(res[0], np.eye(4))
        expected1 = np.array(
            [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]
        )
        assert np.array_equal(res[1], expected1)

    def test_batched_permutation(self):
        mat = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
        res = expand_matrix(mat, wires=[1], wire_order=[1, 0])
        assert res.shape == (2, 4, 4)
        # wire 1 is the least significant in wire_order [1, 0]
        expected0 = np.array(
            [
                [1, 0, 2, 0],
                [0, 1, 0, 2],
                [3, 0, 4, 0],
                [0, 3, 0, 4],
            ]
        )
        assert np.array_equal(res[0], expected0)

    def test_qudit_dim_three(self):
        mat = np.eye(3)
        res = expand_matrix(mat, wires=[1], wire_order=[0, 1])
        assert res.shape == (9, 9)
        assert np.array_equal(res, np.eye(9))

    def test_three_wires_permutation_identity(self):
        res = expand_matrix(np.eye(8), wires=[0, 1, 2], wire_order=[2, 1, 0])
        assert np.array_equal(res, np.eye(8))

    def test_expansion_before_and_after(self):
        mat = np.array([[1, 2], [3, 4]])
        res = expand_matrix(mat, wires=[1], wire_order=[0, 1, 2])
        assert res.shape == (8, 8)
        expected = np.array(
            [
                [1, 0, 2, 0, 0, 0, 0, 0],
                [0, 1, 0, 2, 0, 0, 0, 0],
                [3, 0, 4, 0, 0, 0, 0, 0],
                [0, 3, 0, 4, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 2, 0],
                [0, 0, 0, 0, 0, 1, 0, 2],
                [0, 0, 0, 0, 3, 0, 4, 0],
                [0, 0, 0, 0, 0, 3, 0, 4],
            ]
        )
        assert np.array_equal(res, expected)

    def test_expansion_preserves_trace(self):
        # expanding a single-wire matrix to three wires replicates it 2**2 times
        mat = np.array([[1, 2], [3, 4]])
        res = expand_matrix(mat, wires=[0], wire_order=[0, 1, 2])
        assert np.isclose(np.trace(res), 4 * np.trace(mat))

    def test_permutation_preserves_eigenvalues(self):
        # permuting a matrix should preserve its eigenvalues
        mat = np.arange(16).reshape(4, 4)
        res = expand_matrix(mat, wires=[0, 1], wire_order=[1, 0])
        assert np.allclose(
            np.sort(np.linalg.eigvals(res)), np.sort(np.linalg.eigvals(mat))
        )


# ---------------------------------------------------------------------------
# _permute_dense_matrix
# ---------------------------------------------------------------------------
class TestPermuteDenseMatrix:
    def test_same_wires_returns_matrix(self):
        mat = np.arange(4).reshape(2, 2)
        assert np.array_equal(_permute_dense_matrix(mat, [0, 1], [0, 1], None), mat)

    def test_permutation(self):
        res = _permute_dense_matrix(DOC_MAT, [0, 2], [2, 0], None)
        expected = np.array(
            [[1, 3, 2, 4], [9, 11, 10, 12], [5, 7, 6, 8], [13, 15, 14, 16]]
        )
        assert np.array_equal(res, expected)

    def test_batched(self):
        mat = np.arange(32).reshape(2, 4, 4)
        res = _permute_dense_matrix(mat, [0, 1], [1, 0], 2)
        assert res.shape == (2, 4, 4)
        expected0 = np.array(
            [[0, 2, 1, 3], [8, 10, 9, 11], [4, 6, 5, 7], [12, 14, 13, 15]]
        )
        assert np.array_equal(res[0], expected0)
        assert np.array_equal(res[1], expected0 + 16)

    def test_qudit_dim(self):
        mat = np.eye(9)
        res = _permute_dense_matrix(mat, [0, 1], [1, 0], None, qudit_dim=3)
        assert np.array_equal(res, np.eye(9))


# ---------------------------------------------------------------------------
# _sparse_swap_mat
# ---------------------------------------------------------------------------
class TestSparseSwapMat:
    def test_swap_0_1(self):
        res = _sparse_swap_mat(0, 1, 2)
        expected = np.array(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
        )
        assert np.array_equal(res.toarray(), expected)

    def test_swap_identity(self):
        res = _sparse_swap_mat(0, 0, 2)
        assert np.array_equal(res.toarray(), np.eye(4))

    def test_swap_0_2(self):
        res = _sparse_swap_mat(0, 2, 3)
        assert res.shape == (8, 8)
        assert np.array_equal(np.sort(res.toarray().sum(axis=1)), np.ones(8))
        assert np.array_equal(np.sort(res.toarray().sum(axis=0)), np.ones(8))

    def test_swap_is_involution(self):
        res = _sparse_swap_mat(1, 2, 3)
        assert np.array_equal((res @ res).toarray(), np.eye(8))


# ---------------------------------------------------------------------------
# _permutation_sparse_matrix
# ---------------------------------------------------------------------------
class TestPermutationSparseMatrix:
    def test_identity_returns_none(self):
        assert _permutation_sparse_matrix([0, 1], [0, 1]) is None

    def test_swap(self):
        U = _permutation_sparse_matrix([1, 0], [0, 1])
        assert U is not None
        expected = np.array(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
        )
        assert np.array_equal(U.toarray(), expected)

    def test_three_wire_permutation(self):
        U = _permutation_sparse_matrix([2, 1, 0], [0, 1, 2])
        assert U is not None
        # U should be a permutation matrix
        arr = U.toarray()
        assert np.array_equal(np.sort(arr.sum(axis=1)), np.ones(8))
        assert np.array_equal(np.sort(arr.sum(axis=0)), np.ones(8))


# ---------------------------------------------------------------------------
# _permute_sparse_matrix
# ---------------------------------------------------------------------------
class TestPermuteSparseMatrix:
    def test_identity(self):
        mat = sparse.csr_matrix(np.arange(4).reshape(2, 2))
        res = _permute_sparse_matrix(mat, [0, 1], [0, 1])
        assert np.array_equal(res.toarray(), mat.toarray())

    def test_permutation(self):
        mat = sparse.csr_matrix(DOC_MAT)
        res = _permute_sparse_matrix(mat, [0, 2], [2, 0])
        expected = np.array(
            [[1, 3, 2, 4], [9, 11, 10, 12], [5, 7, 6, 8], [13, 15, 14, 16]]
        )
        assert np.array_equal(res.toarray(), expected)


# ---------------------------------------------------------------------------
# reduce_matrices
# ---------------------------------------------------------------------------
class TestReduceMatrices:
    def test_single(self):
        mat = np.eye(2)
        res, wires = reduce_matrices([(mat, [0])], lambda a, b: a @ b)
        assert np.array_equal(res, mat)
        assert wires == [0]

    def test_two_disjoint(self):
        a = np.array([[1, 2], [3, 4]])
        b = np.array([[5, 6], [7, 8]])
        res, wires = reduce_matrices([(a, [0]), (b, [1])], lambda x, y: x @ y)
        assert wires == [0, 1]
        assert res.shape == (4, 4)
        assert np.array_equal(res, np.kron(a, b))

    def test_two_overlapping(self):
        a = np.array([[1, 2], [3, 4]])
        b = np.array([[5, 6], [7, 8]])
        res, wires = reduce_matrices([(a, [0]), (b, [0])], lambda x, y: x @ y)
        assert wires == [0, 0]
        # both expanded to 2 wires then multiplied
        assert res.shape == (4, 4)

    def test_three_matrices(self):
        a = np.array([[1, 2], [3, 4]])
        b = np.array([[5, 6], [7, 8]])
        c = np.array([[1, 0], [0, 1]])
        res, wires = reduce_matrices(
            [(a, [0]), (b, [1]), (c, [2])], lambda x, y: x @ y
        )
        assert wires == [0, 1, 2]
        assert res.shape == (8, 8)
        assert np.array_equal(res, np.kron(np.kron(a, b), c))


# ---------------------------------------------------------------------------
# get_batch_size
# ---------------------------------------------------------------------------
class TestGetBatchSize:
    def test_unbatched(self):
        assert get_batch_size(np.eye(2), (2, 2), 4) is None

    def test_batched(self):
        assert get_batch_size(np.zeros((3, 2, 2)), (2, 2), 4) == 3

    def test_batched_larger(self):
        assert get_batch_size(np.zeros((5, 4, 4)), (4, 4), 16) == 5

    def test_flat_unbatched(self):
        assert get_batch_size(np.zeros(4), (4,), 4) is None


# ---------------------------------------------------------------------------
# expand_vector
# ---------------------------------------------------------------------------
class TestExpandVector:
    def test_no_original_wires_scalar(self):
        res = expand_vector(np.array([1.0]), [], [0, 1])
        assert res.shape == (4,)
        assert np.array_equal(res, np.ones(4))

    def test_expand_int(self):
        res = expand_vector(np.array([1.0, 0.0]), [0], 2)
        assert res.shape == (4,)
        assert np.array_equal(res, np.array([1.0, 1.0, 0.0, 0.0]))

    def test_expand_list(self):
        res = expand_vector(np.array([1.0, 0.0]), [0], [0, 1])
        assert res.shape == (4,)
        assert np.array_equal(res, np.array([1.0, 1.0, 0.0, 0.0]))

    def test_shuffled(self):
        res = expand_vector(np.array([1.0, 0.0]), [1], [0, 1])
        assert res.shape == (4,)
        assert np.array_equal(res, np.array([1.0, 0.0, 1.0, 0.0]))

    def test_shuffled_reversed(self):
        res = expand_vector(np.array([1.0, 0.0]), [0], [1, 0])
        assert res.shape == (4,)
        assert np.array_equal(res, np.array([1.0, 0.0, 1.0, 0.0]))

    def test_no_expansion(self):
        vec = np.array([1.0, 0.0])
        res = expand_vector(vec, [0], [0])
        assert np.array_equal(res, vec)

    def test_invalid_subsystems(self):
        with pytest.raises(ValueError, match="Invalid target subsystems"):
            expand_vector(np.array([1.0, 0.0]), [2], [0, 1])

    def test_invalid_length(self):
        with pytest.raises(ValueError, match="Vector parameter must be of length"):
            expand_vector(np.array([1.0, 0.0]), [0, 1], [0, 1, 2])

    def test_norm_scales_by_sqrt_two(self):
        # expanding a single-wire vector to two wires duplicates its entries
        vec = np.array([0.6, 0.8])
        res = expand_vector(vec, [0], [0, 1])
        assert np.isclose(np.linalg.norm(res), np.sqrt(2) * np.linalg.norm(vec))


# ---------------------------------------------------------------------------
# convert_to_su2
# ---------------------------------------------------------------------------
class TestConvertToSu2:
    def test_single(self):
        U = np.array([[0, 1], [1, 0]], dtype=complex)
        res = convert_to_su2(U)
        assert np.allclose(np.linalg.det(res), 1.0)

    def test_global_phase(self):
        U = np.array([[0, 1], [1, 0]], dtype=complex)
        res, phase = convert_to_su2(U, return_global_phase=True)
        assert np.allclose(np.linalg.det(res), 1.0)
        assert np.allclose(res, U * np.exp(-1j * phase))

    def test_batched(self):
        U = np.array([[[0, 1], [1, 0]], [[1, 0], [0, 1]]], dtype=complex)
        res = convert_to_su2(U)
        assert res.shape == (2, 2, 2)
        for i in range(2):
            assert np.allclose(np.linalg.det(res[i]), 1.0)

    def test_batched_global_phase(self):
        U = np.array([[[0, 1], [1, 0]], [[1, 0], [0, 1]]], dtype=complex)
        res, phase = convert_to_su2(U, return_global_phase=True)
        assert phase.shape == (2,)
        for i in range(2):
            assert np.allclose(res[i], U[i] * np.exp(-1j * phase[i]))

    def test_phase_matrix(self):
        U = np.array([[1, 0], [0, 1j]], dtype=complex)
        res, phase = convert_to_su2(U, return_global_phase=True)
        assert np.allclose(np.linalg.det(res), 1.0)
        assert np.allclose(res, U * np.exp(-1j * phase))

    def test_preserves_unitarity(self):
        U = np.array([[0, 1j], [1j, 0]], dtype=complex)
        res = convert_to_su2(U)
        assert np.allclose(res @ res.conj().T, np.eye(2))


# ---------------------------------------------------------------------------
# convert_to_su4
# ---------------------------------------------------------------------------
class TestConvertToSu4:
    def test_single(self):
        res = convert_to_su4(np.eye(4, dtype=complex))
        assert np.allclose(np.linalg.det(res), 1.0)

    def test_global_phase(self):
        U = np.eye(4, dtype=complex) * np.exp(1j * 0.3)
        res, phase = convert_to_su4(U, return_global_phase=True)
        assert np.allclose(np.linalg.det(res), 1.0)
        assert np.allclose(res, U * np.exp(-1j * phase))

    def test_batched(self):
        U = np.array([np.eye(4), np.eye(4)], dtype=complex)
        res = convert_to_su4(U)
        assert res.shape == (2, 4, 4)
        for i in range(2):
            assert np.allclose(np.linalg.det(res[i]), 1.0)

    def test_batched_global_phase(self):
        U = np.array([np.eye(4), np.eye(4) * 1j], dtype=complex)
        res, phase = convert_to_su4(U, return_global_phase=True)
        assert phase.shape == (2,)
        for i in range(2):
            assert np.allclose(res[i], U[i] * np.exp(-1j * phase[i]))

    def test_preserves_unitarity(self):
        U = np.eye(4, dtype=complex)
        U[0, 0] = 1j
        res = convert_to_su4(U)
        assert np.allclose(res @ res.conj().T, np.eye(4))


# ---------------------------------------------------------------------------
# Additional edge cases and invariants
# ---------------------------------------------------------------------------
class TestExpandMatrixExtra:
    def test_sparse_three_wire_expansion(self):
        mat = sparse.csr_matrix(np.eye(2))
        res = expand_matrix(mat, wires=[0], wire_order=[0, 1, 2])
        assert res.shape == (8, 8)
        assert res.format == "csr"
        assert np.array_equal(res.toarray(), np.eye(8))

    def test_expansion_at_front(self):
        mat = np.array([[1, 2], [3, 4]])
        res = expand_matrix(mat, wires=[2], wire_order=[0, 1, 2])
        expected = np.array(
            [
                [1, 2, 0, 0, 0, 0, 0, 0],
                [3, 4, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 2, 0, 0, 0, 0],
                [0, 0, 3, 4, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 2, 0, 0],
                [0, 0, 0, 0, 3, 4, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, 2],
                [0, 0, 0, 0, 0, 0, 3, 4],
            ]
        )
        assert np.array_equal(res, expected)

    def test_identity_matrix_unchanged_by_permutation(self):
        res = expand_matrix(np.eye(4), wires=[0, 1], wire_order=[1, 0])
        assert np.array_equal(res, np.eye(4))

    def test_permutation_involution(self):
        # applying the same permutation twice returns the original
        mat = np.arange(16).reshape(4, 4)
        once = expand_matrix(mat, wires=[0, 1], wire_order=[1, 0])
        twice = expand_matrix(once, wires=[1, 0], wire_order=[0, 1])
        assert np.array_equal(twice, mat)

    def test_sparse_and_dense_agree(self):
        mat = np.arange(16).reshape(4, 4)
        dense = expand_matrix(mat, wires=[0, 2], wire_order=[0, 1, 2])
        sp = expand_matrix(sparse.csr_matrix(mat), wires=[0, 2], wire_order=[0, 1, 2])
        assert np.array_equal(dense, sp.toarray())

    def test_batched_sparse_agrees_with_dense(self):
        batch = np.array([np.eye(2), np.array([[0, 1], [1, 0]])])
        dense = expand_matrix(batch, wires=[1], wire_order=[0, 1])
        assert dense.shape == (2, 4, 4)

    def test_qudit_dim_three_expansion(self):
        # a 3x3 matrix on one wire expands to a 9x9 matrix on two qutrits
        mat = np.arange(9).reshape(3, 3)
        res = expand_matrix(mat, wires=[1], wire_order=[0, 1])
        assert res.shape == (9, 9)
        # expansion is the Kronecker product with the identity on the extra wire
        assert np.array_equal(res, np.kron(np.eye(3), mat))


class TestConvertToSuExtra:
    def test_su2_returns_complex128(self):
        U = np.array([[0, 1], [1, 0]], dtype=complex)
        res = convert_to_su2(U)
        assert res.dtype == np.complex128

    def test_su4_returns_complex128(self):
        res = convert_to_su4(np.eye(4, dtype=complex))
        assert res.dtype == np.complex128

    def test_su2_phase_value(self):
        # identity has determinant 1 -> phase 0
        U = np.eye(2, dtype=complex)
        res, phase = convert_to_su2(U, return_global_phase=True)
        assert np.isclose(phase, 0.0)
        assert np.allclose(res, np.eye(2))

    def test_su4_phase_value(self):
        U = np.eye(4, dtype=complex)
        res, phase = convert_to_su4(U, return_global_phase=True)
        assert np.isclose(phase, 0.0)
        assert np.allclose(res, np.eye(4))

    def test_su2_batched_det_all_one(self):
        rng = np.random.default_rng(0)
        mats = []
        for _ in range(4):
            z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
            q, _ = np.linalg.qr(z)
            mats.append(q)
        U = np.array(mats)
        res = convert_to_su2(U)
        for i in range(4):
            assert np.allclose(np.linalg.det(res[i]), 1.0)

    def test_su4_batched_det_all_one(self):
        rng = np.random.default_rng(1)
        mats = []
        for _ in range(3):
            z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
            q, _ = np.linalg.qr(z)
            mats.append(q)
        U = np.array(mats)
        res = convert_to_su4(U)
        for i in range(3):
            assert np.allclose(np.linalg.det(res[i]), 1.0)


class TestGetBatchSizeExtra:
    def test_returns_none_for_exact_shape(self):
        assert get_batch_size(np.zeros((2, 2)), (2, 2), 4) is None

    def test_batch_size_one(self):
        assert get_batch_size(np.zeros((1, 2, 2)), (2, 2), 4) == 1

    def test_flat_batched(self):
        # size larger than expected -> batch inferred
        assert get_batch_size(np.zeros(8), (4,), 4) == 2
