"""Comprehensive deterministic pytest suite for
``pennylane.math.matrix_manipulation``.

All symbols are imported from the installed package (never from the local
``target_source_readonly`` copy). Tests are self-contained and fast.
"""

import numpy as np
import pytest
import scipy.sparse as sp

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

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


# =====================================================================
# expand_matrix
# =====================================================================
class TestExpandMatrix:
    def test_default_wire_order_returns_same_object(self):
        m = np.arange(4).reshape(2, 2)
        assert expand_matrix(m, wires=[0]) is m

    def test_none_wire_order_returns_same_object(self):
        m = X.copy()
        assert expand_matrix(m, wires=[0], wire_order=None) is m

    def test_equal_wire_order_returns_same_values(self):
        m = np.arange(16).reshape(4, 4)
        assert np.array_equal(expand_matrix(m, wires=[0, 2], wire_order=[0, 2]), m)

    def test_int_wire_is_normalised(self):
        assert np.allclose(expand_matrix(X, wires=0, wire_order=[0]), X)

    def test_tuple_wires_accepted(self):
        res = expand_matrix(X, wires=(1,), wire_order=(0, 1))
        assert np.allclose(res, np.kron(I2, X))

    def test_permutation_matches_docstring(self):
        matrix = np.arange(1, 17).reshape(4, 4)
        res = expand_matrix(matrix, wires=[0, 2], wire_order=[2, 0])
        expected = np.array(
            [[1, 3, 2, 4], [9, 11, 10, 12], [5, 7, 6, 8], [13, 15, 14, 16]]
        )
        assert np.array_equal(res, expected)

    def test_expansion_matches_docstring(self):
        matrix = np.arange(1, 17).reshape(4, 4)
        res = expand_matrix(matrix, wires=[0, 2], wire_order=[0, 1, 2])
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
        assert np.array_equal(res, expected)

    def test_no_wires_scalar_returns_complex(self):
        res = expand_matrix(np.array([[2.0 + 0j]]), wires=[], wire_order=[0])
        assert isinstance(res, complex)
        assert res == 2.0 + 0j

    def test_expand_single_qubit_to_two(self):
        res = expand_matrix(X, wires=[0], wire_order=[0, 1])
        assert np.allclose(res, np.kron(X, I2))

    def test_expand_single_qubit_on_third_wire(self):
        res = expand_matrix(Z, wires=[2], wire_order=[0, 1, 2])
        assert np.allclose(res, np.kron(np.kron(I2, I2), Z))

    def test_permutation_of_two_qubit_operator(self):
        res = expand_matrix(np.kron(X, Z), wires=[0, 1], wire_order=[1, 0])
        assert np.allclose(res, np.kron(Z, X))

    def test_expansion_preserves_unitarity(self):
        res = expand_matrix(H, wires=[1], wire_order=[0, 1, 2])
        assert res.shape == (8, 8)
        assert np.allclose(res @ res.conj().T, np.eye(8))

    def test_sparse_input(self):
        mat = sp.csr_matrix([[0, 1], [1, 0]])
        res = expand_matrix(mat, wires=[1], wire_order=[0, 1])
        assert sp.issparse(res)
        expected = np.array(
            [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=float
        )
        assert np.allclose(res.toarray(), expected)

    def test_sparse_default_format_is_csr(self):
        mat = sp.csr_matrix([[0, 1], [1, 0]])
        res = expand_matrix(mat, wires=[1], wire_order=[0, 1])
        assert res.format == "csr"

    def test_sparse_format_kwarg(self):
        mat = sp.csr_matrix([[0, 1], [1, 0]])
        res = expand_matrix(mat, wires=[1], wire_order=[0, 1], sparse_format="csc")
        assert res.format == "csc"

    def test_sparse_same_wire_order_returns_input(self):
        mat = sp.csr_matrix([[0, 1], [1, 0]])
        assert expand_matrix(mat, wires=[0], wire_order=[0]) is mat

    def test_batched_dense(self):
        mat = np.stack([X, Z])
        res = expand_matrix(mat, wires=[0], wire_order=[0, 1])
        assert res.shape == (2, 4, 4)
        assert np.allclose(res[0], np.kron(X, I2))
        assert np.allclose(res[1], np.kron(Z, I2))

    def test_batched_dense_permuted(self):
        mat = np.stack([np.kron(X, Z), np.kron(Z, X)])
        res = expand_matrix(mat, wires=[0, 1], wire_order=[1, 0])
        assert res.shape == (2, 4, 4)
        assert np.allclose(res[0], np.kron(Z, X))
        assert np.allclose(res[1], np.kron(X, Z))

    def test_qudit_dim_inference_two_qutrits(self):
        mat = np.eye(9)
        res = expand_matrix(mat, wires=[0, 1], wire_order=[0, 1, 2])
        assert res.shape == (27, 27)

    def test_qudit_dim_inference_qutrit(self):
        mat = np.eye(3)
        res = expand_matrix(mat, wires=[0], wire_order=[0, 1])
        assert res.shape == (9, 9)

    def test_wire_order_superset_noncontiguous(self):
        mat = np.arange(16).reshape(4, 4)
        res = expand_matrix(mat, wires=[3, 0], wire_order=[0, 1, 2, 3])
        assert res.shape == (16, 16)

    def test_expansion_agrees_with_kron_for_identity_fill(self):
        # A single-qubit op expanded into a 3-wire register equals the
        # explicit tensor product with identities.
        res = expand_matrix(Y, wires=[1], wire_order=[0, 1, 2])
        assert np.allclose(res, np.kron(np.kron(I2, Y), I2))


# =====================================================================
# sparse helpers
# =====================================================================
class TestSparseSwapMat:
    def test_shape_and_type(self):
        s = _sparse_swap_mat(0, 1, 2)
        assert sp.issparse(s)
        assert s.shape == (4, 4)

    def test_swap_acts_correctly(self):
        s = _sparse_swap_mat(0, 1, 2)
        vec = np.array([1, 2, 3, 4])
        assert np.allclose(s @ vec, np.array([1, 3, 2, 4]))

    def test_is_permutation_matrix(self):
        s = _sparse_swap_mat(0, 1, 2).toarray()
        assert np.allclose(s.sum(axis=0), 1)
        assert np.allclose(s.sum(axis=1), 1)
        assert set(np.unique(s)) <= {0, 1}

    def test_identical_indices_is_identity(self):
        assert np.allclose(_sparse_swap_mat(1, 1, 2).toarray(), np.eye(4))

    def test_swap_of_three_wire_system(self):
        s = _sparse_swap_mat(0, 2, 3)
        vec = np.arange(8)
        assert np.allclose(s @ vec, np.array([0, 4, 2, 6, 1, 5, 3, 7]))

    def test_involution(self):
        s = _sparse_swap_mat(0, 1, 3)
        assert np.allclose((s @ s).toarray(), np.eye(8))


class TestPermutationSparseMatrix:
    def test_none_when_already_ordered(self):
        assert _permutation_sparse_matrix([0, 1], [0, 1]) is None

    def test_returns_permutation(self):
        u = _permutation_sparse_matrix([1, 0], [0, 1])
        assert u.shape == (4, 4)
        vec = np.array([1, 2, 3, 4])
        assert np.allclose(u @ vec, np.array([1, 3, 2, 4]))

    def test_is_orthogonal(self):
        u = _permutation_sparse_matrix([2, 0, 1], [0, 1, 2])
        assert np.allclose((u.T @ u).toarray(), np.eye(8))

    def test_input_lists_are_mutated_in_place(self):
        wires = [1, 0]
        _permutation_sparse_matrix(wires, [0, 1])
        assert wires == [0, 1]


class TestPermuteSparseMatrix:
    def test_no_permutation_returns_same(self):
        mat = sp.csr_matrix(np.arange(16).reshape(4, 4))
        res = _permute_sparse_matrix(mat, [0, 1], [0, 1])
        assert np.allclose(res.toarray(), mat.toarray())

    def test_permutes_like_dense(self):
        mat = np.arange(16).reshape(4, 4)
        res = _permute_sparse_matrix(sp.csr_matrix(mat), [1, 0], [0, 1])
        expected = _permute_dense_matrix(mat, [1, 0], [0, 1], None)
        assert np.allclose(res.toarray(), expected)


class TestPermuteDenseMatrix:
    def test_identity_when_equal(self):
        mat = np.arange(4).reshape(2, 2)
        res = _permute_dense_matrix(mat, [0, 1], [0, 1], None)
        assert np.array_equal(res, mat)

    def test_permutes_two_qubit(self):
        mat = np.arange(16).reshape(4, 4)
        res = _permute_dense_matrix(mat, [1, 0], [0, 1], None)
        expected = np.array(
            [[0, 2, 1, 3], [8, 10, 9, 11], [4, 6, 5, 7], [12, 14, 13, 15]]
        )
        assert np.array_equal(res, expected)

    def test_batch_dim_preserved(self):
        mat = np.stack([np.arange(16).reshape(4, 4)] * 2)
        res = _permute_dense_matrix(mat, [1, 0], [0, 1], batch_dim=2)
        assert res.shape == (2, 4, 4)
        assert np.array_equal(res[0], res[1])


# =====================================================================
# reduce_matrices
# =====================================================================
class TestReduceMatrices:
    def test_reduce_kron_matches_explicit_expansion(self):
        gen = [(X, [0]), (Z, [1])]
        res, wires = reduce_matrices(gen, np.kron)
        assert wires == [0, 1]
        m1 = expand_matrix(X, [0], wire_order=[0, 1])
        m2 = expand_matrix(Z, [1], wire_order=[0, 1])
        assert np.allclose(res, np.kron(m1, m2))

    def test_reduce_matmul_same_wire(self):
        gen = [(X, [0]), (X, [0])]
        res, wires = reduce_matrices(gen, np.matmul)
        assert wires == [0, 0]
        assert np.allclose(res, np.eye(4))

    def test_single_element_generator(self):
        res, wires = reduce_matrices([(X, [0])], np.matmul)
        assert wires == [0]
        assert np.allclose(res, X)


# =====================================================================
# get_batch_size
# =====================================================================
class TestGetBatchSize:
    def test_not_batched_exact_shape(self):
        assert get_batch_size(np.zeros((2, 2)), (2, 2), 4) is None

    def test_batched_by_ndim(self):
        assert get_batch_size(np.zeros((3, 2, 2)), (2, 2), 4) == 3

    def test_batched_by_size(self):
        assert get_batch_size(np.zeros((2, 4)), (2, 2), 4) == 2

    def test_smaller_than_expected_is_none(self):
        assert get_batch_size(np.zeros((2, 1)), (2, 2), 4) is None

    def test_larger_expected_size(self):
        assert get_batch_size(np.zeros((5, 4, 4)), (4, 4), 16) == 5


# =====================================================================
# expand_vector
# =====================================================================
class TestExpandVector:
    def test_qubit_expansion_tiles_with_ones(self):
        # Expanding a 2-dim vector over a new wire multiplies it by ones(2).
        res = expand_vector(np.array([1, 0]), [0], [0, 1])
        assert np.allclose(res, np.array([1, 1, 0, 0]))

    def test_int_expanded_wires(self):
        res = expand_vector(np.array([1, 0]), [0], 2)
        assert np.allclose(res, np.array([1, 1, 0, 0]))

    def test_two_wire_expansion(self):
        res = expand_vector(np.array([1, 2, 3, 4]), [0, 1], [0, 1, 2])
        assert np.allclose(res, np.array([1, 1, 2, 2, 3, 3, 4, 4]))

    def test_shuffle_wires(self):
        res = expand_vector(np.array([1, 2, 3, 4]), [0, 1], [1, 0])
        assert np.allclose(res, np.array([1, 3, 2, 4]))

    def test_empty_original_wires(self):
        res = expand_vector(np.array([2.0]), [], [0, 1])
        assert np.allclose(res, 2.0 * np.ones(4))

    def test_output_length(self):
        res = expand_vector(np.array([1.0, 0.0]), [0], [0, 1, 2])
        assert res.shape == (8,)

    def test_invalid_subsystems_raises(self):
        with pytest.raises(ValueError, match="Invalid target subsystems"):
            expand_vector(np.array([1, 0]), [1], [0])

    def test_wrong_length_raises(self):
        with pytest.raises(ValueError, match="Vector parameter must be of length"):
            expand_vector(np.array([1, 0, 0]), [0, 1], [0, 1, 2])


# =====================================================================
# convert_to_su2 / convert_to_su4
# =====================================================================
class TestConvertToSu2:
    def test_identity_unchanged(self):
        assert np.allclose(convert_to_su2(np.eye(2, dtype=complex)), np.eye(2))

    def test_determinant_is_one(self):
        for u in (1j * X, np.exp(0.9j) * H, 1j * Y):
            assert np.allclose(np.linalg.det(convert_to_su2(u)), 1)

    def test_return_global_phase_reconstructs_input(self):
        u = 1j * X
        res, phase = convert_to_su2(u, return_global_phase=True)
        assert np.allclose(np.linalg.det(res), 1)
        assert np.allclose(u, np.exp(1j * phase) * res)

    def test_global_phase_scalar_for_non_batched(self):
        u = np.exp(0.4j) * H
        _, phase = convert_to_su2(u, return_global_phase=True)
        assert np.ndim(phase) == 0

    def test_batched(self):
        u = np.stack([1j * X, np.eye(2, dtype=complex), np.exp(0.5j) * Y])
        res = convert_to_su2(u)
        assert res.shape == (3, 2, 2)
        for m in res:
            assert np.allclose(np.linalg.det(m), 1)

    def test_batched_return_global_phase(self):
        u = np.stack([1j * X, np.exp(0.5j) * Y])
        res, phase = convert_to_su2(u, return_global_phase=True)
        assert phase.shape == (2,)
        assert np.allclose(u, np.exp(1j * phase)[:, None, None] * res)

    def test_output_dtype_complex(self):
        res = convert_to_su2(np.eye(2))
        assert np.iscomplexobj(res)


class TestConvertToSu4:
    def test_identity_unchanged(self):
        assert np.allclose(convert_to_su4(np.eye(4, dtype=complex)), np.eye(4))

    def test_determinant_is_one(self):
        u = np.exp(0.7j) * np.eye(4)
        assert np.allclose(np.linalg.det(convert_to_su4(u)), 1)

    def test_return_global_phase_reconstructs_input(self):
        u = np.exp(0.7j) * np.eye(4)
        res, phase = convert_to_su4(u, return_global_phase=True)
        assert np.allclose(u, np.exp(1j * phase) * res)

    def test_batched(self):
        u = np.stack(
            [np.exp(1j * 0.3) * np.eye(4), np.eye(4, dtype=complex)]
        )
        res = convert_to_su4(u)
        assert res.shape == (2, 4, 4)
        for m in res:
            assert np.allclose(np.linalg.det(m), 1)

    def test_batched_return_global_phase(self):
        u = np.stack([np.exp(1j * 0.3) * np.eye(4), np.exp(0.6j) * np.eye(4)])
        res, phase = convert_to_su4(u, return_global_phase=True)
        assert phase.shape == (2,)
        assert np.allclose(u, np.exp(1j * phase)[:, None, None] * res)

    def test_unitary_stays_unitary(self):
        # A genuinely non-diagonal 4x4 unitary.
        u = np.kron(H, H).astype(complex) * np.exp(1j * 1.1)
        res = convert_to_su4(u)
        assert np.allclose(res @ res.conj().T, np.eye(4))
        assert np.allclose(np.linalg.det(res), 1)


# =====================================================================
# Additional edge-case coverage (refinement pass)
# =====================================================================
class TestExpandMatrixEdgeCases:
    def test_nonadjacent_permutation_with_gap(self):
        # Z on wire 2 (2nd factor), X on wire 0 (1st factor) -> Z (x) I (x) X
        res = expand_matrix(np.kron(X, Z), wires=[2, 0], wire_order=[0, 1, 2])
        assert np.allclose(res, np.kron(Z, np.kron(I2, X)))

    def test_expand_three_wires_nonadjacent_shape(self):
        mat = np.eye(8)  # 3-qubit operator
        res = expand_matrix(mat, wires=[3, 0, 2], wire_order=[0, 1, 2, 3, 4])
        assert res.shape == (32, 32)

    def test_qutrit_swap(self):
        A = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=complex)
        B = np.diag([1, 2, 3]).astype(complex)
        res = expand_matrix(np.kron(A, B), wires=[0, 1], wire_order=[1, 0])
        assert np.allclose(res, np.kron(B, A))

    def test_qutrit_identity_fill(self):
        A = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=complex)
        res = expand_matrix(A, wires=[0], wire_order=[0, 1])
        assert np.allclose(res, np.kron(A, np.eye(3)))

    def test_list_wires_not_mutated(self):
        wires = [0, 2]
        expand_matrix(np.arange(16).reshape(4, 4), wires=wires, wire_order=[0, 1, 2])
        assert wires == [0, 2]


class TestPermuteDenseQudit:
    def test_qudit_dim_three_swap(self):
        A = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=complex)
        B = np.diag([1, 2, 3]).astype(complex)
        mat = np.kron(A, B)
        res = _permute_dense_matrix(mat, [1, 0], [0, 1], None, qudit_dim=3)
        assert np.allclose(res, np.kron(B, A))

    def test_qudit_dim_three_identity(self):
        mat = np.arange(9).reshape(3, 3).astype(complex)
        res = _permute_dense_matrix(mat, [0, 1], [0, 1], None, qudit_dim=3)
        assert np.array_equal(res, mat)


class TestExpandVectorQutrit:
    def test_qutrit_vector_expands_with_ones(self):
        v = np.array([1.0, 2.0, 3.0])
        res = expand_vector(v, [0], [0, 1])
        assert np.allclose(res, np.kron(v, np.ones(3)))

    def test_output_dtype_numeric(self):
        res = expand_vector(np.array([1, 0]), [0], [0, 1])
        assert np.issubdtype(np.asarray(res).dtype, np.number)


class TestConversionPhaseInvariants:
    def test_su2_phase_is_angle_over_two(self):
        u = np.exp(1j * 0.8) * H
        _, phase = convert_to_su2(u, return_global_phase=True)
        expected = np.angle(np.linalg.det(u)) / 2
        assert np.isclose(phase, expected)

    def test_su4_phase_is_angle_over_four(self):
        u = np.exp(1j * 1.3) * np.eye(4)
        _, phase = convert_to_su4(u, return_global_phase=True)
        expected = np.angle(np.linalg.det(u)) / 4
        assert np.isclose(phase, expected)

    def test_su2_default_returns_matrix_only(self):
        res = convert_to_su2(np.eye(2, dtype=complex))
        assert isinstance(res, np.ndarray)

    def test_su4_default_returns_matrix_only(self):
        res = convert_to_su4(np.eye(4, dtype=complex))
        assert isinstance(res, np.ndarray)
