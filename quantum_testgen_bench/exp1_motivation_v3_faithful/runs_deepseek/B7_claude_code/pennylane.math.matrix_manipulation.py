"""Deterministic pytest suite for pennylane.math.matrix_manipulation."""

import numpy as np
import pytest
import scipy.sparse as sp

from pennylane import math
from pennylane.math.matrix_manipulation import (
    expand_matrix,
    _permute_sparse_matrix,
    _permute_dense_matrix,
    _sparse_swap_mat,
    _permutation_sparse_matrix,
    reduce_matrices,
    get_batch_size,
    expand_vector,
    convert_to_su2,
    convert_to_su4,
)


class TestExpandMatrix:
    def test_no_wire_order_returns_same(self):
        m = np.arange(16).reshape(4, 4)
        assert np.array_equal(expand_matrix(m, wires=[0, 2]), m)

    def test_same_wire_order_returns_same_object(self):
        m = np.eye(2)
        assert expand_matrix(m, wires=[0], wire_order=[0]) is m

    def test_single_int_wire(self):
        m = np.eye(2)
        assert np.array_equal(expand_matrix(m, wires=0), m)

    def test_permutation_docstring(self):
        matrix = np.arange(1, 17).reshape(4, 4)
        res = expand_matrix(matrix, wires=[0, 2], wire_order=[2, 0])
        expected = np.array(
            [[1, 3, 2, 4], [9, 11, 10, 12], [5, 7, 6, 8], [13, 15, 14, 16]]
        )
        assert np.array_equal(res, expected)

    def test_expand_docstring(self):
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

    def test_identity_expansion_unchanged_entries(self):
        res = expand_matrix(np.eye(2), wires=[0], wire_order=[0, 1])
        assert np.array_equal(res, np.eye(4))

    def test_expand_prepends_identity(self):
        res = expand_matrix(np.array([[0, 1], [1, 0]]), wires=[1], wire_order=[0, 1])
        assert np.array_equal(res, np.kron(np.eye(2), np.array([[0, 1], [1, 0]])))

    def test_sparse_expand(self):
        mat = sp.csr_matrix([[0, 1], [1, 0]])
        res = expand_matrix(mat, wires=[1], wire_order=[0, 1])
        expected = np.array([[0.0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
        assert sp.issparse(res)
        assert np.array_equal(res.toarray(), expected)

    def test_sparse_format_optional(self):
        mat = sp.csr_matrix([[0, 1], [1, 0]])
        res = expand_matrix(mat, wires=[1], wire_order=[0, 1], sparse_format="coo")
        assert res.format == "coo"

    def test_batched(self):
        batch = np.array([np.eye(2), np.array([[0, 1], [1, 0]])])
        res = expand_matrix(batch, wires=[1], wire_order=[0, 1])
        assert res.shape == (2, 4, 4)
        assert np.array_equal(res[0], np.eye(4))
        assert np.array_equal(
            res[1],
            np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]),
        )

    def test_batched_expansion_only(self):
        batch = np.array([np.eye(2), 2 * np.eye(2)])
        res = expand_matrix(batch, wires=[0], wire_order=[0, 1])
        assert res.shape == (2, 4, 4)
        assert np.array_equal(res[0], np.eye(4))
        assert np.array_equal(res[1], 2 * np.eye(4))

    def test_qutrit_expand(self):
        res = expand_matrix(np.eye(3), wires=[0], wire_order=[0, 1])
        assert res.shape == (9, 9)
        assert np.array_equal(res, np.eye(9))

    def test_qutrit_expand_and_permute(self):
        res = expand_matrix(np.eye(3), wires=[0], wire_order=[1, 0])
        assert np.array_equal(res, np.eye(9))

    def test_empty_wires_scalar(self):
        res = expand_matrix(np.array([[3 + 4j]]), wires=[], wire_order=[0])
        assert res == 3 + 4j

    def test_empty_wires_same_order(self):
        res = expand_matrix(np.array([[2.0]]), wires=[], wire_order=[])
        assert np.array_equal(res, np.array([[2.0]]))

    def test_preserves_dtype(self):
        res = expand_matrix(np.eye(2, dtype=np.float32), wires=[0], wire_order=[0, 1])
        assert res.dtype == np.float32

    def test_wire_labels_nontrivial(self):
        mat = np.array([[0, 1], [1, 0]])
        res = expand_matrix(mat, wires=["b"], wire_order=["a", "b"])
        assert np.array_equal(res, np.kron(np.eye(2), mat))

    def test_identity_expansion_and_permute_mixed(self):
        res = expand_matrix(np.array([[0, 1], [1, 0]]), wires=[1], wire_order=[2, 1, 0])
        assert res.shape == (8, 8)
        assert np.array_equal(
            res, np.kron(np.eye(2), np.kron(np.array([[0, 1], [1, 0]]), np.eye(2)))
        )

    def test_compare_dense_sparse(self):
        mat = sp.csr_matrix([[0, 1], [1, 0]])
        dense = expand_matrix(mat.toarray(), wires=[1], wire_order=[0, 1])
        sparse = expand_matrix(mat, wires=[1], wire_order=[0, 1])
        assert np.allclose(dense, sparse.toarray())


def test_sparse_swap_mat_identity_when_same():
    res = _sparse_swap_mat(0, 0, 2)
    assert np.array_equal(res.toarray(), np.eye(4))


def test_sparse_swap_mat():
    res = _sparse_swap_mat(0, 1, 2)
    expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    assert np.array_equal(res.toarray(), expected)


def test_sparse_swap_mat_is_involution():
    a = _sparse_swap_mat(0, 2, 3).toarray()
    assert np.array_equal(a @ a, np.eye(8))


def test_permutation_sparse_matrix_identity():
    assert _permutation_sparse_matrix([0, 1], [0, 1]) is None


def test_permutation_sparse_matrix_swap():
    U = _permutation_sparse_matrix([1, 0], [0, 1])
    expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    assert np.array_equal(U.toarray(), expected)


def test_permutation_sparse_matrix_is_permutation():
    U = _permutation_sparse_matrix([2, 0, 1], [0, 1, 2]).toarray()
    assert np.array_equal(U @ U.T, np.eye(8))


def test_permute_dense_matrix_identity():
    m = np.arange(1, 17).reshape(4, 4)
    assert _permute_dense_matrix(m, [0, 2], [0, 2], None) is m


def test_permute_dense_matrix_swap():
    m = np.arange(1, 17).reshape(4, 4)
    res = _permute_dense_matrix(m, [0, 2], [2, 0], None)
    expected = np.array([[1, 3, 2, 4], [9, 11, 10, 12], [5, 7, 6, 8], [13, 15, 14, 16]])
    assert np.array_equal(res, expected)


def test_permute_sparse_matrix_swap():
    m = sp.csr_matrix(np.arange(1, 17).reshape(4, 4))
    res = _permute_sparse_matrix(m, [0, 2], [2, 0])
    expected = np.array([[1, 3, 2, 4], [9, 11, 10, 12], [5, 7, 6, 8], [13, 15, 14, 16]])
    assert np.array_equal(res.toarray(), expected)
    assert sp.issparse(res)


def test_permute_sparse_matrix_identity_unchanged():
    m = sp.csr_matrix(np.eye(2))
    res = _permute_sparse_matrix(m, [0], [0])
    assert np.array_equal(res.toarray(), np.eye(2))


def test_reduce_matrices_two_ops():
    def rf(a, b):
        return a @ b

    gen = [
        (np.array([[0, 1], [1, 0]]), [0]),
        (np.array([[1, 0], [0, -1]]), [1]),
    ]
    res, wires = reduce_matrices(gen, rf)
    assert wires == [0, 1]
    expected = np.kron(np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]]))
    assert np.array_equal(res, expected)


def test_reduce_matrices_single():
    res, wires = reduce_matrices([(np.eye(2), [0])], lambda a, b: a @ b)
    assert np.array_equal(res, np.eye(2))
    assert wires == [0]


def test_reduce_matrices_shares_wire():
    def rf(a, b):
        return a @ b

    gen = [
        (np.array([[0, 1], [1, 0]]), [0]),
        (np.array([[0, 1], [1, 0]]), [0]),
    ]
    res, wires = reduce_matrices(gen, rf)
    assert wires == [0, 0]
    assert np.array_equal(res, np.eye(4))


def test_get_batch_size_none():
    assert get_batch_size(np.eye(2), (2, 2), 4) is None


def test_get_batch_size_batch():
    assert get_batch_size(np.zeros((3, 2, 2)), (2, 2), 4) == 3


def test_get_batch_size_large():
    assert get_batch_size(np.zeros((5, 4, 4)), (4, 4), 16) == 5


def test_expand_vector_basic():
    res = expand_vector(np.array([1.0, 0.0]), [0], [0, 1])
    assert res.shape == (4,)
    assert np.array_equal(res, np.array([1.0, 1, 0, 0]))


def test_expand_vector_returns_kron_of_ones():
    v = np.array([1.0, 0.0, 0.0, 1.0])
    res = expand_vector(v, [0, 1], [0, 1, 2])
    assert res.shape == (8,)
    assert np.allclose(res, np.kron(v, np.ones(2)))


def test_expand_vector_int_wires():
    res = expand_vector(np.array([1.0, 0.0]), [0], 2)
    assert res.shape == (4,)


def test_expand_vector_empty_original():
    res = expand_vector(np.array(2.0), [], [0, 1])
    assert np.array_equal(res, 2.0 * np.ones(4))


def test_expand_vector_shuffled_wires():
    res = expand_vector(np.array([1.0, 0.0]), [1], [0, 1])
    assert res.shape == (4,)


def test_expand_vector_invalid_subsystems():
    with pytest.raises(ValueError, match="Invalid target subsystems"):
        expand_vector(np.array([1.0, 0.0]), [0], [1, 2])


def test_expand_vector_bad_length():
    with pytest.raises(ValueError, match="must be of length"):
        expand_vector(np.array([1.0, 0.0, 0.0]), [0, 1], [0, 1])


def test_expand_vector_no_expansion():
    v = np.array([1.0, 0.0, 0.0, 1.0])
    res = expand_vector(v, [0, 1], [0, 1])
    assert res.shape == (4,)
    assert np.allclose(res, v)


def test_convert_to_su2_determinant_one():
    rng = np.random.default_rng(1234)
    A = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    Q, _ = np.linalg.qr(A)
    res = convert_to_su2(Q)
    assert np.allclose(np.linalg.det(res), 1, atol=1e-6)


def test_convert_to_su2_global_phase():
    U = np.diag([1.0, 1j])
    res, phase = convert_to_su2(U, return_global_phase=True)
    assert np.allclose(np.linalg.det(res), 1)
    assert np.allclose(phase, np.pi / 4)


def test_convert_to_su2_equivalent_up_to_phase():
    U = np.array([[0.6, 0.8], [0.8, -0.6]], dtype=complex) * np.exp(1j * 0.7)
    res = convert_to_su2(U)
    ratio = res / U
    assert np.allclose(ratio, ratio[0, 0])


def test_convert_to_su2_batched():
    U = np.array([np.eye(2), np.eye(2) * 1j])
    res = convert_to_su2(U)
    assert res.shape == (2, 2, 2)


def test_convert_to_su2_batched_determinants():
    rng = np.random.default_rng(0)
    Us = []
    for _ in range(4):
        A = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
        Q, _ = np.linalg.qr(A)
        Us.append(Q)
    Us = np.array(Us)
    res, phases = convert_to_su2(Us, return_global_phase=True)
    assert res.shape == (4, 2, 2)
    for i in range(4):
        assert np.allclose(np.linalg.det(res[i]), 1, atol=1e-6)


def test_convert_to_su2_casts_to_complex():
    res = convert_to_su2(np.eye(2, dtype=np.float64))
    assert np.iscomplexobj(res)


def test_convert_to_su4_determinant_one():
    rng = np.random.default_rng(42)
    A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    Q, _ = np.linalg.qr(A)
    res = convert_to_su4(Q)
    assert np.allclose(np.linalg.det(res), 1, atol=1e-6)


def test_convert_to_su4_global_phase():
    U = np.eye(4) * np.exp(1j * 0.3)
    res, phase = convert_to_su4(U, return_global_phase=True)
    assert np.allclose(np.linalg.det(res), 1)
    assert np.allclose(phase, 0.3)


def test_convert_to_su4_batched():
    U = np.array([np.eye(4), np.eye(4) * 1j])
    res = convert_to_su4(U)
    assert res.shape == (2, 4, 4)
    for i in range(2):
        assert np.allclose(np.linalg.det(res[i]), 1)


def test_convert_to_su4_batched_global_phase():
    U = np.array([np.eye(4), np.eye(4) * 1j])
    res, phase = convert_to_su4(U, return_global_phase=True)
    assert res.shape == (2, 4, 4)
    assert phase.shape == (2,)


def test_expand_matrix_batched_permute_and_expand():
    batch = np.array([np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]])])
    res = expand_matrix(batch, wires=[0], wire_order=[1, 0])
    assert res.shape == (2, 4, 4)
    assert np.array_equal(res[0], np.kron(np.eye(2), np.array([[0, 1], [1, 0]])))
    assert np.array_equal(res[1], np.kron(np.eye(2), np.array([[1, 0], [0, -1]])))


def test_permute_dense_matrix_batched():
    b = np.array([np.eye(4), np.arange(16).reshape(4, 4)])
    res = _permute_dense_matrix(b, [0, 1], [1, 0], 2)
    assert res.shape == (2, 4, 4)
    assert np.array_equal(res[0], np.eye(4))
    expected = np.array([0, 2, 1, 3, 8, 10, 9, 11, 4, 6, 5, 7, 12, 14, 13, 15]).reshape(4, 4)
    assert np.array_equal(res[1], expected)


def test_reduce_matrices_with_kron():
    res, wires = reduce_matrices(
        [(np.array([[0, 1], [1, 0]]), [0]), (np.array([[1, 0], [0, -1]]), [1])],
        np.kron,
    )
    assert wires == [0, 1]
    assert np.array_equal(res, np.kron(np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]])))


def test_convert_to_su2_batched_phase_shape():
    U = np.array([np.eye(2), np.eye(2) * 1j])
    res, phase = convert_to_su2(U, return_global_phase=True)
    assert res.shape == (2, 2, 2)
    assert phase.shape == (2,)
    assert np.allclose(phase, [0.0, np.pi / 2])


def test_convert_to_su2_return_type_tuple_len():
    out = convert_to_su2(np.eye(2), return_global_phase=True)
    assert isinstance(out, tuple) and len(out) == 2
    assert isinstance(convert_to_su2(np.eye(2)), np.ndarray)
