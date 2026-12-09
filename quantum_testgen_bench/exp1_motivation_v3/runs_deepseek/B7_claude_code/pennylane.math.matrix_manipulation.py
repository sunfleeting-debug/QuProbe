"""Deterministic pytest suite for pennylane.math.matrix_manipulation."""

import numpy as np
import pytest
from scipy import sparse

import pennylane.math.matrix_manipulation as mm
from pennylane.math.matrix_manipulation import (
    convert_to_su2,
    convert_to_su4,
    expand_matrix,
    expand_vector,
    get_batch_size,
    reduce_matrices,
)

np.random.seed(42)


class TestExpandMatrix:
    def test_identity_when_wire_order_none(self):
        mat = np.arange(1, 17).reshape(4, 4)
        out = expand_matrix(mat, wires=[0, 2])
        assert np.array_equal(out, mat)

    def test_identity_when_wire_order_equal(self):
        mat = np.arange(1, 17).reshape(4, 4)
        out = expand_matrix(mat, wires=[0, 2], wire_order=[0, 2])
        assert np.array_equal(out, mat)

    def test_permutation_of_wires(self):
        mat = np.arange(1, 17).reshape(4, 4)
        out = expand_matrix(mat, wires=[0, 2], wire_order=[2, 0])
        expected = np.array(
            [[1, 3, 2, 4], [9, 11, 10, 12], [5, 7, 6, 8], [13, 15, 14, 16]]
        )
        assert np.array_equal(out, expected)

    def test_expand_with_extra_wire(self):
        mat = np.arange(1, 17).reshape(4, 4)
        out = expand_matrix(mat, wires=[0, 2], wire_order=[0, 1, 2])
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
        assert np.array_equal(out, expected)

    def test_int_wires(self):
        out = expand_matrix(np.eye(2), wires=0, wire_order=[0, 1])
        assert out.shape == (4, 4)

    def test_int_wires_equals_list(self):
        a = expand_matrix(np.eye(2), wires=0, wire_order=[0, 1])
        b = expand_matrix(np.eye(2), wires=[0], wire_order=[0, 1])
        assert np.array_equal(a, b)

    def test_empty_wires_scalar_matrix(self):
        out = expand_matrix(np.array([[1.0]]), wires=[], wire_order=[0])
        assert isinstance(out, complex)
        assert out == 1 + 0j

    def test_empty_wires_identity(self):
        out = expand_matrix(np.array([[1.0]]), wires=[], wire_order=[0, 1])
        assert out == 1 + 0j

    def test_no_wires_returns_mat_when_wire_order_none(self):
        out = expand_matrix(1.0, wires=[], wire_order=None)
        assert out == 1.0

    def test_swap_expansion(self):
        out = expand_matrix(np.array([[0, 1], [1, 0]]), wires=[1], wire_order=[0, 1])
        expected = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
        assert np.array_equal(out, expected)

    def test_qutrit_dimension_inferred(self):
        out = expand_matrix(np.eye(9), wires=[0, 1], wire_order=[0, 1, 2])
        assert out.shape == (27, 27)

    def test_wire_not_in_order_raises(self):
        with pytest.raises(ValueError):
            expand_matrix(np.eye(2), wires=[5], wire_order=[0, 1])

    def test_returns_same_object_when_no_change(self):
        mat = np.eye(4)
        out = expand_matrix(mat, wires=[0, 2], wire_order=[0, 2])
        assert out is mat

    @pytest.mark.parametrize("fmt", ["csr", "coo", "csc"])
    def test_sparse_input_format(self, fmt):
        mat = sparse.csr_matrix([[0, 1], [1, 0]])
        out = expand_matrix(mat, wires=[1], wire_order=[0, 1], sparse_format=fmt)
        assert sparse.issparse(out)
        assert out.format == fmt
        expected = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
        assert np.array_equal(out.toarray(), expected)

    def test_sparse_permutation(self):
        mat = sparse.csr_matrix(np.arange(1, 17).reshape(4, 4))
        out = expand_matrix(mat, wires=[0, 2], wire_order=[2, 0])
        expected = np.array(
            [[1, 3, 2, 4], [9, 11, 10, 12], [5, 7, 6, 8], [13, 15, 14, 16]]
        )
        assert np.array_equal(out.toarray(), expected)

    def test_batched_expansion(self):
        batch = np.stack([np.eye(2), np.array([[0, 1], [1, 0]])])
        out = expand_matrix(batch, wires=[1], wire_order=[0, 1])
        assert out.shape == (2, 4, 4)
        assert np.array_equal(out[0], np.eye(4))
        swap = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
        assert np.array_equal(out[1], swap)

    def test_batched_expansion_small_subset(self):
        batch = np.stack([np.ones((2, 2)), 2 * np.ones((2, 2))])
        out = expand_matrix(batch, wires=[0], wire_order=[0, 1])
        assert out.shape == (2, 4, 4)
        assert np.array_equal(out[0], np.kron(np.ones((2, 2)), np.eye(2)))
        assert np.array_equal(out[1], np.kron(2 * np.ones((2, 2)), np.eye(2)))

    def test_unitary_expansion_is_unitary(self):
        u = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        out = expand_matrix(u, wires=[1], wire_order=[0, 1, 2])
        assert out.shape == (8, 8)
        assert np.allclose(out @ out.conj().T, np.eye(8))

    def test_kron_consistency(self):
        op = np.array([[1, 2], [3, 4]])
        out = expand_matrix(op, wires=[1], wire_order=[0, 1])
        assert np.array_equal(out, np.kron(np.eye(2), op))

    def test_preserves_float_dtype(self):
        out = expand_matrix(np.eye(2, dtype=np.float32), wires=[1], wire_order=[0, 1])
        assert out.dtype == np.float32


class TestPermutationHelpers:
    def test_permute_dense_noop(self):
        mat = np.eye(4)
        out = mm._permute_dense_matrix(mat, [0, 1], [0, 1], None)
        assert np.array_equal(out, mat)

    def test_permute_dense_swap(self):
        mat = np.arange(16).reshape(4, 4)
        out = mm._permute_dense_matrix(mat, [1, 0], [0, 1], None)
        assert out.shape == (4, 4)

    def test_permute_dense_batch_shape(self):
        mat = np.zeros((3, 4, 4))
        out = mm._permute_dense_matrix(mat, [0, 1], [1, 0], 3)
        assert out.shape == (3, 4, 4)

    def test_permutation_sparse_identity_returns_none(self):
        assert mm._permutation_sparse_matrix([0, 1], [0, 1]) is None

    def test_permutation_sparse_swap(self):
        U = mm._permutation_sparse_matrix([1, 0], [0, 1])
        expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
        assert np.array_equal(U.toarray(), expected)

    def test_permute_sparse_noop(self):
        mat = sparse.eye(4, format="csr")
        out = mm._permute_sparse_matrix(mat, [0, 1], [0, 1])
        assert np.array_equal(out.toarray(), mat.toarray())

    def test_permute_sparse_applies(self):
        mat = sparse.csr_matrix(np.arange(16).reshape(4, 4))
        out = mm._permute_sparse_matrix(mat, [1, 0], [0, 1])
        assert out.shape == (4, 4)

    def test_sparse_swap_mat_structure(self):
        S = mm._sparse_swap_mat(0, 1, 2)
        expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
        assert np.array_equal(S.toarray(), expected)

    def test_sparse_swap_mat_is_involution(self):
        S = mm._sparse_swap_mat(0, 2, 3)
        assert np.array_equal((S @ S).toarray(), np.eye(8))

    def test_sparse_swap_mat_same_qubit(self):
        S = mm._sparse_swap_mat(1, 1, 3)
        assert np.array_equal(S.toarray(), np.eye(8))


class TestGetBatchSize:
    def test_unbatched(self):
        assert get_batch_size(np.zeros((2, 2)), (2, 2), 4) is None

    def test_batched(self):
        assert get_batch_size(np.zeros((5, 2, 2)), (2, 2), 4) == 5

    def test_larger_ndim_returns_ratio(self):
        assert get_batch_size(np.zeros((2, 3, 2, 2)), (2, 2), 4) == 6

    def test_square_batch(self):
        assert get_batch_size(np.zeros((4, 4, 4)), (4, 4), 16) == 4

    def test_size_greater_than_expected(self):
        assert get_batch_size(np.zeros((8,)), (2, 2), 4) == 2


class TestExpandVector:
    def test_single_wire_to_two(self):
        out = expand_vector(np.array([1.0, 0.0]), [0], [0, 1])
        assert np.allclose(out, [1.0, 1.0, 0.0, 0.0])

    def test_int_expanded_wires(self):
        out = expand_vector(np.array([1.0, 0.0]), [0], 2)
        assert np.allclose(out, [1.0, 1.0, 0.0, 0.0])

    def test_no_expansion_preserves(self):
        v = np.array([1.0, 0.0])
        out = expand_vector(v, [0], [0])
        assert np.allclose(out, v)

    def test_shuffled_wires(self):
        # single-wire vector on wire [0] expanded onto reordered wires [1, 0]
        v = np.array([0.0, 1.0])
        out = expand_vector(v, [0], [1, 0])
        assert np.allclose(out, [0.0, 1.0, 0.0, 1.0])

    def test_shuffled_wires_nonzero_component(self):
        v = np.array([1.0, 0.0])
        out = expand_vector(v, [0], [1, 0])
        assert np.allclose(out, [1.0, 0.0, 1.0, 0.0])

    def test_empty_original_wires(self):
        out = expand_vector(np.array(3.0), [], [0, 1])
        assert np.allclose(out, [3.0, 3.0, 3.0, 3.0])

    def test_empty_original_wires_int_expansion(self):
        # len() is called on expanded_wires, so an int is not accepted here
        with pytest.raises(TypeError):
            expand_vector(np.array([5.0]), [], 3)

    def test_two_wire_identity(self):
        v = np.array([1.0, 0.0, 0.0, 0.0])
        out = expand_vector(v, [0, 1], [0, 1])
        assert np.allclose(out, v)

    def test_three_wire_expansion_tensordot_state(self):
        # a normalized two-qubit state expanded with extra |0> wires is not
        # renormalized: the norm grows by sqrt(2) per added wire
        v = np.array([1.0, 0.0, 0.0, 0.0])
        out = expand_vector(v, [0, 1], [0, 1, 2])
        assert out.shape == (8,)
        assert np.allclose(out, [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        assert np.isclose(np.linalg.norm(out), np.sqrt(2))

    def test_three_wire_expansion_basis_component(self):
        # |01> on wires [0, 1] expanded onto [0, 1, 2]
        v = np.array([0.0, 1.0, 0.0, 0.0])
        out = expand_vector(v, [0, 1], [0, 1, 2])
        assert np.allclose(out, [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])

    def test_invalid_subsystems_raises(self):
        with pytest.raises(ValueError):
            expand_vector(np.array([1.0, 0.0]), [0], [1, 2])

    def test_invalid_length_raises(self):
        with pytest.raises(ValueError):
            expand_vector(np.array([1.0, 0.0, 0.0]), [0, 1], [0, 1, 2])


class TestConvertToSu2:
    def test_det_one(self):
        U = np.array([[0, 1], [1, 0]], dtype=complex)
        out = convert_to_su2(U)
        assert np.isclose(np.linalg.det(out), 1.0)

    def test_identity(self):
        out = convert_to_su2(np.eye(2, dtype=complex))
        assert np.allclose(out, np.eye(2))

    def test_global_phase_returned(self):
        U = np.array([[0, 1], [1, 0]], dtype=complex)
        out, phase = convert_to_su2(U, return_global_phase=True)
        assert np.isclose(np.linalg.det(out), 1.0)
        assert np.isclose(phase, np.pi / 2)

    def test_equivalent_up_to_phase(self):
        U = np.array([[1, 1], [1j, -1j]], dtype=complex) / np.sqrt(2)
        out, phase = convert_to_su2(U, return_global_phase=True)
        assert np.allclose(out, U * np.exp(-1j * phase))

    def test_batched(self):
        U = np.array([np.eye(2), [[0, 1], [1, 0]]]).astype(complex)
        out = convert_to_su2(U)
        assert out.shape == (2, 2, 2)
        for m in out:
            assert np.isclose(np.linalg.det(m), 1.0)

    def test_batched_return_phase(self):
        U = np.array([np.eye(2), [[0, 1], [1, 0]]]).astype(complex)
        out, phase = convert_to_su2(U, return_global_phase=True)
        assert out.shape == (2, 2, 2)
        assert phase.shape == (2,)

    def test_phase_unitary_preserved(self):
        rng = np.random.default_rng(0)
        z = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
        q, _ = np.linalg.qr(z)
        out = convert_to_su2(q)
        assert np.allclose(out @ out.conj().T, np.eye(2))
        assert np.isclose(np.linalg.det(out), 1.0)


class TestConvertToSu4:
    def test_det_one(self):
        U = np.eye(4, dtype=complex)
        out = convert_to_su4(U)
        assert np.isclose(np.linalg.det(out), 1.0)

    def test_global_phase(self):
        out, phase = convert_to_su4(np.eye(4, dtype=complex), return_global_phase=True)
        assert np.isclose(phase, 0.0)
        assert np.allclose(out, np.eye(4))

    def test_phase_factor(self):
        U = np.exp(1j * np.pi / 8) * np.eye(4)
        out, phase = convert_to_su4(U, return_global_phase=True)
        assert np.isclose(phase, np.pi / 8)
        assert np.allclose(out, np.eye(4))

    def test_batched(self):
        U = np.array([np.eye(4), 1j * np.eye(4)]).astype(complex)
        out = convert_to_su4(U)
        assert out.shape == (2, 4, 4)
        for m in out:
            assert np.isclose(np.linalg.det(m), 1.0)

    def test_batched_return_phase(self):
        U = np.array([np.eye(4), -np.eye(4)]).astype(complex)
        out, phase = convert_to_su4(U, return_global_phase=True)
        assert out.shape == (2, 4, 4)
        assert phase.shape == (2,)


class TestReduceMatrices:
    def test_single_element(self):
        mat = np.eye(2)
        out, wires = reduce_matrices(iter([(mat, [0])]), lambda a, b: a @ b)
        assert np.array_equal(out, mat)
        assert wires == [0]

    def test_two_disjoint_ops(self):
        m1 = np.array([[1, 2], [3, 4]])
        m2 = np.array([[0, 1], [1, 0]])
        out, wires = reduce_matrices(iter([(m1, [0]), (m2, [1])]), lambda a, b: a @ b)
        assert wires == [0, 1]
        assert np.array_equal(out, np.kron(m1, m2))

    def test_reduce_sum(self):
        m1 = np.eye(2)
        m2 = np.eye(2)
        out, wires = reduce_matrices(iter([(m1, [0]), (m2, [1])]), lambda a, b: a + b)
        assert wires == [0, 1]
        assert np.array_equal(out, np.kron(np.eye(2), np.eye(2)) * 2)


def test_module_exports_callables():
    for name in [
        "expand_matrix",
        "expand_vector",
        "reduce_matrices",
        "get_batch_size",
        "convert_to_su2",
        "convert_to_su4",
    ]:
        assert callable(getattr(mm, name))
