import numpy as np
import pytest
from scipy.sparse import csr_matrix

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


# ---------------------------------------------------------------------------
# expand_matrix
# ---------------------------------------------------------------------------

def test_expand_matrix_no_wire_order_returns_input():
    mat = np.eye(2)
    result = expand_matrix(mat, wires=[0])
    assert np.allclose(result, mat)


def test_expand_matrix_same_wire_order_returns_input():
    mat = np.eye(2)
    result = expand_matrix(mat, wires=[0], wire_order=[0])
    assert np.allclose(result, mat)


def test_expand_matrix_int_wires():
    mat = np.array([[1, 0], [0, -1]])
    result = expand_matrix(mat, wires=0, wire_order=[0, 1])
    expected = np.kron(mat, np.eye(2))
    assert np.allclose(result, expected)


def test_expand_matrix_single_wire_identity_extension():
    mat = np.array([[0, 1], [1, 0]])
    result = expand_matrix(mat, wires=[1], wire_order=[0, 1])
    expected = np.kron(np.eye(2), mat)
    assert np.allclose(result, expected)


def test_expand_matrix_permutation():
    mat = np.array([[0, 1], [1, 0]])
    result = expand_matrix(mat, wires=[0], wire_order=[1, 0])
    expected = np.kron(np.eye(2), mat)
    assert np.allclose(result, expected)


def test_expand_matrix_two_wire_permutation():
    mat = np.eye(4)
    result = expand_matrix(mat, wires=[0, 1], wire_order=[1, 0])
    swap = np.array([[1, 0, 0, 0],
                     [0, 0, 1, 0],
                     [0, 1, 0, 0],
                     [0, 0, 0, 1]])
    expected = swap @ mat @ swap
    assert np.allclose(result, expected)


def test_expand_matrix_empty_wires_1x1():
    mat = np.array([[3.0 + 1j]])
    result = expand_matrix(mat, wires=[], wire_order=[0])
    assert result == complex(3.0 + 1j)


def test_expand_matrix_sparse_interface():
    mat = csr_matrix(np.array([[0, 1], [1, 0]]))
    result = expand_matrix(mat, wires=[1], wire_order=[0, 1])
    assert isinstance(result, csr_matrix)
    expected = np.kron(np.eye(2), np.array([[0, 1], [1, 0]]))
    assert np.allclose(result.toarray(), expected)


def test_expand_matrix_sparse_format_argument():
    mat = csr_matrix(np.array([[0, 1], [1, 0]]))
    result = expand_matrix(mat, wires=[1], wire_order=[0, 1], sparse_format="csc")
    assert result.format == "csc"


def test_expand_matrix_batched():
    mat = np.array([np.eye(2), np.array([[0, 1], [1, 0]])])
    result = expand_matrix(mat, wires=[1], wire_order=[0, 1])
    assert result.shape == (2, 4, 4)
    assert np.allclose(result[0], np.eye(4))
    assert np.allclose(result[1], np.kron(np.eye(2), np.array([[0, 1], [1, 0]])))


# ---------------------------------------------------------------------------
# _permute_sparse_matrix
# ---------------------------------------------------------------------------

def test_permute_sparse_matrix_identity():
    mat = csr_matrix(np.eye(4))
    result = _permute_sparse_matrix(mat, [0, 1], [0, 1])
    assert np.allclose(result.toarray(), np.eye(4))


def test_permute_sparse_matrix_swap():
    mat = csr_matrix(np.diag([1.0, 2.0, 3.0, 4.0]))
    result = _permute_sparse_matrix(mat, [1, 0], [0, 1])
    expected = np.diag([1.0, 3.0, 2.0, 4.0])
    assert np.allclose(result.toarray(), expected)


# ---------------------------------------------------------------------------
# _permute_dense_matrix
# ---------------------------------------------------------------------------

def test_permute_dense_matrix_identity():
    mat = np.eye(4)
    result = _permute_dense_matrix(mat, [0, 1], [0, 1], None)
    assert np.allclose(result, mat)


def test_permute_dense_matrix_swap():
    mat = np.diag([1.0, 2.0, 3.0, 4.0])
    result = _permute_dense_matrix(mat, [1, 0], [0, 1], None)
    expected = np.diag([1.0, 3.0, 2.0, 4.0])
    assert np.allclose(result, expected)


def test_permute_dense_matrix_batched():
    mat = np.array([np.eye(4), np.eye(4)])
    result = _permute_dense_matrix(mat, [1, 0], [0, 1], batch_dim=2)
    assert result.shape == (2, 4, 4)


# ---------------------------------------------------------------------------
# _sparse_swap_mat
# ---------------------------------------------------------------------------

def test_sparse_swap_mat_2_qubits():
    swap = _sparse_swap_mat(0, 1, 2)
    expected = np.array([[1, 0, 0, 0],
                         [0, 0, 1, 0],
                         [0, 1, 0, 0],
                         [0, 0, 0, 1]])
    assert np.allclose(swap.toarray(), expected)


def test_sparse_swap_mat_same_qubit():
    swap = _sparse_swap_mat(0, 0, 2)
    assert np.allclose(swap.toarray(), np.eye(4))


def test_sparse_swap_mat_3_qubits():
    swap = _sparse_swap_mat(0, 2, 3)
    expected = np.zeros((8, 8))
    for i in range(8):
        bits = list(format(i, "03b"))
        bits[0], bits[2] = bits[2], bits[0]
        j = int("".join(bits), 2)
        expected[j, i] = 1
    assert np.allclose(swap.toarray(), expected)


# ---------------------------------------------------------------------------
# _permutation_sparse_matrix
# ---------------------------------------------------------------------------

def test_permutation_sparse_matrix_identity():
    U = _permutation_sparse_matrix([0, 1], [0, 1])
    assert U is None


def test_permutation_sparse_matrix_swap():
    U = _permutation_sparse_matrix([1, 0], [0, 1])
    expected = np.array([[1, 0, 0, 0],
                         [0, 0, 1, 0],
                         [0, 1, 0, 0],
                         [0, 0, 0, 1]])
    assert np.allclose(U.toarray(), expected)


# ---------------------------------------------------------------------------
# reduce_matrices
# ---------------------------------------------------------------------------

def test_reduce_matrices_single():
    mat = np.eye(2)
    result, wires = reduce_matrices([(mat, [0])], lambda a, b: a @ b)
    assert np.allclose(result, mat)
    assert wires == [0]


def test_reduce_matrices_two():
    mat1 = np.array([[0, 1], [1, 0]])
    mat2 = np.array([[1, 0], [0, -1]])
    result, wires = reduce_matrices(
        [(mat1, [0]), (mat2, [1])], lambda a, b: a @ b
    )
    expected = np.kron(mat1, mat2)
    assert np.allclose(result, expected)
    assert wires == [0, 1]


# ---------------------------------------------------------------------------
# get_batch_size
# ---------------------------------------------------------------------------

def test_get_batch_size_no_batch():
    tensor = np.eye(2)
    assert get_batch_size(tensor, (2, 2), 4) is None


def test_get_batch_size_batched():
    tensor = np.array([np.eye(2), np.eye(2)])
    assert get_batch_size(tensor, (2, 2), 4) == 2


def test_get_batch_size_batched_3():
    tensor = np.array([np.eye(2)] * 3)
    assert get_batch_size(tensor, (2, 2), 4) == 3


# ---------------------------------------------------------------------------
# expand_vector
# ---------------------------------------------------------------------------

def test_expand_vector_no_original_wires():
    vec = np.array([1.0])
    result = expand_vector(vec, [], [0, 1])
    assert np.allclose(result, np.ones(4))


def test_expand_vector_same_wires():
    vec = np.array([1.0, 0.0])
    result = expand_vector(vec, [0], [0])
    assert np.allclose(result, vec)


def test_expand_vector_extension():
    # expand_vector uses tensordot with axes=0 (outer product), so the
    # resulting vector is the outer product of the original vector with ones.
    vec = np.array([1.0, 0.0])
    result = expand_vector(vec, [0], [0, 1])
    expected = np.array([1.0, 1.0, 0.0, 0.0])
    assert np.allclose(result, expected)


def test_expand_vector_permutation():
    vec = np.array([1.0, 0.0])
    result = expand_vector(vec, [1], [0, 1])
    expected = np.array([1.0, 0.0, 1.0, 0.0])
    assert np.allclose(result, expected)


def test_expand_vector_invalid_subsystems():
    vec = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match="Invalid target subsystems"):
        expand_vector(vec, [2], [0, 1])


def test_expand_vector_wrong_length():
    vec = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="Vector parameter must be of length"):
        expand_vector(vec, [0], [0, 1])


def test_expand_vector_integer_expanded_wires():
    vec = np.array([1.0, 0.0])
    result = expand_vector(vec, [0], 2)
    expected = np.array([1.0, 1.0, 0.0, 0.0])
    assert np.allclose(result, expected)


# ---------------------------------------------------------------------------
# convert_to_su2
# ---------------------------------------------------------------------------

def test_convert_to_su2_identity():
    U = np.eye(2, dtype=complex)
    result = convert_to_su2(U)
    assert np.allclose(result, np.eye(2))


def test_convert_to_su2_determinant_one():
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    result = convert_to_su2(U)
    assert np.isclose(np.linalg.det(result), 1.0)


def test_convert_to_su2_global_phase():
    U = np.array([[1j, 0], [0, 1j]], dtype=complex)
    result, phase = convert_to_su2(U, return_global_phase=True)
    assert np.isclose(np.linalg.det(result), 1.0)
    assert np.isclose(phase, np.angle(np.linalg.det(U)) / 2)


def test_convert_to_su2_batched():
    U = np.array([np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex)])
    result = convert_to_su2(U)
    assert result.shape == (2, 2, 2)
    for i in range(2):
        assert np.isclose(np.linalg.det(result[i]), 1.0)


def test_convert_to_su2_batched_global_phase():
    U = np.array([np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex)])
    result, phase = convert_to_su2(U, return_global_phase=True)
    assert result.shape == (2, 2, 2)
    assert phase.shape == (2,)


# ---------------------------------------------------------------------------
# convert_to_su4
# ---------------------------------------------------------------------------

def test_convert_to_su4_identity():
    U = np.eye(4, dtype=complex)
    result = convert_to_su4(U)
    assert np.allclose(result, np.eye(4))


def test_convert_to_su4_determinant_one():
    U = np.eye(4, dtype=complex) * 1j
    result = convert_to_su4(U)
    assert np.isclose(np.linalg.det(result), 1.0)


def test_convert_to_su4_global_phase():
    U = np.eye(4, dtype=complex) * 1j
    result, phase = convert_to_su4(U, return_global_phase=True)
    assert np.isclose(np.linalg.det(result), 1.0)
    assert np.isclose(phase, np.angle(np.linalg.det(U)) / 4)


def test_convert_to_su4_batched():
    U = np.array([np.eye(4, dtype=complex), np.eye(4, dtype=complex) * 1j])
    result = convert_to_su4(U)
    assert result.shape == (2, 4, 4)
    for i in range(2):
        assert np.isclose(np.linalg.det(result[i]), 1.0)


def test_convert_to_su4_batched_global_phase():
    U = np.array([np.eye(4, dtype=complex), np.eye(4, dtype=complex) * 1j])
    result, phase = convert_to_su4(U, return_global_phase=True)
    assert result.shape == (2, 4, 4)
    assert phase.shape == (2,)