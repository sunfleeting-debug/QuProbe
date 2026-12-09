# === Segment 0 ===
import numpy as np
import pytest
from scipy.sparse import csr_matrix, issparse
from pennylane.math.matrix_manipulation import expand_matrix, reduce_matrices, get_batch_size, expand_vector, convert_to_su2, convert_to_su4

def test_expand_matrix_identity_when_wire_order_matches_s0_1():
    """If wire_order equals wires, the matrix is returned unchanged."""
    mat = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = expand_matrix(mat, wires=[0], wire_order=[0])
    assert np.allclose(result, mat)

def test_expand_matrix_none_wire_order_returns_input_s0_2():
    """If wire_order is None, the matrix is returned unchanged."""
    mat = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = expand_matrix(mat, wires=[0], wire_order=None)
    assert np.allclose(result, mat)

def test_expand_matrix_single_qubit_to_two_wires_s0_3():
    """Expanding a single-qubit matrix to a two-wire order produces a 4x4 matrix."""
    mat = np.array([[1.0, 0.0], [0.0, -1.0]])
    result = expand_matrix(mat, wires=[0], wire_order=[0, 1])
    expected = np.kron(mat, np.eye(2))
    assert result.shape == (4, 4)
    assert np.allclose(result, expected)

def test_expand_matrix_single_qubit_on_second_wire_s0_4():
    """Expanding a single-qubit matrix placed on the second wire."""
    mat = np.array([[1.0, 0.0], [0.0, -1.0]])
    result = expand_matrix(mat, wires=[1], wire_order=[0, 1])
    expected = np.kron(np.eye(2), mat)
    assert result.shape == (4, 4)
    assert np.allclose(result, expected)

def test_expand_matrix_int_wires_s0_5():
    """Passing an int for wires is treated as a single-element list."""
    mat = np.array([[1.0, 0.0], [0.0, -1.0]])
    result = expand_matrix(mat, wires=0, wire_order=[0, 1])
    expected = np.kron(mat, np.eye(2))
    assert np.allclose(result, expected)

def test_expand_matrix_scalar_no_wires_s0_6():
    """A 1x1 matrix with no wires returns a complex scalar."""
    mat = np.array([[2.0 + 1j]])
    result = expand_matrix(mat, wires=[], wire_order=[0])
    assert result == complex(2.0 + 1j)

def test_expand_matrix_sparse_interface_s0_7():
    """Sparse input returns a sparse matrix of the requested format."""
    mat = csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]]))
    result = expand_matrix(mat, wires=[0], wire_order=[0, 1])
    assert issparse(result)
    assert result.shape == (4, 4)
    expected = np.kron(np.array([[1.0, 0.0], [0.0, -1.0]]), np.eye(2))
    assert np.allclose(result.toarray(), expected)

def test_expand_matrix_sparse_format_argument_s0_8():
    """The sparse_format argument controls the output sparse format."""
    mat = csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]]))
    result = expand_matrix(mat, wires=[0], wire_order=[0, 1], sparse_format='csc')
    assert issparse(result)
    assert result.format == 'csc'

def test_expand_matrix_batched_s0_9():
    """Batched matrices are expanded along the batch dimension."""
    batch = np.stack([np.eye(2), np.array([[0.0, 1.0], [1.0, 0.0]])])
    result = expand_matrix(batch, wires=[0], wire_order=[0, 1])
    assert result.shape == (2, 4, 4)
    assert np.allclose(result[0], np.kron(np.eye(2), np.eye(2)))
    assert np.allclose(result[1], np.kron(np.eye(2), np.array([[0.0, 1.0], [1.0, 0.0]])))

def test_expand_matrix_permutation_of_wires_s0_10():
    """Expanding a two-qubit matrix with a permuted wire order permutes correctly."""
    mat = np.kron(np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([[0.0, 1.0], [1.0, 0.0]]))
    result = expand_matrix(mat, wires=[0, 1], wire_order=[1, 0])
    expected = np.kron(np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[1.0, 0.0], [0.0, -1.0]]))
    assert np.allclose(result, expected)

def test_reduce_matrices_single_element_s0_11():
    """Reducing a single matrix returns it unchanged with its wires."""
    mat = np.array([[1.0, 0.0], [0.0, -1.0]])
    result, wires = reduce_matrices([(mat, [0])], lambda a, b: a @ b)
    assert np.allclose(result, mat)
    assert wires == [0]

def test_reduce_matrices_two_elements_s0_12():
    """Reducing two matrices expands and combines them."""
    mat1 = np.array([[1.0, 0.0], [0.0, -1.0]])
    mat2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    result, wires = reduce_matrices([(mat1, [0]), (mat2, [1])], lambda a, b: a @ b)
    assert wires == [0, 1]
    expected = np.kron(mat1, mat2)
    assert np.allclose(result, expected)

def test_reduce_matrices_uses_reduce_func_s0_13():
    """The provided reduce_func is applied cumulatively."""
    mat1 = np.array([[1.0, 0.0], [0.0, -1.0]])
    mat2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    result, _ = reduce_matrices([(mat1, [0]), (mat2, [0])], lambda a, b: a + b)
    assert np.allclose(result, mat1 + mat2)

def test_get_batch_size_no_batch_s0_14():
    """A tensor matching the expected shape has no batch dimension."""
    tensor = np.eye(2)
    assert get_batch_size(tensor, (2, 2), 4) is None

def test_get_batch_size_with_batch_s0_15():
    """A tensor with an extra leading dimension reports the batch size."""
    tensor = np.stack([np.eye(2), np.eye(2), np.eye(2)])
    assert get_batch_size(tensor, (2, 2), 4) == 3

def test_get_batch_size_flat_batch_s0_16():
    """A flat tensor larger than expected size reports a batch size."""
    tensor = np.ones(8)
    assert get_batch_size(tensor, (2, 2), 4) == 2

def test_expand_vector_no_original_wires_s0_17():
    """With no original wires, the vector is broadcast to the expanded size."""
    vector = np.array([2.0])
    result = expand_vector(vector, [], [0, 1])
    assert result.shape == (4,)
    assert np.allclose(result, 2.0 * np.ones(4))

def test_expand_vector_same_wires_s0_18():
    """Expanding to the same wires returns the same vector."""
    vector = np.array([1.0, 0.0])
    result = expand_vector(vector, [0], [0])
    assert np.allclose(result, vector)

def test_expand_vector_adds_wire_s0_19():
    """Expanding a single-qubit vector to two wires."""
    vector = np.array([1.0, 0.0])
    result = expand_vector(vector, [0], [0, 1])
    assert result.shape == (4,)
    assert np.allclose(result, np.array([1.0, 0.0, 0.0, 0.0]))

def test_expand_vector_reorders_wires_s0_20():
    """Expanding with a permuted wire order moves the subsystem."""
    vector = np.array([1.0, 0.0])
    result = expand_vector(vector, [0], [1, 0])
    assert result.shape == (4,)
    assert np.allclose(result, np.array([1.0, 0.0, 0.0, 0.0]))

def test_expand_vector_invalid_subsystems_raises_s0_21():
    """Raising when expanded_wires does not contain original_wires."""
    vector = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match='Invalid target subsystems'):
        expand_vector(vector, [2], [0, 1])

def test_expand_vector_wrong_length_raises_s0_22():
    """Raising when the vector length does not match the wires."""
    vector = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='Vector parameter must be of length'):
        expand_vector(vector, [0], [0, 1])

def test_convert_to_su2_identity_s0_23():
    """The identity is already in SU(2)."""
    U = np.eye(2, dtype=complex)
    result = convert_to_su2(U)
    assert np.allclose(result, np.eye(2))
    assert np.isclose(np.linalg.det(result), 1.0)

def test_convert_to_su2_phase_removed_s0_24():
    """A global phase is removed so the determinant becomes 1."""
    U = np.exp(1j * 0.7) * np.eye(2, dtype=complex)
    result = convert_to_su2(U)
    assert np.isclose(np.linalg.det(result), 1.0)
    assert np.allclose(result, np.eye(2))

def test_convert_to_su2_return_global_phase_s0_25():
    """Returning the global phase alongside the SU(2) matrix."""
    U = np.exp(1j * 0.7) * np.eye(2, dtype=complex)
    result, phase = convert_to_su2(U, return_global_phase=True)
    assert np.isclose(np.linalg.det(result), 1.0)
    assert np.isclose(phase, 0.7)

def test_convert_to_su2_batched_s0_26():
    """Batched conversion applies to each matrix in the batch."""
    U = np.stack([np.eye(2, dtype=complex), np.exp(1j * 0.5) * np.eye(2, dtype=complex)])
    result = convert_to_su2(U)
    assert result.shape == (2, 2, 2)
    for i in range(2):
        assert np.isclose(np.linalg.det(result[i]), 1.0)

def test_convert_to_su4_identity_s0_27():
    """The 4x4 identity is already in SU(4)."""
    U = np.eye(4, dtype=complex)
    result = convert_to_su4(U)
    assert np.allclose(result, np.eye(4))
    assert np.isclose(np.linalg.det(result), 1.0)

def test_convert_to_su4_phase_removed_s0_28():
    """A global phase is removed so the determinant becomes 1."""
    U = np.exp(1j * 0.9) * np.eye(4, dtype=complex)
    result = convert_to_su4(U)
    assert np.isclose(np.linalg.det(result), 1.0)
    assert np.allclose(result, np.eye(4))

def test_convert_to_su4_return_global_phase_s0_29():
    """Returning the global phase alongside the SU(4) matrix."""
    U = np.exp(1j * 0.9) * np.eye(4, dtype=complex)
    result, phase = convert_to_su4(U, return_global_phase=True)
    assert np.isclose(np.linalg.det(result), 1.0)
    assert np.isclose(phase, 0.9)

def test_convert_to_su4_batched_s0_30():
    """Batched conversion applies to each matrix in the batch."""
    U = np.stack([np.eye(4, dtype=complex), np.exp(1j * 0.3) * np.eye(4, dtype=complex)])
    result = convert_to_su4(U)
    assert result.shape == (2, 4, 4)
    for i in range(2):
        assert np.isclose(np.linalg.det(result[i]), 1.0)

# === Segment 1 ===
import numpy as np
import pytest
from scipy.sparse import csr_matrix, eye

from pennylane.math import matrix_manipulation as mm


class TestExpandMatrixEdgeCases:
    def test_expand_matrix_no_wires_returns_scalar(self):
        mat = np.array([[0.5 + 0.5j]])
        result = mm.expand_matrix(mat, wires=[], wire_order=[0, 1])
        assert result == complex(mat[0, 0])

    def test_expand_matrix_no_wires_no_wire_order(self):
        mat = np.array([[0.5 + 0.5j]])
        result = mm.expand_matrix(mat, wires=[])
        assert result == complex(mat[0, 0])

    def test_expand_matrix_wire_order_none_returns_same(self):
        mat = np.eye(2)
        result = mm.expand_matrix(mat, wires=[0], wire_order=None)
        assert np.allclose(result, mat)

    def test_expand_matrix_wire_order_equals_wires(self):
        mat = np.eye(2)
        result = mm.expand_matrix(mat, wires=[0], wire_order=[0])
        assert np.allclose(result, mat)

    def test_expand_matrix_int_wires(self):
        mat = np.eye(2)
        result = mm.expand_matrix(mat, wires=0, wire_order=[0, 1])
        assert result.shape == (4, 4)

    def test_expand_matrix_sparse_format_coo(self):
        mat = csr_matrix(np.eye(2))
        result = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1], sparse_format="coo")
        assert result.format == "coo"

    def test_expand_matrix_sparse_format_csc(self):
        mat = csr_matrix(np.eye(2))
        result = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1], sparse_format="csc")
        assert result.format == "csc"

    def test_expand_matrix_batched(self):
        mat = np.array([np.eye(2), np.eye(2) * 2])
        result = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1])
        assert result.shape == (2, 4, 4)

    def test_expand_matrix_batched_with_wire_difference(self):
        mat = np.array([np.eye(2), np.eye(2) * 2])
        result = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1, 2])
        assert result.shape == (2, 8, 8)

    def test_expand_matrix_qudit_dim(self):
        mat = np.eye(3)
        result = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1])
        assert result.shape == (9, 9)

    def test_expand_matrix_sparse_batched(self):
        mat = csr_matrix(np.eye(2))
        result = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1])
        assert result.shape == (4, 4)


class TestPermuteSparseMatrix:
    def test_permute_sparse_matrix_no_permutation(self):
        mat = csr_matrix(np.eye(4))
        result = mm._permute_sparse_matrix(mat, [0, 1], [0, 1])
        assert np.allclose(result.toarray(), np.eye(4))

    def test_permute_sparse_matrix_with_permutation(self):
        mat = csr_matrix(np.eye(4))
        result = mm._permute_sparse_matrix(mat, [1, 0], [0, 1])
        assert result.shape == (4, 4)


class TestPermuteDenseMatrix:
    def test_permute_dense_matrix_same_wires(self):
        mat = np.eye(4)
        result = mm._permute_dense_matrix(mat, [0, 1], [0, 1], None)
        assert np.allclose(result, mat)

    def test_permute_dense_matrix_batched(self):
        mat = np.array([np.eye(4), np.eye(4)])
        result = mm._permute_dense_matrix(mat, [1, 0], [0, 1], 2)
        assert result.shape == (2, 4, 4)

    def test_permute_dense_matrix_qudit_dim(self):
        mat = np.eye(9)
        result = mm._permute_dense_matrix(mat, [1, 0], [0, 1], None, qudit_dim=3)
        assert result.shape == (9, 9)


class TestSparseSwapMat:
    def test_sparse_swap_mat_same_qubit(self):
        result = mm._sparse_swap_mat(0, 0, 2)
        assert np.allclose(result.toarray(), np.eye(4))

    def test_sparse_swap_mat_swap(self):
        result = mm._sparse_swap_mat(0, 1, 2)
        expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
        assert np.allclose(result.toarray(), expected)


class TestPermutationSparseMatrix:
    def test_permutation_sparse_matrix_identity(self):
        result = mm._permutation_sparse_matrix([0, 1], [0, 1])
        assert result is None

    def test_permutation_sparse_matrix_swap(self):
        result = mm._permutation_sparse_matrix([1, 0], [0, 1])
        assert result is not None
        assert result.shape == (4, 4)


class TestReduceMatrices:
    def test_reduce_matrices_single(self):
        mat = np.eye(2)
        result, wires = mm.reduce_matrices([(mat, [0])], lambda a, b: a @ b)
        assert np.allclose(result, mat)
        assert wires == [0]

    def test_reduce_matrices_multiple(self):
        mat1 = np.eye(2)
        mat2 = np.eye(2) * 2
        result, wires = mm.reduce_matrices(
            [(mat1, [0]), (mat2, [1])], lambda a, b: a @ b
        )
        assert result.shape == (4, 4)
        assert wires == [0, 1]


class TestGetBatchSize:
    def test_get_batch_size_no_batch(self):
        tensor = np.eye(2)
        result = mm.get_batch_size(tensor, (2, 2), 4)
        assert result is None

    def test_get_batch_size_with_batch(self):
        tensor = np.array([np.eye(2), np.eye(2)])
        result = mm.get_batch_size(tensor, (2, 2), 4)
        assert result == 2

    def test_get_batch_size_larger(self):
        tensor = np.zeros((3, 2, 2))
        result = mm.get_batch_size(tensor, (2, 2), 4)
        assert result == 3


class TestExpandVector:
    def test_expand_vector_empty_original_wires(self):
        # A scalar-like input (shape (1,)) squeezes to a scalar and broadcasts
        vector = np.array([1.0])
        result = mm.expand_vector(vector, [], [0, 1])
        assert result.shape == (4,)

    def test_expand_vector_int_expanded_wires(self):
        vector = np.array([1.0, 0.0])
        result = mm.expand_vector(vector, [0], 2)
        assert result.shape == (4,)

    def test_expand_vector_invalid_subsystems(self):
        vector = np.array([1.0, 0.0])
        with pytest.raises(ValueError, match="Invalid target subsystems"):
            mm.expand_vector(vector, [2], [0, 1])

    def test_expand_vector_wrong_length(self):
        # length 5 is not a valid qudit_order**N for N=1 (qudit_order would be 5,
        # but 5**1 == 5, so use a length that doesn't match a power)
        vector = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        with pytest.raises(ValueError, match="Vector parameter must be of length"):
            mm.expand_vector(vector, [0, 1], [0, 1, 2])

    def test_expand_vector_no_extra_dims(self):
        vector = np.array([1.0, 0.0])
        result = mm.expand_vector(vector, [0], [0])
        assert result.shape == (2,)

    def test_expand_vector_with_extra_dims(self):
        vector = np.array([1.0, 0.0])
        result = mm.expand_vector(vector, [0], [0, 1, 2])
        assert result.shape == (8,)


class TestConvertToSU2:
    def test_convert_to_su2_identity(self):
        U = np.eye(2, dtype=complex)
        result = mm.convert_to_su2(U)
        assert np.allclose(result, np.eye(2))

    def test_convert_to_su2_return_phase(self):
        U = np.eye(2, dtype=complex) * 1j
        result, phase = mm.convert_to_su2(U, return_global_phase=True)
        assert np.allclose(result, np.eye(2))
        assert np.isclose(phase, np.pi / 4)

    def test_convert_to_su2_batched(self):
        U = np.array([np.eye(2, dtype=complex), np.eye(2, dtype=complex) * 1j])
        result = mm.convert_to_su2(U)
        assert result.shape == (2, 2, 2)

    def test_convert_to_su2_batched_return_phase(self):
        U = np.array([np.eye(2, dtype=complex), np.eye(2, dtype=complex) * 1j])
        result, phase = mm.convert_to_su2(U, return_global_phase=True)
        assert result.shape == (2, 2, 2)
        assert phase.shape == (2,)


class TestConvertToSU4:
    def test_convert_to_su4_identity(self):
        U = np.eye(4, dtype=complex)
        result = mm.convert_to_su4(U)
        assert np.allclose(result, np.eye(4))

    def test_convert_to_su4_return_phase(self):
        U = np.eye(4, dtype=complex) * 1j
        result, phase = mm.convert_to_su4(U, return_global_phase=True)
        assert np.allclose(result, np.eye(4))
        assert np.isclose(phase, np.pi / 8)

    def test_convert_to_su4_batched(self):
        U = np.array([np.eye(4, dtype=complex), np.eye(4, dtype=complex) * 1j])
        result = mm.convert_to_su4(U)
        assert result.shape == (2, 4, 4)

    def test_convert_to_su4_batched_return_phase(self):
        U = np.array([np.eye(4, dtype=complex), np.eye(4, dtype=complex) * 1j])
        result, phase = mm.convert_to_su4(U, return_global_phase=True)
        assert result.shape == (2, 4, 4)
        assert phase.shape == (2,)

# === Segment 2 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import expand_matrix

def test_expand_matrix_batched_with_wire_difference_s2_1():
    """Batched matrix with a wire difference triggers the batch_dim branch (line 153)."""
    batch = np.stack([np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([[0.0, 1.0], [1.0, 0.0]])])
    assert batch.shape == (2, 2, 2)
    result = expand_matrix(batch, wires=[0], wire_order=[0, 1])
    assert result.shape == (2, 4, 4)
    expected = np.stack([np.kron(batch[0], np.eye(2)), np.kron(batch[1], np.eye(2))])
    assert np.allclose(result, expected)

# === Segment 3 ===
import numpy as np
import pytest
from pennylane import math
from pennylane.math.matrix_manipulation import get_batch_size

def test_get_batch_size_exception_branch_s3_1(monkeypatch):
    """Cover the `if not math.is_abstract(tensor)` branch in get_batch_size.

    Force `math.size` to raise so the except block executes, then check the
    is_abstract branch is evaluated.
    """

    def raising_size(tensor):
        raise ValueError('forced failure')
    monkeypatch.setattr(math, 'size', raising_size)
    tensor = np.eye(2)
    with pytest.raises(ValueError, match='forced failure'):
        get_batch_size(tensor, (2, 2), 4)

# === Segment 4 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import expand_matrix

def test_expand_matrix_batch_of_matrices_s4_1():
    """Expanding a batch of matrices should hit the batch_matrices branch (line 154)."""
    batch = np.array([[[1.0, 0.0], [0.0, -1.0]], [[0.0, 1.0], [1.0, 0.0]]])
    result = expand_matrix(batch, wires=[0], wire_order=[0, 1])
    expected = np.array([np.kron(m, np.eye(2)) for m in batch])
    assert result.shape == (2, 4, 4)
    assert np.allclose(result, expected)

def test_expand_matrix_batch_on_second_wire_s4_2():
    """Batch expansion when the matrix acts on the second wire."""
    batch = np.array([[[1.0, 0.0], [0.0, -1.0]], [[0.0, 1.0], [1.0, 0.0]]])
    result = expand_matrix(batch, wires=[1], wire_order=[0, 1])
    expected = np.array([np.kron(np.eye(2), m) for m in batch])
    assert result.shape == (2, 4, 4)
    assert np.allclose(result, expected)

# === Segment 5 ===
import numpy as np
import pytest
from scipy.sparse import csr_matrix, issparse
from pennylane.math.matrix_manipulation import expand_matrix

def test_expand_matrix_wire_difference_dense_s5_1():
    """Line 159: dense matrix with a wire difference triggers kron_interface."""
    mat = np.array([[1.0, 0.0], [0.0, -1.0]])
    result = expand_matrix(mat, wires=[0], wire_order=[0, 1])
    expected = np.kron(mat, np.eye(2))
    assert result.shape == (4, 4)
    assert np.allclose(result, expected)

def test_expand_matrix_wire_difference_dense_second_wire_s5_2():
    """Line 159: dense matrix placed on second wire with wire difference."""
    mat = np.array([[1.0, 0.0], [0.0, -1.0]])
    result = expand_matrix(mat, wires=[1], wire_order=[0, 1])
    expected = np.kron(np.eye(2), mat)
    assert result.shape == (4, 4)
    assert np.allclose(result, expected)

def test_expand_matrix_wire_difference_sparse_s5_3():
    """Line 159: sparse matrix with a wire difference triggers kron_interface."""
    mat = csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]]))
    result = expand_matrix(mat, wires=[0], wire_order=[0, 1])
    assert issparse(result)
    assert result.shape == (4, 4)
    expected = np.kron(np.array([[1.0, 0.0], [0.0, -1.0]]), np.eye(2))
    assert np.allclose(result.toarray(), expected)

def test_expand_matrix_wire_difference_three_wires_s5_4():
    """Line 159: expanding to three wires with a non-trivial wire difference."""
    mat = np.array([[1.0, 0.0], [0.0, -1.0]])
    result = expand_matrix(mat, wires=[0], wire_order=[0, 1, 2])
    expected = np.kron(mat, np.eye(4))
    assert result.shape == (8, 8)
    assert np.allclose(result, expected)
