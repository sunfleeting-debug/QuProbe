# === Segment 0 ===
import numpy as np
import pytest
from scipy.sparse import csr_matrix, issparse
from pennylane.math import matrix_manipulation as mm

def test_expand_matrix_identity_when_wire_order_matches_s0_1_s0_1():
    mat = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = mm.expand_matrix(mat, wires=[0], wire_order=[0])
    assert np.allclose(result, mat)

def test_expand_matrix_none_wire_order_returns_input_s0_2_s0_2():
    mat = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = mm.expand_matrix(mat, wires=[0], wire_order=None)
    assert np.allclose(result, mat)

def test_expand_matrix_single_qubit_to_two_wires_s0_3_s0_3():
    mat = np.array([[1.0, 0.0], [0.0, -1.0]])
    result = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1])
    expected = np.kron(mat, np.eye(2))
    assert np.allclose(result, expected)

def test_expand_matrix_single_qubit_on_second_wire_s0_4_s0_4():
    mat = np.array([[1.0, 0.0], [0.0, -1.0]])
    result = mm.expand_matrix(mat, wires=[1], wire_order=[0, 1])
    expected = np.kron(np.eye(2), mat)
    assert np.allclose(result, expected)

def test_expand_matrix_int_wires_s0_5_s0_5():
    mat = np.array([[1.0, 0.0], [0.0, -1.0]])
    result = mm.expand_matrix(mat, wires=0, wire_order=[0, 1])
    expected = np.kron(mat, np.eye(2))
    assert np.allclose(result, expected)

def test_expand_matrix_permutes_wires_s0_6_s0_6():
    mat = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = mm.expand_matrix(mat, wires=[0], wire_order=[1, 0])
    expected = np.kron(np.eye(2), mat)
    assert np.allclose(result, expected)

def test_expand_matrix_two_qubit_permutation_s0_7_s0_7():
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    result = mm.expand_matrix(cnot, wires=[0, 1], wire_order=[1, 0])
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    expected = swap @ cnot @ swap
    assert np.allclose(result, expected)

def test_expand_matrix_sparse_interface_s0_8_s0_8():
    mat = csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]]))
    result = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1])
    assert issparse(result)
    expected = np.kron(np.array([[1.0, 0.0], [0.0, -1.0]]), np.eye(2))
    assert np.allclose(result.toarray(), expected)

def test_expand_matrix_sparse_format_argument_s0_9_s0_9():
    mat = csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]]))
    result = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1], sparse_format='csc')
    assert result.format == 'csc'

def test_expand_matrix_batched_s0_10_s0_10():
    batch = np.stack([np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([[0.0, 1.0], [1.0, 0.0]])])
    result = mm.expand_matrix(batch, wires=[0], wire_order=[0, 1])
    assert result.shape == (2, 4, 4)
    assert np.allclose(result[0], np.kron(batch[0], np.eye(2)))
    assert np.allclose(result[1], np.kron(batch[1], np.eye(2)))

def test_expand_matrix_empty_wires_1x1_s0_11_s0_11():
    mat = np.array([[0.5 + 0.5j]])
    result = mm.expand_matrix(mat, wires=[], wire_order=[0])
    assert result == complex(mat[0, 0])

def test_permute_dense_matrix_identity_s0_12_s0_12():
    mat = np.eye(4)
    result = mm._permute_dense_matrix(mat, [0, 1], [0, 1], None)
    assert np.allclose(result, mat)

def test_permute_dense_matrix_swap_s0_13_s0_13():
    mat = np.arange(16).reshape(4, 4)
    result = mm._permute_dense_matrix(mat, [0, 1], [1, 0], None)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    expected = swap @ mat @ swap
    assert np.allclose(result, expected)

def test_permute_dense_matrix_batched_s0_14_s0_14():
    mat = np.arange(32).reshape(2, 4, 4)
    result = mm._permute_dense_matrix(mat, [0, 1], [1, 0], 2)
    assert result.shape == (2, 4, 4)

def test_sparse_swap_mat_swaps_qubits_s0_15_s0_15():
    swap = mm._sparse_swap_mat(0, 1, 2)
    assert issparse(swap)
    expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    assert np.allclose(swap.toarray(), expected)

def test_sparse_swap_mat_same_qubit_is_identity_s0_16_s0_16():
    swap = mm._sparse_swap_mat(0, 0, 2)
    assert np.allclose(swap.toarray(), np.eye(4))

def test_permutation_sparse_matrix_identity_s0_17_s0_17():
    result = mm._permutation_sparse_matrix([0, 1], [0, 1])
    assert result is None

def test_permutation_sparse_matrix_swap_s0_18_s0_18():
    result = mm._permutation_sparse_matrix([0, 1], [1, 0])
    assert issparse(result)
    expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    assert np.allclose(result.toarray(), expected)

def test_reduce_matrices_single_element_s0_19_s0_19():
    mat = np.array([[1.0, 0.0], [0.0, -1.0]])
    result, wires = mm.reduce_matrices([(mat, [0])], lambda a, b: a @ b)
    assert np.allclose(result, mat)
    assert wires == [0]

def test_reduce_matrices_two_elements_s0_20_s0_20():
    z = np.array([[1.0, 0.0], [0.0, -1.0]])
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    result, wires = mm.reduce_matrices([(z, [0]), (x, [1])], lambda a, b: a @ b)
    expected = np.kron(z, x)
    assert np.allclose(result, expected)
    assert wires == [0, 1]

def test_get_batch_size_no_batch_s0_21_s0_21():
    tensor = np.eye(2)
    assert mm.get_batch_size(tensor, (2, 2), 4) is None

def test_get_batch_size_with_batch_s0_22_s0_22():
    tensor = np.zeros((3, 2, 2))
    assert mm.get_batch_size(tensor, (2, 2), 4) == 3

def test_get_batch_size_larger_ndim_s0_23_s0_23():
    tensor = np.zeros((5, 3, 2, 2))
    assert mm.get_batch_size(tensor, (2, 2), 4) == 15

def test_expand_vector_no_original_wires_s0_24_s0_24():
    vec = np.array([1.0])
    result = mm.expand_vector(vec, [], [0, 1])
    assert result.shape == (4,)
    assert np.allclose(result, np.ones(4))

def test_expand_vector_same_wires_s0_25_s0_25():
    vec = np.array([1.0, 0.0])
    result = mm.expand_vector(vec, [0], [0])
    assert np.allclose(result, vec)

def test_expand_vector_invalid_target_subsystems_s0_26_s0_26():
    vec = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match='Invalid target subsystems'):
        mm.expand_vector(vec, [2], [0, 1])

def test_convert_to_su2_identity_s0_27_s0_27():
    U = np.eye(2, dtype=complex)
    result = mm.convert_to_su2(U)
    assert np.allclose(result, np.eye(2))
    assert np.isclose(np.linalg.det(result), 1.0)

def test_convert_to_su2_global_phase_s0_28_s0_28():
    U = np.eye(2, dtype=complex) * np.exp(1j * 0.5)
    result = mm.convert_to_su2(U)
    assert np.isclose(np.linalg.det(result), 1.0)

def test_convert_to_su2_batched_s0_29_s0_29():
    U = np.stack([np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex)])
    result = mm.convert_to_su2(U)
    assert result.shape == (2, 2, 2)
    for i in range(2):
        assert np.isclose(np.linalg.det(result[i]), 1.0)

def test_convert_to_su4_identity_s0_30_s0_30():
    U = np.eye(4, dtype=complex)
    result = mm.convert_to_su4(U)
    assert np.allclose(result, np.eye(4))
    assert np.isclose(np.linalg.det(result), 1.0)

def test_convert_to_su4_global_phase_s0_31_s0_31():
    U = np.eye(4, dtype=complex) * np.exp(1j * 0.8)
    result = mm.convert_to_su4(U)
    assert np.isclose(np.linalg.det(result), 1.0)

def test_convert_to_su4_batched_s0_32_s0_32():
    U = np.stack([np.eye(4, dtype=complex), np.eye(4, dtype=complex) * np.exp(1j)])
    result = mm.convert_to_su4(U)
    assert result.shape == (2, 4, 4)
    for i in range(2):
        assert np.isclose(np.linalg.det(result[i]), 1.0)
import numpy as np
import pytest
from scipy.sparse import csr_matrix, issparse
from pennylane.math import matrix_manipulation as mm

def test_expand_matrix_no_wires_returns_scalar_s1_1_s0_33():
    """A (1, 1) matrix with no wires should collapse to a complex scalar."""
    mat = np.array([[0.5 + 0.5j]])
    result = mm.expand_matrix(mat, wires=[], wire_order=[0, 1])
    assert isinstance(result, complex)
    assert result == 0.5 + 0.5j

def test_expand_matrix_wire_order_none_returns_input_s1_2_s0_34():
    mat = np.eye(4)
    result = mm.expand_matrix(mat, wires=[0, 1], wire_order=None)
    assert result is mat

def test_expand_matrix_wire_order_equals_wires_returns_input_s1_3_s0_35():
    mat = np.eye(4)
    result = mm.expand_matrix(mat, wires=[0, 1], wire_order=[0, 1])
    assert result is mat

def test_expand_matrix_int_wire_is_accepted_s1_4_s0_36():
    mat = np.array([[0, 1], [1, 0]])
    result = mm.expand_matrix(mat, wires=0, wire_order=[0, 1])
    expected = np.kron(mat, np.eye(2))
    assert np.allclose(result, expected)

def test_expand_matrix_sparse_format_argument_s1_5_s0_37():
    mat = csr_matrix(np.array([[0, 1], [1, 0]]))
    result = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1], sparse_format='csc')
    assert issparse(result)
    assert result.format == 'csc'

def test_expand_matrix_sparse_default_format_is_csr_s1_6_s0_38():
    mat = csr_matrix(np.array([[0, 1], [1, 0]]))
    result = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1])
    assert issparse(result)
    assert result.format == 'csr'

def test_expand_matrix_batched_dense_s1_7_s0_39():
    batch = np.stack([np.eye(2), np.array([[0, 1], [1, 0]])])
    result = mm.expand_matrix(batch, wires=[0], wire_order=[0, 1])
    assert result.shape == (2, 4, 4)
    assert np.allclose(result[0], np.eye(4))
    assert np.allclose(result[1], np.kron(np.array([[0, 1], [1, 0]]), np.eye(2)))

def test_expand_matrix_batched_sparse_s1_8_s0_40():
    batch = np.stack([np.eye(2), np.array([[0, 1], [1, 0]])])
    result = mm.expand_matrix(batch, wires=[0], wire_order=[0, 1])
    assert result.shape == (2, 4, 4)

def test_expand_matrix_qudit_dim_three_s1_9_s0_41():
    """Non-qubit qudit dimension should be inferred from matrix size."""
    mat = np.eye(3)
    result = mm.expand_matrix(mat, wires=[0], wire_order=[0, 1])
    assert result.shape == (9, 9)
    assert np.allclose(result, np.kron(np.eye(3), np.eye(3)))

def test_expand_matrix_permutation_of_wires_s1_10_s0_42():
    mat = np.array([[0, 1], [1, 0]])
    result = mm.expand_matrix(mat, wires=[1], wire_order=[0, 1])
    expected = np.kron(np.eye(2), mat)
    assert np.allclose(result, expected)

def test_permute_sparse_matrix_identity_when_orders_match_s1_11_s0_43():
    mat = csr_matrix(np.eye(4))
    result = mm._permute_sparse_matrix(mat, [0, 1], [0, 1])
    assert np.allclose(result.toarray(), np.eye(4))

def test_permutation_sparse_matrix_returns_none_when_already_ordered_s1_12_s0_44():
    U = mm._permutation_sparse_matrix([0, 1], [0, 1])
    assert U is None

def test_permutation_sparse_matrix_swaps_s1_13_s0_45():
    U = mm._permutation_sparse_matrix([1, 0], [0, 1])
    assert U is not None
    expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    assert np.allclose(U.toarray(), expected)

def test_permute_dense_matrix_no_change_s1_14_s0_46():
    mat = np.eye(4)
    result = mm._permute_dense_matrix(mat, [0, 1], [0, 1], None)
    assert result is mat

def test_permute_dense_matrix_batched_s1_15_s0_47():
    mat = np.stack([np.eye(4), np.eye(4)])
    result = mm._permute_dense_matrix(mat, [1, 0], [0, 1], batch_dim=2)
    assert result.shape == (2, 4, 4)

def test_sparse_swap_mat_same_qubit_is_identity_s1_16_s0_48():
    S = mm._sparse_swap_mat(0, 0, 2)
    assert np.allclose(S.toarray(), np.eye(4))

def test_sparse_swap_mat_swaps_qubits_s1_17_s0_49():
    S = mm._sparse_swap_mat(0, 1, 2)
    expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    assert np.allclose(S.toarray(), expected)

def test_reduce_matrices_single_element_s1_18_s0_50():
    mat = np.eye(2)
    result, wires = mm.reduce_matrices([(mat, [0])], lambda a, b: a @ b)
    assert np.allclose(result, mat)
    assert wires == [0]

def test_reduce_matrices_multiple_elements_s1_19_s0_51():
    a = np.array([[0, 1], [1, 0]])
    b = np.array([[1, 0], [0, -1]])
    result, wires = mm.reduce_matrices([(a, [0]), (b, [1])], lambda x, y: x @ y)
    assert wires == [0, 1]
    expected = np.kron(a, b)
    assert np.allclose(result, expected)

def test_get_batch_size_no_batch_s1_20_s0_52():
    tensor = np.eye(2)
    assert mm.get_batch_size(tensor, (2, 2), 4) is None

def test_get_batch_size_with_batch_s1_21_s0_53():
    tensor = np.zeros((3, 2, 2))
    assert mm.get_batch_size(tensor, (2, 2), 4) == 3

def test_get_batch_size_returns_none_for_abstract_tensor_s1_22_s0_54():
    """When math.size raises and the tensor is abstract, return None."""
    from unittest.mock import patch

    class AbstractTensor:
        pass
    with patch.object(mm.math, 'size', side_effect=TypeError('abstract')):
        with patch.object(mm.math, 'is_abstract', return_value=True):
            result = mm.get_batch_size(AbstractTensor(), (2, 2), 4)
    assert result is None

def test_expand_vector_no_original_wires_s1_23_s0_55():
    """With no original wires, the scalar value is broadcast over the expanded space."""
    v = np.array([1.0])
    result = mm.expand_vector(v, [], [0, 1])
    assert result.shape == (4,)
    assert np.allclose(result, np.ones(4))

def test_expand_vector_integer_expanded_wires_s1_24_s0_56():
    v = np.array([1.0, 0.0])
    result = mm.expand_vector(v, [0], 2)
    assert result.shape == (4,)

def test_expand_vector_invalid_subsystems_raises_s1_25_s0_57():
    v = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match='Invalid target subsystems'):
        mm.expand_vector(v, [2], [0, 1])

def test_expand_vector_identity_when_no_extra_wires_s1_26_s0_58():
    v = np.array([1.0, 0.0])
    result = mm.expand_vector(v, [0], [0])
    assert np.allclose(result, v)

def test_convert_to_su2_returns_su2_s1_27_s0_59():
    U = np.array([[1j, 0], [0, 1j]])
    result = mm.convert_to_su2(U)
    det = np.linalg.det(result)
    assert np.isclose(det, 1.0)

def test_convert_to_su2_return_global_phase_s1_28_s0_60():
    U = np.array([[1j, 0], [0, 1j]])
    result, phase = mm.convert_to_su2(U, return_global_phase=True)
    assert np.isclose(np.linalg.det(result), 1.0)
    assert np.isclose(phase, np.angle(np.linalg.det(U)) / 2)

def test_convert_to_su2_batched_s1_29_s0_61():
    U = np.stack([np.array([[1j, 0], [0, 1j]]), np.eye(2, dtype=complex)])
    result = mm.convert_to_su2(U)
    assert result.shape == (2, 2, 2)
    for i in range(2):
        assert np.isclose(np.linalg.det(result[i]), 1.0)

def test_convert_to_su2_batched_return_phase_s1_30_s0_62():
    U = np.stack([np.array([[1j, 0], [0, 1j]]), np.eye(2, dtype=complex)])
    result, phase = mm.convert_to_su2(U, return_global_phase=True)
    assert result.shape == (2, 2, 2)
    assert phase.shape == (2,)

def test_convert_to_su4_returns_su4_s1_31_s0_63():
    U = np.eye(4, dtype=complex) * 1j
    result = mm.convert_to_su4(U)
    assert np.isclose(np.linalg.det(result), 1.0)

def test_convert_to_su4_return_global_phase_s1_32_s0_64():
    U = np.eye(4, dtype=complex) * 1j
    result, phase = mm.convert_to_su4(U, return_global_phase=True)
    assert np.isclose(np.linalg.det(result), 1.0)
    assert np.isclose(phase, np.angle(np.linalg.det(U)) / 4)

def test_convert_to_su4_batched_s1_33_s0_65():
    U = np.stack([np.eye(4, dtype=complex) * 1j, np.eye(4, dtype=complex)])
    result = mm.convert_to_su4(U)
    assert result.shape == (2, 4, 4)
    for i in range(2):
        assert np.isclose(np.linalg.det(result[i]), 1.0)

def test_convert_to_su4_batched_return_phase_s1_34_s0_66():
    U = np.stack([np.eye(4, dtype=complex) * 1j, np.eye(4, dtype=complex)])
    result, phase = mm.convert_to_su4(U, return_global_phase=True)
    assert result.shape == (2, 4, 4)
    assert phase.shape == (2,)

# === Segment 1 ===
import numpy as np
import pytest
from unittest.mock import patch
import pennylane.math.matrix_manipulation as mm

def test_get_batch_size_ndim_greater_size_equal_s1_1():
    """Batch size should be returned when ndim exceeds expected but size matches expected_size."""
    tensor = np.zeros((2, 2, 2))
    expected_shape = (2, 2)
    expected_size = 8
    result = mm.get_batch_size(tensor, expected_shape, expected_size)
    assert result == 1

def test_get_batch_size_ndim_equal_size_greater_s1_2():
    """Batch size should be returned when size exceeds expected but ndim matches expected_shape length."""
    tensor = np.zeros((2, 4))
    expected_shape = (2, 2)
    expected_size = 4
    result = mm.get_batch_size(tensor, expected_shape, expected_size)
    assert result == 2
