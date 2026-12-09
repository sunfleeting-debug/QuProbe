# === Segment 0 ===
import numpy as np
import pytest
from scipy.sparse import csr_matrix, issparse
from pennylane.math.matrix_manipulation import expand_matrix, reduce_matrices, get_batch_size, expand_vector, convert_to_su2, convert_to_su4, _permute_sparse_matrix, _permute_dense_matrix, _sparse_swap_mat, _permutation_sparse_matrix
X = np.array([[0, 1], [1, 0]])
I2 = np.eye(2)

def test_expand_matrix_int_wires_s0_1():
    mat = np.eye(2)
    res = expand_matrix(mat, 0)
    assert np.allclose(res, mat)

def test_expand_matrix_empty_wires_returns_scalar_s0_2():
    mat = np.array([[3.0 + 1j]])
    res = expand_matrix(mat, [], wire_order=[0])
    assert isinstance(res, complex)
    assert res == 3.0 + 1j

def test_expand_matrix_empty_wires_no_wire_order_s0_3():
    mat = np.array([[5.0]])
    res = expand_matrix(mat, [])
    assert res == 5.0

def test_expand_matrix_early_return_none_wire_order_s0_4():
    mat = np.eye(4)
    res = expand_matrix(mat, [0, 1])
    assert res is mat

def test_expand_matrix_early_return_equal_wire_order_s0_5():
    mat = np.eye(4)
    res = expand_matrix(mat, [0, 1], wire_order=[0, 1])
    assert res is mat

def test_expand_matrix_simple_identity_padding_s0_6():
    mat = X
    res = expand_matrix(mat, [1], wire_order=[0, 1])
    expected = np.kron(I2, mat)
    assert np.allclose(res, expected)

def test_expand_matrix_wire_difference_s0_7():
    mat = np.kron(X, X)
    res = expand_matrix(mat, [0, 2], wire_order=[0, 1, 2])
    expected = np.kron(np.kron(X, I2), X)
    assert res.shape == (8, 8)
    assert np.allclose(res, expected)

def test_expand_matrix_batched_s0_8():
    mat = np.array([np.eye(2), X])
    res = expand_matrix(mat, [0], wire_order=[0, 1])
    assert res.shape == (2, 4, 4)
    assert np.allclose(res[0], np.eye(4))
    assert np.allclose(res[1], np.kron(X, I2))

def test_expand_matrix_batched_with_wire_difference_s0_9():
    mat = np.array([np.kron(X, X), np.kron(X, X)])
    res = expand_matrix(mat, [0, 2], wire_order=[0, 1, 2])
    assert res.shape == (2, 8, 8)
    expected = np.kron(np.kron(X, I2), X)
    assert np.allclose(res[0], expected)
    assert np.allclose(res[1], expected)

def test_expand_matrix_scipy_interface_s0_10():
    mat = csr_matrix(X)
    res = expand_matrix(mat, [0], wire_order=[0, 1])
    assert issparse(res)
    expected = np.kron(X, I2)
    assert np.allclose(res.toarray(), expected)

def test_expand_matrix_scipy_sparse_format_s0_11():
    mat = csr_matrix(X)
    res = expand_matrix(mat, [0], wire_order=[0, 1], sparse_format='coo')
    assert res.format == 'coo'

def test_expand_matrix_scipy_with_wire_difference_s0_12():
    mat = csr_matrix(np.kron(X, X))
    res = expand_matrix(mat, [0, 2], wire_order=[0, 1, 2])
    assert issparse(res)
    expected = np.kron(np.kron(X, I2), X)
    assert res.shape == (8, 8)
    assert np.allclose(res.toarray(), expected)

def test_expand_matrix_pre_post_identities_s0_13():
    mat = X
    res = expand_matrix(mat, [1], wire_order=[0, 1, 2])
    expected = np.kron(np.kron(I2, mat), I2)
    assert np.allclose(res, expected)

def test_expand_matrix_zero_pre_identities_s0_14():
    mat = X
    res = expand_matrix(mat, [0], wire_order=[0, 1, 2])
    expected = np.kron(np.kron(mat, I2), I2)
    assert np.allclose(res, expected)

def test_expand_matrix_zero_post_identities_s0_15():
    mat = X
    res = expand_matrix(mat, [2], wire_order=[0, 1, 2])
    expected = np.kron(np.kron(I2, I2), mat)
    assert np.allclose(res, expected)

def test_expand_matrix_qudit_dim_s0_16():
    mat = np.eye(3)
    res = expand_matrix(mat, [0], wire_order=[0, 1])
    assert res.shape == (9, 9)

def test_permute_sparse_matrix_identity_s0_17():
    mat = csr_matrix(np.eye(4))
    res = _permute_sparse_matrix(mat, [0, 1], [0, 1])
    assert np.allclose(res.toarray(), np.eye(4))

def test_permute_sparse_matrix_swaps_s0_18():
    mat = csr_matrix(np.eye(4))
    res = _permute_sparse_matrix(mat, [0, 1], [1, 0])
    assert np.allclose(res.toarray(), np.eye(4))

def test_sparse_swap_mat_shape_s0_19():
    mat = _sparse_swap_mat(0, 1, 2)
    assert mat.shape == (4, 4)

def test_sparse_swap_mat_same_index_s0_20():
    mat = _sparse_swap_mat(0, 0, 2)
    assert np.allclose(mat.toarray(), np.eye(4))

def test_permutation_sparse_matrix_none_when_equal_s0_21():
    res = _permutation_sparse_matrix([0, 1], [0, 1])
    assert res is None

def test_permutation_sparse_matrix_swaps_s0_22():
    res = _permutation_sparse_matrix([0, 1], [1, 0])
    assert res is not None
    assert res.shape == (4, 4)

def test_permute_dense_matrix_equal_s0_23():
    mat = np.eye(4)
    res = _permute_dense_matrix(mat, [0, 1], [0, 1], None)
    assert res is mat

def test_permute_dense_matrix_swap_s0_24():
    mat = np.arange(16).reshape(4, 4)
    res = _permute_dense_matrix(mat, [0, 1], [1, 0], None)
    assert res.shape == (4, 4)

def test_permute_dense_matrix_batched_s0_25():
    mat = np.arange(32).reshape(2, 4, 4)
    res = _permute_dense_matrix(mat, [0, 1], [1, 0], 2)
    assert res.shape == (2, 4, 4)

def test_reduce_matrices_basic_s0_26():
    gen = [(np.eye(2), [0]), (X, [1])]
    res, wires = reduce_matrices(gen, lambda a, b: a @ b)
    assert wires == [0, 1]
    assert res.shape == (4, 4)

def test_reduce_matrices_empty_raises_s0_27():
    with pytest.raises(TypeError):
        reduce_matrices([], lambda a, b: a @ b)

def test_reduce_matrices_single_s0_28():
    gen = [(np.eye(2), [0])]
    res, wires = reduce_matrices(gen, lambda a, b: a @ b)
    assert wires == [0]
    assert np.allclose(res, np.eye(2))

def test_get_batch_size_no_batch_s0_29():
    tensor = np.eye(2)
    assert get_batch_size(tensor, (2, 2), 4) is None

def test_get_batch_size_batched_s0_30():
    tensor = np.zeros((3, 2, 2))
    assert get_batch_size(tensor, (2, 2), 4) == 3

def test_get_batch_size_larger_size_s0_31():
    tensor = np.zeros((5, 4, 4))
    assert get_batch_size(tensor, (4, 4), 16) == 5

def test_get_batch_size_exact_expected_s0_32():
    tensor = np.zeros(4)
    assert get_batch_size(tensor, (4,), 4) is None

def test_expand_vector_simple_s0_33():
    vec = np.array([1.0, 0.0])
    res = expand_vector(vec, [0], [0, 1])
    assert res.shape == (4,)

def test_expand_vector_empty_original_wires_s0_34():
    vec = np.array([2.0])
    res = expand_vector(vec, [], [0, 1])
    assert res.shape == (4,)
    assert np.allclose(res, 2.0)

def test_expand_vector_integral_expanded_wires_s0_35():
    vec = np.array([1.0, 0.0])
    res = expand_vector(vec, [0], 2)
    assert res.shape == (4,)

def test_expand_vector_invalid_subsystems_s0_36():
    vec = np.array([1.0, 0.0])
    with pytest.raises(ValueError):
        expand_vector(vec, [0, 1], [0])

def test_expand_vector_wrong_length_s0_37():
    vec = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        expand_vector(vec, [0, 1], [0, 1, 2])

def test_expand_vector_no_extra_dims_s0_38():
    vec = np.array([1.0, 0.0])
    res = expand_vector(vec, [0], [0])
    assert res.shape == (2,)

def test_convert_to_su2_det_one_s0_39():
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    res = convert_to_su2(U)
    assert np.isclose(np.linalg.det(res), 1.0)

def test_convert_to_su2_returns_phase_s0_40():
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    res, phase = convert_to_su2(U, return_global_phase=True)
    assert np.isclose(np.linalg.det(res), 1.0)
    assert np.isclose(np.angle(np.linalg.det(U)), 2 * phase)

def test_convert_to_su2_batched_s0_41():
    U = np.array([np.eye(2), np.array([[0, 1], [1, 0]])], dtype=complex)
    res = convert_to_su2(U)
    assert res.shape == (2, 2, 2)
    for i in range(2):
        assert np.isclose(np.linalg.det(res[i]), 1.0)

def test_convert_to_su2_batched_phase_s0_42():
    U = np.array([np.eye(2), np.array([[0, 1], [1, 0]])], dtype=complex)
    res, phase = convert_to_su2(U, return_global_phase=True)
    assert res.shape == (2, 2, 2)
    assert phase.shape == (2,)

def test_convert_to_su4_det_one_s0_43():
    U = np.eye(4, dtype=complex)
    res = convert_to_su4(U)
    assert np.isclose(np.linalg.det(res), 1.0)

def test_convert_to_su4_returns_phase_s0_44():
    U = np.eye(4, dtype=complex) * 1j
    res, phase = convert_to_su4(U, return_global_phase=True)
    assert np.isclose(np.linalg.det(res), 1.0)
    assert np.isclose(np.angle(np.linalg.det(U)), 4 * phase)

def test_convert_to_su4_batched_s0_45():
    U = np.array([np.eye(4), np.eye(4) * 1j], dtype=complex)
    res = convert_to_su4(U)
    assert res.shape == (2, 4, 4)
    for i in range(2):
        assert np.isclose(np.linalg.det(res[i]), 1.0)

def test_convert_to_su4_batched_phase_s0_46():
    U = np.array([np.eye(4), np.eye(4) * 1j], dtype=complex)
    res, phase = convert_to_su4(U, return_global_phase=True)
    assert res.shape == (2, 4, 4)
    assert phase.shape == (2,)
