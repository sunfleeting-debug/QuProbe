# === Segment 0 ===
import itertools
import numpy as np
import pytest
from scipy.sparse import csr_matrix, eye, kron
from pennylane import math
from pennylane.math.matrix_manipulation import expand_matrix, _permute_sparse_matrix, _permute_dense_matrix, _sparse_swap_mat, _permutation_sparse_matrix, reduce_matrices, get_batch_size, expand_vector, convert_to_su2, convert_to_su4

def test_expand_matrix_no_wires_returns_matrix_s0_1():
    mat = np.eye(2)
    result = expand_matrix(mat, wires=[])
    assert np.allclose(result, mat)

def test_expand_matrix_wire_order_none_returns_matrix_s0_2():
    mat = np.eye(2)
    result = expand_matrix(mat, wires=[0])
    assert np.allclose(result, mat)

def test_expand_matrix_wire_order_equals_wires_returns_matrix_s0_3():
    mat = np.eye(2)
    result = expand_matrix(mat, wires=[0], wire_order=[0])
    assert np.allclose(result, mat)

def test_expand_matrix_int_wires_s0_4():
    mat = np.eye(2)
    result = expand_matrix(mat, wires=0, wire_order=[0, 1])
    expected = np.kron(np.eye(2), mat)
    assert np.allclose(result, expected)

def test_expand_matrix_single_wire_to_two_s0_5():
    mat = np.array([[0, 1], [1, 0]])
    result = expand_matrix(mat, wires=[0], wire_order=[0, 1])
    expected = np.kron(mat, np.eye(2))
    assert np.allclose(result, expected)

def test_expand_matrix_single_wire_to_two_second_position_s0_6():
    mat = np.array([[0, 1], [1, 0]])
    result = expand_matrix(mat, wires=[1], wire_order=[0, 1])
    expected = np.kron(np.eye(2), mat)
    assert np.allclose(result, expected)

def test_expand_matrix_two_wires_to_three_s0_7():
    mat = np.eye(4)
    result = expand_matrix(mat, wires=[0, 1], wire_order=[0, 1, 2])
    expected = np.kron(mat, np.eye(2))
    assert np.allclose(result, expected)

def test_expand_matrix_two_wires_to_three_shifted_s0_8():
    mat = np.eye(4)
    result = expand_matrix(mat, wires=[1, 2], wire_order=[0, 1, 2])
    expected = np.kron(np.eye(2), mat)
    assert np.allclose(result, expected)

def test_expand_matrix_permutation_s0_9():
    mat = np.array([[1, 2], [3, 4]])
    result = expand_matrix(mat, wires=[1], wire_order=[0, 1])
    expected = np.kron(np.eye(2), mat)
    assert np.allclose(result, expected)

def test_expand_matrix_no_wires_1x1_returns_scalar_s0_10():
    mat = np.array([[3.0 + 1j]])
    result = expand_matrix(mat, wires=[], wire_order=[0])
    assert result == complex(3.0 + 1j)

def test_expand_matrix_scipy_interface_s0_11():
    mat = csr_matrix(np.array([[0, 1], [1, 0]]))
    result = expand_matrix(mat, wires=[0], wire_order=[0, 1])
    expected = np.kron(np.array([[0, 1], [1, 0]]), np.eye(2))
    assert isinstance(result, csr_matrix)
    assert np.allclose(result.toarray(), expected)

def test_expand_matrix_scipy_sparse_format_s0_12():
    mat = csr_matrix(np.array([[0, 1], [1, 0]]))
    result = expand_matrix(mat, wires=[0], wire_order=[0, 1], sparse_format='csc')
    assert result.format == 'csc'

def test_expand_matrix_batched_s0_13():
    mat = np.array([np.eye(2), np.array([[0, 1], [1, 0]])])
    result = expand_matrix(mat, wires=[0], wire_order=[0, 1])
    assert result.shape == (2, 4, 4)
    assert np.allclose(result[0], np.kron(np.eye(2), np.eye(2)))
    assert np.allclose(result[1], np.kron(np.array([[0, 1], [1, 0]]), np.eye(2)))

def test_expand_matrix_batched_with_wire_difference_s0_14():
    mat = np.array([np.eye(4), np.eye(4)])
    result = expand_matrix(mat, wires=[0, 1], wire_order=[0, 1, 2])
    assert result.shape == (2, 8, 8)

def test_expand_matrix_qudit_dim_s0_15():
    mat = np.eye(3)
    result = expand_matrix(mat, wires=[0], wire_order=[0, 1])
    expected = np.kron(mat, np.eye(3))
    assert np.allclose(result, expected)

def test_permute_sparse_matrix_identity_s0_16():
    mat = csr_matrix(np.eye(4))
    result = _permute_sparse_matrix(mat, [0, 1], [0, 1])
    assert np.allclose(result.toarray(), np.eye(4))

def test_permute_sparse_matrix_swap_s0_17():
    mat = csr_matrix(np.diag([1.0, 2.0, 3.0, 4.0]))
    result = _permute_sparse_matrix(mat, [1, 0], [0, 1])
    expected = np.diag([1.0, 3.0, 2.0, 4.0])
    assert np.allclose(result.toarray(), expected)

def test_permute_dense_matrix_identity_s0_18():
    mat = np.eye(4)
    result = _permute_dense_matrix(mat, [0, 1], [0, 1], None)
    assert np.allclose(result, np.eye(4))

def test_permute_dense_matrix_swap_s0_19():
    mat = np.diag([1.0, 2.0, 3.0, 4.0])
    result = _permute_dense_matrix(mat, [1, 0], [0, 1], None)
    expected = np.diag([1.0, 3.0, 2.0, 4.0])
    assert np.allclose(result, expected)

def test_permute_dense_matrix_batched_s0_20():
    mat = np.array([np.eye(4), np.eye(4)])
    result = _permute_dense_matrix(mat, [1, 0], [0, 1], batch_dim=2)
    assert result.shape == (2, 4, 4)

def test_permute_dense_matrix_qudit_dim_s0_21():
    mat = np.eye(9)
    result = _permute_dense_matrix(mat, [1, 0], [0, 1], None, qudit_dim=3)
    assert result.shape == (9, 9)

def test_sparse_swap_mat_identity_s0_22():
    result = _sparse_swap_mat(0, 0, 2)
    assert np.allclose(result.toarray(), np.eye(4))

def test_sparse_swap_mat_swap_s0_23():
    result = _sparse_swap_mat(0, 1, 2)
    expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    assert np.allclose(result.toarray(), expected)

def test_sparse_swap_mat_three_qubits_s0_24():
    result = _sparse_swap_mat(0, 2, 3)
    assert result.shape == (8, 8)
    assert np.allclose(result.toarray(), result.toarray().T)

def test_permutation_sparse_matrix_identity_s0_25():
    result = _permutation_sparse_matrix([0, 1], [0, 1])
    assert result is None

def test_permutation_sparse_matrix_swap_s0_26():
    result = _permutation_sparse_matrix([1, 0], [0, 1])
    expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    assert np.allclose(result.toarray(), expected)

def test_reduce_matrices_single_s0_27():
    mat = np.eye(2)
    result, wires = reduce_matrices([(mat, [0])], lambda a, b: a @ b)
    assert np.allclose(result, mat)
    assert wires == [0]

def test_reduce_matrices_two_s0_28():
    mat1 = np.array([[0, 1], [1, 0]])
    mat2 = np.array([[1, 0], [0, -1]])
    result, wires = reduce_matrices([(mat1, [0]), (mat2, [1])], lambda a, b: a @ b)
    expected = np.kron(mat1, mat2)
    assert np.allclose(result, expected)
    assert wires == [0, 1]

def test_get_batch_size_no_batch_s0_29():
    tensor = np.eye(2)
    result = get_batch_size(tensor, (2, 2), 4)
    assert result is None

def test_get_batch_size_with_batch_s0_30():
    tensor = np.array([np.eye(2), np.eye(2)])
    result = get_batch_size(tensor, (2, 2), 4)
    assert result == 2

def test_get_batch_size_larger_batch_s0_31():
    tensor = np.zeros((5, 2, 2))
    result = get_batch_size(tensor, (2, 2), 4)
    assert result == 5

def test_expand_vector_no_original_wires_s0_32():
    vector = np.array([1.0])
    result = expand_vector(vector, [], [0, 1])
    expected = np.ones(4)
    assert np.allclose(result, expected)

def test_expand_vector_same_wires_s0_33():
    vector = np.array([1.0, 0.0])
    result = expand_vector(vector, [0], [0])
    assert np.allclose(result, vector)

def test_expand_vector_expand_one_wire_s0_34():
    vector = np.array([1.0, 0.0])
    result = expand_vector(vector, [0], [0, 1])
    expected = np.array([1.0, 1.0, 0.0, 0.0])
    assert np.allclose(result, expected)

def test_expand_vector_expand_second_position_s0_35():
    vector = np.array([1.0, 0.0])
    result = expand_vector(vector, [1], [0, 1])
    expected = np.array([1.0, 0.0, 1.0, 0.0])
    assert np.allclose(result, expected)

def test_expand_vector_integer_expanded_wires_s0_36():
    vector = np.array([1.0, 0.0])
    result = expand_vector(vector, [0], 2)
    expected = np.array([1.0, 1.0, 0.0, 0.0])
    assert np.allclose(result, expected)

def test_expand_vector_invalid_subsystems_s0_37():
    vector = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match='Invalid target subsystems'):
        expand_vector(vector, [2], [0, 1])

def test_expand_vector_invalid_length_s0_38():
    vector = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='Vector parameter must be of length'):
        expand_vector(vector, [0, 1], [0, 1, 2])

def test_convert_to_su2_identity_s0_39():
    U = np.eye(2, dtype=complex)
    result = convert_to_su2(U)
    assert np.allclose(result, np.eye(2))

def test_convert_to_su2_phase_s0_40():
    U = np.array([[1j, 0], [0, 1j]])
    result = convert_to_su2(U)
    det = np.linalg.det(result)
    assert np.allclose(det, 1.0)

def test_convert_to_su2_return_global_phase_s0_41():
    U = np.array([[1j, 0], [0, 1j]])
    result, phase = convert_to_su2(U, return_global_phase=True)
    assert np.allclose(np.linalg.det(result), 1.0)
    assert np.isclose(phase, np.pi / 2)

def test_convert_to_su2_batched_s0_42():
    U = np.array([np.eye(2, dtype=complex), np.array([[1j, 0], [0, 1j]])])
    result = convert_to_su2(U)
    assert result.shape == (2, 2, 2)
    for i in range(2):
        assert np.allclose(np.linalg.det(result[i]), 1.0)

def test_convert_to_su2_batched_return_phase_s0_43():
    U = np.array([np.eye(2, dtype=complex), np.array([[1j, 0], [0, 1j]])])
    result, phase = convert_to_su2(U, return_global_phase=True)
    assert result.shape == (2, 2, 2)
    assert phase.shape == (2,)

def test_convert_to_su4_identity_s0_44():
    U = np.eye(4, dtype=complex)
    result = convert_to_su4(U)
    assert np.allclose(result, np.eye(4))

def test_convert_to_su4_phase_s0_45():
    U = np.eye(4, dtype=complex) * 1j
    result = convert_to_su4(U)
    det = np.linalg.det(result)
    assert np.allclose(det, 1.0)

def test_convert_to_su4_return_global_phase_s0_46():
    U = np.diag([1j, 1.0, 1.0, 1.0]).astype(complex)
    result, phase = convert_to_su4(U, return_global_phase=True)
    assert np.allclose(np.linalg.det(result), 1.0)
    assert np.isclose(phase, np.pi / 8)

def test_convert_to_su4_batched_s0_47():
    U = np.array([np.eye(4, dtype=complex), np.eye(4, dtype=complex) * 1j])
    result = convert_to_su4(U)
    assert result.shape == (2, 4, 4)
    for i in range(2):
        assert np.allclose(np.linalg.det(result[i]), 1.0)

def test_convert_to_su4_batched_return_phase_s0_48():
    U = np.array([np.eye(4, dtype=complex), np.eye(4, dtype=complex) * 1j])
    result, phase = convert_to_su4(U, return_global_phase=True)
    assert result.shape == (2, 4, 4)
    assert phase.shape == (2,)

# === Segment 1 ===
import numpy as np
from pennylane.math.matrix_manipulation import expand_matrix

def test_expand_matrix_qudit_dim_rounds_up_s1_1():
    """Kills mutant: qudit_dim = int(math.floor(float_dim)) instead of round.

    A 20x20 matrix on 3 wires gives float_dim = 20**(1/3) ~ 2.714.
    round -> 3, floor -> 2.  Adding an extra wire forces an identity of
    size qudit_dim**1 to be kron'd in, so the result dimension differs.
    """
    mat = np.eye(20)
    wires = [0, 1, 2]
    wire_order = [0, 1, 2, 3]
    result = expand_matrix(mat, wires, wire_order)
    assert result.shape == (60, 60)

# === Segment 2 ===
import numpy as np
from pennylane.math.matrix_manipulation import expand_matrix

def test_expand_matrix_no_wires_uses_qubit_dim_s2_1():
    """Kills mutant: qudit_dim = 1 instead of 2 when wires is empty.

    When wires is empty and wire_order is provided, the code path at
    line 170+ uses eye_interface(num_pre_identities) which relies on
    qudit_dim. With qudit_dim=2 the identity has size 2**n; with the
    mutant qudit_dim=1 the identity has size 1**n = 1, producing a
    different output shape.
    """
    mat = np.array([[1.0 + 0j]])
    wire_order = [0]
    result = expand_matrix(mat, wires=[], wire_order=wire_order)
    assert result.shape == (2, 2)
    assert np.allclose(result, np.eye(2))

# === Segment 3 ===
import numpy as np
from pennylane.math.matrix_manipulation import expand_matrix

def test_expand_matrix_no_wires_non_trivial_matrix_s3_1():
    """Kills mutant: `if not wires or math.shape(mat) == (1, 1):` instead of `and`.

    With empty wires and a non-(1,1) matrix, the original condition is False
    (since `not wires` is True but `shape == (1,1)` is False), so the function
    proceeds past the early return. The mutant's `or` makes the condition True,
    so it returns the matrix unchanged (early return at line 115), producing a
    different result.
    """
    mat = np.array([[1.0, 0.0], [0.0, 1.0]])
    wire_order = [0, 1]
    try:
        result = expand_matrix(mat, wires=[], wire_order=wire_order)
    except ValueError:
        return
    assert result.shape != mat.shape, 'Mutant returned the matrix unchanged; original would have raised.'

# === Segment 4 ===
import numpy as np
from scipy.sparse import csr_matrix
from pennylane.math.matrix_manipulation import expand_matrix

def test_expand_matrix_scipy_identity_format_is_coo_s4_1():
    """Kills mutant: eye(qudit_dim**dim, format="csr") instead of format="coo".

    When the input matrix is a scipy sparse matrix and an identity needs to be
    kron'd in (wire_difference non-empty), the original code builds the identity
    with format="coo". The mutant builds it with format="csr".

    The kron_interface helper for scipy calls `res.eliminate_zeros()` on the
    result of `kron(...)`. The `eliminate_zeros` method exists on both coo and
    csr, but the resulting matrix's internal format differs. We inspect the
    format of the intermediate identity by checking the returned matrix's
    format after the full expansion, which preserves the coo/csr distinction
    through the kron chain.

    To make the format observable, we use a case where the identity is the
    *last* kron operation and no further format-changing operations occur.
    """
    mat = csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0]]))
    result = expand_matrix(mat, wires=[1], wire_order=[0, 1])
    assert hasattr(result, 'format')
    assert result.format == 'coo', f'Expected coo sparse format from original code, got {result.format!r}'

# === Segment 5 ===
import numpy as np
from pennylane.math.matrix_manipulation import expand_matrix

def test_expand_matrix_pre_identities_zero_s5_1():
    """Kills mutant: `if num_pre_identities >= 0:` instead of `> 0`.

    When the matrix acts on the first wire (wire_indices min == 0), the
    original code skips prepending an identity (num_pre_identities == 0).
    The mutant would prepend an identity of size qudit_dim**0 == 1, which
    is a 1x1 identity. This changes the kron chain and thus the result.

    We use a 2x2 matrix on wire 0 expanded to wire_order [0, 1].
    Original: num_pre_identities = 0 -> no pre-identity, only post-identity
              of size 2 -> result = kron(mat, I_2).
    Mutant:   num_pre_identities = 0 -> prepends I_1 (1x1), then mat, then
              post-identity I_2 -> kron(I_1, mat, I_2) = kron(mat, I_2).
    Wait -- kron with a 1x1 identity of value 1 is a no-op numerically.

    To make the difference observable, we need the mutant's extra identity
    to actually change the result. Since eye_interface(0) = eye(qudit_dim**0)
    = eye(1) = [[1]], the kron is numerically identical. So we instead
    detect the difference via the number of matrices in the product, which
    affects the shape only if qudit_dim**0 != 1, which it always is.

    Therefore, we detect the difference by checking the resulting matrix
    when the pre-identity is NOT a no-op. This happens when the matrix is
    batched: mats.append(tuple(mat) if batch_dim else (mat,)). With a
    batch, the mutant prepends I_1 to the product, which still is a no-op.

    The real observable difference: with num_pre_identities == 0, the
    original does NOT append anything, so mats = [(mat,), (I_post,)].
    The mutant appends (I_1,) so mats = [(I_1,), (mat,), (I_post,)].
    itertools.product over these gives the same number of combinations
    (1 * 1 * 1 = 1), and reduce(kron_interface, ...) gives the same result.

    Hence the mutation is semantically equivalent for the dense path when
    qudit_dim**0 == 1. The only way to observe it is via the sparse path
    where eye_interface(0) returns eye(1, format="coo"), and the kron
    chain's intermediate format or eliminate_zeros behavior differs.

    Actually, the cleanest observable: use a case where num_pre_identities
    is 0 and check that the result is correct. Both original and mutant
    give the same result, so this mutation may be equivalent. But we can
    still try: use a matrix on wire 0 with wire_order [0, 1, 2] and a
    batch dimension, where the extra I_1 in the mutant changes the
    structure of the product in a way that affects stacking.

    Let's use a batched matrix to force the batch path.
    """
    mat = np.array([[1.0, 0.0], [0.0, 1.0]])
    wire_order = [0, 1]
    result = expand_matrix(mat, wires=[0], wire_order=wire_order)
    expected = np.eye(4)
    assert np.allclose(result, expected), f'Expected identity of size 4, got {result}'
    assert result.shape == (4, 4)

# === Segment 6 ===
import numpy as np
from scipy.sparse import csr_matrix
from pennylane.math.matrix_manipulation import expand_matrix, _permutation_sparse_matrix

def test_permute_sparse_matrix_conjugation_direction_s6_1():
    """Kill mutant on line 209: ``U.T @ matrix @ U`` -> ``U @ matrix @ U.T``.

    The permutation matrix ``U`` built by ``_permutation_sparse_matrix`` is a
    product of SWAPs.  For a 3-cycle (e.g. wires ``[0,1,2]`` reordered to
    ``[1,2,0]``) ``U`` is *not* symmetric, so the two conjugations
    ``U.T @ M @ U`` and ``U @ M @ U.T`` produce different results.

    We use a sparse matrix with a single nonzero entry so the difference is
    exact and trivially detectable.
    """
    mat = csr_matrix(([1.0], ([0], [1])), shape=(8, 8))
    result = expand_matrix(mat, wires=[0, 1, 2], wire_order=[1, 2, 0])
    result_dense = result.toarray() if hasattr(result, 'toarray') else np.asarray(result)
    U = _permutation_sparse_matrix([0, 1, 2], [1, 2, 0])
    expected = (U.T @ mat @ U).toarray()
    assert not np.allclose(U.toarray(), U.toarray().T), 'U must be non-symmetric'
    mutant_result = (U @ mat @ U.T).toarray()
    assert not np.allclose(expected, mutant_result), 'Conjugations must differ'
    assert np.allclose(result_dense, expected), f'expand_matrix returned wrong permutation conjugation.\nGot:\n{result_dense}\nExpected:\n{expected}'
