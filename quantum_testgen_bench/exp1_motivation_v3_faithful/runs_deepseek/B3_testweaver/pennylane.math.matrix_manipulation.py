# === Segment 0 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import convert_to_su2

def _random_unitary(n):
    """Generate a random n x n unitary matrix via QR decomposition."""
    A = np.random.randn(n, n) + 1j * np.random.randn(n, n)
    Q, R = np.linalg.qr(A)
    d = np.diagonal(R)
    ph = d / np.abs(d)
    Q = Q * ph
    return Q

def test_convert_to_su2_single_matrix_s0_1():
    """A single 2x2 unitary should be converted to SU(2) with det == 1."""
    U = _random_unitary(2)
    result = convert_to_su2(U)
    assert result.shape == (2, 2)
    assert np.allclose(np.linalg.det(result), 1.0, atol=1e-08)
    phase = np.vdot(result, U) / 2.0
    assert np.allclose(U, phase * result, atol=1e-08)

def test_convert_to_su2_returns_global_phase_s0_2():
    """When return_global_phase=True, the returned phase should reproduce U."""
    U = _random_unitary(2)
    su2, phase = convert_to_su2(U, return_global_phase=True)
    assert su2.shape == (2, 2)
    assert np.allclose(np.linalg.det(su2), 1.0, atol=1e-08)
    assert np.allclose(U, np.exp(1j * phase) * su2, atol=1e-08)

def test_convert_to_su2_batched_s0_3():
    """A batch of 2x2 unitaries should be converted elementwise."""
    batch_size = 5
    Us = np.stack([_random_unitary(2) for _ in range(batch_size)])
    result = convert_to_su2(Us)
    assert result.shape == (batch_size, 2, 2)
    for i in range(batch_size):
        assert np.allclose(np.linalg.det(result[i]), 1.0, atol=1e-08)
        phase = np.vdot(result[i], Us[i]) / 2.0
        assert np.allclose(Us[i], phase * result[i], atol=1e-08)

def test_convert_to_su2_batched_global_phase_s0_4():
    """Batched conversion with global phase returned."""
    batch_size = 4
    Us = np.stack([_random_unitary(2) for _ in range(batch_size)])
    su2, phases = convert_to_su2(Us, return_global_phase=True)
    assert su2.shape == (batch_size, 2, 2)
    assert phases.shape == (batch_size,)
    for i in range(batch_size):
        assert np.allclose(np.linalg.det(su2[i]), 1.0, atol=1e-08)
        assert np.allclose(Us[i], np.exp(1j * phases[i]) * su2[i], atol=1e-08)

def test_convert_to_su2_identity_s0_5():
    """The identity is already in SU(2) and should be returned unchanged."""
    U = np.eye(2, dtype=complex)
    result = convert_to_su2(U)
    assert np.allclose(result, np.eye(2), atol=1e-08)
    su2, phase = convert_to_su2(U, return_global_phase=True)
    assert np.allclose(su2, np.eye(2), atol=1e-08)
    assert np.allclose(phase, 0.0, atol=1e-08)

def test_convert_to_su2_known_pauli_s0_6():
    """A Pauli matrix (det = -1) should be converted to SU(2)."""
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    result = convert_to_su2(U)
    assert np.allclose(np.linalg.det(result), 1.0, atol=1e-08)
    phase = np.vdot(result, U) / 2.0
    assert np.allclose(U, phase * result, atol=1e-08)

# === Segment 1 ===
import numpy as np
import pytest
from pennylane import math
from pennylane.math.matrix_manipulation import convert_to_su4

def _random_unitary_s1(n, seed=None):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    Q, R = np.linalg.qr(A)
    D = np.diagonal(R)
    ph = D / np.abs(D)
    Q = Q * ph
    return Q

def test_convert_to_su4_returns_su4_matrix_s1_1():
    """A generic unitary should be converted to a matrix with determinant 1."""
    U = _random_unitary_s1(4, seed=42)
    result = convert_to_su4(U)
    assert result.shape == (4, 4)
    assert np.allclose(np.linalg.det(result), 1.0, atol=1e-08)

def test_convert_to_su4_equivalent_up_to_global_phase_s1_2():
    """The converted matrix should equal U up to a global phase."""
    U = _random_unitary_s1(4, seed=7)
    result = convert_to_su4(U)
    ratio = U / result
    phase = ratio[0, 0]
    assert np.allclose(ratio, phase, atol=1e-08)
    assert np.isclose(np.abs(phase), 1.0, atol=1e-08)

def test_convert_to_su4_return_global_phase_s1_3():
    """When return_global_phase=True, a tuple is returned with the phase."""
    U = _random_unitary_s1(4, seed=11)
    result, phase = convert_to_su4(U, return_global_phase=True)
    assert result.shape == (4, 4)
    assert np.allclose(np.linalg.det(result), 1.0, atol=1e-08)
    reconstructed = np.exp(1j * phase) * result
    assert np.allclose(reconstructed, U, atol=1e-08)

def test_convert_to_su4_identity_s1_4():
    """The identity is already in SU(4)."""
    U = np.eye(4, dtype=complex)
    result = convert_to_su4(U)
    assert np.allclose(result, np.eye(4), atol=1e-08)

def test_convert_to_su4_identity_with_phase_s1_5():
    """Identity with a global phase should be converted to identity."""
    U = np.exp(1j * 0.7) * np.eye(4, dtype=complex)
    result, phase = convert_to_su4(U, return_global_phase=True)
    assert np.allclose(result, np.eye(4), atol=1e-08)
    assert np.isclose(phase, 0.7, atol=1e-08)

def test_convert_to_su4_determinant_phase_s1_6():
    """The global phase should be one quarter of the determinant's angle."""
    U = _random_unitary_s1(4, seed=3)
    _, phase = convert_to_su4(U, return_global_phase=True)
    expected_phase = np.angle(np.linalg.det(U)) / 4
    assert np.isclose(phase, expected_phase, atol=1e-08)

def test_convert_to_su4_batched_s1_7():
    """Batched input should be handled correctly."""
    U1 = _random_unitary_s1(4, seed=1)
    U2 = _random_unitary_s1(4, seed=2)
    U = np.stack([U1, U2])
    result = convert_to_su4(U)
    assert result.shape == (2, 4, 4)
    for i in range(2):
        assert np.allclose(np.linalg.det(result[i]), 1.0, atol=1e-08)

def test_convert_to_su4_batched_return_global_phase_s1_8():
    """Batched input with return_global_phase=True."""
    U1 = _random_unitary_s1(4, seed=5)
    U2 = _random_unitary_s1(4, seed=6)
    U = np.stack([U1, U2])
    result, phase = convert_to_su4(U, return_global_phase=True)
    assert result.shape == (2, 4, 4)
    assert phase.shape == (2,)
    for i in range(2):
        reconstructed = np.exp(1j * phase[i]) * result[i]
        assert np.allclose(reconstructed, U[i], atol=1e-08)

def test_convert_to_su4_preserves_unitarity_s1_9():
    """The converted matrix should remain unitary."""
    U = _random_unitary_s1(4, seed=99)
    result = convert_to_su4(U)
    assert np.allclose(result @ result.conj().T, np.eye(4), atol=1e-08)

# === Segment 2 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import reduce_matrices, expand_matrix

def _matmul_reduce(m1, m2):
    return m1 @ m2

def test_reduce_matrices_single_element_s2_1():
    """A single (matrix, wires) pair should be returned unchanged."""
    mat = np.array([[1.0, 2.0], [3.0, 4.0]])
    wires = [0]
    result_mat, result_wires = reduce_matrices([(mat, wires)], _matmul_reduce)
    assert np.allclose(result_mat, mat)
    assert result_wires == [0]

def test_reduce_matrices_two_disjoint_wires_s2_2():
    """Two single-qubit matrices on disjoint wires should be expanded and multiplied."""
    mat1 = np.array([[1.0, 0.0], [0.0, 1.0]])
    mat2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    wires1 = [0]
    wires2 = [1]
    result_mat, result_wires = reduce_matrices([(mat1, wires1), (mat2, wires2)], _matmul_reduce)
    assert result_wires == [0, 1]
    expected = expand_matrix(mat1, wires1, wire_order=[0, 1]) @ expand_matrix(mat2, wires2, wire_order=[0, 1])
    assert np.allclose(result_mat, expected)
    assert result_mat.shape == (4, 4)

def test_reduce_matrices_three_operators_s2_3():
    """Reduction should be cumulative from left to right."""
    mat1 = np.array([[1.0, 0.0], [0.0, 1.0]])
    mat2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    mat3 = np.array([[1.0, 0.0], [0.0, -1.0]])
    result_mat, result_wires = reduce_matrices([(mat1, [0]), (mat2, [1]), (mat3, [2])], _matmul_reduce)
    assert result_wires == [0, 1, 2]
    assert result_mat.shape == (8, 8)
    expected = expand_matrix(mat1, [0], wire_order=[0, 1, 2]) @ expand_matrix(mat2, [1], wire_order=[0, 1, 2]) @ expand_matrix(mat3, [2], wire_order=[0, 1, 2])
    assert np.allclose(result_mat, expected)

def test_reduce_matrices_overlapping_wires_s2_4():
    """Operators acting on the same wire should be multiplied on that wire."""
    mat1 = np.array([[0.0, 1.0], [1.0, 0.0]])
    mat2 = np.array([[1.0, 0.0], [0.0, -1.0]])
    result_mat, result_wires = reduce_matrices([(mat1, [0]), (mat2, [0])], _matmul_reduce)
    assert result_wires == [0, 0]
    expected = expand_matrix(mat1, [0], wire_order=[0, 0]) @ expand_matrix(mat2, [0], wire_order=[0, 0])
    assert np.allclose(result_mat, expected)

def test_reduce_matrices_uses_generator_s2_5():
    """The input may be a generator, not just a list."""
    mat1 = np.array([[1.0, 0.0], [0.0, 1.0]])
    mat2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    gen = ((m, w) for m, w in [(mat1, [0]), (mat2, [1])])
    result_mat, result_wires = reduce_matrices(gen, _matmul_reduce)
    assert result_wires == [0, 1]
    assert result_mat.shape == (4, 4)

def test_reduce_matrices_custom_reduce_func_s2_6():
    """A custom reduce function should be applied."""
    mat1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    mat2 = np.array([[5.0, 6.0], [7.0, 8.0]])

    def add_func(m1, m2):
        return m1 + m2
    result_mat, result_wires = reduce_matrices([(mat1, [0]), (mat2, [0])], add_func)
    assert result_wires == [0, 0]
    expected = expand_matrix(mat1, [0], wire_order=[0, 0]) + expand_matrix(mat2, [0], wire_order=[0, 0])
    assert np.allclose(result_mat, expected)

# === Segment 3 ===
import pytest
import numpy as np
from pennylane.math.matrix_manipulation import get_batch_size

def test_get_batch_size_unbatched_s3_1():
    """Test that an unbatched tensor returns None."""
    tensor = np.eye(3)
    assert get_batch_size(tensor, (3, 3), 9) is None

def test_get_batch_size_batched_extra_dim_s3_2():
    """Test that a tensor with an extra leading dimension returns the batch size."""
    tensor = np.zeros((5, 3, 3))
    assert get_batch_size(tensor, (3, 3), 9) == 5

def test_get_batch_size_batched_larger_size_s3_3():
    """Test that a tensor with a larger size than expected returns the batch size."""
    tensor = np.zeros((4, 3, 3))
    assert get_batch_size(tensor, (3, 3), 9) == 4

def test_get_batch_size_batched_1d_s3_4():
    """Test batching for a 1D expected shape."""
    tensor = np.zeros((7, 4))
    assert get_batch_size(tensor, (4,), 4) == 7

def test_get_batch_size_scalar_s3_5():
    """Test that a scalar tensor returns None."""
    tensor = np.array(3.0)
    assert get_batch_size(tensor, (), 1) is None

def test_get_batch_size_batched_scalar_s3_6():
    """Test that a batched scalar returns the batch size."""
    tensor = np.array([1.0, 2.0, 3.0])
    assert get_batch_size(tensor, (), 1) == 3

def test_get_batch_size_exact_match_s3_7():
    """Test that a tensor matching expected shape and size returns None."""
    tensor = np.zeros((2, 3))
    assert get_batch_size(tensor, (2, 3), 6) is None

def test_get_batch_size_abstract_tensor_s3_8():
    """Test that an abstract tensor does not raise and returns None."""

    class AbstractTensor:
        pass
    import pennylane.math.matrix_manipulation as mm
    original_size = mm.math.size
    original_ndim = mm.math.ndim
    original_is_abstract = mm.math.is_abstract

    def raise_size(_):
        raise ValueError('abstract')

    def raise_ndim(_):
        raise ValueError('abstract')

    def is_abstract(_):
        return True
    mm.math.size = raise_size
    mm.math.ndim = raise_ndim
    mm.math.is_abstract = is_abstract
    try:
        result = get_batch_size(AbstractTensor(), (3, 3), 9)
        assert result is None
    finally:
        mm.math.size = original_size
        mm.math.ndim = original_ndim
        mm.math.is_abstract = original_is_abstract

def test_get_batch_size_non_abstract_raises_s3_9():
    """Test that a non-abstract tensor raising an error propagates the exception."""

    class BadTensor:
        pass
    import pennylane.math.matrix_manipulation as mm
    original_size = mm.math.size
    original_ndim = mm.math.ndim
    original_is_abstract = mm.math.is_abstract

    def raise_size(_):
        raise ValueError('bad tensor')

    def raise_ndim(_):
        raise ValueError('bad tensor')

    def is_abstract(_):
        return False
    mm.math.size = raise_size
    mm.math.ndim = raise_ndim
    mm.math.is_abstract = is_abstract
    try:
        with pytest.raises(ValueError, match='bad tensor'):
            get_batch_size(BadTensor(), (3, 3), 9)
    finally:
        mm.math.size = original_size
        mm.math.ndim = original_ndim
        mm.math.is_abstract = original_is_abstract

# === Segment 4 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import _permute_dense_matrix

def test_permute_dense_matrix_identity_when_wires_equal_wire_order_s4_1():
    """If wires == wire_order, the matrix should be returned unchanged."""
    matrix = np.arange(16).reshape(4, 4)
    result = _permute_dense_matrix(matrix, wires=[0, 1], wire_order=[0, 1], batch_dim=None)
    assert np.array_equal(result, matrix)

def test_permute_dense_matrix_swaps_two_wires_s4_2():
    """Permuting a 2-qubit matrix with swapped wire order should swap the qubit axes."""
    matrix = np.arange(16).reshape(4, 4)
    result = _permute_dense_matrix(matrix, wires=[0, 1], wire_order=[1, 0], batch_dim=None)
    expected = matrix.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
    assert np.array_equal(result, expected)

def test_permute_dense_matrix_three_wires_permutation_s4_3():
    """Permuting a 3-qubit matrix should match a manual reshape/transpose/reshape."""
    matrix = np.arange(64).reshape(8, 8)
    wires = [0, 1, 2]
    wire_order = [2, 0, 1]
    result = _permute_dense_matrix(matrix, wires=wires, wire_order=wire_order, batch_dim=None)
    perm = [wires.index(w) for w in wire_order]
    perm += [p + 3 for p in perm]
    expected = matrix.reshape(2, 2, 2, 2, 2, 2).transpose(perm).reshape(8, 8)
    assert np.array_equal(result, expected)

def test_permute_dense_matrix_with_extra_wires_in_wire_order_s4_4():
    """wire_order containing a wire not in wires should raise ValueError."""
    matrix = np.arange(16).reshape(4, 4)
    wires = [0, 1]
    wire_order = [0, 1, 2]
    with pytest.raises(ValueError):
        _permute_dense_matrix(matrix, wires=wires, wire_order=wire_order, batch_dim=None)

def test_permute_dense_matrix_batched_s4_5():
    """Batched matrices should preserve the batch dimension."""
    batch_dim = 3
    matrix = np.arange(batch_dim * 16).reshape(batch_dim, 4, 4)
    wires = [0, 1]
    wire_order = [1, 0]
    result = _permute_dense_matrix(matrix, wires=wires, wire_order=wire_order, batch_dim=batch_dim)
    perm = [wires.index(w) for w in wire_order]
    perm += [p + 2 for p in perm]
    perm = [0] + [p + 1 for p in perm]
    expected = matrix.reshape(batch_dim, 2, 2, 2, 2).transpose(perm).reshape(batch_dim, 4, 4)
    assert np.array_equal(result, expected)

def test_permute_dense_matrix_qudit_dim_three_s4_6():
    """Test with qudit dimension 3 (qutrits)."""
    matrix = np.arange(81).reshape(9, 9)
    wires = [0, 1]
    wire_order = [1, 0]
    result = _permute_dense_matrix(matrix, wires=wires, wire_order=wire_order, batch_dim=None, qudit_dim=3)
    perm = [wires.index(w) for w in wire_order]
    perm += [p + 2 for p in perm]
    expected = matrix.reshape(3, 3, 3, 3).transpose(perm).reshape(9, 9)
    assert np.array_equal(result, expected)

# === Segment 5 ===
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from pennylane.math.matrix_manipulation import _sparse_swap_mat

def _dense(mat):
    return np.asarray(mat.todense())

def test_sparse_swap_mat_returns_csr_matrix_s5_1():
    mat = _sparse_swap_mat(0, 1, 2)
    assert isinstance(mat, csr_matrix)
    assert mat.shape == (4, 4)

def test_sparse_swap_mat_two_qubits_s5_2():
    mat = _dense(_sparse_swap_mat(0, 1, 2))
    expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    assert np.allclose(mat, expected)

def test_sparse_swap_mat_is_permutation_matrix_s5_3():
    n = 3
    mat = _dense(_sparse_swap_mat(0, 2, n))
    assert np.allclose(mat.sum(axis=0), np.ones(2 ** n))
    assert np.allclose(mat.sum(axis=1), np.ones(2 ** n))
    assert set(np.unique(mat)).issubset({0.0, 1.0})

def test_sparse_swap_mat_swaps_basis_states_s5_4():
    n = 3
    mat = _sparse_swap_mat(0, 2, n)
    vec = np.zeros(2 ** n)
    vec[4] = 1.0
    result = mat @ vec
    expected = np.zeros(2 ** n)
    expected[1] = 1.0
    assert np.allclose(result, expected)

def test_sparse_swap_mat_adjacent_qubits_s5_5():
    n = 3
    mat = _dense(_sparse_swap_mat(1, 2, n))
    vec = np.zeros(2 ** n)
    vec[6] = 1.0
    result = mat @ vec
    expected = np.zeros(2 ** n)
    expected[5] = 1.0
    assert np.allclose(result, expected)

def test_sparse_swap_mat_same_qubit_is_identity_s5_6():
    n = 3
    mat = _dense(_sparse_swap_mat(1, 1, n))
    assert np.allclose(mat, np.eye(2 ** n))

def test_sparse_swap_mat_single_qubit_s5_7():
    mat = _dense(_sparse_swap_mat(0, 0, 1))
    assert np.allclose(mat, np.eye(2))

def test_sparse_swap_mat_involution_s5_8():
    n = 3
    mat = _sparse_swap_mat(0, 2, n)
    product = mat @ mat
    assert np.allclose(_dense(product), np.eye(2 ** n))

def test_sparse_swap_mat_symmetry_s5_9():
    n = 3
    mat_ij = _dense(_sparse_swap_mat(0, 2, n))
    mat_ji = _dense(_sparse_swap_mat(2, 0, n))
    assert np.allclose(mat_ij, mat_ji)

def test_sparse_swap_mat_larger_n_s5_10():
    n = 4
    mat = _sparse_swap_mat(1, 3, n)
    assert mat.shape == (2 ** n, 2 ** n)
    dense = _dense(mat)
    assert np.allclose(dense.sum(axis=0), np.ones(2 ** n))
    assert np.allclose(dense.sum(axis=1), np.ones(2 ** n))

# === Segment 6 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import expand_matrix

def test_expand_matrix_batched_with_wire_difference_s6_1():
    """Test expand_matrix reaches the batch_dim branch (line 153) when there is a wire difference.

    To reach line 153 we need:
      - wires is non-empty and wire_order is not None and wire_order != wires
        (so we don't hit the early return at line 114-115)
      - wire_difference is non-empty (line 152 is True), which requires the
        wires to be non-contiguous within wire_order
      - mat has 3 dimensions so batch_dim is not None (line 125)
    """
    mat = np.array([np.eye(4), 2.0 * np.eye(4)])
    assert mat.shape == (2, 4, 4)
    wires = [0, 2]
    wire_order = [0, 1, 2]
    wire_indices = [wire_order.index(w) for w in wires]
    subset = wire_order[min(wire_indices):max(wire_indices) + 1]
    assert set(subset) - set(wires) == {1}
    result = expand_matrix(mat, wires, wire_order=wire_order)
    assert result.shape == (2, 8, 8)
    assert np.allclose(result[0], np.eye(8))
    assert np.allclose(result[1], 2.0 * np.eye(8))

def test_expand_matrix_batched_non_identity_s6_2():
    """Test expand_matrix with a batched non-identity matrix and a wire difference."""
    X = np.array([[0.0, 1.0], [1.0, 0.0]])
    I2 = np.eye(2)
    base = np.kron(X, I2)
    mat = np.stack([base, 2.0 * base, -1.0 * base])
    assert mat.shape == (3, 4, 4)
    wires = [0, 2]
    wire_order = [0, 1, 2]
    result = expand_matrix(mat, wires, wire_order=wire_order)
    assert result.shape == (3, 8, 8)
    expected = np.kron(np.kron(X, I2), I2)
    assert np.allclose(result[0], expected)
    assert np.allclose(result[1], 2.0 * expected)
    assert np.allclose(result[2], -1.0 * expected)

# === Segment 7 ===
import pytest
import numpy as np
from scipy.sparse import csr_matrix
from pennylane.math.matrix_manipulation import _permutation_sparse_matrix, expand_matrix

def test_permutation_sparse_matrix_reaches_line_286_s7_1():
    """Test that _permutation_sparse_matrix reaches line 286.

    Line 286 is the condition `if expanded_wires[i] != wire_order[i]:`
    inside the loop over `range(n_total_wires)`. To reach it, the function
    must be called with a non-empty `wire_order` so the loop body executes.
    """
    result = _permutation_sparse_matrix([0, 1], [0, 1])
    assert result is None
    result = _permutation_sparse_matrix([0, 1], [1, 0])
    assert result is not None
    assert result.shape == (4, 4)
    expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    np.testing.assert_array_equal(result.toarray(), expected)
    result = _permutation_sparse_matrix([0], [0])
    assert result is None
    result = _permutation_sparse_matrix([0, 1, 2], [2, 1, 0])
    assert result is not None
    assert result.shape == (8, 8)
    expected_3q = np.zeros((8, 8))
    for idx in range(8):
        bits = [idx >> 2 - k & 1 for k in range(3)]
        swapped = bits[2] << 2 | bits[1] << 1 | bits[0]
        expected_3q[swapped, idx] = 1
    np.testing.assert_array_equal(result.toarray(), expected_3q)

def test_expand_matrix_scipy_permutation_reaches_line_286_s7_2():
    """Integration test: expand_matrix with a scipy sparse matrix and
    permuted wires should route through _permutation_sparse_matrix and
    reach line 286 with the condition True.
    """
    mat = csr_matrix(np.eye(4))
    result = expand_matrix(mat, wires=[1, 0], wire_order=[0, 1])
    assert result.shape == (4, 4)
    expected = np.eye(4)
    np.testing.assert_array_equal(result.toarray(), expected)

# === Segment 8 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import expand_vector

def test_expand_vector_integer_expanded_wires_s8_1():
    """Test expand_vector with integer expanded_wires reaches line 370.

    To reach line 370, we need:
    1. original_wires to be non-empty (so the early return at line 367-369 is skipped)
    2. expanded_wires to be an integer (to test the isinstance check at line 370)
    """
    vector = np.array([1, 0])
    original_wires = [0]
    expanded_wires = 2
    result = expand_vector(vector, original_wires, expanded_wires)
    assert result is not None
    assert len(result) == 4
    assert np.allclose(result, [1, 1, 0, 0])

# === Segment 9 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import expand_matrix

def test_expand_matrix_returns_early_when_wire_order_none_or_equal_s9_1():
    """Test that expand_matrix returns the input matrix unchanged when
    wire_order is None or equals wires, reaching the early return at line 115.
    """
    mat1 = np.array([[1, 0], [0, 1]])
    wires1 = [0]
    result1 = expand_matrix(mat1, wires1, wire_order=None)
    assert result1 is mat1
    mat2 = np.eye(4)
    wires2 = [0, 1]
    result2 = expand_matrix(mat2, wires2, wire_order=[0, 1])
    assert result2 is mat2
    mat3 = np.eye(2)
    result3 = expand_matrix(mat3, 0, wire_order=None)
    assert result3 is mat3
    mat4 = np.eye(2)
    result4 = expand_matrix(mat4, 0, wire_order=[0])
    assert result4 is mat4
    mat5 = np.eye(8)
    wires5 = [0, 1, 2]
    result5 = expand_matrix(mat5, wires5, wire_order=[0, 1, 2])
    assert result5 is mat5

# === Segment 10 ===
import numpy as np
import pytest
from scipy.sparse import csr_matrix, issparse
from pennylane.math.matrix_manipulation import expand_matrix

def test_expand_matrix_scipy_kron_interface_s10_1():
    """
    Test that expand_matrix reaches the scipy branch of kron_interface
    (line 134) when given a scipy sparse matrix and a wire_order that
    introduces a wire difference.
    """
    mat = csr_matrix(np.eye(4))
    wires = [0, 2]
    wire_order = [0, 1, 2]
    result = expand_matrix(mat, wires, wire_order=wire_order)
    assert issparse(result)
    assert result.shape == (8, 8)
    result_dense = result.toarray()
    expected = np.eye(8)
    assert np.allclose(result_dense, expected)

# === Segment 11 ===
import pytest
import numpy as np
from pennylane.math.matrix_manipulation import expand_vector

def test_expand_vector_empty_original_wires_s11_1():
    """Test expand_vector with empty original_wires reaches line 368.

    When original_wires is empty, expand_vector should squeeze the input
    vector (removing singleton dimensions) and return it. This test ensures
    the code path at line 368 (`val = math.squeeze(vector)`) is executed.
    """
    vector = np.array([[[1.0, 2.0, 3.0, 4.0]]])
    original_wires = []
    expanded_wires = [0, 1]
    result = expand_vector(vector, original_wires, expanded_wires)
    expected = np.squeeze(vector)
    assert np.allclose(result, expected)
    assert result.shape == (4,)

def test_expand_vector_empty_original_wires_1d_s11_2():
    """Test expand_vector with empty original_wires and a 1D vector.

    A 1D vector has no singleton dimensions, so squeezing should be a no-op
    and the function should still return the same values.
    """
    vector = np.array([1.0, 2.0, 3.0, 4.0])
    original_wires = []
    expanded_wires = [0, 1]
    result = expand_vector(vector, original_wires, expanded_wires)
    expected = np.squeeze(vector)
    assert np.allclose(result, expected)
    assert result.shape == (4,)

# === Segment 12 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import expand_matrix

def test_expand_matrix_no_wires_s12_1():
    """Calling expand_matrix with an empty wire list should hit the
    `else` branch and set qudit_dim = 2 (line 112)."""
    mat = np.array([[1.0]])
    result = expand_matrix(mat, wires=[], wire_order=[])
    assert np.allclose(result, mat)
    assert result.shape == (1, 1)

# === Segment 13 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import expand_matrix

def test_expand_matrix_empty_wires_1x1_s13_1():
    """expand_matrix with empty wires and a 1x1 matrix returns the scalar as a complex.

    This specifically exercises the branch at line 118:
        return complex(mat[0, 0])
    which is only reached when `wires` is empty, `wire_order` is not None and
    differs from `wires`, and the matrix has shape (1, 1).
    """
    mat = np.array([[5.0]])
    result = expand_matrix(mat, wires=[], wire_order=[0])
    assert isinstance(result, complex)
    assert result == complex(5.0)
    assert result == 5.0 + 0j

def test_expand_matrix_empty_wires_1x1_negative_s13_2():
    """Same branch with a negative scalar value."""
    mat = np.array([[-3.5]])
    result = expand_matrix(mat, wires=[], wire_order=[0, 1])
    assert isinstance(result, complex)
    assert result == complex(-3.5)

# === Segment 14 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import expand_vector

def test_expand_vector_invalid_original_wires_s14_1():
    """Test that expand_vector raises ValueError when original_wires contains
    wires not present in expanded_wires (executes line 381).

    To reach line 381, we need:
    1. original_wires to be non-empty (so the early return at line 367-369 is skipped)
    2. expanded_wires to be a sequence (or integer that expands to a sequence)
    3. set(expanded_wires) must NOT be a superset of original_wires
    """
    vector = np.array([1, 0])
    original_wires = [1]
    expanded_wires = [0]
    with pytest.raises(ValueError, match="Invalid target subsystems provided in 'original_wires' argument."):
        expand_vector(vector, original_wires, expanded_wires)

# === Segment 15 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import expand_vector

def test_expand_vector_invalid_length_s15_1():
    """Test expand_vector raises ValueError when vector length doesn't match qudit_order**N.

    To reach line 384, we need:
    1. original_wires to be non-empty (so the early return at line 367-369 is skipped)
    2. expanded_wires to be a sequence (not an integer) so it's used as-is
    3. set(expanded_wires).issuperset(original_wires) to be True (skip line 381)
    4. math.shape(vector) != (qudit_order**N,) to be True

    We use a vector of length 5 with N=2 original wires. Then:
    - qudit_order = int(2 ** (log2(5) / 2)) = int(2 ** 1.161) = int(2.236) = 2
    - qudit_order**N = 2**2 = 4
    - math.shape(vector) = (5,)
    - (5,) != (4,) is True, so line 384 executes.
    """
    vector = np.array([1, 0, 0, 0, 0])
    original_wires = [0, 1]
    expanded_wires = [0, 1, 2]
    with pytest.raises(ValueError, match='Vector parameter must be of length'):
        expand_vector(vector, original_wires, expanded_wires)

# === Segment 16 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import expand_vector

def test_expand_vector_same_wires_reaches_line_394_s16_1():
    """Test expand_vector with equal-length original_wires and expanded_wires reaches line 394.

    To reach line 394 (the else branch of `if D > 0:`), we need D <= 0,
    i.e., M <= N where M = len(expanded_wires) and N = len(original_wires).

    We also need:
    1. original_wires to be non-empty (so the early return at line 367-369 is skipped)
    2. expanded_wires to be a superset of original_wires (line 380 check)
    3. vector shape to match qudit_order**N (line 383 check)

    The simplest way is to set expanded_wires == original_wires, giving D = 0.
    """
    vector = np.array([1, 0])
    original_wires = [0]
    expanded_wires = [0]
    result = expand_vector(vector, original_wires, expanded_wires)
    assert result is not None
    assert np.allclose(result, [1, 0])
