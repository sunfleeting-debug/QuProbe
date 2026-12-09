# === Segment 0 ===
import numpy as np
import pytest
from scipy import sparse
from pennylane import math
from pennylane.math.matrix_manipulation import expand_matrix, _permute_dense_matrix, _permute_sparse_matrix, _permutation_sparse_matrix, _sparse_swap_mat

def test_expand_matrix_wires_int_s0_1():
    """Test that an int `wires` argument is converted to a list (line 105-106)."""
    mat = np.array([[1, 0], [0, 1]])
    res = expand_matrix(mat, wires=0, wire_order=[0])
    assert np.allclose(res, mat)

def test_expand_matrix_no_wires_qudit_dim_default_s0_2():
    """Test the `else` branch where wires is empty -> qudit_dim = 2 (line 111-112)."""
    mat = np.array([[1.0]])
    res = expand_matrix(mat, wires=[], wire_order=None)
    assert np.allclose(res, mat)

def test_expand_matrix_no_wires_1x1_returns_complex_s0_3():
    """Test the branch returning complex(mat[0,0]) for empty wires and 1x1 matrix (line 117-118)."""
    mat = np.array([[3.0 + 4j]])
    res = expand_matrix(mat, wires=[], wire_order=[0])
    assert res == complex(3.0 + 4j)
    assert isinstance(res, complex)

def test_expand_matrix_wire_order_none_returns_mat_s0_4():
    """Test early return when wire_order is None (line 114-115)."""
    mat = np.array([[1, 2], [3, 4]])
    res = expand_matrix(mat, wires=[0], wire_order=None)
    assert np.allclose(res, mat)

def test_expand_matrix_wire_order_equals_wires_returns_mat_s0_5():
    """Test early return when wire_order == wires (line 114-115)."""
    mat = np.array([[1, 2], [3, 4]])
    res = expand_matrix(mat, wires=[0, 1], wire_order=[0, 1])
    assert np.allclose(res, mat)

def test_expand_matrix_permutation_dense_s0_6():
    """Test dense permutation path (lines 120-165)."""
    matrix = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]])
    res = expand_matrix(matrix, wires=[0, 2], wire_order=[2, 0])
    expected = np.array([[1, 3, 2, 4], [9, 11, 10, 12], [5, 7, 6, 8], [13, 15, 14, 16]])
    assert np.allclose(res, expected)

def test_expand_matrix_expand_dense_s0_7():
    """Test dense expansion with extra wires (lines 152-159, 170-191)."""
    matrix = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]])
    res = expand_matrix(matrix, wires=[0, 2], wire_order=[0, 1, 2])
    expected = np.array([[1, 2, 0, 0, 3, 4, 0, 0], [5, 6, 0, 0, 7, 8, 0, 0], [0, 0, 1, 2, 0, 0, 3, 4], [0, 0, 5, 6, 0, 0, 7, 8], [9, 10, 0, 0, 11, 12, 0, 0], [13, 14, 0, 0, 15, 16, 0, 0], [0, 0, 9, 10, 0, 0, 11, 12], [0, 0, 13, 14, 0, 0, 15, 16]])
    assert np.allclose(res, expected)

def test_expand_matrix_expand_pre_identities_s0_8():
    """Test expansion where num_pre_identities > 0 (lines 172-174)."""
    matrix = np.array([[1, 2], [3, 4]])
    res = expand_matrix(matrix, wires=[2], wire_order=[0, 1, 2])
    expected = np.kron(np.eye(4), matrix)
    assert np.allclose(res, expected)

def test_expand_matrix_expand_post_identities_s0_9():
    """Test expansion where num_post_identities > 0 (lines 178-191)."""
    matrix = np.array([[1, 2], [3, 4]])
    res = expand_matrix(matrix, wires=[0], wire_order=[0, 1, 2])
    expected = np.kron(matrix, np.eye(4))
    assert np.allclose(res, expected)

def test_expand_matrix_batched_dense_s0_10():
    """Test batched dense expansion (lines 153-157)."""
    matrix = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
    res = expand_matrix(matrix, wires=[1], wire_order=[0, 1])
    expected = np.array([[[1, 2, 0, 0], [3, 4, 0, 0], [0, 0, 1, 2], [0, 0, 3, 4]], [[5, 6, 0, 0], [7, 8, 0, 0], [0, 0, 5, 6], [0, 0, 7, 8]]])
    assert np.allclose(res, expected)

def test_expand_matrix_batched_dense_permute_s0_11():
    """Test batched dense permutation path (batch_dim not None in _permute_dense_matrix)."""
    matrix = np.array([[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]], [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]])
    res = expand_matrix(matrix, wires=[0, 2], wire_order=[2, 0])
    expected = np.array([[[1, 3, 2, 4], [9, 11, 10, 12], [5, 7, 6, 8], [13, 15, 14, 16]], [[1, 3, 2, 4], [9, 11, 10, 12], [5, 7, 6, 8], [13, 15, 14, 16]]])
    assert np.allclose(res, expected)

def test_expand_matrix_sparse_s0_12():
    """Test scipy sparse path (lines 128-129, 133-136, 162-163)."""
    mat = sparse.csr_matrix([[0, 1], [1, 0]])
    res = expand_matrix(mat, wires=[1], wire_order=[0, 1])
    expected = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    assert sparse.issparse(res)
    assert np.allclose(res.toarray(), expected)

def test_expand_matrix_sparse_permute_s0_13():
    """Test scipy sparse permutation path."""
    mat = sparse.csr_matrix([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]])
    res = expand_matrix(mat, wires=[0, 2], wire_order=[2, 0])
    expected = np.array([[1, 3, 2, 4], [9, 11, 10, 12], [5, 7, 6, 8], [13, 15, 14, 16]])
    assert sparse.issparse(res)
    assert np.allclose(res.toarray(), expected)

def test_expand_matrix_sparse_expand_s0_14():
    """Test scipy sparse expansion with extra wires."""
    mat = sparse.csr_matrix([[1, 2], [3, 4]])
    res = expand_matrix(mat, wires=[0], wire_order=[0, 1])
    expected = np.kron(np.array([[1, 2], [3, 4]]), np.eye(2))
    assert sparse.issparse(res)
    assert np.allclose(res.toarray(), expected)

def test_expand_matrix_torch_s0_15():
    """Test torch interface path (lines 137-141)."""
    torch = pytest.importorskip('torch')
    matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    res = expand_matrix(matrix, wires=['b'], wire_order=['a', 'b'])
    assert isinstance(res, torch.Tensor)
    assert res.requires_grad
    expected = np.kron(np.array([[1.0, 2.0], [3.0, 4.0]]), np.eye(2))
    assert np.allclose(res.detach().numpy(), expected)

def test_expand_matrix_torch_permute_s0_16():
    """Test torch interface permutation path."""
    torch = pytest.importorskip('torch')
    matrix = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]])
    res = expand_matrix(matrix, wires=[0, 2], wire_order=[2, 0])
    expected = np.array([[1, 3, 2, 4], [9, 11, 10, 12], [5, 7, 6, 8], [13, 15, 14, 16]])
    assert np.allclose(res.numpy(), expected)

def test_expand_matrix_qudit_dim_s0_17():
    """Test qudit dimension > 2 (line 109-110)."""
    mat = np.eye(3)
    res = expand_matrix(mat, wires=[0], wire_order=[0, 1])
    expected = np.kron(np.eye(3), np.eye(3))
    assert np.allclose(res, expected)

def test_permute_dense_matrix_identity_s0_18():
    """Test _permute_dense_matrix early return when wires == wire_order."""
    matrix = np.array([[1, 2], [3, 4]])
    res = _permute_dense_matrix(matrix, [0, 1], [0, 1], None)
    assert np.allclose(res, matrix)

def test_permute_dense_matrix_batch_s0_19():
    """Test _permute_dense_matrix with batch_dim set."""
    matrix = np.arange(32).reshape(2, 4, 4)
    res = _permute_dense_matrix(matrix, [0, 2], [2, 0], 2)
    assert res.shape == (2, 4, 4)

def test_permute_sparse_matrix_identity_s0_20():
    """Test _permute_sparse_matrix when no permutation needed (U is None)."""
    matrix = sparse.csr_matrix([[1, 2], [3, 4]])
    res = _permute_sparse_matrix(matrix, [0, 1], [0, 1])
    assert np.allclose(res.toarray(), matrix.toarray())

def test_permute_sparse_matrix_permute_s0_21():
    """Test _permute_sparse_matrix with an actual permutation."""
    matrix = sparse.csr_matrix([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]])
    res = _permute_sparse_matrix(matrix, [0, 2], [2, 0])
    expected = np.array([[1, 3, 2, 4], [9, 11, 10, 12], [5, 7, 6, 8], [13, 15, 14, 16]])
    assert np.allclose(res.toarray(), expected)

def test_permutation_sparse_matrix_none_s0_22():
    """Test _permutation_sparse_matrix returns None when no swap needed."""
    res = _permutation_sparse_matrix([0, 1], [0, 1])
    assert res is None

def test_permutation_sparse_matrix_swap_s0_23():
    """Test _permutation_sparse_matrix returns a permutation matrix."""
    res = _permutation_sparse_matrix([0, 1], [1, 0])
    assert res is not None
    assert sparse.issparse(res)
    expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    assert np.allclose(res.toarray(), expected)

def test_sparse_swap_mat_s0_24():
    """Test _sparse_swap_mat generates a correct SWAP matrix."""
    res = _sparse_swap_mat(0, 1, 2)
    expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    assert np.allclose(res.toarray(), expected)

def test_sparse_swap_mat_same_index_s0_25():
    """Test _sparse_swap_mat when swapping identical indices (si == sj branch)."""
    res = _sparse_swap_mat(0, 0, 2)
    assert np.allclose(res.toarray(), np.eye(4))

# === Segment 1 ===
import numpy as np
import pytest
from pennylane import math
from pennylane.math.matrix_manipulation import convert_to_su2

def test_convert_to_su2_batched_s1_1():
    """Test convert_to_su2 on a batched input (covers the batch_size branch)."""
    U = np.array([[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]], dtype=complex)
    result = convert_to_su2(U)
    assert result.shape == (2, 2, 2)
    for mat in result:
        assert np.allclose(math.linalg.det(mat), 1.0)

def test_convert_to_su2_batched_return_global_phase_s1_2():
    """Test convert_to_su2 batched with return_global_phase=True."""
    U = np.array([[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]], dtype=complex)
    result, phase = convert_to_su2(U, return_global_phase=True)
    assert result.shape == (2, 2, 2)
    assert phase.shape == (2,)
    for mat in result:
        assert np.allclose(math.linalg.det(mat), 1.0)

def test_convert_to_su2_unbatched_s1_3():
    """Test convert_to_su2 on a single (unbatched) matrix (covers the else branch)."""
    U = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    result = convert_to_su2(U)
    assert result.shape == (2, 2)
    assert np.allclose(math.linalg.det(result), 1.0)

def test_convert_to_su2_unbatched_return_global_phase_s1_4():
    """Test convert_to_su2 unbatched with return_global_phase=True."""
    U = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    result, phase = convert_to_su2(U, return_global_phase=True)
    assert result.shape == (2, 2)
    assert np.allclose(math.linalg.det(result), 1.0)
    assert np.ndim(phase) == 0

def test_convert_to_su2_global_phase_value_s1_5():
    """Verify the returned global phase is consistent with the input matrix."""
    U = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex) * np.exp(1j * 0.5)
    result, phase = convert_to_su2(U, return_global_phase=True)
    assert np.allclose(math.linalg.det(result), 1.0)
    reconstructed = result * np.exp(1j * phase)
    assert np.allclose(reconstructed, U)

# === Segment 2 ===
import pytest
from pennylane import math
from pennylane.math.matrix_manipulation import get_batch_size

def test_get_batch_size_abstract_tensor_swallows_exception_s2_1(monkeypatch):
    """Branch 341->347 and lines 349-350: when math.size raises and the tensor
    is abstract, the exception is swallowed and None is returned."""

    class AbstractTensor:
        pass
    tensor = AbstractTensor()

    def raising_size(_tensor):
        raise ValueError('abstract tensor has no concrete size')
    monkeypatch.setattr(math, 'size', raising_size)
    monkeypatch.setattr(math, 'is_abstract', lambda _tensor: True)
    result = get_batch_size(tensor, expected_shape=(2, 2), expected_size=4)
    assert result is None

def test_get_batch_size_non_abstract_tensor_reraises_s2_2(monkeypatch):
    """Lines 349-350: when math.size raises and the tensor is not abstract,
    the original exception is re-raised."""

    class ConcreteTensor:
        pass
    tensor = ConcreteTensor()

    def raising_size(_tensor):
        raise ValueError('boom')
    monkeypatch.setattr(math, 'size', raising_size)
    monkeypatch.setattr(math, 'is_abstract', lambda _tensor: False)
    with pytest.raises(ValueError, match='boom'):
        get_batch_size(tensor, expected_shape=(2, 2), expected_size=4)

# === Segment 3 ===
import numpy as np
import pytest
from pennylane import math
from pennylane.math.matrix_manipulation import convert_to_su4

def _random_su4(seed):
    """Helper to build a random 4x4 unitary with determinant 1."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(A)
    diag = np.diagonal(R)
    ph = diag / np.abs(diag)
    Q = Q * ph
    det = np.linalg.det(Q)
    Q = Q / det ** (1 / 4)
    return Q

def test_convert_to_su4_unbatched_s3_1():
    """Unbatched input exercises the else branch (lines 465-467)."""
    U = _random_su4(0)
    U = U * np.exp(1j * 0.7)
    result = convert_to_su4(U)
    assert result.shape == (4, 4)
    assert np.allclose(np.linalg.det(result), 1.0)
    assert np.allclose(result, U * np.exp(-1j * np.angle(np.linalg.det(U)) / 4))

def test_convert_to_su4_unbatched_return_global_phase_s3_2():
    """Unbatched input with return_global_phase=True (line 467 tuple branch)."""
    U = _random_su4(1) * np.exp(1j * 0.3)
    result, phase = convert_to_su4(U, return_global_phase=True)
    assert result.shape == (4, 4)
    assert np.allclose(np.linalg.det(result), 1.0)
    assert np.allclose(phase, np.angle(np.linalg.det(U)) / 4)
    assert np.allclose(result, U * np.exp(-1j * phase))

def test_convert_to_su4_batched_s3_3():
    """Batched input exercises the if branch (lines 460-463)."""
    U0 = _random_su4(2) * np.exp(1j * 0.2)
    U1 = _random_su4(3) * np.exp(1j * 0.9)
    U = np.stack([U0, U1])
    result = convert_to_su4(U)
    assert result.shape == (2, 4, 4)
    for i in range(2):
        assert np.allclose(np.linalg.det(result[i]), 1.0)
        assert np.allclose(result[i], U[i] * np.exp(-1j * np.angle(np.linalg.det(U[i])) / 4))

def test_convert_to_su4_batched_return_global_phase_s3_4():
    """Batched input with return_global_phase=True."""
    U0 = _random_su4(4) * np.exp(1j * 0.1)
    U1 = _random_su4(5) * np.exp(1j * 0.5)
    U = np.stack([U0, U1])
    result, phase = convert_to_su4(U, return_global_phase=True)
    assert result.shape == (2, 4, 4)
    assert phase.shape == (2,)
    for i in range(2):
        assert np.allclose(np.linalg.det(result[i]), 1.0)
        assert np.allclose(phase[i], np.angle(np.linalg.det(U[i])) / 4)
        assert np.allclose(result[i], U[i] * np.exp(-1j * phase[i]))

# === Segment 4 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import reduce_matrices

def test_reduce_matrices_single_element_s4_1():
    """A single-element generator should return that element unchanged."""
    mat = np.array([[1.0, 2.0], [3.0, 4.0]])
    wires = [0]

    def reduce_func(m1, m2):
        raise AssertionError('reduce_func should not be called for a single element')
    reduced_mat, final_wires = reduce_matrices(iter([(mat, wires)]), reduce_func)
    assert np.allclose(reduced_mat, mat)
    assert final_wires == [0]

def test_reduce_matrices_two_elements_same_wires_s4_2():
    """Two matrices on the same wire label get expanded to the doubled wire order."""
    mat1 = np.array([[1.0, 0.0], [0.0, 1.0]])
    mat2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    wires1 = [0]
    wires2 = [0]

    def reduce_func(m1, m2):
        return m1 @ m2
    reduced_mat, final_wires = reduce_matrices(iter([(mat1, wires1), (mat2, wires2)]), reduce_func)
    from pennylane.math.matrix_manipulation import expand_matrix
    exp1 = expand_matrix(mat1, wires1, wire_order=[0, 0])
    exp2 = expand_matrix(mat2, wires2, wire_order=[0, 0])
    assert exp1.shape == (4, 4)
    assert exp2.shape == (4, 4)
    assert np.allclose(reduced_mat, exp1 @ exp2)
    assert final_wires == [0, 0]

def test_reduce_matrices_two_elements_different_wires_s4_3():
    """Two matrices on different wires should be expanded and combined."""
    mat1 = np.array([[1.0, 0.0], [0.0, 1.0]])
    mat2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    wires1 = [0]
    wires2 = [1]

    def reduce_func(m1, m2):
        return m1 @ m2
    reduced_mat, final_wires = reduce_matrices(iter([(mat1, wires1), (mat2, wires2)]), reduce_func)
    expected = np.kron(mat1, mat2)
    assert np.allclose(reduced_mat, expected)
    assert final_wires == [0, 1]

def test_reduce_matrices_three_elements_s4_4():
    """Three matrices should be reduced cumulatively from left to right."""
    mat1 = np.array([[1.0, 0.0], [0.0, 1.0]])
    mat2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    mat3 = np.array([[1.0, 0.0], [0.0, -1.0]])
    wires1 = [0]
    wires2 = [1]
    wires3 = [2]

    def reduce_func(m1, m2):
        return m1 @ m2
    reduced_mat, final_wires = reduce_matrices(iter([(mat1, wires1), (mat2, wires2), (mat3, wires3)]), reduce_func)
    expected = np.kron(np.kron(mat1, mat2), mat3)
    assert np.allclose(reduced_mat, expected)
    assert final_wires == [0, 1, 2]

def test_reduce_matrices_uses_expand_matrix_s4_5(monkeypatch):
    """Verify expand_and_reduce calls expand_matrix with the correct wire_order."""
    import pennylane.math.matrix_manipulation as mm
    calls = []
    original_expand = mm.expand_matrix

    def spy_expand(mat, wires, wire_order=None, **kwargs):
        calls.append((wires, list(wire_order) if wire_order is not None else None))
        return original_expand(mat, wires, wire_order=wire_order, **kwargs)
    monkeypatch.setattr(mm, 'expand_matrix', spy_expand)
    mat1 = np.eye(2)
    mat2 = np.eye(2)
    wires1 = [0]
    wires2 = [1]

    def reduce_func(m1, m2):
        return m1 @ m2
    reduced_mat, final_wires = mm.reduce_matrices(iter([(mat1, wires1), (mat2, wires2)]), reduce_func)
    assert len(calls) == 2
    assert calls[0] == ([0], [0, 1])
    assert calls[1] == ([1], [0, 1])
    assert final_wires == [0, 1]
    assert np.allclose(reduced_mat, np.eye(4))

def test_reduce_matrices_empty_generator_raises_s4_6():
    """An empty generator should raise a TypeError from functools.reduce."""

    def reduce_func(m1, m2):
        return m1 @ m2
    with pytest.raises(TypeError):
        reduce_matrices(iter([]), reduce_func)

# === Segment 5 ===
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from pennylane.math.matrix_manipulation import _permutation_sparse_matrix

def test_permutation_sparse_matrix_multiple_mismatches_s5_1():
    """Two mismatches force U to be non-None on the second iteration,
    exercising the branch where `if U is None` is False (287->289)."""
    expanded_wires = [0, 1, 2]
    wire_order = [2, 1, 0]
    U = _permutation_sparse_matrix(expanded_wires, wire_order)
    assert U is not None
    assert isinstance(U, csr_matrix)
    n = len(wire_order)
    dense = U.toarray()
    assert np.allclose(dense @ dense.T, np.eye(2 ** n))
    assert np.allclose(dense.T @ dense, np.eye(2 ** n))
    assert set(np.unique(dense)).issubset({0, 1})
    assert np.allclose(dense.sum(axis=0), np.ones(2 ** n))
    assert np.allclose(dense.sum(axis=1), np.ones(2 ** n))

def test_permutation_sparse_matrix_second_mismatch_skips_init_s5_2():
    """Directly verify the 287->289 branch: the first mismatch initializes U,
    the second mismatch must reuse the existing U (not re-create it)."""
    expanded_wires = [0, 1, 2, 3]
    wire_order = [3, 2, 1, 0]
    U = _permutation_sparse_matrix(expanded_wires, wire_order)
    assert U is not None
    assert isinstance(U, csr_matrix)
    n = len(wire_order)
    dense = U.toarray()
    assert np.allclose(dense @ dense.T, np.eye(2 ** n))
    assert np.allclose(dense.T @ dense, np.eye(2 ** n))
    assert set(np.unique(dense)).issubset({0, 1})

def test_permutation_sparse_matrix_no_mismatch_returns_none_s5_3():
    """When the orders already match, no swaps occur and U stays None."""
    expanded_wires = [0, 1, 2]
    wire_order = [0, 1, 2]
    U = _permutation_sparse_matrix(expanded_wires, wire_order)
    assert U is None
