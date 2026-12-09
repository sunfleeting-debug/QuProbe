# === Segment 0 ===
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from pennylane.math.matrix_manipulation import expand_matrix

def test_expand_matrix_int_wires_returns_original_s0_1():
    """Line 105-106: wires given as int gets wrapped in a list."""
    mat = np.array([[1.0, 2.0], [3.0, 4.0]])
    res = expand_matrix(mat, wires=0, wire_order=[0])
    assert np.allclose(res, mat)

def test_expand_matrix_no_wires_returns_original_s0_2():
    """Lines 108-115: empty wires -> qudit_dim=2 and early return when wire_order is None."""
    mat = np.array([[1.0, 2.0], [3.0, 4.0]])
    res = expand_matrix(mat, wires=[], wire_order=None)
    assert np.allclose(res, mat)

def test_expand_matrix_no_wires_wire_order_equal_s0_3():
    """Line 114-115: wire_order equals wires -> return mat unchanged."""
    mat = np.array([[1.0, 2.0], [3.0, 4.0]])
    res = expand_matrix(mat, wires=[0], wire_order=[0])
    assert np.allclose(res, mat)

def test_expand_matrix_no_wires_scalar_s0_4():
    """Lines 117-118: no wires and 1x1 matrix -> return complex scalar."""
    mat = np.array([[2.0 + 1j]])
    res = expand_matrix(mat, wires=[], wire_order=[0])
    assert res == complex(2.0 + 1j)

def test_expand_matrix_dense_expansion_s0_5():
    """Lines 120-141, 146-149, 152-159, 162-167: dense expansion path."""
    mat = np.array([[1.0, 2.0], [3.0, 4.0]])
    res = expand_matrix(mat, wires=[1], wire_order=[0, 1])
    expected = np.array([[1.0, 2.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 3.0, 4.0]])
    assert np.allclose(res, expected)

def test_expand_matrix_dense_permutation_s0_6():
    """Lines 146-149, 162-167: permutation of wires."""
    mat = np.array([[1.0, 2.0], [3.0, 4.0]])
    res = expand_matrix(mat, wires=[0], wire_order=[1, 0])
    expected = np.array([[1.0, 2.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 3.0, 4.0]])
    assert np.allclose(res, expected)

def test_expand_matrix_sparse_expansion_s0_7():
    """Lines 128-136, 162-163: scipy sparse path with expansion."""
    mat = csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    res = expand_matrix(mat, wires=[1], wire_order=[0, 1])
    expected = np.array([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
    assert np.allclose(res.toarray(), expected)

def test_expand_matrix_sparse_no_expansion_s0_8():
    """Lines 128-136, 162-163: scipy sparse path without expansion."""
    mat = csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    res = expand_matrix(mat, wires=[0], wire_order=[0])
    assert np.allclose(res.toarray(), mat.toarray())

def test_expand_matrix_batched_dense_s0_9():
    """Lines 152-157: batched dense expansion path."""
    mat = np.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
    res = expand_matrix(mat, wires=[1], wire_order=[0, 1])
    expected = np.array([[[1.0, 2.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 3.0, 4.0]], [[5.0, 6.0, 0.0, 0.0], [7.0, 8.0, 0.0, 0.0], [0.0, 0.0, 5.0, 6.0], [0.0, 0.0, 7.0, 8.0]]])
    assert np.allclose(res, expected)

def test_expand_matrix_batched_sparse_s0_10():
    """Lines 128-136, 152-157: batched sparse expansion path."""
    mat = csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    res = expand_matrix(mat, wires=[1], wire_order=[0, 1])
    expected = np.array([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
    assert np.allclose(res.toarray(), expected)

def test_expand_matrix_qudit_dim_s0_11():
    """Lines 108-110: qudit_dim computed from matrix shape and wires."""
    mat = np.eye(9)
    res = expand_matrix(mat, wires=[0, 1], wire_order=[0, 1])
    assert np.allclose(res, mat)

def test_expand_matrix_permutation_with_extra_wires_s0_12():
    """Lines 146-149, 152-159, 162-167: permutation with extra wires."""
    mat = np.array([[1.0, 2.0], [3.0, 4.0]])
    res = expand_matrix(mat, wires=[2], wire_order=[0, 1, 2])
    expected = np.array([[1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0]])
    assert np.allclose(res, expected)

# === Segment 1 ===
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from pennylane.math.matrix_manipulation import expand_matrix

def test_expand_matrix_torch_contiguous_s1_1():
    """Lines 137-141: torch interface path with contiguous calls."""
    torch = pytest.importorskip('torch')
    mat = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    res = expand_matrix(mat, wires=[1], wire_order=[0, 1])
    expected = torch.tensor([[1.0, 2.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 3.0, 4.0]])
    assert torch.allclose(res, expected)

def test_expand_matrix_batched_dense_expansion_s1_2():
    """Lines 152-157: batched dense expansion path (batch_dim not None)."""
    mat = np.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
    res = expand_matrix(mat, wires=[1], wire_order=[0, 1])
    expected = np.array([[[1.0, 2.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 3.0, 4.0]], [[5.0, 6.0, 0.0, 0.0], [7.0, 8.0, 0.0, 0.0], [0.0, 0.0, 5.0, 6.0], [0.0, 0.0, 7.0, 8.0]]])
    assert np.allclose(res, expected)

def test_expand_matrix_batched_dense_permutation_s1_3():
    """Lines 152-157, 162-167: batched dense with permutation."""
    mat = np.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
    res = expand_matrix(mat, wires=[0], wire_order=[1, 0])
    expected = np.array([[[1.0, 2.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 3.0, 4.0]], [[5.0, 6.0, 0.0, 0.0], [7.0, 8.0, 0.0, 0.0], [0.0, 0.0, 5.0, 6.0], [0.0, 0.0, 7.0, 8.0]]])
    assert np.allclose(res, expected)

def test_expand_matrix_post_identities_s1_4():
    """Line 180: num_post_identities > 0 branch."""
    mat = np.array([[1.0, 2.0], [3.0, 4.0]])
    res = expand_matrix(mat, wires=[0], wire_order=[0, 1, 2])
    expected = np.array([[1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0], [3.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0, 0.0], [0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0]])
    assert np.allclose(res, expected)

def test_expand_matrix_pre_and_post_identities_s1_5():
    """Lines 172-180: both pre and post identities."""
    mat = np.array([[1.0, 2.0], [3.0, 4.0]])
    res = expand_matrix(mat, wires=[1], wire_order=[0, 1, 2])
    expected = np.array([[1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0], [3.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0], [0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 4.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 4.0]])
    assert np.allclose(res, expected)

def test_expand_matrix_batched_post_identities_s1_6():
    """Lines 152-157, 180: batched with post identities."""
    mat = np.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
    res = expand_matrix(mat, wires=[0], wire_order=[0, 1])
    expected = np.array([[[1.0, 0.0, 2.0, 0.0], [0.0, 1.0, 0.0, 2.0], [3.0, 0.0, 4.0, 0.0], [0.0, 3.0, 0.0, 4.0]], [[5.0, 0.0, 6.0, 0.0], [0.0, 5.0, 0.0, 6.0], [7.0, 0.0, 8.0, 0.0], [0.0, 7.0, 0.0, 8.0]]])
    assert np.allclose(res, expected)

# === Segment 2 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import convert_to_su2

def test_convert_to_su2_unbatched_s2_1():
    U = np.array([[1j, 0], [0, 1j]], dtype=complex)
    result = convert_to_su2(U)
    assert result.shape == (2, 2)
    expected = U * np.exp(-1j * np.pi / 2)
    assert np.allclose(result, expected)
    assert np.allclose(np.linalg.det(result), 1.0)

def test_convert_to_su2_unbatched_return_phase_s2_2():
    U = np.array([[1j, 0], [0, 1j]], dtype=complex)
    result, phase = convert_to_su2(U, return_global_phase=True)
    assert result.shape == (2, 2)
    assert np.isscalar(phase) or np.ndim(phase) == 0
    assert np.allclose(phase, np.pi / 2)
    expected = U * np.exp(-1j * phase)
    assert np.allclose(result, expected)
    assert np.allclose(np.linalg.det(result), 1.0)

def test_convert_to_su2_batched_s2_3():
    U = np.array([[[1j, 0], [0, 1j]], [[0, 1], [1, 0]], [[1, 0], [0, 1]]], dtype=complex)
    result = convert_to_su2(U)
    assert result.shape == (3, 2, 2)
    for i in range(3):
        assert np.allclose(np.linalg.det(result[i]), 1.0)
    expected0 = U[0] * np.exp(-1j * np.pi / 2)
    assert np.allclose(result[0], expected0)
    expected1 = U[1] * np.exp(-1j * np.pi / 2)
    assert np.allclose(result[1], expected1)
    assert np.allclose(result[2], U[2])

def test_convert_to_su2_batched_return_phase_s2_4():
    U = np.array([[[1j, 0], [0, 1j]], [[0, 1], [1, 0]]], dtype=complex)
    result, phase = convert_to_su2(U, return_global_phase=True)
    assert result.shape == (2, 2, 2)
    assert phase.shape == (2,)
    assert np.allclose(phase, [np.pi / 2, np.pi / 2])
    for i in range(2):
        assert np.allclose(np.linalg.det(result[i]), 1.0)
        assert np.allclose(result[i], U[i] * np.exp(-1j * phase[i]))

def test_convert_to_su2_singular_determinant_s2_5():
    U = np.array([[0, 0], [0, 0]], dtype=complex)
    result = convert_to_su2(U)
    assert result.shape == (2, 2)
    assert np.allclose(result, U)
    result_phase, phase = convert_to_su2(U, return_global_phase=True)
    assert np.allclose(phase, 0.0)
    assert np.allclose(result_phase, U)

# === Segment 3 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import convert_to_su4

def _su4_matrix(seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(A)
    D = np.diag(R)
    D = D / np.abs(D)
    return Q * D

def test_convert_to_su4_single_matrix_no_phase_s3_1():
    U = _su4_matrix(0)
    out = convert_to_su4(U)
    assert out.shape == (4, 4)
    assert np.allclose(np.linalg.det(out), 1.0, atol=1e-08)
    assert np.allclose(out @ out.conj().T, np.eye(4), atol=1e-08)

def test_convert_to_su4_single_matrix_with_phase_s3_2():
    U = _su4_matrix(1)
    out, phase = convert_to_su4(U, return_global_phase=True)
    assert out.shape == (4, 4)
    assert np.allclose(np.linalg.det(out), 1.0, atol=1e-08)
    assert np.isscalar(phase) or np.ndim(phase) == 0
    assert np.allclose(out * np.exp(1j * phase), U, atol=1e-08)

def test_convert_to_su4_batched_no_phase_s3_3():
    U = np.stack([_su4_matrix(2), _su4_matrix(3), _su4_matrix(4)])
    out = convert_to_su4(U)
    assert out.shape == (3, 4, 4)
    for i in range(3):
        assert np.allclose(np.linalg.det(out[i]), 1.0, atol=1e-08)
        assert np.allclose(out[i] @ out[i].conj().T, np.eye(4), atol=1e-08)

def test_convert_to_su4_batched_with_phase_s3_4():
    U = np.stack([_su4_matrix(5), _su4_matrix(6)])
    out, phase = convert_to_su4(U, return_global_phase=True)
    assert out.shape == (2, 4, 4)
    assert np.shape(phase) == (2,)
    for i in range(2):
        assert np.allclose(np.linalg.det(out[i]), 1.0, atol=1e-08)
        assert np.allclose(out[i] * np.exp(1j * phase[i]), U[i], atol=1e-08)

def test_convert_to_su4_identity_s3_5():
    U = np.eye(4, dtype=complex)
    out = convert_to_su4(U)
    assert np.allclose(out, np.eye(4), atol=1e-08)
    out2, phase = convert_to_su4(U, return_global_phase=True)
    assert np.allclose(out2, np.eye(4), atol=1e-08)
    assert np.allclose(phase, 0.0, atol=1e-08)

def test_convert_to_su4_dtype_cast_s3_6():
    U = np.eye(4, dtype=np.complex64)
    out = convert_to_su4(U)
    assert out.dtype == np.complex128

# === Segment 4 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import reduce_matrices, expand_matrix

def test_reduce_matrices_single_pair_s4_1():
    """Cover the reduce path with a single (matrix, wires) pair."""
    mat = np.array([[1.0, 0.0], [0.0, 1.0]])
    wires = [0]

    def reduce_func(a, b):
        return a @ b
    reduced_mat, final_wires = reduce_matrices([(mat, wires)], reduce_func)
    assert np.allclose(reduced_mat, mat)
    assert final_wires == [0]

def test_reduce_matrices_two_pairs_s4_2():
    """Cover expand_and_reduce with two pairs on disjoint wires."""
    mat1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    wires1 = [0]
    mat2 = np.array([[5.0, 6.0], [7.0, 8.0]])
    wires2 = [1]

    def reduce_func(a, b):
        return a @ b
    reduced_mat, final_wires = reduce_matrices([(mat1, wires1), (mat2, wires2)], reduce_func)
    expected = np.kron(mat1, mat2)
    assert np.allclose(reduced_mat, expected)
    assert final_wires == [0, 1]

def test_reduce_matrices_three_pairs_s4_3():
    """Cover cumulative reduction across three pairs."""
    mat1 = np.array([[1.0, 0.0], [0.0, 1.0]])
    wires1 = [0]
    mat2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    wires2 = [1]
    mat3 = np.array([[1.0, 0.0], [0.0, -1.0]])
    wires3 = [2]

    def reduce_func(a, b):
        return a @ b
    reduced_mat, final_wires = reduce_matrices([(mat1, wires1), (mat2, wires2), (mat3, wires3)], reduce_func)
    expected = np.kron(np.kron(mat1, mat2), mat3)
    assert np.allclose(reduced_mat, expected)
    assert final_wires == [0, 1, 2]

def test_reduce_matrices_overlapping_wires_s4_4():
    """Cover expand_and_reduce when wires overlap."""
    mat1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    wires1 = [0]
    mat2 = np.array([[5.0, 6.0], [7.0, 8.0]])
    wires2 = [0]

    def reduce_func(a, b):
        return a @ b
    reduced_mat, final_wires = reduce_matrices([(mat1, wires1), (mat2, wires2)], reduce_func)
    expanded_wires = wires1 + wires2
    exp_mat1 = expand_matrix(mat1, wires1, wire_order=expanded_wires)
    exp_mat2 = expand_matrix(mat2, wires2, wire_order=expanded_wires)
    expected = exp_mat1 @ exp_mat2
    assert np.allclose(reduced_mat, expected)
    assert final_wires == [0, 0]

def test_reduce_matrices_reduce_func_called_with_expanded_s4_5():
    """Verify reduce_func receives expanded matrices and returns expected result."""
    mat1 = np.array([[1.0, 0.0], [0.0, 1.0]])
    wires1 = [0]
    mat2 = np.array([[2.0, 0.0], [0.0, 3.0]])
    wires2 = [1]
    calls = []

    def reduce_func(a, b):
        calls.append((a.shape, b.shape))
        return a + b
    reduced_mat, final_wires = reduce_matrices([(mat1, wires1), (mat2, wires2)], reduce_func)
    assert len(calls) == 1
    assert calls[0] == ((4, 4), (4, 4))
    expected = np.kron(mat1, np.eye(2)) + np.kron(np.eye(2), mat2)
    assert np.allclose(reduced_mat, expected)
    assert final_wires == [0, 1]

# === Segment 5 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import get_batch_size

def test_get_batch_size_no_batch_s5_1():
    """A tensor matching expected shape/size has no batch dimension."""
    tensor = np.zeros((2, 2))
    assert get_batch_size(tensor, (2, 2), 4) is None

def test_get_batch_size_batched_by_size_s5_2():
    """A tensor with larger size than expected is batched."""
    tensor = np.zeros((3, 2, 2))
    assert get_batch_size(tensor, (2, 2), 4) == 3

def test_get_batch_size_batched_by_ndim_s5_3():
    """A tensor with more dims than expected is batched."""
    tensor = np.zeros((5, 2, 2))
    assert get_batch_size(tensor, (2, 2), 4) == 5

def test_get_batch_size_exception_non_abstract_reraises_s5_4(monkeypatch):
    """When math.size raises and tensor is not abstract, the error is re-raised (lines 349-350)."""
    import pennylane.math.matrix_manipulation as mm

    class BadTensor:
        pass

    def raise_size(_):
        raise ValueError('boom')
    monkeypatch.setattr(mm.math, 'size', raise_size)
    monkeypatch.setattr(mm.math, 'is_abstract', lambda t: False)
    with pytest.raises(ValueError, match='boom'):
        get_batch_size(BadTensor(), (2, 2), 4)

def test_get_batch_size_exception_abstract_returns_none_s5_5(monkeypatch):
    """When math.size raises and tensor is abstract, return None."""
    import pennylane.math.matrix_manipulation as mm

    class AbstractTensor:
        pass

    def raise_size(_):
        raise ValueError('boom')
    monkeypatch.setattr(mm.math, 'size', raise_size)
    monkeypatch.setattr(mm.math, 'is_abstract', lambda t: True)
    assert get_batch_size(AbstractTensor(), (2, 2), 4) is None

# === Segment 6 ===
import numpy as np
from scipy.sparse import csr_matrix
from pennylane.math.matrix_manipulation import _sparse_swap_mat

def test_sparse_swap_mat_basic_s6_1():
    n = 2
    qubit_i, qubit_j = (0, 1)
    mat = _sparse_swap_mat(qubit_i, qubit_j, n)
    assert isinstance(mat, csr_matrix)
    assert mat.shape == (2 ** n, 2 ** n)
    dense = mat.toarray()
    expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    assert np.array_equal(dense, expected)

def test_sparse_swap_mat_identity_when_same_qubit_s6_2():
    n = 3
    qubit_i = qubit_j = 1
    mat = _sparse_swap_mat(qubit_i, qubit_j, n)
    assert isinstance(mat, csr_matrix)
    assert mat.shape == (2 ** n, 2 ** n)
    assert np.array_equal(mat.toarray(), np.eye(2 ** n))

def test_sparse_swap_mat_three_qubits_s6_3():
    n = 3
    qubit_i, qubit_j = (0, 2)
    mat = _sparse_swap_mat(qubit_i, qubit_j, n)
    assert isinstance(mat, csr_matrix)
    assert mat.shape == (2 ** n, 2 ** n)
    dense = mat.toarray()
    for idx in range(2 ** n):
        bits = list(format(idx, f'0{n}b'))
        bits[0], bits[2] = (bits[2], bits[0])
        expected_idx = int('0b' + ''.join(bits), 2)
        assert dense[expected_idx, idx] == 1
    assert np.array_equal(dense, dense.T)
    assert np.array_equal(dense @ dense, np.eye(2 ** n))

def test_sparse_swap_mat_adjacent_qubits_three_s6_4():
    n = 3
    qubit_i, qubit_j = (1, 2)
    mat = _sparse_swap_mat(qubit_i, qubit_j, n)
    assert isinstance(mat, csr_matrix)
    assert mat.shape == (2 ** n, 2 ** n)
    dense = mat.toarray()
    for idx in range(2 ** n):
        bits = list(format(idx, f'0{n}b'))
        bits[1], bits[2] = (bits[2], bits[1])
        expected_idx = int('0b' + ''.join(bits), 2)
        assert dense[expected_idx, idx] == 1
    assert np.array_equal(dense, dense.T)
    assert np.array_equal(dense @ dense, np.eye(2 ** n))

def test_sparse_swap_mat_single_qubit_s6_5():
    n = 1
    qubit_i, qubit_j = (0, 0)
    mat = _sparse_swap_mat(qubit_i, qubit_j, n)
    assert isinstance(mat, csr_matrix)
    assert mat.shape == (2, 2)
    assert np.array_equal(mat.toarray(), np.eye(2))

# === Segment 7 ===
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from pennylane.math.matrix_manipulation import _permute_sparse_matrix

def test_permute_sparse_matrix_identity_permutation_s7_1():
    """When wire_order equals wires, the permutation matrix is identity and
    lines 209-210 execute, returning the same matrix (with zeros eliminated)."""
    matrix = csr_matrix(np.array([[1.0, 0.0], [0.0, 2.0]]))
    wires = [0, 1]
    wire_order = [0, 1]
    result = _permute_sparse_matrix(matrix, wires, wire_order)
    assert isinstance(result, csr_matrix)
    np.testing.assert_allclose(result.toarray(), matrix.toarray())

def test_permute_sparse_matrix_reorders_wires_s7_2():
    """A non-trivial permutation exercises U.T @ matrix @ U and eliminate_zeros."""
    matrix = csr_matrix(np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0], [0.0, 0.0, 0.0, 4.0]]))
    wires = [0, 1]
    wire_order = [1, 0]
    result = _permute_sparse_matrix(matrix, wires, wire_order)
    expected = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 4.0]])
    np.testing.assert_allclose(result.toarray(), expected)

def test_permute_sparse_matrix_eliminates_zeros_s7_3():
    """Ensure eliminate_zeros is called on the permuted matrix (line 210).

    Use a 2-wire permutation so that U is not None, and include an explicit
    stored zero that should be removed by eliminate_zeros.
    """
    data = np.array([0.0, 1.0, 2.0, 3.0])
    indices = np.array([0, 1, 2, 3])
    indptr = np.array([0, 1, 2, 3, 4])
    matrix = csr_matrix((data, indices, indptr), shape=(4, 4))
    assert matrix.nnz == 4
    wires = [0, 1]
    wire_order = [1, 0]
    result = _permute_sparse_matrix(matrix, wires, wire_order)
    assert result.nnz == 3
    np.testing.assert_allclose(result.toarray(), np.diag([0.0, 2.0, 1.0, 3.0]))

# === Segment 8 ===
import numpy as np
import pytest
from pennylane.math.matrix_manipulation import _permute_dense_matrix

def test_permute_dense_matrix_no_batch_s8_1():
    matrix = np.arange(16).reshape(4, 4)
    wires = [0, 1]
    wire_order = [1, 0]
    result = _permute_dense_matrix(matrix, wires, wire_order, batch_dim=None)
    expected = np.array([[0, 2, 1, 3], [8, 10, 9, 11], [4, 6, 5, 7], [12, 14, 13, 15]])
    assert np.array_equal(result, expected)

def test_permute_dense_matrix_with_batch_s8_2():
    matrix = np.arange(32).reshape(2, 4, 4)
    wires = [0, 1]
    wire_order = [1, 0]
    result = _permute_dense_matrix(matrix, wires, wire_order, batch_dim=2)
    expected = np.array([[[0, 2, 1, 3], [8, 10, 9, 11], [4, 6, 5, 7], [12, 14, 13, 15]], [[16, 18, 17, 19], [24, 26, 25, 27], [20, 22, 21, 23], [28, 30, 29, 31]]])
    assert np.array_equal(result, expected)

def test_permute_dense_matrix_qudit_dim_s8_3():
    matrix = np.arange(81).reshape(9, 9)
    wires = [0, 1]
    wire_order = [1, 0]
    result = _permute_dense_matrix(matrix, wires, wire_order, batch_dim=None, qudit_dim=3)
    expected = np.zeros((9, 9), dtype=int)
    for i in range(9):
        for j in range(9):
            a, b = divmod(i, 3)
            c, d = divmod(j, 3)
            new_i = b * 3 + a
            new_j = d * 3 + c
            expected[new_i, new_j] = matrix[i, j]
    assert np.array_equal(result, expected)

def test_permute_dense_matrix_identity_s8_4():
    matrix = np.arange(16).reshape(4, 4)
    wires = [0, 1]
    wire_order = [0, 1]
    result = _permute_dense_matrix(matrix, wires, wire_order, batch_dim=None)
    assert np.array_equal(result, matrix)
