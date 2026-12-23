# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import von_neumann_entropy

def test_von_neumann_entropy_pure_state_s0_1():
    """A pure state (rank-1 density matrix) should have zero entropy."""
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    result = von_neumann_entropy(rho)
    assert result == pytest.approx(0.0, abs=1e-07)

def test_von_neumann_entropy_maximally_mixed_qubit_s0_2():
    """Maximally mixed qubit I/2 should have entropy of 1 bit."""
    rho = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    result = von_neumann_entropy(rho)
    assert result == pytest.approx(1.0, abs=1e-07)

def test_von_neumann_entropy_partial_mixed_state_s0_3():
    """A partially mixed state should have entropy between 0 and 1."""
    rho = np.array([[0.9, 0], [0, 0.1]], dtype=complex)
    result = von_neumann_entropy(rho)
    expected = -(0.9 * np.log2(0.9) + 0.1 * np.log2(0.1))
    assert result == pytest.approx(expected, abs=1e-07)

def test_von_neumann_entropy_two_qubit_product_state_s0_4():
    """A product state of two qubits |00><00| should have zero entropy."""
    rho = np.zeros((4, 4), dtype=complex)
    rho[0, 0] = 1.0
    result = von_neumann_entropy(rho)
    assert result == pytest.approx(0.0, abs=1e-07)

def test_von_neumann_entropy_two_qubit_maximally_entangled_s0_5():
    """A maximally entangled state (Bell state) density matrix should have entropy 0 (pure state)."""
    psi = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    result = von_neumann_entropy(rho)
    assert result == pytest.approx(0.0, abs=1e-07)

def test_von_neumann_entropy_two_qubit_mixed_s0_6():
    """A mixed state on two qubits with known entropy."""
    rho = np.zeros((4, 4), dtype=complex)
    rho[0, 0] = 0.5
    rho[2, 2] = 0.5
    result = von_neumann_entropy(rho)
    expected = -(0.5 * np.log2(0.5) + 0.5 * np.log2(0.5))
    assert result == pytest.approx(expected, abs=1e-07)

def test_von_neumann_entropy_qid_shape_provided_s0_7():
    """Passing qid_shape explicitly should work for a valid density matrix."""
    rho = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    result = von_neumann_entropy(rho, qid_shape=(2,))
    assert result == pytest.approx(1.0, abs=1e-07)

def test_von_neumann_entropy_validate_false_s0_8():
    """With validate=False, no validation is performed."""
    rho = np.array([[0.6, 0], [0, 0.6]], dtype=complex)
    result = von_neumann_entropy(rho, validate=False)
    assert isinstance(result, float)

def test_von_neumann_entropy_invalid_state_raises_s0_9():
    """An invalid density matrix should raise ValueError when validate=True."""
    rho = np.array([[1.5, 0], [0, -0.5]], dtype=complex)
    with pytest.raises(ValueError):
        von_neumann_entropy(rho, validate=True)

def test_von_neumann_entropy_quantum_state_density_matrix_s0_10():
    """A QuantumState wrapping a density matrix should compute entropy correctly."""
    rho = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    qs = cirq.QuantumState(rho, qid_shape=(2,))
    result = von_neumann_entropy(qs)
    assert result == pytest.approx(1.0, abs=1e-07)

def test_von_neumann_entropy_quantum_state_pure_s0_11():
    """A QuantumState wrapping a pure state tensor should return 0.0."""
    psi = np.array([1, 0], dtype=complex)
    qs = cirq.QuantumState(psi, qid_shape=(2,))
    result = von_neumann_entropy(qs)
    assert result == pytest.approx(0.0, abs=1e-07)

def test_von_neumann_entropy_non_square_returns_zero_s0_12():
    """A non-square state (pure state tensor) should return 0.0."""
    psi = np.array([1, 0, 0, 0], dtype=complex)
    result = von_neumann_entropy(psi, validate=False)
    assert result == pytest.approx(0.0, abs=1e-07)

def test_von_neumann_entropy_three_qubit_mixed_s0_13():
    """A mixed state on three qubits with known entropy."""
    rho = np.zeros((8, 8), dtype=complex)
    rho[0, 0] = 0.5
    rho[7, 7] = 0.5
    result = von_neumann_entropy(rho)
    expected = -(0.5 * np.log2(0.5) + 0.5 * np.log2(0.5))
    assert result == pytest.approx(expected, abs=1e-07)

# === Segment 1 ===
import numpy as np
import pytest
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_both_state_vectors_1d_s1_1():
    """Both inputs are 1D normalized state vectors - should pass through unchanged."""
    sv1 = np.array([1.0, 0.0])
    sv2 = np.array([0.0, 1.0])
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(sv1, sv2, None, False, 1e-08)
    np.testing.assert_array_equal(r1, sv1)
    np.testing.assert_array_equal(r2, sv2)

def test_both_density_matrices_2d_s1_2():
    """Both inputs are 2D square density matrices with qid_shape specified."""
    dm1 = np.array([[1, 0], [0, 0]], dtype=complex)
    dm2 = np.array([[0, 0], [0, 1]], dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(dm1, dm2, (2,), False, 1e-08)
    np.testing.assert_array_equal(r1, dm1)
    np.testing.assert_array_equal(r2, dm2)

def test_both_density_matrices_2d_with_validation_s1_3():
    """Both inputs are valid density matrices with validation enabled."""
    dm1 = np.array([[1, 0], [0, 0]], dtype=complex)
    dm2 = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(dm1, dm2, (2,), True, 1e-08)
    np.testing.assert_array_equal(r1, dm1)
    np.testing.assert_array_equal(r2, dm2)

def test_ambiguous_square_matrices_raises_s1_4():
    """Two 2D square matrices with qid_shape=None should raise ValueError."""
    dm1 = np.array([[1, 0], [0, 0]], dtype=complex)
    dm2 = np.array([[0, 0], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='ambiguous'):
        _numpy_arrays_to_state_vectors_or_density_matrices(dm1, dm2, None, False, 1e-08)

def test_state_tensor_3d_converted_to_vector_s1_5():
    """A 3D state tensor should be reshaped to 1D."""
    st = np.array([[[1, 0], [0, 0]], [[0, 0], [0, 1]]], dtype=complex)
    sv = np.array([1, 0, 0, 0, 0, 0, 0, 1], dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(st, sv, None, False, 1e-08)
    assert r1.ndim == 1
    np.testing.assert_array_equal(r1, st.reshape(-1))
    np.testing.assert_array_equal(r2, sv)

def test_state_tensor_2d_non_square_converted_to_vector_s1_6():
    """A 2D non-square array (state tensor) should be reshaped to 1D."""
    st = np.ones((2, 4), dtype=complex) / np.sqrt(8)
    sv = np.ones(8, dtype=complex) / np.sqrt(8)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(st, sv, None, False, 1e-08)
    assert r1.ndim == 1
    np.testing.assert_array_equal(r1, st.reshape(-1))
    np.testing.assert_array_equal(r2, sv)

def test_state1_tensor_state2_density_matrix_s1_7():
    """state1 is a state tensor (smaller first dim), state2 is a density matrix."""
    st = np.array([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=complex)
    dm = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(st, dm, None, False, 1e-08)
    assert r1.ndim == 1
    assert r2.ndim == 2
    np.testing.assert_array_equal(r1, st.reshape(-1))
    np.testing.assert_array_equal(r2, dm)

def test_state1_density_matrix_state2_tensor_s1_8():
    """state1 is a density matrix (larger first dim), state2 is a state tensor."""
    dm = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex)
    st = np.array([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(dm, st, None, False, 1e-08)
    assert r1.ndim == 2
    assert r2.ndim == 1
    np.testing.assert_array_equal(r1, dm)
    np.testing.assert_array_equal(r2, st.reshape(-1))

def test_state1_tensor_state2_vector_matching_prod_s1_9():
    """state1 is 2D state tensor, state2 is 1D vector with matching product of shapes."""
    st = np.array([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=complex)
    sv = np.zeros(8, dtype=complex)
    sv[0] = 1.0
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(st, sv, None, False, 1e-08)
    assert r1.ndim == 1
    assert r2.ndim == 1
    np.testing.assert_array_equal(r1, st.reshape(-1))
    np.testing.assert_array_equal(r2, sv)

def test_state1_vector_state2_tensor_matching_prod_s1_10():
    """state1 is 1D vector, state2 is 2D state tensor with matching product of shapes."""
    sv = np.zeros(8, dtype=complex)
    sv[0] = 1.0
    st = np.array([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(sv, st, None, False, 1e-08)
    assert r1.ndim == 1
    assert r2.ndim == 1
    np.testing.assert_array_equal(r1, sv)
    np.testing.assert_array_equal(r2, st.reshape(-1))

def test_validation_mismatched_dimensions_raises_s1_11():
    """Validation should raise ValueError when dimensions don't match."""
    sv1 = np.array([1.0, 0.0])
    sv2 = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(sv1, sv2, None, True, 1e-08)

def test_validation_invalid_qid_shape_raises_s1_12():
    """Validation should raise ValueError when dimension doesn't match qid_shape."""
    sv1 = np.array([1.0, 0.0])
    sv2 = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match='Invalid state dimension'):
        _numpy_arrays_to_state_vectors_or_density_matrices(sv1, sv2, (4,), True, 1e-08)

def test_validation_valid_state_vectors_s1_13():
    """Validation passes for valid normalized state vectors."""
    sv1 = np.array([1.0, 0.0])
    sv2 = np.array([0.0, 1.0])
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(sv1, sv2, (2,), True, 1e-08)
    np.testing.assert_array_equal(r1, sv1)
    np.testing.assert_array_equal(r2, sv2)

def test_validation_valid_density_matrices_s1_14():
    """Validation passes for valid density matrices."""
    dm1 = np.array([[1, 0], [0, 0]], dtype=complex)
    dm2 = np.array([[0, 0], [0, 1]], dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(dm1, dm2, (2,), True, 1e-08)
    np.testing.assert_array_equal(r1, dm1)
    np.testing.assert_array_equal(r2, dm2)

def test_qid_shape_with_multiple_qubits_s1_15():
    """Test with qid_shape representing multiple qubits."""
    sv1 = np.array([1, 0, 0, 0], dtype=complex)
    sv2 = np.array([0, 0, 0, 1], dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(sv1, sv2, (2, 2), True, 1e-08)
    np.testing.assert_array_equal(r1, sv1)
    np.testing.assert_array_equal(r2, sv2)

def test_qid_shape_mismatch_with_validation_s1_16():
    """Test that qid_shape mismatch raises during validation."""
    sv1 = np.array([1, 0, 0, 0], dtype=complex)
    sv2 = np.array([0, 0, 0, 1], dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(sv1, sv2, (2, 2), True, 1e-08)
    np.testing.assert_array_equal(r1, sv1)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        _numpy_arrays_to_state_vectors_or_density_matrices(sv1, sv2, (2, 3), True, 1e-08)

def test_both_1d_no_validation_s1_17():
    """Both 1D arrays with no validation - simple pass-through."""
    sv1 = np.array([1.0, 0.0, 0.0])
    sv2 = np.array([0.0, 1.0, 0.0])
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(sv1, sv2, None, False, 1e-08)
    np.testing.assert_array_equal(r1, sv1)
    np.testing.assert_array_equal(r2, sv2)

def test_2d_non_square_ndim_gt2_s1_18():
    """Test arrays with ndim > 2 are reshaped to 1D."""
    st = np.zeros((2, 2, 2), dtype=complex)
    st[0, 0, 0] = 1.0
    sv = np.zeros(8, dtype=complex)
    sv[0] = 1.0
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(st, sv, None, False, 1e-08)
    assert r1.ndim == 1
    assert r1.shape == (8,)
    np.testing.assert_array_equal(r1, st.reshape(-1))
    np.testing.assert_array_equal(r2, sv)

def test_same_shape_2d_with_qid_shape_matching_s1_19():
    """Two 2D arrays with same shape where shape matches qid_shape (state tensors)."""
    st1 = np.array([[1, 0], [0, 0]], dtype=complex)
    st2 = np.array([[0, 0], [0, 1]], dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(st1, st2, (2, 2), False, 1e-08)
    assert r1.ndim == 1
    assert r2.ndim == 1
    np.testing.assert_array_equal(r1, st1.reshape(-1))
    np.testing.assert_array_equal(r2, st2.reshape(-1))

def test_same_shape_2d_with_qid_shape_not_matching_s1_20():
    """Two 2D arrays with same shape where shape doesn't match qid_shape - stays as 2D."""
    dm1 = np.array([[1, 0], [0, 0]], dtype=complex)
    dm2 = np.array([[0, 0], [0, 1]], dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(dm1, dm2, (4,), False, 1e-08)
    assert r1.ndim == 2
    assert r2.ndim == 2

# === Segment 2 ===
import numpy as np
import pytest
from cirq.qis.measures import _fidelity_state_vectors_or_density_matrices

def test_fidelity_identical_state_vectors_s2_1():
    """Fidelity of a state vector with itself should be 1."""
    v = np.array([1.0, 0.0])
    result = _fidelity_state_vectors_or_density_matrices(v, v)
    assert result == pytest.approx(1.0)

def test_fidelity_orthogonal_state_vectors_s2_2():
    """Fidelity of orthogonal state vectors should be 0."""
    v1 = np.array([1.0, 0.0])
    v2 = np.array([0.0, 1.0])
    result = _fidelity_state_vectors_or_density_matrices(v1, v2)
    assert result == pytest.approx(0.0)

def test_fidelity_non_orthogonal_state_vectors_s2_3():
    """Fidelity of two non-orthogonal state vectors."""
    v1 = np.array([1.0, 0.0])
    v2 = np.array([1.0, 1.0]) / np.sqrt(2)
    result = _fidelity_state_vectors_or_density_matrices(v1, v2)
    assert result == pytest.approx(0.5)

def test_fidelity_state_vector_with_complex_s2_4():
    """Fidelity with complex state vectors."""
    v1 = np.array([1.0, 0.0], dtype=complex)
    v2 = np.array([0.0, 1.0], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(v1, v2)
    assert result == pytest.approx(0.0)
    v3 = np.array([1.0 / np.sqrt(2), 1j / np.sqrt(2)])
    v4 = np.array([1.0 / np.sqrt(2), -1j / np.sqrt(2)])
    result2 = _fidelity_state_vectors_or_density_matrices(v3, v4)
    assert result2 == pytest.approx(0.0)

def test_fidelity_state_vector_and_density_matrix_s2_5():
    """Fidelity between a state vector and a density matrix."""
    v = np.array([1.0, 0.0])
    rho = np.outer(v, v)
    result = _fidelity_state_vectors_or_density_matrices(v, rho)
    assert result == pytest.approx(1.0)

def test_fidelity_density_matrix_and_state_vector_s2_6():
    """Fidelity between a density matrix and a state vector (reversed order)."""
    v = np.array([0.0, 1.0])
    rho = np.outer(v, v)
    result = _fidelity_state_vectors_or_density_matrices(rho, v)
    assert result == pytest.approx(1.0)

def test_fidelity_state_vector_and_mixed_density_matrix_s2_7():
    """Fidelity between a state vector and a mixed state density matrix."""
    v = np.array([1.0, 0.0])
    rho = np.eye(2) / 2.0
    result = _fidelity_state_vectors_or_density_matrices(v, rho)
    assert result == pytest.approx(0.5)

def test_fidelity_two_density_matrices_identical_pure_s2_8():
    """Fidelity of two identical pure-state density matrices should be 1."""
    v = np.array([1.0, 0.0])
    rho = np.outer(v, v)
    result = _fidelity_state_vectors_or_density_matrices(rho, rho)
    assert result == pytest.approx(1.0)

def test_fidelity_two_density_matrices_orthogonal_pure_s2_9():
    """Fidelity of two orthogonal pure-state density matrices should be 0."""
    v1 = np.array([1.0, 0.0])
    v2 = np.array([0.0, 1.0])
    rho1 = np.outer(v1, v1)
    rho2 = np.outer(v2, v2)
    result = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    assert result == pytest.approx(0.0)

# === Segment 3 ===
import pytest
import numpy as np
from cirq.qis.measures import _validate_int_state

def test_valid_state_no_qid_shape_s3_1():
    """State is non-negative and qid_shape is None — should not raise."""
    _validate_int_state(0, None)
    _validate_int_state(5, None)
    _validate_int_state(100, None)

def test_valid_state_with_qid_shape_s3_2():
    """State is within bounds of qid_shape — should not raise."""
    _validate_int_state(0, (2, 2))
    _validate_int_state(3, (2, 2))
    _validate_int_state(7, (2, 2, 2))
    _validate_int_state(0, (3, 4))
    _validate_int_state(11, (3, 4))

def test_negative_state_raises_s3_3():
    """Negative state should raise ValueError."""
    with pytest.raises(ValueError, match='must be non-negative'):
        _validate_int_state(-1, None)
    with pytest.raises(ValueError, match='must be non-negative'):
        _validate_int_state(-5, (2, 2))

def test_state_exceeds_qid_shape_raises_s3_4():
    """State >= product of qid_shape should raise ValueError."""
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_int_state(4, (2, 2))
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_int_state(8, (2, 2, 2))
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_int_state(12, (3, 4))

def test_boundary_state_exactly_at_max_s3_5():
    """State exactly at dim-1 should be valid."""
    _validate_int_state(3, (2, 2))
    _validate_int_state(7, (2, 2, 2))

def test_boundary_state_one_past_max_s3_6():
    """State exactly at dim should raise ValueError."""
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_int_state(4, (2, 2))

def test_qid_shape_single_element_s3_7():
    """Single-element qid_shape should work correctly."""
    _validate_int_state(0, (5,))
    _validate_int_state(4, (5,))
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_int_state(5, (5,))

def test_qid_shape_with_ones_s3_8():
    """qid_shape containing 1s should still compute product correctly."""
    _validate_int_state(0, (1, 1, 2))
    _validate_int_state(1, (1, 1, 2))
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_int_state(2, (1, 1, 2))

def test_error_message_contains_state_value_s3_9():
    """Error message for negative state should contain the offending value."""
    with pytest.raises(ValueError, match='-3'):
        _validate_int_state(-3, None)

def test_error_message_contains_dim_info_s3_10():
    """Error message for out-of-bounds state should contain shape and max info."""
    with pytest.raises(ValueError, match='\\(2, 3\\)'):
        _validate_int_state(6, (2, 3))

# === Segment 4 ===
import numpy as np
import pytest
from cirq.qis.measures import _sqrt_positive_semidefinite_matrix

def test_sqrt_identity_s4_1():
    """Square root of identity should be identity."""
    mat = np.eye(3)
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.eye(3), atol=1e-12)

def test_sqrt_diagonal_positive_s4_2():
    """Square root of a diagonal PSD matrix should be element-wise sqrt."""
    mat = np.diag([4.0, 9.0, 16.0])
    result = _sqrt_positive_semidefinite_matrix(mat)
    expected = np.diag([2.0, 3.0, 4.0])
    np.testing.assert_allclose(result, expected, atol=1e-12)

def test_sqrt_of_square_reconstructs_s4_3():
    """sqrt(M @ M) should reconstruct M for a symmetric PSD matrix M."""
    np.random.seed(42)
    B = np.random.randn(4, 4)
    M = B @ B.T
    sqrt_M = _sqrt_positive_semidefinite_matrix(M)
    np.testing.assert_allclose(sqrt_M @ sqrt_M, M, atol=1e-10)

def test_sqrt_result_is_psd_s4_4():
    """The result of sqrt should itself be PSD (all eigenvalues >= 0)."""
    np.random.seed(123)
    B = np.random.randn(3, 3)
    M = B @ B.T
    sqrt_M = _sqrt_positive_semidefinite_matrix(M)
    eigs = np.linalg.eigvalsh(sqrt_M)
    assert np.all(eigs >= -1e-10)

def test_sqrt_zero_matrix_s4_5():
    """Square root of zero matrix should be zero matrix."""
    mat = np.zeros((3, 3))
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.zeros((3, 3)), atol=1e-12)

def test_sqrt_scalar_multiple_identity_s4_6():
    """sqrt(c * I) = sqrt(c) * I for c > 0."""
    c = 25.0
    mat = c * np.eye(4)
    result = _sqrt_positive_semidefinite_matrix(mat)
    expected = np.sqrt(c) * np.eye(4)
    np.testing.assert_allclose(result, expected, atol=1e-12)

def test_sqrt_1x1_s4_7():
    """Edge case: 1x1 matrix."""
    mat = np.array([[9.0]])
    result = _sqrt_positive_semidefinite_matrix(mat)
    expected = np.array([[3.0]])
    np.testing.assert_allclose(result, expected, atol=1e-12)

def test_sqrt_symmetric_result_s4_8():
    """Result should be Hermitian (symmetric for real matrices)."""
    np.random.seed(7)
    B = np.random.randn(5, 5)
    M = B @ B.T
    sqrt_M = _sqrt_positive_semidefinite_matrix(M)
    np.testing.assert_allclose(sqrt_M, sqrt_M.T, atol=1e-10)

def test_sqrt_rank_deficient_s4_9():
    """Square root of a rank-deficient PSD matrix."""
    v = np.array([1.0, 2.0, 3.0])
    M = np.outer(v, v)
    sqrt_M = _sqrt_positive_semidefinite_matrix(M)
    np.testing.assert_allclose(sqrt_M @ sqrt_M, M, atol=1e-10)
    eigs = np.linalg.eigvalsh(sqrt_M)
    assert np.sum(np.abs(eigs) > 1e-06) == 1

# === Segment 5 ===
import pytest
import cirq
import numpy as np
from cirq.qis.measures import _validate_product_state

def _make_ket(index, dim=2):
    """Create a ket state vector of dimension dim with 1 at position index."""
    state = np.zeros(dim, dtype=complex)
    state[index] = 1.0
    return state

def test_validate_product_state_matching_shape_s5_1():
    """When qid_shape matches the product state's implicit shape, no error is raised."""
    state = cirq.ProductState([_make_ket(0), _make_ket(1)])
    _validate_product_state(state, (2, 2))

def test_validate_product_state_mismatched_shape_s5_2():
    """When qid_shape does not match, a ValueError is raised."""
    state = cirq.ProductState([_make_ket(0), _make_ket(1)])
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_product_state(state, (3, 2))

def test_validate_product_state_none_shape_s5_3():
    """When qid_shape is None, no validation is performed and no error is raised."""
    state = cirq.ProductState([_make_ket(0), _make_ket(1)])
    _validate_product_state(state, None)

def test_validate_product_state_single_qubit_s5_4():
    """Single qubit product state with matching shape."""
    state = cirq.ProductState([_make_ket(1)])
    _validate_product_state(state, (2,))

def test_validate_product_state_single_qubit_mismatch_s5_5():
    """Single qubit product state with mismatched shape raises ValueError."""
    state = cirq.ProductState([_make_ket(1)])
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_product_state(state, (2, 2))

def test_validate_product_state_three_qubits_s5_6():
    """Three qubit product state with matching shape."""
    state = cirq.ProductState([_make_ket(0), _make_ket(1), _make_ket(0)])
    _validate_product_state(state, (2, 2, 2))

def test_validate_product_state_three_qubits_mismatch_s5_7():
    """Three qubit product state with mismatched shape raises ValueError."""
    state = cirq.ProductState([_make_ket(0), _make_ket(1), _make_ket(0)])
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_product_state(state, (2, 2, 3))

def test_validate_product_state_error_message_content_s5_8():
    """The error message contains the specified and actual shapes."""
    state = cirq.ProductState([_make_ket(0), _make_ket(1)])
    with pytest.raises(ValueError, match='Specified shape \\(3, 2\\)'):
        _validate_product_state(state, (3, 2))

def test_validate_product_state_empty_product_state_s5_9():
    """Empty product state with empty qid_shape should not raise."""
    state = cirq.ProductState([])
    _validate_product_state(state, ())

def test_validate_product_state_empty_product_state_mismatch_s5_10():
    """Empty product state with non-empty qid_shape raises ValueError."""
    state = cirq.ProductState([])
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_product_state(state, (2,))

# === Segment 6 ===
import pytest
from cirq.qis.measures import fidelity

def test_fidelity_with_integer_states_s6_1():
    """Test fidelity function with integer basis states to reach line 105."""
    result_same = fidelity(0, 0)
    assert result_same == pytest.approx(1.0, abs=1e-07)
    result_different = fidelity(0, 1)
    assert result_different == pytest.approx(0.0, abs=1e-07)
    result_same_larger = fidelity(3, 3)
    assert result_same_larger == pytest.approx(1.0, abs=1e-07)
    result_different_larger = fidelity(1, 2)
    assert result_different_larger == pytest.approx(0.0, abs=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
from cirq.qis.measures import fidelity

def test_fidelity_complex_state_vectors_s7_1():
    """Test fidelity with complex numpy array state vectors to reach line 129."""
    state1 = np.array([1.0 + 0j, 0.0 + 0j])
    state2 = np.array([1.0 + 0j, 0.0 + 0j])
    result = fidelity(state1, state2)
    assert result == pytest.approx(1.0)
    state3 = np.array([0.0 + 0j, 1.0 + 0j])
    result2 = fidelity(state1, state3)
    assert result2 == pytest.approx(0.0)
    state4 = np.array([1 / np.sqrt(2) + 0j, 1 / np.sqrt(2) + 0j])
    state5 = np.array([1 / np.sqrt(2) + 0j, -1 / np.sqrt(2) + 0j])
    result3 = fidelity(state4, state5)
    assert result3 == pytest.approx(0.0)
    result4 = fidelity(state4, state4)
    assert result4 == pytest.approx(1.0)

# === Segment 8 ===
import numpy as np
import pytest
from cirq.qis.measures import fidelity

def test_fidelity_reaches_line_129_complex_arrays_s8_1():
    """Test that specifically targets reaching line 129 with complex numpy arrays."""
    state1 = np.array([1 + 2j, 3 + 4j], dtype=np.complex128)
    state2 = np.array([1 + 2j, 3 + 4j], dtype=np.complex128)
    state1 = state1 / np.linalg.norm(state1)
    state2 = state2 / np.linalg.norm(state2)
    result = fidelity(state1, state2, validate=False)
    assert result == pytest.approx(1.0)
    state3 = np.array([1 - 1j, 2 + 3j], dtype=np.complex128)
    state3 = state3 / np.linalg.norm(state3)
    result2 = fidelity(state1, state3, validate=False)
    assert 0.0 <= result2 <= 1.0
    assert isinstance(result2, float)

# === Segment 9 ===
import cirq
import numpy as np
from cirq.qis.measures import fidelity

def test_fidelity_with_wave_states_and_none_qid_shape_s9_1():
    """Test that fidelity reaches line 142 by passing WaveState objects with qid_shape=None."""
    state1 = cirq.QuantumState(np.array([1, 0], dtype=complex))
    state2 = cirq.QuantumState(np.array([1, 0], dtype=complex))
    result = fidelity(state1, state2, qid_shape=None)
    assert result == 1.0
    state3 = cirq.QuantumState(np.array([0, 1], dtype=complex))
    result2 = fidelity(state1, state3, qid_shape=None)
    assert result2 == 0.0
    state4 = cirq.QuantumState(np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=complex))
    result3 = fidelity(state1, state4, qid_shape=None)
    assert np.isclose(result3, 0.5)

# === Segment 10 ===
import numpy as np
import pytest
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_numpy_arrays_state_tensor_and_state_vector_s10_1():
    """Test that a 2D square state tensor and a 1D state vector are handled correctly.
    
    This exercises the elif branch at line 191 where:
    - state1 is a 2D square array (state tensor, not reshaped by first if)
    - state2 is a 1D array (state vector)
    - Their total element counts match
    """
    state1 = np.array([[1 + 0j, 0 + 0j], [0 + 0j, 0 + 0j]], dtype=complex)
    state2 = np.array([1 + 0j, 0 + 0j, 0 + 0j, 0 + 0j], dtype=complex)
    result1, result2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1=state1, state2=state2, qid_shape=(2, 2), validate=True, atol=1e-07)
    assert result1.ndim == 1
    assert result2.ndim == 1
    assert result1.shape == (4,)
    assert result2.shape == (4,)
    np.testing.assert_allclose(result1, result2, atol=1e-07)

# === Segment 11 ===
import numpy as np
import pytest
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_state_tensor_2d_and_state_vector_1d_s11_1():
    """Test the elif branch at line 191 where state1 is 2D and state2 is 1D.
    
    To reach line 191, we need:
    - The first if (line 169) to be False: NOT (state1.ndim == 2 AND state2.ndim == 2)
    - The elif condition to be True: state1.ndim == 2 AND state2.ndim < 2 AND shapes match
    
    This requires state1 to be 2D and state2 to be 1D.
    """
    state1 = np.array([[1, 0], [0, 0]], dtype=complex)
    state2 = np.array([1, 0, 0, 0], dtype=complex)
    result1, result2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1=state1, state2=state2, qid_shape=(2, 2), validate=True, atol=1e-07)
    assert result1.ndim == 1, f'Expected 1D, got {result1.ndim}D'
    assert result2.ndim == 1, f'Expected 1D, got {result2.ndim}D'
    assert result1.shape == (4,), f'Expected shape (4,), got {result1.shape}'
    assert result2.shape == (4,), f'Expected shape (4,), got {result2.shape}'
    np.testing.assert_allclose(result1, result2, atol=1e-07)

# === Segment 12 ===
import pytest
import numpy as np
import cirq
from cirq.qis.measures import entanglement_fidelity

def test_entanglement_fidelity_with_simple_gate_s12_1():
    """Test that entanglement_fidelity reaches line 319 and computes correctly."""
    gate = cirq.H
    result = entanglement_fidelity(gate)
    assert result == 0.0
    identity_gate = cirq.I
    result_identity = entanglement_fidelity(identity_gate)
    assert result_identity == 1.0
    x_gate = cirq.X
    result_x = entanglement_fidelity(x_gate)
    assert result_x == 0.0

# === Segment 13 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity

def test_fidelity_product_states_s13_1():
    """Test fidelity with ProductState objects to reach line 122."""
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    state1 = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    state2 = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    result = fidelity(state1, state2)
    assert result == pytest.approx(1.0)
    state3 = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
    result2 = fidelity(state1, state3)
    assert result2 == pytest.approx(0.0)
    state4 = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_PLUS})
    state5 = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_PLUS})
    result3 = fidelity(state4, state5)
    assert result3 == pytest.approx(1.0)

# === Segment 14 ===
import numpy as np
import pytest
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_state1_smaller_square_matrix_converted_to_vector_s14_1():
    """state1 is a smaller 2D square matrix, state2 is a larger 2D square matrix.
    This should trigger line 183: elif state1.shape[0] < state2.shape[0]
    where state1 is treated as a state tensor and converted to a state vector."""
    state1 = np.array([[1, 0], [0, 0]], dtype=complex)
    state2 = np.eye(4, dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-08)
    assert r1.ndim == 1
    np.testing.assert_array_equal(r1, state1.reshape(-1))
    assert r2.ndim == 2
    np.testing.assert_array_equal(r2, state2)

# === Segment 15 ===
import numpy as np
import pytest
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_2d_matrix_with_1d_vector_converts_matrix_to_vector_s15_1():
    """state1 is a 2D square matrix, state2 is a 1D vector with same number of elements.
    This should trigger line 191: elif (state1.ndim == 2 and state2.ndim < 2 
    and np.prod(state1.shape) == np.prod(state2.shape))
    where state1 is treated as a state tensor and converted to a state vector."""
    state1 = np.array([[1, 0], [0, 0]], dtype=complex)
    state2 = np.array([1, 0, 0, 0], dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-08)
    assert r1.ndim == 1
    np.testing.assert_array_equal(r1, state1.reshape(-1))
    assert r2.ndim == 1
    np.testing.assert_array_equal(r2, state2)

# === Segment 16 ===
import numpy as np
import pytest
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_2d_matrix_with_1d_vector_same_element_count_s16_1():
    """state1 is a 2D square matrix, state2 is a 1D vector with the same total number of elements.
    This should trigger line 191: elif (state1.ndim == 2 and state2.ndim < 2 
    and np.prod(state1.shape) == np.prod(state2.shape))
    where state1 is treated as a state tensor and converted to a state vector."""
    state1 = np.array([[1, 0], [0, 0]], dtype=complex)
    state2 = np.array([1, 0, 0, 0], dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-08)
    assert r1.ndim == 1
    np.testing.assert_array_equal(r1, state1.reshape(-1))
    assert r2.ndim == 1
    np.testing.assert_array_equal(r2, state2)

# === Segment 17 ===
import numpy as np
import pytest
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_numpy_arrays_state_vector_and_state_tensor_s17_1():
    """Test that a 1D state vector and a 2D square state tensor are handled correctly.
    
    This exercises the elif branch at line 198 where:
    - state1 is a 1D array (state vector)
    - state2 is a 2D square array (state tensor, not reshaped by first if)
    - Their total element counts match
    """
    state1 = np.array([1 + 0j, 0 + 0j, 0 + 0j, 0 + 0j], dtype=complex)
    state2 = np.array([[1 + 0j, 0 + 0j], [0 + 0j, 0 + 0j]], dtype=complex)
    result1, result2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1=state1, state2=state2, qid_shape=(2, 2), validate=True, atol=1e-07)
    assert result1.ndim == 1
    assert result2.ndim == 1
    assert result1.shape == (4,)
    assert result2.shape == (4,)
    np.testing.assert_allclose(result1, result2, atol=1e-07)

# === Segment 18 ===
import numpy as np
import pytest
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_numpy_arrays_state_vector_and_state_tensor_executes_line_198_s18_1():
    """Test that a 1D state vector and a 2D square state tensor execute line 198.
    
    This exercises the elif branch at line 198 where:
    - state1 is a 1D array (state vector, ndim < 2)
    - state2 is a 2D square array (state tensor, ndim == 2)
    - Their total element counts match
    - The condition at line 191 is False (state1.ndim != 2)
    - Therefore line 198 is evaluated and its condition is True
    """
    state1 = np.array([1 + 0j, 0 + 0j, 0 + 0j, 0 + 0j], dtype=complex)
    state2 = np.array([[1 + 0j, 0 + 0j], [0 + 0j, 0 + 0j]], dtype=complex)
    result1, result2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1=state1, state2=state2, qid_shape=(2, 2), validate=True, atol=1e-07)
    assert result1.ndim == 1
    assert result2.ndim == 1
    assert result1.shape == (4,)
    assert result2.shape == (4,)
    np.testing.assert_allclose(result1, result2, atol=1e-07)

# === Segment 19 ===
import importlib
import unittest.mock
import cirq
import cirq.qis.measures

def test_type_checking_import_cirq_s19_1():
    """Execute the 'if TYPE_CHECKING: import cirq' block by patching TYPE_CHECKING to True."""
    with unittest.mock.patch('typing.TYPE_CHECKING', True):
        importlib.reload(cirq.qis.measures)

# === Segment 20 ===
import pytest
import cirq
from cirq.qis.measures import fidelity

def test_fidelity_mismatched_product_states_s20_1():
    """Test fidelity with ProductState objects having different numbers of qubits to trigger line 114."""
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    q2 = cirq.LineQubit(2)
    state1 = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    state2 = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO, q2: cirq.KET_ZERO})
    with pytest.raises(ValueError, match='Mismatched number of qubits in product states: 2 and 3.'):
        fidelity(state1, state2)
