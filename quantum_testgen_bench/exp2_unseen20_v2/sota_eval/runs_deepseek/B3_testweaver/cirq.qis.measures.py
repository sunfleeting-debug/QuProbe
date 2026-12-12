# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import von_neumann_entropy

def test_von_neumann_entropy_pure_state_s0_1():
    state = np.array([1.0, 0.0], dtype=np.complex128)
    assert von_neumann_entropy(state) == pytest.approx(0.0, abs=1e-07)

def test_von_neumann_entropy_maximally_mixed_qubit_s0_2():
    rho = np.eye(2, dtype=np.complex128) / 2
    assert von_neumann_entropy(rho) == pytest.approx(1.0, abs=1e-07)

def test_von_neumann_entropy_maximally_mixed_qutrit_s0_3():
    rho = np.eye(3, dtype=np.complex128) / 3
    assert von_neumann_entropy(rho) == pytest.approx(np.log2(3), abs=1e-07)

def test_von_neumann_entropy_bell_state_s0_4():
    state = np.zeros(4, dtype=np.complex128)
    state[0] = 1 / np.sqrt(2)
    state[3] = 1 / np.sqrt(2)
    assert von_neumann_entropy(state) == pytest.approx(0.0, abs=1e-07)

def test_von_neumann_entropy_product_state_s0_5():
    state = np.zeros(4, dtype=np.complex128)
    state[1] = 1.0
    assert von_neumann_entropy(state) == pytest.approx(0.0, abs=1e-07)

def test_von_neumann_entropy_density_matrix_with_qid_shape_s0_6():
    rho = np.eye(2, dtype=np.complex128) / 2
    assert von_neumann_entropy(rho, qid_shape=(2,)) == pytest.approx(1.0, abs=1e-07)

def test_von_neumann_entropy_quantum_state_density_matrix_s0_7():
    rho = np.eye(2, dtype=np.complex128) / 2
    qs = cirq.QuantumState(rho, qid_shape=(2,))
    assert von_neumann_entropy(qs) == pytest.approx(1.0, abs=1e-07)

def test_von_neumann_entropy_quantum_state_pure_s0_8():
    state = np.array([1.0, 0.0], dtype=np.complex128)
    qs = cirq.QuantumState(state, qid_shape=(2,))
    assert von_neumann_entropy(qs) == pytest.approx(0.0, abs=1e-07)

def test_von_neumann_entropy_invalid_density_matrix_raises_s0_9():
    rho = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.complex128)
    with pytest.raises(ValueError):
        von_neumann_entropy(rho, validate=True)

def test_von_neumann_entropy_invalid_density_matrix_no_validate_s0_10():
    rho = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.complex128)
    result = von_neumann_entropy(rho, validate=False)
    assert isinstance(result, float)

def test_von_neumann_entropy_invalid_state_raises_s0_11():
    state = np.array([1.0, 1.0], dtype=np.complex128)
    with pytest.raises(ValueError):
        von_neumann_entropy(state, validate=True)

def test_von_neumann_entropy_invalid_state_no_validate_s0_12():
    state = np.array([1.0, 1.0], dtype=np.complex128)
    assert von_neumann_entropy(state, validate=False) == 0.0

def test_von_neumann_entropy_atol_parameter_s0_13():
    rho = np.eye(2, dtype=np.complex128) / 2
    assert von_neumann_entropy(rho, atol=0.001) == pytest.approx(1.0, abs=1e-07)

def test_von_neumann_entropy_three_qubit_ghz_s0_14():
    state = np.zeros(8, dtype=np.complex128)
    state[0] = 1 / np.sqrt(2)
    state[7] = 1 / np.sqrt(2)
    assert von_neumann_entropy(state) == pytest.approx(0.0, abs=1e-07)

def test_von_neumann_entropy_mixed_two_qubit_s0_15():
    rho = np.zeros((4, 4), dtype=np.complex128)
    rho[0, 0] = 0.5
    rho[3, 3] = 0.5
    assert von_neumann_entropy(rho) == pytest.approx(1.0, abs=1e-07)

# === Segment 1 ===
import numpy as np
import pytest
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_state_tensor_to_state_vector_s1_1():
    state1 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    state2 = np.array([[0, 1], [0, 0]], dtype=np.complex128)
    qid_shape = (2, 2)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape, validate=False, atol=1e-08)
    assert s1.shape == (4,)
    assert s2.shape == (4,)
    np.testing.assert_allclose(s1, state1.reshape(-1))
    np.testing.assert_allclose(s2, state2.reshape(-1))

def test_density_matrix_unchanged_s1_2():
    dm1 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    dm2 = np.array([[0, 0], [0, 1]], dtype=np.complex128)
    qid_shape = (2,)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(dm1, dm2, qid_shape, validate=False, atol=1e-08)
    assert s1.shape == (2, 2)
    assert s2.shape == (2, 2)
    np.testing.assert_allclose(s1, dm1)
    np.testing.assert_allclose(s2, dm2)

def test_ambiguous_square_matrices_raises_s1_3():
    state1 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    state2 = np.array([[0, 1], [0, 0]], dtype=np.complex128)
    with pytest.raises(ValueError, match='ambiguous'):
        _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-08)

def test_state_tensor_and_density_matrix_mixed_s1_4():
    state1 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    dm2 = np.eye(4, dtype=np.complex128) / 4
    qid_shape = (2, 2)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, dm2, qid_shape, validate=False, atol=1e-08)
    assert s1.shape == (4,)
    assert s2.shape == (4, 4)
    np.testing.assert_allclose(s1, state1.reshape(-1))
    np.testing.assert_allclose(s2, dm2)

def test_density_matrix_and_state_tensor_mixed_s1_5():
    dm1 = np.eye(4, dtype=np.complex128) / 4
    state2 = np.array([[0, 1], [0, 0]], dtype=np.complex128)
    qid_shape = (2, 2)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(dm1, state2, qid_shape, validate=False, atol=1e-08)
    assert s1.shape == (4, 4)
    assert s2.shape == (4,)
    np.testing.assert_allclose(s1, dm1)
    np.testing.assert_allclose(s2, state2.reshape(-1))

def test_state_tensor_and_vector_same_size_s1_6():
    state1 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    state2 = np.array([0, 1, 0, 0], dtype=np.complex128)
    qid_shape = (2, 2)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape, validate=False, atol=1e-08)
    assert s1.shape == (4,)
    assert s2.shape == (4,)
    np.testing.assert_allclose(s1, state1.reshape(-1))
    np.testing.assert_allclose(s2, state2)

def test_vector_and_state_tensor_same_size_s1_7():
    state1 = np.array([1, 0, 0, 0], dtype=np.complex128)
    state2 = np.array([[0, 1], [0, 0]], dtype=np.complex128)
    qid_shape = (2, 2)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape, validate=False, atol=1e-08)
    assert s1.shape == (4,)
    assert s2.shape == (4,)
    np.testing.assert_allclose(s1, state1)
    np.testing.assert_allclose(s2, state2.reshape(-1))

def test_validate_mismatched_dimensions_raises_s1_8():
    state1 = np.array([1, 0], dtype=np.complex128)
    state2 = np.array([1, 0, 0], dtype=np.complex128)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=True, atol=1e-08)

def test_validate_invalid_qid_shape_dimension_raises_s1_9():
    state1 = np.array([1, 0], dtype=np.complex128)
    state2 = np.array([0, 1], dtype=np.complex128)
    qid_shape = (3,)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=qid_shape, validate=True, atol=1e-08)

def test_validate_density_matrix_invalid_raises_s1_10():
    dm1 = np.array([[2, 0], [0, 0]], dtype=np.complex128)
    dm2 = np.array([[0, 0], [0, 1]], dtype=np.complex128)
    qid_shape = (2,)
    with pytest.raises(ValueError):
        _numpy_arrays_to_state_vectors_or_density_matrices(dm1, dm2, qid_shape=qid_shape, validate=True, atol=1e-08)

def test_validate_state_vector_invalid_raises_s1_11():
    state1 = np.array([2, 0], dtype=np.complex128)
    state2 = np.array([0, 1], dtype=np.complex128)
    qid_shape = (2,)
    with pytest.raises(ValueError):
        _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=qid_shape, validate=True, atol=1e-08)

def test_validate_valid_inputs_pass_s1_12():
    state1 = np.array([1, 0], dtype=np.complex128)
    state2 = np.array([0, 1], dtype=np.complex128)
    qid_shape = (2,)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=qid_shape, validate=True, atol=1e-08)
    np.testing.assert_allclose(s1, state1)
    np.testing.assert_allclose(s2, state2)

def test_validate_density_matrix_valid_pass_s1_13():
    dm1 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    dm2 = np.array([[0, 0], [0, 1]], dtype=np.complex128)
    qid_shape = (2,)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(dm1, dm2, qid_shape=qid_shape, validate=True, atol=1e-08)
    np.testing.assert_allclose(s1, dm1)
    np.testing.assert_allclose(s2, dm2)

def test_validate_qid_shape_none_infers_dim_s1_14():
    state1 = np.array([1, 0], dtype=np.complex128)
    state2 = np.array([0, 1], dtype=np.complex128)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=True, atol=1e-08)
    np.testing.assert_allclose(s1, state1)
    np.testing.assert_allclose(s2, state2)

# === Segment 2 ===
import numpy as np
import pytest
from scipy import linalg
from cirq.qis.measures import _fidelity_state_vectors_or_density_matrices

def _random_state_vector(dim, seed):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    return v / np.linalg.norm(v)

def _random_density_matrix(dim, seed):
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = m @ m.conj().T
    return rho / np.trace(rho)

def test_state_vector_vs_state_vector_s2_1():
    v1 = _random_state_vector(4, 1)
    v2 = _random_state_vector(4, 2)
    expected = np.abs(np.vdot(v1, v2)) ** 2
    result = _fidelity_state_vectors_or_density_matrices(v1, v2)
    assert np.isclose(result, expected)
    assert 0.0 <= result <= 1.0 + 1e-09

def test_state_vector_vs_state_vector_identical_s2_2():
    v = _random_state_vector(5, 3)
    result = _fidelity_state_vectors_or_density_matrices(v, v)
    assert np.isclose(result, 1.0)

def test_state_vector_vs_state_vector_orthogonal_s2_3():
    v1 = np.array([1.0, 0.0, 0.0], dtype=complex)
    v2 = np.array([0.0, 1.0, 0.0], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(v1, v2)
    assert np.isclose(result, 0.0)

def test_state_vector_vs_density_matrix_s2_4():
    v = _random_state_vector(3, 4)
    rho = _random_density_matrix(3, 5)
    expected = np.real(np.conjugate(v) @ rho @ v)
    result = _fidelity_state_vectors_or_density_matrices(v, rho)
    assert np.isclose(result, expected)
    assert 0.0 <= result <= 1.0 + 1e-09

def test_density_matrix_vs_state_vector_s2_5():
    v = _random_state_vector(3, 6)
    rho = _random_density_matrix(3, 7)
    expected = np.real(np.conjugate(v) @ rho @ v)
    result = _fidelity_state_vectors_or_density_matrices(rho, v)
    assert np.isclose(result, expected)
    assert 0.0 <= result <= 1.0 + 1e-09

def test_state_vector_vs_density_matrix_pure_s2_6():
    v = _random_state_vector(4, 8)
    rho = np.outer(v, np.conjugate(v))
    result = _fidelity_state_vectors_or_density_matrices(v, rho)
    assert np.isclose(result, 1.0)

def test_density_matrix_vs_density_matrix_identical_s2_7():
    rho = _random_density_matrix(3, 9)
    result = _fidelity_state_vectors_or_density_matrices(rho, rho)
    assert np.isclose(result, 1.0)

def test_density_matrix_vs_density_matrix_orthogonal_s2_8():
    rho1 = np.diag([1.0, 0.0]).astype(complex)
    rho2 = np.diag([0.0, 1.0]).astype(complex)
    result = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    assert np.isclose(result, 0.0)

def test_density_matrix_vs_density_matrix_pure_states_s2_9():
    v1 = _random_state_vector(3, 10)
    v2 = _random_state_vector(3, 11)
    rho1 = np.outer(v1, np.conjugate(v1))
    rho2 = np.outer(v2, np.conjugate(v2))
    expected = np.abs(np.vdot(v1, v2)) ** 2
    result = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    assert np.isclose(result, expected)

def test_density_matrix_vs_density_matrix_symmetry_s2_10():
    rho1 = _random_density_matrix(4, 12)
    rho2 = _random_density_matrix(4, 13)
    result12 = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    result21 = _fidelity_state_vectors_or_density_matrices(rho2, rho1)
    assert np.isclose(result12, result21)

def test_density_matrix_vs_density_matrix_mixed_s2_11():
    rho1 = _random_density_matrix(3, 14)
    rho2 = _random_density_matrix(3, 15)
    rho1_sqrt = linalg.sqrtm(rho1)
    rho2_sqrt = linalg.sqrtm(rho2)
    expected = np.sum(linalg.svdvals(rho1_sqrt @ rho2_sqrt)) ** 2
    result = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    assert np.isclose(result, expected)
    assert 0.0 <= result <= 1.0 + 1e-09

def test_single_qubit_state_vectors_s2_12():
    v1 = np.array([1.0, 0.0], dtype=complex)
    v2 = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
    result = _fidelity_state_vectors_or_density_matrices(v1, v2)
    assert np.isclose(result, 0.5)

def test_raises_on_invalid_dimensions_s2_13():
    v = _random_state_vector(2, 16)
    tensor = np.zeros((2, 2, 2), dtype=complex)
    with pytest.raises(ValueError):
        _fidelity_state_vectors_or_density_matrices(tensor, v)
    with pytest.raises(ValueError):
        _fidelity_state_vectors_or_density_matrices(v, tensor)
    with pytest.raises(ValueError):
        _fidelity_state_vectors_or_density_matrices(tensor, tensor)

# === Segment 3 ===
import numpy as np
import pytest
from cirq.qis.measures import _validate_int_state

def test_validate_int_state_valid_no_shape_s3_1():
    _validate_int_state(0, None)
    _validate_int_state(1, None)
    _validate_int_state(12345, None)

def test_validate_int_state_valid_with_shape_s3_2():
    _validate_int_state(0, (2,))
    _validate_int_state(1, (2,))
    _validate_int_state(0, (2, 3))
    _validate_int_state(5, (2, 3))
    _validate_int_state(0, (2, 2, 2))
    _validate_int_state(7, (2, 2, 2))

def test_validate_int_state_negative_raises_s3_3():
    with pytest.raises(ValueError, match='non-negative'):
        _validate_int_state(-1, None)
    with pytest.raises(ValueError, match='non-negative'):
        _validate_int_state(-1, (2, 3))
    with pytest.raises(ValueError, match='non-negative'):
        _validate_int_state(-100, (2,))

def test_validate_int_state_out_of_range_raises_s3_4():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(2, (2,))
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(6, (2, 3))
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(8, (2, 2, 2))

def test_validate_int_state_boundary_values_s3_5():
    _validate_int_state(1, (2,))
    _validate_int_state(5, (2, 3))
    _validate_int_state(7, (2, 2, 2))
    with pytest.raises(ValueError):
        _validate_int_state(2, (2,))
    with pytest.raises(ValueError):
        _validate_int_state(6, (2, 3))
    with pytest.raises(ValueError):
        _validate_int_state(8, (2, 2, 2))

def test_validate_int_state_single_dimension_one_s3_6():
    _validate_int_state(0, (1,))
    with pytest.raises(ValueError):
        _validate_int_state(1, (1,))

def test_validate_int_state_large_shape_s3_7():
    shape = (2,) * 20
    dim = 2 ** 20
    _validate_int_state(dim - 1, shape)
    with pytest.raises(ValueError):
        _validate_int_state(dim, shape)

def test_validate_int_state_error_message_contains_state_and_shape_s3_8():
    with pytest.raises(ValueError) as exc_info:
        _validate_int_state(10, (2, 3))
    msg = str(exc_info.value)
    assert '10' in msg
    assert '(2, 3)' in msg
    assert '5' in msg

# === Segment 4 ===
import numpy as np
import pytest
from cirq.qis.measures import _sqrt_positive_semidefinite_matrix

def test_sqrt_psd_identity_s4_1():
    mat = np.eye(3)
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.eye(3), atol=1e-08)

def test_sqrt_psd_diagonal_s4_2():
    mat = np.diag([4.0, 9.0, 16.0])
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.diag([2.0, 3.0, 4.0]), atol=1e-08)

def test_sqrt_psd_squares_back_to_original_s4_3():
    rng = np.random.default_rng(1234)
    a = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    mat = a @ a.conj().T
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result @ result, mat, atol=1e-08)

def test_sqrt_psd_is_hermitian_s4_4():
    rng = np.random.default_rng(42)
    a = rng.standard_normal((5, 5)) + 1j * rng.standard_normal((5, 5))
    mat = a @ a.conj().T
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, result.conj().T, atol=1e-08)

def test_sqrt_psd_singular_matrix_s4_5():
    mat = np.array([[1.0, 1.0], [1.0, 1.0]])
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result @ result, mat, atol=1e-08)

def test_sqrt_psd_zero_matrix_s4_6():
    mat = np.zeros((3, 3))
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.zeros((3, 3)), atol=1e-08)

def test_sqrt_psd_one_by_one_s4_7():
    mat = np.array([[25.0]])
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.array([[5.0]]), atol=1e-08)

def test_sqrt_psd_real_symmetric_s4_8():
    mat = np.array([[2.0, 1.0], [1.0, 2.0]])
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result @ result, mat, atol=1e-08)
    np.testing.assert_allclose(result, result.T, atol=1e-08)

# === Segment 5 ===
import pytest
import numpy as np
from cirq.qis.measures import fidelity

def test_fidelity_integer_states_reaches_validate_branch_s5_1():
    """Test that fidelity with two integer states reaches the validate branch (line 106)."""
    result = fidelity(0, 0, qid_shape=(2,))
    assert np.isclose(result, 1.0)
    result = fidelity(0, 1, qid_shape=(2,))
    assert np.isclose(result, 0.0)
    result = fidelity(0, 0, qid_shape=(2,), validate=False)
    assert np.isclose(result, 1.0)
    result = fidelity(1, 1, qid_shape=(2,), validate=False)
    assert np.isclose(result, 1.0)

# === Segment 6 ===
import numpy as np
import pytest
from cirq.qis.measures import fidelity
from cirq.qis.states import quantum_state

def test_fidelity_reaches_qid_shape_none_branch_s6_1():
    """Test that fidelity reaches the `if qid_shape is None:` branch (line 141).

    The early-return branches in `fidelity` handle:
      - both ints (line 105)
      - both ProductState (line 112)
      - both complex numpy arrays (line 129)

    Passing `QuantumState` objects (returned by `quantum_state`) bypasses all
    of these branches, so execution falls through to line 141.
    """
    state1 = quantum_state(np.array([1, 0], dtype=np.complex64))
    state2 = quantum_state(np.array([1, 0], dtype=np.complex64))
    result = fidelity(state1, state2)
    assert result == pytest.approx(1.0)
    state3 = quantum_state(np.array([0, 1], dtype=np.complex64))
    result_orth = fidelity(state1, state3)
    assert result_orth == pytest.approx(0.0)
    state4 = quantum_state(np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex64))
    result_super = fidelity(state1, state4)
    assert result_super == pytest.approx(0.5)
    result_explicit = fidelity(state1, state2, qid_shape=None)
    assert result_explicit == pytest.approx(1.0)

# === Segment 7 ===
import numpy as np
import pytest
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_numpy_arrays_to_state_vectors_or_density_matrices_elif_branch_s7_1():
    """Test the elif branch at line 191 where state1 is 2D square and state2 is 1D."""
    state1 = np.eye(2, dtype=complex)
    state2 = np.array([1, 0, 0, 0], dtype=complex)
    result1, result2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-07)
    assert result1.ndim == 1
    assert result1.shape == (4,)
    assert result2.ndim == 1
    assert result2.shape == (4,)
    np.testing.assert_array_equal(result1, state1.reshape(-1))
    np.testing.assert_array_equal(result2, state2)

# === Segment 8 ===
import pytest
import cirq
from cirq.qis.measures import fidelity

def test_validate_product_state_raises_on_mismatched_qid_shape_s8_1():
    """Reach the ValueError in _validate_product_state by passing a qid_shape
    that differs from the all-2s shape implied by the product state."""
    q0, q1 = cirq.LineQubit.range(2)
    state1 = cirq.ProductState({q0: 0, q1: 1})
    state2 = cirq.ProductState({q0: 1, q1: 0})
    assert isinstance(state1, cirq.ProductState)
    assert isinstance(state2, cirq.ProductState)
    assert len(state1) == len(state2) == 2
    with pytest.raises(ValueError) as exc_info:
        fidelity(state1, state2, qid_shape=(3, 3), validate=True)
    msg = str(exc_info.value)
    assert 'Invalid state for given qid shape' in msg
    assert 'Specified shape (3, 3)' in msg
    assert 'has shape (2, 2)' in msg

# === Segment 9 ===
import pytest
import cirq
from cirq.qis.measures import fidelity

def test_fidelity_product_state_mismatched_qubit_count_s9_1():
    q0, q1 = cirq.LineQubit.range(2)
    state1 = cirq.ProductState({q0: 0, q1: 0})
    state2 = cirq.ProductState({q0: 0})
    with pytest.raises(ValueError, match='Mismatched number of qubits in product states'):
        fidelity(state1, state2)
    with pytest.raises(ValueError, match='Mismatched number of qubits in product states'):
        fidelity(state2, state1)

# === Segment 10 ===
import pytest
import cirq
from cirq.qis.measures import fidelity

def test_fidelity_product_states_validates_second_state_s10_1():
    """Test that fidelity validates the second product state (line 120).

    This test ensures that when both inputs are ProductState instances with
    matching lengths and validate=True, the function proceeds past the
    validation of state1 (line 119) and reaches the validation of state2
    (line 120).
    """
    q0, q1 = cirq.LineQubit.range(2)
    state1 = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
    state2 = cirq.ProductState({q0: cirq.KET_ONE, q1: cirq.KET_ZERO})
    assert isinstance(state1, cirq.ProductState)
    assert isinstance(state2, cirq.ProductState)
    assert len(state1) == len(state2)
    result = fidelity(state1, state2, validate=True)
    assert result == 0.0
    result_same = fidelity(state1, state1, validate=True)
    assert result_same == 1.0
    result_explicit = fidelity(state1, state2, validate=True)
    assert result_explicit == 0.0

# === Segment 11 ===
import numpy as np
import pytest
from cirq.qis.measures import fidelity

def test_fidelity_reaches_numpy_array_branch_s11_1():
    """Test that fidelity with two complex numpy state vectors reaches line 138."""
    state1 = np.array([1.0, 0.0], dtype=np.complex128)
    state2 = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    result = fidelity(state1, state2)
    assert np.isclose(result, 0.5)
    assert isinstance(result, float)

# === Segment 12 ===
import pytest
import numpy as np
from cirq.qis.measures import fidelity

def test_fidelity_invalid_states_raises_value_error_s12_1():
    """Test that fidelity raises an error when states cannot be interpreted."""
    with pytest.raises(Exception):
        fidelity('invalid_state_1', 'invalid_state_2')
    with pytest.raises(Exception):
        fidelity([1, 2, 3], [4, 5, 6])
    with pytest.raises(Exception):
        fidelity(np.array([1, 0], dtype=complex), 'invalid')

# === Segment 13 ===
import numpy as np
import cirq
from cirq.qis.measures import fidelity

def test_fidelity_complex_ndarray_states_executes_line_129_s13_1():
    """Test that fidelity executes line 129 (the complex ndarray check).

    This test passes two complex numpy arrays as state vectors, which:
    - Skips the int branch (line 105) since neither is an int.
    - Skips the ProductState branch (line 112) since neither is a ProductState.
    - Reaches line 129, where the multi-line `if` condition checks that both
      states are complex numpy arrays. The condition evaluates to True, and
      execution proceeds into the block.
    """
    state1 = np.array([1.0, 0.0], dtype=np.complex128)
    state2 = np.array([0.0, 1.0], dtype=np.complex128)
    assert isinstance(state1, np.ndarray) and state1.dtype.kind == 'c'
    assert isinstance(state2, np.ndarray) and state2.dtype.kind == 'c'
    result = fidelity(state1, state2, validate=True)
    assert np.isclose(result, 0.0)
    result_same = fidelity(state1, state1, validate=True)
    assert np.isclose(result_same, 1.0)
    real_state1 = np.array([1.0, 0.0], dtype=np.float64)
    real_state2 = np.array([0.0, 1.0], dtype=np.float64)
    result_real = fidelity(real_state1, real_state2, validate=True)
    assert np.isclose(result_real, 0.0)

# === Segment 14 ===
import numpy as np
import pytest
import cirq

def test_fidelity_complex_ndarray_state_vectors_s14_1():
    state1 = np.array([1.0, 0.0], dtype=np.complex128)
    state2 = np.array([1.0, 0.0], dtype=np.complex128)
    result = cirq.fidelity(state1, state2)
    assert isinstance(result, float)
    assert result == pytest.approx(1.0)
    state3 = np.array([0.0, 1.0], dtype=np.complex128)
    result = cirq.fidelity(state1, state3)
    assert result == pytest.approx(0.0)
    state4 = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    result = cirq.fidelity(state1, state4)
    assert result == pytest.approx(0.5)

def test_fidelity_complex_ndarray_with_validation_s14_2():
    state1 = np.array([1.0, 0.0], dtype=np.complex128)
    state2 = np.array([0.0, 1.0], dtype=np.complex128)
    result = cirq.fidelity(state1, state2, qid_shape=(2,), validate=True)
    assert result == pytest.approx(0.0)
    bad_state = np.array([1.0, 1.0], dtype=np.complex128)
    with pytest.raises(ValueError):
        cirq.fidelity(state1, bad_state, validate=True)
    result = cirq.fidelity(state1, bad_state, validate=False)
    assert isinstance(result, float)

# === Segment 15 ===
import numpy as np
import pytest
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_state_tensor_and_state_vector_s15_1():
    """Test case that executes line 191 (the elif branch).

    This test provides:
    - state1: a 2x2 square matrix (state tensor)
    - state2: a 1D array of length 4 (state vector)

    After the initial two if-blocks, state1 remains 2D (since it's square)
    and state2 remains 1D. This makes the first `if` condition
    (state1.ndim == 2 and state2.ndim == 2) False, and the `elif` condition
    (state1.ndim == 2 and state2.ndim < 2 and matching element counts) True,
    thereby executing line 191.
    """
    state1 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    state2 = np.array([0, 1, 0, 0], dtype=np.complex128)
    qid_shape = (2, 2)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape, validate=False, atol=1e-08)
    assert s1.shape == (4,)
    assert s2.shape == (4,)
    np.testing.assert_allclose(s1, state1.reshape(-1))
    np.testing.assert_allclose(s2, state2)

# === Segment 16 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_state_vector_and_density_matrix_mixed_s16_1():
    state1 = np.array([1, 0, 0, 0], dtype=np.complex128)
    dm2 = np.eye(4, dtype=np.complex128) / 4
    qid_shape = (2, 2)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, dm2, qid_shape, validate=False, atol=1e-08)
    assert s1.shape == (4,)
    assert s2.shape == (4, 4)
    np.testing.assert_allclose(s1, state1)
    np.testing.assert_allclose(s2, dm2)

# === Segment 17 ===
import numpy as np
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_state_vector_and_state_tensor_mixed_s17_1():
    state1 = np.array([1, 0, 0, 0], dtype=np.complex128)
    state2 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    qid_shape = (2, 2)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape, validate=False, atol=1e-08)
    assert s1.shape == (4,)
    assert s2.shape == (4,)
    np.testing.assert_allclose(s1, state1)
    np.testing.assert_allclose(s2, state2.reshape(-1))

# === Segment 18 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import entanglement_fidelity

def test_entanglement_fidelity_identity_channel_s18_1():
    kraus_ops = [np.eye(2, dtype=np.complex128)]
    channel = cirq.KrausChannel(kraus_ops)
    assert entanglement_fidelity(channel) == pytest.approx(1.0, abs=1e-07)

def test_entanglement_fidelity_depolarizing_channel_s18_2():
    p = 0.0
    I = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    kraus_ops = [np.sqrt(1 - p) * I, np.sqrt(p / 3) * X, np.sqrt(p / 3) * Y, np.sqrt(p / 3) * Z]
    channel = cirq.KrausChannel(kraus_ops)
    assert entanglement_fidelity(channel) == pytest.approx(1.0, abs=1e-07)

# === Segment 19 ===
import importlib
import typing
from unittest import mock
import numpy as np
import pytest
import cirq.qis.measures as measures_module
from cirq.qis.measures import von_neumann_entropy

def test_type_checking_block_imports_cirq_s19_1():
    """Execute line 38: `import cirq` inside `if TYPE_CHECKING:`.

    The `if TYPE_CHECKING:` block is normally skipped at runtime because
    `typing.TYPE_CHECKING` is `False`. By patching `typing.TYPE_CHECKING`
    to `True` and reloading the module, the block executes and line 38
    (`import cirq`) runs.
    """
    with mock.patch.object(typing, 'TYPE_CHECKING', True):
        importlib.reload(measures_module)
    state = np.array([1.0, 0.0], dtype=np.complex128)
    assert von_neumann_entropy(state) == pytest.approx(0.0, abs=1e-07)
    importlib.reload(measures_module)
