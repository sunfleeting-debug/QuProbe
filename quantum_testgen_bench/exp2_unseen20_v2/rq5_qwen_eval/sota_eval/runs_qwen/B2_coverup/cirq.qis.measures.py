# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import von_neumann_entropy
from cirq.qis.states import QuantumState

def test_von_neumann_entropy_density_matrix_state_s0_1():
    rho = np.array([[0.5, 0.0], [0.0, 0.5]])
    state = QuantumState(rho, qid_shape=(2,))
    assert state._is_density_matrix()
    entropy = von_neumann_entropy(state)
    assert entropy == pytest.approx(1.0)

def test_von_neumann_entropy_ndarray_density_matrix_s0_2():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]])
    entropy = von_neumann_entropy(rho)
    assert entropy == pytest.approx(0.0)

def test_von_neumann_entropy_ndarray_density_matrix_validate_false_s0_3():
    rho = np.array([[0.5, 0.0], [0.0, 0.5]])
    entropy = von_neumann_entropy(rho, validate=False)
    assert entropy == pytest.approx(1.0)

def test_von_neumann_entropy_ndarray_density_matrix_with_qid_shape_s0_4():
    rho = np.array([[0.5, 0.0], [0.0, 0.5]])
    entropy = von_neumann_entropy(rho, qid_shape=(2,), validate=True)
    assert entropy == pytest.approx(1.0)

def test_von_neumann_entropy_pure_state_tensor_s0_5():
    state = np.array([1.0, 0.0])
    entropy = von_neumann_entropy(state)
    assert entropy == 0.0

def test_von_neumann_entropy_pure_state_tensor_validate_s0_6():
    state = np.array([1.0, 0.0])
    entropy = von_neumann_entropy(state, validate=True)
    assert entropy == 0.0

def test_von_neumann_entropy_invalid_state_s0_7():
    invalid_state = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(ValueError):
        von_neumann_entropy(invalid_state, validate=True)

def test_von_neumann_entropy_invalid_state_validate_false_s0_8():
    invalid_state = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    entropy = von_neumann_entropy(invalid_state, validate=False)
    assert entropy == 0.0

# === Segment 1 ===
import numpy as np
import cirq
from cirq.qis.measures import entanglement_fidelity

def test_entanglement_fidelity_identity_s1_1():
    """Test entanglement fidelity of the identity channel (should be 1.0)."""
    identity_gate = cirq.I
    result = entanglement_fidelity(identity_gate)
    assert np.isclose(result, 1.0)

def test_entanglement_fidelity_amplitude_damp_s1_2():
    """Test entanglement fidelity of an amplitude damping channel."""
    channel = cirq.amplitude_damp(0.5)
    result = entanglement_fidelity(channel)
    expected = (1 + np.sqrt(0.5)) ** 2 / 4
    assert np.isclose(result, expected)

def test_entanglement_fidelity_two_qubit_channel_s1_3():
    """Test entanglement fidelity of a two-qubit channel."""
    kraus_ops = [np.eye(4)]
    channel = cirq.KrausChannel(kraus_ops)
    result = entanglement_fidelity(channel)
    assert np.isclose(result, 1.0)

def test_entanglement_fidelity_zero_channel_s1_4():
    """Test entanglement fidelity of a channel with zero Kraus operators."""
    kraus_ops = [np.zeros((2, 2))]
    channel = cirq.KrausChannel(kraus_ops)
    result = entanglement_fidelity(channel)
    assert np.isclose(result, 0.0)

def test_entanglement_fidelity_multiple_kraus_ops_s1_5():
    """Test entanglement fidelity with multiple Kraus operators."""
    k0 = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    k1 = np.array([[0, 0.5], [0.5, 0]], dtype=complex)
    channel = cirq.KrausChannel([k0, k1])
    result = entanglement_fidelity(channel)
    assert np.isclose(result, 0.25)

# === Segment 2 ===
import numpy as np
import pytest
from cirq.qis.measures import _numpy_arrays_to_state_vectors_or_density_matrices

def test_state1_ndim_gt2_reshapes_s2_1():
    """Lines 163-165: state1.ndim > 2 triggers reshape."""
    state1_3d = np.zeros((2, 2, 2))
    state1_3d[0, 0, 0] = 1.0
    state2 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1_3d, state2, qid_shape=None, validate=False, atol=1e-08)
    assert r1.ndim == 1
    assert r1.shape == (8,)
    assert r2.ndim == 1

def test_state2_ndim_gt2_reshapes_s2_2():
    """Lines 166-168: state2.ndim > 2 triggers reshape."""
    state1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    state2_3d = np.zeros((2, 2, 2))
    state2_3d[0, 0, 0] = 1.0
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2_3d, qid_shape=None, validate=False, atol=1e-08)
    assert r1.ndim == 1
    assert r2.ndim == 1
    assert r2.shape == (8,)

def test_state1_ndim2_nonsquare_reshapes_s2_3():
    """Lines 163-165: state1 is 2D but non-square triggers reshape."""
    state1 = np.ones((2, 3))
    state2 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-08)
    assert r1.ndim == 1
    assert r1.shape == (6,)

def test_state2_ndim2_nonsquare_reshapes_s2_4():
    """Lines 166-168: state2 is 2D but non-square triggers reshape."""
    state1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    state2 = np.ones((3, 2))
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-08)
    assert r2.ndim == 1
    assert r2.shape == (6,)

def test_both_2d_same_shape_qid_shape_none_raises_s2_5():
    """Lines 169-177: both 2D, same shape, qid_shape is None -> ValueError."""
    state1 = np.eye(2)
    state2 = np.eye(2)
    with pytest.raises(ValueError, match='ambiguous'):
        _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-08)

def test_both_2d_same_shape_matches_qid_shape_reshapes_s2_6():
    """Lines 179-182: both 2D, same shape, shape == qid_shape -> reshape both."""
    state1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    state2 = np.array([[0.0, 1.0], [0.0, 0.0]])
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(2, 2), validate=False, atol=1e-08)
    assert r1.ndim == 1
    assert r2.ndim == 1
    assert r1.shape == (4,)
    assert r2.shape == (4,)

def test_both_2d_same_shape_not_qid_shape_no_reshape_s2_7():
    """Lines 171-182: both 2D, same shape, shape != qid_shape -> no reshape in that branch."""
    dm1 = np.array([[1, 0], [0, 0]], dtype=float)
    dm2 = np.array([[0, 0], [0, 1]], dtype=float)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(dm1, dm2, qid_shape=(4,), validate=False, atol=1e-08)
    assert r1.ndim == 2
    assert r2.ndim == 2

def test_both_2d_state1_smaller_reshapes_s2_8():
    """Lines 183-186: state1.shape[0] < state2.shape[0] -> reshape state1."""
    state1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    state2 = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=float)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-08)
    assert r1.ndim == 1
    assert r1.shape == (4,)
    assert r2.ndim == 2

def test_both_2d_state2_smaller_reshapes_s2_9():
    """Lines 187-190: state1.shape[0] > state2.shape[0] -> reshape state2."""
    state1 = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=float)
    state2 = np.array([[1.0, 0.0], [0.0, 0.0]])
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-08)
    assert r1.ndim == 2
    assert r2.ndim == 1
    assert r2.shape == (4,)

def test_state1_2d_state2_1d_matching_prod_reshapes_state1_s2_10():
    """Lines 191-197: state1 is 2D, state2 is 1D, prod matches -> reshape state1."""
    state1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    state2 = np.array([1.0, 0.0, 0.0, 0.0])
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-08)
    assert r1.ndim == 1
    assert r1.shape == (4,)
    assert r2.ndim == 1

def test_state1_1d_state2_2d_matching_prod_reshapes_state2_s2_11():
    """Lines 198-204: state1 is 1D, state2 is 2D, prod matches -> reshape state2."""
    state1 = np.array([1.0, 0.0, 0.0, 0.0])
    state2 = np.array([[1.0, 0.0], [0.0, 0.0]])
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-08)
    assert r1.ndim == 1
    assert r2.ndim == 1
    assert r2.shape == (4,)

def test_validate_mismatched_dimensions_raises_s2_12():
    """Lines 206-214: validate=True, dim1 != dim2 -> ValueError."""
    state1 = np.array([1.0, 0.0])
    state2 = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=True, atol=1e-08)

def test_validate_qid_shape_none_sets_qid_shape_and_validates_vectors_s2_13():
    """Lines 215-216, 225-229: validate=True, qid_shape=None, both 1D state vectors."""
    state1 = np.array([1.0, 0.0])
    state2 = np.array([0.0, 1.0])
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=True, atol=1e-08)
    assert r1.ndim == 1
    assert r2.ndim == 1

def test_validate_qid_shape_provided_valid_dim_s2_14():
    """Lines 218-219, 225-229: validate=True, qid_shape provided, dim matches."""
    state1 = np.array([1.0, 0.0, 0.0, 0.0])
    state2 = np.array([0.0, 1.0, 0.0, 0.0])
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(2, 2), validate=True, atol=1e-08)
    assert r1.ndim == 1
    assert r2.ndim == 1

def test_validate_qid_shape_provided_invalid_dim_raises_s2_15():
    """Lines 218-223: validate=True, qid_shape provided, dim doesn't match -> ValueError."""
    state1 = np.array([1.0, 0.0])
    state2 = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match='Invalid state dimension'):
        _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(4,), validate=True, atol=1e-08)

def test_validate_density_matrices_s2_16():
    """Lines 225-227: validate=True, both states are 2D density matrices."""
    dm1 = np.array([[1, 0], [0, 0]], dtype=float)
    dm2 = np.array([[0, 0], [0, 1]], dtype=float)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(dm1, dm2, qid_shape=(2,), validate=True, atol=1e-08)
    assert r1.ndim == 2
    assert r2.ndim == 2

def test_validate_mixed_state_vector_and_density_matrix_s2_17():
    """Lines 225-229: validate=True, one state is 1D vector, other is 2D density matrix."""
    state1 = np.array([1.0, 0.0])
    state2 = np.array([[1.0, 0.0], [0.0, 0.0]])
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(2,), validate=True, atol=1e-08)
    assert r1.ndim == 1
    assert r2.ndim == 2

def test_no_validate_skips_all_validation_s2_18():
    """Line 206: validate=False skips the entire validation block."""
    state1 = np.array([1.0, 0.0])
    state2 = np.array([0.0, 1.0])
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-08)
    assert r1.ndim == 1
    assert r2.ndim == 1

# === Segment 3 ===
import numpy as np
import pytest
from scipy import linalg
from cirq.qis.measures import _fidelity_state_vectors_or_density_matrices

def test_fidelity_state_vectors_s3_1():
    state1 = np.array([1, 0])
    state2 = np.array([0, 1])
    fidelity = _fidelity_state_vectors_or_density_matrices(state1, state2)
    assert fidelity == 0.0
    state1 = np.array([1, 0])
    state2 = np.array([1, 0])
    fidelity = _fidelity_state_vectors_or_density_matrices(state1, state2)
    assert fidelity == 1.0
    state1 = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)])
    state2 = np.array([1 / np.sqrt(2), -1 / np.sqrt(2)])
    fidelity = _fidelity_state_vectors_or_density_matrices(state1, state2)
    assert np.isclose(fidelity, 0.0)

def test_fidelity_vector_and_density_matrix_s3_2():
    state_vector = np.array([1, 0])
    density_matrix = np.array([[1, 0], [0, 0]])
    fidelity = _fidelity_state_vectors_or_density_matrices(state_vector, density_matrix)
    assert fidelity == 1.0
    state_vector = np.array([1, 0])
    density_matrix = np.array([[0, 0], [0, 1]])
    fidelity = _fidelity_state_vectors_or_density_matrices(state_vector, density_matrix)
    assert fidelity == 0.0
    state_vector = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)])
    density_matrix = np.array([[0.5, 0.5], [0.5, 0.5]])
    fidelity = _fidelity_state_vectors_or_density_matrices(state_vector, density_matrix)
    assert np.isclose(fidelity, 1.0)

def test_fidelity_density_matrix_and_vector_s3_3():
    density_matrix = np.array([[1, 0], [0, 0]])
    state_vector = np.array([1, 0])
    fidelity = _fidelity_state_vectors_or_density_matrices(density_matrix, state_vector)
    assert fidelity == 1.0
    density_matrix = np.array([[0, 0], [0, 1]])
    state_vector = np.array([1, 0])
    fidelity = _fidelity_state_vectors_or_density_matrices(density_matrix, state_vector)
    assert fidelity == 0.0
    density_matrix = np.array([[0.5, 0.5], [0.5, 0.5]])
    state_vector = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)])
    fidelity = _fidelity_state_vectors_or_density_matrices(density_matrix, state_vector)
    assert np.isclose(fidelity, 1.0)

def test_fidelity_density_matrices_s3_4():
    rho1 = np.array([[1, 0], [0, 0]])
    rho2 = np.array([[1, 0], [0, 0]])
    fidelity = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    assert np.isclose(fidelity, 1.0)
    rho1 = np.array([[1, 0], [0, 0]])
    rho2 = np.array([[0, 0], [0, 1]])
    fidelity = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    assert np.isclose(fidelity, 0.0)
    rho1 = np.array([[0.5, 0.5], [0.5, 0.5]])
    rho2 = np.array([[0.5, -0.5], [-0.5, 0.5]])
    fidelity = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    assert np.isclose(fidelity, 0.0)
    rho1 = np.array([[0.5, 0], [0, 0.5]])
    rho2 = np.array([[0.5, 0], [0, 0.5]])
    fidelity = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    assert np.isclose(fidelity, 1.0)

def test_fidelity_invalid_dimensions_s3_5():
    state1 = np.array([[[1]]])
    state2 = np.array([1])
    with pytest.raises(ValueError):
        _fidelity_state_vectors_or_density_matrices(state1, state2)
    state1 = np.array([1])
    state2 = np.array([[[1]]])
    with pytest.raises(ValueError):
        _fidelity_state_vectors_or_density_matrices(state1, state2)
    state1 = np.array([[[1]]])
    state2 = np.array([[[1]]])
    with pytest.raises(ValueError):
        _fidelity_state_vectors_or_density_matrices(state1, state2)

# === Segment 4 ===
import pytest
import numpy as np
from cirq.qis.measures import _validate_int_state

def test_validate_int_state_negative_state_s4_1():
    """Test that negative state raises ValueError (covers lines 48-49)."""
    with pytest.raises(ValueError) as exc_info:
        _validate_int_state(-1, None)
    error_message = str(exc_info.value)
    assert 'Invalid state: A state specified as an integer must be non-negative' in error_message
    assert 'but -1 was given' in error_message

def test_validate_int_state_negative_state_with_qid_shape_s4_2():
    """Test that negative state raises ValueError even with qid_shape provided."""
    with pytest.raises(ValueError) as exc_info:
        _validate_int_state(-5, (2, 2))
    error_message = str(exc_info.value)
    assert 'Invalid state: A state specified as an integer must be non-negative' in error_message
    assert 'but -5 was given' in error_message

def test_validate_int_state_state_exceeds_dimension_s4_3():
    """Test that state >= dimension raises ValueError (covers lines 53-56)."""
    qid_shape = (2, 3)
    with pytest.raises(ValueError) as exc_info:
        _validate_int_state(6, qid_shape)
    error_message = str(exc_info.value)
    assert 'Invalid state for given qid shape' in error_message
    assert 'The maximum computational basis state for qid shape (2, 3) is 5' in error_message
    assert 'but 6 was given' in error_message

def test_validate_int_state_state_far_exceeds_dimension_s4_4():
    """Test that state much larger than dimension raises ValueError."""
    qid_shape = (2, 2, 2)
    with pytest.raises(ValueError) as exc_info:
        _validate_int_state(100, qid_shape)
    error_message = str(exc_info.value)
    assert 'Invalid state for given qid shape' in error_message
    assert 'The maximum computational basis state for qid shape (2, 2, 2) is 7' in error_message
    assert 'but 100 was given' in error_message

def test_validate_int_state_valid_state_no_qid_shape_s4_5():
    """Test that valid state with no qid_shape doesn't raise exception."""
    _validate_int_state(0, None)
    _validate_int_state(10, None)
    _validate_int_state(1000, None)

def test_validate_int_state_valid_state_with_qid_shape_s4_6():
    """Test that valid state within dimension doesn't raise exception."""
    qid_shape = (2, 3)
    _validate_int_state(0, qid_shape)
    _validate_int_state(1, qid_shape)
    _validate_int_state(5, qid_shape)

def test_validate_int_state_boundary_state_s4_7():
    """Test boundary condition where state equals dimension."""
    qid_shape = (4, 5)
    with pytest.raises(ValueError) as exc_info:
        _validate_int_state(20, qid_shape)
    error_message = str(exc_info.value)
    assert 'The maximum computational basis state for qid shape (4, 5) is 19' in error_message
    assert 'but 20 was given' in error_message

def test_validate_int_state_single_dimension_qid_shape_s4_8():
    """Test with single dimension qid_shape."""
    qid_shape = (10,)
    _validate_int_state(9, qid_shape)
    with pytest.raises(ValueError):
        _validate_int_state(10, qid_shape)

# === Segment 5 ===
import pytest
import cirq
from cirq.qis.measures import _validate_product_state

def test_validate_product_state_mismatched_qid_shape_raises_s5_1():
    """Test that _validate_product_state raises ValueError when qid_shape doesn't match product state shape."""
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    state = cirq.KET_ZERO(q0) * cirq.KET_ZERO(q1)
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_product_state(state, (3, 2))

def test_validate_product_state_matching_qid_shape_no_error_s5_2():
    """Test that _validate_product_state doesn't raise when qid_shape matches."""
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    state = cirq.KET_ZERO(q0) * cirq.KET_ZERO(q1)
    _validate_product_state(state, (2, 2))

def test_validate_product_state_none_qid_shape_no_error_s5_3():
    """Test that _validate_product_state doesn't raise when qid_shape is None."""
    q0 = cirq.LineQubit(0)
    state = cirq.KET_ZERO(q0)
    _validate_product_state(state, None)

# === Segment 6 ===
import numpy as np
from cirq.qis.measures import _sqrt_positive_semidefinite_matrix

def test_sqrt_positive_semidefinite_matrix_s6_1():
    mat = np.array([[2, 0], [0, 3]], dtype=float)
    result = _sqrt_positive_semidefinite_matrix(mat)
    expected = np.array([[np.sqrt(2), 0], [0, np.sqrt(3)]], dtype=float)
    assert np.allclose(result, expected)
    mat_identity = np.eye(2)
    result_identity = _sqrt_positive_semidefinite_matrix(mat_identity)
    assert np.allclose(result_identity, mat_identity)
    mat_neg = np.array([[-1, 0], [0, -4]], dtype=float)
    result_neg = _sqrt_positive_semidefinite_matrix(mat_neg)
    expected_neg = np.array([[1, 0], [0, 2]], dtype=float)
    assert np.allclose(result_neg, expected_neg)
    mat_complex = np.array([[1j, 0], [0, -1j]])
    result_complex = _sqrt_positive_semidefinite_matrix(mat_complex)
    assert result_complex.shape == (2, 2)
    assert np.isfinite(result_complex).all()
    mat_3x3 = np.diag([4, 9, 16])
    result_3x3 = _sqrt_positive_semidefinite_matrix(mat_3x3)
    expected_3x3 = np.diag([2, 3, 4])
    assert np.allclose(result_3x3, expected_3x3)

# === Segment 7 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity
from cirq import value

def test_fidelity_int_states_s7_1():
    assert fidelity(0, 0) == 1.0
    assert fidelity(0, 1) == 0.0
    assert fidelity(1, 1) == 1.0
    assert fidelity(0, 0, validate=False) == 1.0
    with pytest.raises(ValueError, match='must be non-negative'):
        fidelity(-1, 0)
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(2, 0, qid_shape=(2,))

def test_fidelity_product_states_s7_2():
    q0, q1 = cirq.LineQubit.range(2)
    state1 = cirq.KET_ZERO(q0) * cirq.KET_ZERO(q1)
    state2 = cirq.KET_ZERO(q0) * cirq.KET_ZERO(q1)
    assert fidelity(state1, state2) == 1.0
    state3 = cirq.KET_ONE(q0) * cirq.KET_ZERO(q1)
    assert fidelity(state1, state3) == 0.0
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        fidelity(state1, cirq.KET_ZERO(q0))
    assert fidelity(state1, state2, validate=False) == 1.0
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(state1, state2, qid_shape=(3, 3))

def test_fidelity_numpy_complex_arrays_s7_3():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([1, 0], dtype=complex)
    assert fidelity(v1, v2) == 1.0
    v3 = np.array([0, 1], dtype=complex)
    assert fidelity(v1, v3) == 0.0
    d1 = np.array([[1, 0], [0, 0]], dtype=complex)
    d2 = np.array([[1, 0], [0, 0]], dtype=complex)
    assert fidelity(d1, d2, qid_shape=(2,)) == 1.0
    d3 = np.array([[0, 0], [0, 1]], dtype=complex)
    assert fidelity(d1, d3, qid_shape=(2,)) == 0.0
    assert fidelity(v1, d1) == 1.0
    assert fidelity(d1, v1) == 1.0

def test_fidelity_general_case_s7_4():
    s1 = [1, 0]
    s2 = [1, 0]
    assert fidelity(s1, s2, qid_shape=(2,)) == 1.0
    s3 = [0, 1]
    assert fidelity(s1, s3, qid_shape=(2,)) == 0.0
    with pytest.raises(ValueError, match='Failed to infer the qid shape'):
        fidelity([1, 0], [1, 0, 0])
    assert fidelity(s1, s2, qid_shape=(2,), validate=False) == 1.0
