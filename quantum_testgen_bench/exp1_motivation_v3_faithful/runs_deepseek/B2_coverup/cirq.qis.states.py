# === Segment 0 ===
import numpy as np
import pytest
import cirq

def test_dirac_notation_qubits_basic_s0_1():
    state_vector = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex64)
    assert cirq.dirac_notation(state_vector) == '0.71|0⟩ + 0.71|1⟩'

def test_dirac_notation_qid_shape_qudits_s0_2():
    state_vector = np.zeros(12, dtype=np.complex64)
    state_vector[0] = 1.0
    state_vector[11] = 1.0
    result = cirq.dirac_notation(state_vector, qid_shape=(12,))
    assert result == '|0⟩ + |11⟩'

def test_dirac_notation_qid_shape_qudits_small_s0_3():
    state_vector = np.zeros(6, dtype=np.complex64)
    state_vector[0] = 1.0
    state_vector[5] = 1.0
    result = cirq.dirac_notation(state_vector, qid_shape=(2, 3))
    assert result == '|00⟩ + |12⟩'

def test_dirac_notation_shape_mismatch_raises_s0_4():
    state_vector = np.array([1.0, 0.0, 0.0], dtype=np.complex64)
    with pytest.raises(ValueError, match='state_vector has incorrect size'):
        cirq.dirac_notation(state_vector, qid_shape=(2, 2))

def test_dirac_notation_pure_imaginary_s0_5():
    state_vector = np.array([0.0, 1j], dtype=np.complex64)
    result = cirq.dirac_notation(state_vector)
    assert result == '1j|1⟩'

def test_dirac_notation_pure_real_s0_6():
    state_vector = np.array([0.0, 1.0], dtype=np.complex64)
    result = cirq.dirac_notation(state_vector)
    assert result == '|1⟩'

def test_dirac_notation_all_zero_returns_zero_s0_7():
    state_vector = np.zeros(4, dtype=np.complex64)
    assert cirq.dirac_notation(state_vector) == '0'

def test_dirac_notation_negative_component_s0_8():
    state_vector = np.array([1.0, -1.0], dtype=np.complex64)
    result = cirq.dirac_notation(state_vector)
    assert result == '|0⟩ - 1|1⟩'

def test_dirac_notation_complex_component_s0_9():
    state_vector = np.array([1.0 + 1j, 0.0], dtype=np.complex64)
    result = cirq.dirac_notation(state_vector)
    assert result == '(1+1j)|0⟩'

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.qis.states import to_valid_state_vector

def test_to_valid_state_vector_product_state_s1_1():
    ps = cirq.KET_PLUS(0) * cirq.KET_ZERO(1)
    result = to_valid_state_vector(ps)
    assert isinstance(result, np.ndarray)
    assert result.shape == (4,)
    np.testing.assert_allclose(result, ps.state_vector())

def test_to_valid_state_vector_infer_qid_shape_failure_s1_2():

    class Bad:
        pass
    with pytest.raises(ValueError, match='Failed to infer the qid shape'):
        to_valid_state_vector(Bad())

def test_to_valid_state_vector_qid_shape_provided_s1_3():
    result = to_valid_state_vector(0, qid_shape=(3, 2))
    assert result.shape == (6,)
    expected = np.zeros(6, dtype=result.dtype)
    expected[0] = 1
    np.testing.assert_allclose(result, expected)

def test_to_valid_state_vector_num_qubits_mismatch_qid_shape_s1_4():
    with pytest.raises(ValueError, match='num_qubits != len\\(qid_shape\\)'):
        to_valid_state_vector(0, num_qubits=3, qid_shape=(2, 2))

def test_to_valid_state_vector_copies_ndarray_s1_5():
    original = np.array([1, 0], dtype=np.complex64)
    result = to_valid_state_vector(original, num_qubits=1)
    assert result is not original
    np.testing.assert_allclose(result, original)
    result[0] = 0
    assert original[0] == 1

def test_to_valid_state_vector_num_qubits_only_s1_6():
    result = to_valid_state_vector(1, num_qubits=2)
    assert result.shape == (4,)
    expected = np.zeros(4, dtype=result.dtype)
    expected[1] = 1
    np.testing.assert_allclose(result, expected)

# === Segment 2 ===
import numpy as np
import pytest
import cirq

def test_validate_density_matrix_incorrect_dtype_s2_1():
    dm = np.eye(2, dtype=np.complex64)
    with pytest.raises(ValueError, match='Incorrect dtype for density matrix'):
        cirq.validate_density_matrix(dm, qid_shape=(2,), dtype=np.complex128)

def test_validate_density_matrix_incorrect_shape_s2_2():
    dm = np.eye(3, dtype=np.complex128)
    with pytest.raises(ValueError, match='Incorrect shape for density matrix'):
        cirq.validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_not_hermitian_s2_3():
    dm = np.array([[0.5, 0.5], [0.0, 0.5]], dtype=np.complex128)
    with pytest.raises(ValueError, match='not Hermitian'):
        cirq.validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_bad_trace_s2_4():
    dm = np.array([[0.5, 0.0], [0.0, 0.4]], dtype=np.complex128)
    with pytest.raises(ValueError, match='does not have trace 1'):
        cirq.validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_not_positive_semidefinite_s2_5():
    dm = np.array([[1.5, 0.0], [0.0, -0.5]], dtype=np.complex128)
    with pytest.raises(ValueError, match='not positive semidefinite'):
        cirq.validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_valid_s2_6():
    dm = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    cirq.validate_density_matrix(dm, qid_shape=(2,), dtype=np.complex128)

# === Segment 3 ===
import numpy as np
import pytest
import cirq

def test_to_valid_density_matrix_rank2_reshaped_qudits_s3_1():
    qid_shape = (2, 3)
    N = 6
    vec = np.zeros(N, dtype=np.complex128)
    vec[0] = 1.0
    dm_flat = np.outer(vec, np.conj(vec))
    dm_tensor = dm_flat.reshape(qid_shape * 2)
    result = cirq.to_valid_density_matrix(dm_tensor, qid_shape=qid_shape)
    assert result.shape == (N, N)
    np.testing.assert_allclose(result, dm_flat)

def test_to_valid_density_matrix_rank2_matrix_s3_2():
    dm = np.zeros((4, 4), dtype=np.complex128)
    dm[0, 0] = 1.0
    result = cirq.to_valid_density_matrix(dm, num_qubits=2)
    assert result.shape == (4, 4)
    np.testing.assert_allclose(result, dm)

def test_to_valid_density_matrix_state_vector_s3_3():
    result = cirq.to_valid_density_matrix(0, num_qubits=1)
    expected = np.zeros((2, 2), dtype=np.complex128)
    expected[0, 0] = 1.0
    np.testing.assert_allclose(result, expected)

def test_to_valid_density_matrix_ndarray_state_vector_s3_4():
    sv = np.array([1.0, 0.0], dtype=np.complex128)
    result = cirq.to_valid_density_matrix(sv, num_qubits=1)
    expected = np.outer(sv, np.conj(sv))
    np.testing.assert_allclose(result, expected)

# === Segment 4 ===
import numpy as np
import pytest
import cirq

def test_density_matrix_from_state_vector_partial_indices_s4_1():
    state_vector = np.array([1, 0, 0, 0], dtype=np.complex64)
    rho = cirq.density_matrix_from_state_vector(state_vector, indices=[0])
    np.testing.assert_allclose(rho, np.array([[1, 0], [0, 0]], dtype=np.complex64))

def test_density_matrix_from_state_vector_partial_indices_qudits_s4_2():
    state_vector = np.array([0, 0, 1, 0, 0, 0], dtype=np.complex64)
    rho = cirq.density_matrix_from_state_vector(state_vector, indices=[0], qid_shape=(2, 3))
    np.testing.assert_allclose(rho, np.array([[1, 0], [0, 0]], dtype=np.complex64))

def test_density_matrix_from_state_vector_all_indices_s4_3():
    state_vector = np.array([1, 0, 0, 0], dtype=np.complex64)
    rho = cirq.density_matrix_from_state_vector(state_vector, indices=[0, 1])
    np.testing.assert_allclose(rho, np.outer(state_vector, np.conj(state_vector)))

def test_density_matrix_from_state_vector_invalid_indices_s4_4():
    state_vector = np.array([1, 0, 0, 0], dtype=np.complex64)
    with pytest.raises(IndexError):
        cirq.density_matrix_from_state_vector(state_vector, indices=[2])

# === Segment 5 ===
import numpy as np
import pytest
import cirq

def test_validate_invalid_shape_raises_value_error_s5_1():
    """Covers lines 181-186: neither state vector/tensor nor density matrix."""
    data = np.zeros((3, 5), dtype=np.complex64)
    with pytest.raises(ValueError, match='Invalid quantum state'):
        cirq.QuantumState(data, qid_shape=(2, 2))

def test_validate_invalid_shape_message_contents_s5_2():
    """Verify the error message reports the offending shapes."""
    data = np.zeros((3, 5), dtype=np.complex64)
    with pytest.raises(ValueError) as exc_info:
        cirq.QuantumState(data, qid_shape=(2, 2))
    msg = str(exc_info.value)
    assert 'Invalid quantum state' in msg
    assert str(data.shape) in msg
    assert str((2, 2)) in msg

def test_validate_density_matrix_branch_s5_3():
    """Covers line 181-182: valid density matrix path."""
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex64)
    state = cirq.QuantumState(rho, qid_shape=(2,))
    state.validate()
    assert state._is_density_matrix()

# === Segment 6 ===
import numpy as np
import pytest
import cirq

def test_validate_normalized_state_vector_invalid_dtype_s6_1():
    state_vector = np.array([1.0, 0.0], dtype=np.complex64)
    with pytest.raises(ValueError, match='invalid dtype'):
        cirq.qis.states.validate_normalized_state_vector(state_vector, qid_shape=(2,), dtype=np.complex128)

def test_validate_normalized_state_vector_incorrect_size_s6_2():
    state_vector = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    with pytest.raises(ValueError, match='incorrect size'):
        cirq.qis.states.validate_normalized_state_vector(state_vector, qid_shape=(2,))

def test_validate_normalized_state_vector_not_normalized_s6_3():
    state_vector = np.array([1.0, 1.0], dtype=np.complex128)
    with pytest.raises(ValueError, match='not normalized'):
        cirq.qis.states.validate_normalized_state_vector(state_vector, qid_shape=(2,))

def test_validate_normalized_state_vector_valid_s6_4():
    state_vector = np.array([1.0, 0.0], dtype=np.complex128)
    assert cirq.qis.states.validate_normalized_state_vector(state_vector, qid_shape=(2,), dtype=np.complex128) is None

# === Segment 7 ===
import numpy as np
import pytest
import cirq

def test_quantum_state_infers_qid_shape_when_none_s7_1():
    data = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex64)
    state = cirq.QuantumState(data, qid_shape=None)
    assert state.qid_shape == (2, 2)
    assert state._dim == 4
    np.testing.assert_allclose(state.data, data)

def test_quantum_state_validate_false_skips_validation_s7_2():
    data = np.array([1.0, 1.0], dtype=np.complex64)
    state = cirq.QuantumState(data, qid_shape=(2,), validate=False)
    assert state.qid_shape == (2,)
    assert state._dim == 2
    np.testing.assert_allclose(state.data, data)

def test_quantum_state_validate_true_raises_on_invalid_s7_3():
    data = np.array([1.0, 1.0], dtype=np.complex64)
    with pytest.raises(ValueError):
        cirq.QuantumState(data, qid_shape=(2,), validate=True)

# === Segment 8 ===
import numpy as np
import pytest
import cirq

def test_density_matrix_non_square_raises_s8_1():
    state = np.ones((2, 3), dtype=np.complex64)
    with pytest.raises(ValueError, match='square matrix'):
        cirq.density_matrix(state)

def test_density_matrix_non_2d_raises_s8_2():
    state = np.ones((2, 2, 2), dtype=np.complex64)
    with pytest.raises(ValueError, match='square matrix'):
        cirq.density_matrix(state)

def test_density_matrix_infers_qid_shape_s8_3():
    state = np.zeros((4, 4), dtype=np.complex64)
    state[0, 0] = 1
    qstate = cirq.density_matrix(state)
    assert qstate.qid_shape == (2, 2)
    np.testing.assert_allclose(qstate.data, state)

def test_density_matrix_explicit_qid_shape_s8_4():
    state = np.zeros((4, 4), dtype=np.complex64)
    state[0, 0] = 1
    qstate = cirq.density_matrix(state, qid_shape=(4,))
    assert qstate.qid_shape == (4,)
    np.testing.assert_allclose(qstate.data, state)

def test_density_matrix_copy_s8_5():
    state = np.zeros((2, 2), dtype=np.complex64)
    state[0, 0] = 1
    qstate = cirq.density_matrix(state, copy=True)
    assert qstate.data is not state
    np.testing.assert_allclose(qstate.data, state)

# === Segment 9 ===
import numpy as np
import pytest
import cirq

def test_validate_qid_shape_raises_on_size_mismatch_s9_1():
    state_vector = np.zeros(4, dtype=np.complex64)
    with pytest.raises(ValueError, match='is not a power of two or is not a product'):
        cirq.qis.states.validate_qid_shape(state_vector, (2, 3))

def test_validate_qid_shape_raises_on_non_power_of_two_s9_2():
    state_vector = np.zeros(3, dtype=np.complex64)
    with pytest.raises(ValueError, match='is not a power of two or is not a product'):
        cirq.qis.states.validate_qid_shape(state_vector, None)

def test_validate_qid_shape_returns_shape_s9_3():
    state_vector = np.zeros(8, dtype=np.complex64)
    assert cirq.qis.states.validate_qid_shape(state_vector, (2, 2, 2)) == (2, 2, 2)
    assert cirq.qis.states.validate_qid_shape(state_vector, None) == (2, 2, 2)

# === Segment 10 ===
import pytest
import cirq

def test_validate_indices_negative_raises_s10_1():
    with pytest.raises(IndexError, match='Negative index in indices'):
        cirq.qis.states.validate_indices(3, [-1, 0, 1])

def test_validate_indices_negative_only_raises_s10_2():
    with pytest.raises(IndexError, match='Negative index in indices'):
        cirq.qis.states.validate_indices(5, [-2])

def test_validate_indices_out_of_range_raises_s10_3():
    with pytest.raises(IndexError, match='Out of range indices'):
        cirq.qis.states.validate_indices(2, [0, 2])

def test_validate_indices_valid_passes_s10_4():
    assert cirq.qis.states.validate_indices(3, [0, 1, 2]) is None
    assert cirq.qis.states.validate_indices(3, []) is None

# === Segment 11 ===
import numpy as np
import pytest
import cirq

def test_one_hot_index_none_int_shape_s11_1():
    result = cirq.one_hot(shape=5, dtype=np.complex64)
    assert result.shape == (5,)
    assert result[0] == 1
    assert np.sum(result) == 1

def test_one_hot_index_none_sequence_shape_s11_2():
    result = cirq.one_hot(shape=(2, 3), dtype=np.complex64)
    assert result.shape == (2, 3)
    assert result[0, 0] == 1
    assert np.sum(result) == 1

def test_one_hot_index_none_sequence_shape_3d_s11_3():
    result = cirq.one_hot(shape=(2, 3, 4), dtype=np.float64)
    assert result.shape == (2, 3, 4)
    assert result[0, 0, 0] == 1
    assert np.sum(result) == 1

# === Segment 12 ===
import numpy as np
import pytest
import cirq

def test_state_vector_or_density_matrix_returns_state_vector_s12_1():
    """Covers lines 152-154: state_vector() is not None, so it is returned."""
    state_vector = np.array([1, 0], dtype=np.complex64)
    state = cirq.QuantumState(state_vector, qid_shape=(2,))
    result = state.state_vector_or_density_matrix()
    np.testing.assert_allclose(result, state_vector)
    assert result.shape == (2,)
    assert state.state_vector() is not None

def test_state_vector_or_density_matrix_returns_density_matrix_s12_2():
    """Covers line 155: state_vector() is None, so self.data is returned."""
    density_matrix = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    state = cirq.QuantumState(density_matrix, qid_shape=(2,))
    assert state.state_vector() is None
    assert state._is_density_matrix()
    result = state.state_vector_or_density_matrix()
    np.testing.assert_allclose(result, density_matrix)
    assert result is state.data

def test_state_vector_or_density_matrix_state_tensor_returns_vector_s12_3():
    """Covers lines 152-154 for a state tensor (non-density-matrix) input."""
    state_tensor = np.zeros((2, 2), dtype=np.complex64)
    state_tensor[0, 0] = 1
    state = cirq.QuantumState(state_tensor, qid_shape=(2, 2))
    assert state.state_vector() is not None
    result = state.state_vector_or_density_matrix()
    np.testing.assert_allclose(result, state.state_vector())
    assert result.shape == (4,)

# === Segment 13 ===
import numpy as np
import pytest
import cirq

def test_bloch_vector_from_state_vector_zero_state_s13_1():
    state = np.array([1, 0], dtype=np.complex64)
    result = cirq.bloch_vector_from_state_vector(state, 0)
    np.testing.assert_allclose(result, [0, 0, 1], atol=1e-06)
    assert result.dtype == np.float32

def test_bloch_vector_from_state_vector_one_state_s13_2():
    state = np.array([0, 1], dtype=np.complex64)
    result = cirq.bloch_vector_from_state_vector(state, 0)
    np.testing.assert_allclose(result, [0, 0, -1], atol=1e-06)

def test_bloch_vector_from_state_vector_plus_state_s13_3():
    state = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
    result = cirq.bloch_vector_from_state_vector(state, 0)
    np.testing.assert_allclose(result, [1, 0, 0], atol=1e-06)

def test_bloch_vector_from_state_vector_plus_i_state_s13_4():
    state = np.array([1, 1j], dtype=np.complex64) / np.sqrt(2)
    result = cirq.bloch_vector_from_state_vector(state, 0)
    np.testing.assert_allclose(result, [0, 1, 0], atol=1e-06)

def test_bloch_vector_from_state_vector_minus_i_state_s13_5():
    state = np.array([1, -1j], dtype=np.complex64) / np.sqrt(2)
    result = cirq.bloch_vector_from_state_vector(state, 0)
    np.testing.assert_allclose(result, [0, -1, 0], atol=1e-06)

def test_bloch_vector_from_state_vector_second_qubit_s13_6():
    state = np.array([0, 1, 0, 0], dtype=np.complex64)
    result = cirq.bloch_vector_from_state_vector(state, 1)
    np.testing.assert_allclose(result, [0, 0, -1], atol=1e-06)

def test_bloch_vector_from_state_vector_with_qid_shape_s13_7():
    state = np.array([1, 0], dtype=np.complex64)
    result = cirq.bloch_vector_from_state_vector(state, 0, qid_shape=(2,))
    np.testing.assert_allclose(result, [0, 0, 1], atol=1e-06)

def test_bloch_vector_from_state_vector_entangled_qubit_s13_8():
    state = np.array([1, 0, 0, 1], dtype=np.complex64) / np.sqrt(2)
    result0 = cirq.bloch_vector_from_state_vector(state, 0)
    result1 = cirq.bloch_vector_from_state_vector(state, 1)
    np.testing.assert_allclose(result0, [0, 0, 0], atol=1e-06)
    np.testing.assert_allclose(result1, [0, 0, 0], atol=1e-06)

def test_bloch_vector_from_state_vector_invalid_size_raises_s13_9():
    state = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError):
        cirq.bloch_vector_from_state_vector(state, 0)

def test_bloch_vector_from_state_vector_index_out_of_range_raises_s13_10():
    state = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(IndexError):
        cirq.bloch_vector_from_state_vector(state, 1)

# === Segment 14 ===
import numpy as np
import pytest
import cirq

def test_state_tensor_returns_none_for_density_matrix_s14_1():
    """Covers lines 130-131: density matrix branch returns None."""
    dm = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex64)
    state = cirq.QuantumState(dm, qid_shape=(2,))
    assert state._is_density_matrix()
    assert state.state_tensor() is None

def test_state_tensor_reshapes_pure_state_s14_2():
    """Covers lines 130 and 132: pure state branch reshapes data."""
    data = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex64)
    state = cirq.QuantumState(data, qid_shape=(2, 2))
    assert not state._is_density_matrix()
    tensor = state.state_tensor()
    assert tensor is not None
    assert tensor.shape == (2, 2)
    np.testing.assert_allclose(tensor, data.reshape(2, 2))
    np.testing.assert_allclose(tensor.reshape(-1), data)

def test_state_tensor_qudit_pure_state_s14_3():
    """Covers line 132 with a non-qubit qid shape."""
    data = np.zeros(3, dtype=np.complex64)
    data[0] = 1.0
    state = cirq.QuantumState(data, qid_shape=(3,))
    assert not state._is_density_matrix()
    tensor = state.state_tensor()
    assert tensor is not None
    assert tensor.shape == (3,)
    np.testing.assert_allclose(tensor, data)

# === Segment 15 ===
import numpy as np
import pytest
import cirq

def test_eye_tensor_basic_s15_1():
    result = cirq.eye_tensor((2, 2), dtype=np.complex64)
    assert result.shape == (2, 2, 2, 2)
    assert result.dtype == np.complex64
    expected = np.eye(4, dtype=np.complex64).reshape((2, 2, 2, 2))
    np.testing.assert_array_equal(result, expected)

def test_eye_tensor_three_qubit_s15_2():
    result = cirq.eye_tensor((2, 2, 2), dtype=np.float64)
    assert result.shape == (2, 2, 2, 2, 2, 2)
    assert result.dtype == np.float64
    expected = np.eye(8, dtype=np.float64).reshape((2, 2, 2, 2, 2, 2))
    np.testing.assert_array_equal(result, expected)

def test_eye_tensor_qutrit_s15_3():
    result = cirq.eye_tensor((3,), dtype=np.complex128)
    assert result.shape == (3, 3)
    assert result.dtype == np.complex128
    np.testing.assert_array_equal(result, np.eye(3, dtype=np.complex128))

def test_eye_tensor_empty_shape_s15_4():
    result = cirq.eye_tensor((), dtype=np.float32)
    assert result.shape == ()
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, np.eye(1, dtype=np.float32).reshape(()))

def test_eye_tensor_identity_property_s15_5():
    result = cirq.eye_tensor((2, 3), dtype=np.complex128)
    assert result.shape == (2, 3, 2, 3)
    flat = result.reshape(6, 6)
    np.testing.assert_array_equal(flat, np.eye(6, dtype=np.complex128))

# === Segment 16 ===
import numpy as np
import pytest
import cirq

def test_quantum_state_dtype_property_s16_1():
    """Test that QuantumState.dtype returns the dtype of the underlying data."""
    data = np.array([1.0, 0.0], dtype=np.complex64)
    state = cirq.QuantumState(data, qid_shape=(2,), validate=False)
    assert state.dtype == np.dtype(np.complex64)
    assert state.dtype == data.dtype

def test_quantum_state_dtype_property_float64_s16_2():
    """Test dtype property with a float64 array."""
    data = np.array([1.0, 0.0], dtype=np.float64)
    state = cirq.QuantumState(data, qid_shape=(2,), validate=False)
    assert state.dtype == np.dtype(np.float64)
    assert state.dtype == data.dtype

def test_quantum_state_dtype_property_complex128_s16_3():
    """Test dtype property with a complex128 array."""
    data = np.array([1.0, 0.0], dtype=np.complex128)
    state = cirq.QuantumState(data, qid_shape=(2,), validate=False)
    assert state.dtype == np.dtype(np.complex128)
    assert state.dtype == data.dtype

# === Segment 17 ===
import numpy as np
import pytest
import cirq
from cirq.qis.states import _potential_qid_shapes, _QidShapeSet

def test_potential_qid_shapes_quantum_state_s17_1():
    qid_shape = (2, 3)
    data = np.zeros(6, dtype=np.complex64)
    data[0] = 1.0
    state = cirq.QuantumState(data, qid_shape=qid_shape)
    result = _potential_qid_shapes(state)
    assert isinstance(result, _QidShapeSet)
    assert result.explicit_qid_shapes == {qid_shape}
    assert result.unfactorized_total_dimension is None
    assert result.min_qudit_dimensions is None

def test_potential_qid_shapes_product_state_s17_2():
    q0, q1, q2 = cirq.LineQubit.range(3)
    product_state = cirq.KET_ZERO(q0) * cirq.KET_ONE(q1) * cirq.KET_PLUS(q2)
    assert isinstance(product_state, cirq.ProductState)
    result = _potential_qid_shapes(product_state)
    assert isinstance(result, _QidShapeSet)
    assert result.explicit_qid_shapes == {(2, 2, 2)}
    assert result.unfactorized_total_dimension is None
    assert result.min_qudit_dimensions is None

def test_potential_qid_shapes_sequence_conversion_s17_3():
    seq = [0.0, 1.0, 0.0, 0.0]
    result = _potential_qid_shapes(seq)
    assert isinstance(result, _QidShapeSet)
    assert result.unfactorized_total_dimension == 4
    assert result.min_qudit_dimensions is None
    assert result.explicit_qid_shapes == set()

def test_potential_qid_shapes_1d_integer_dtype_s17_4():
    state = np.array([0, 1, 2], dtype=np.int64)
    result = _potential_qid_shapes(state)
    assert isinstance(result, _QidShapeSet)
    assert result.unfactorized_total_dimension == 3
    assert result.min_qudit_dimensions == (1, 2, 3)
    assert result.explicit_qid_shapes == set()

def test_potential_qid_shapes_1d_bool_dtype_s17_5():
    state = np.array([True, False, True], dtype=bool)
    result = _potential_qid_shapes(state)
    assert result.unfactorized_total_dimension == 3
    assert result.min_qudit_dimensions == (2, 1, 2)

def test_potential_qid_shapes_1d_float_dtype_no_min_dims_s17_6():
    state = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    result = _potential_qid_shapes(state)
    assert result.unfactorized_total_dimension == 3
    assert result.min_qudit_dimensions is None

def test_potential_qid_shapes_2d_s17_7():
    state = np.zeros((2, 2), dtype=np.complex64)
    state[0, 0] = 1.0
    result = _potential_qid_shapes(state)
    assert isinstance(result, _QidShapeSet)
    assert result.explicit_qid_shapes == {(2, 2)}
    assert result.unfactorized_total_dimension == 2
    assert result.min_qudit_dimensions is None

def test_potential_qid_shapes_2d_non_square_s17_8():
    state = np.zeros((2, 3), dtype=np.complex64)
    result = _potential_qid_shapes(state)
    assert result.explicit_qid_shapes == {(2, 3)}
    assert result.unfactorized_total_dimension == 2

def test_potential_qid_shapes_3d_s17_9():
    state = np.zeros((2, 2, 2), dtype=np.complex64)
    state[0, 0, 0] = 1.0
    result = _potential_qid_shapes(state)
    assert isinstance(result, _QidShapeSet)
    assert result.explicit_qid_shapes == {(2, 2, 2)}
    assert result.unfactorized_total_dimension is None
    assert result.min_qudit_dimensions is None

def test_potential_qid_shapes_4d_s17_10():
    state = np.zeros((2, 2, 2, 2), dtype=np.complex64)
    result = _potential_qid_shapes(state)
    assert result.explicit_qid_shapes == {(2, 2, 2, 2)}
    assert result.unfactorized_total_dimension is None
    assert result.min_qudit_dimensions is None

# === Segment 18 ===
import cirq.qis.states as states

def test_intersection_subset_all_branches_s18_1():
    a = states._QidShapeSet(explicit_qid_shapes={(2, 2), (3, 3)}, unfactorized_total_dimension=4, min_qudit_dimensions=(2, 2))
    b = states._QidShapeSet(explicit_qid_shapes={(2, 2), (4, 4)}, unfactorized_total_dimension=4, min_qudit_dimensions=(2, 3))
    result = a.intersection_subset(b)
    assert result.explicit_qid_shapes == {(2, 2), (3, 3), (4, 4)}
    assert result.unfactorized_total_dimension == 4
    assert result.min_qudit_dimensions == (2, 3)

def test_intersection_subset_unfactorized_mismatch_s18_2():
    a = states._QidShapeSet(unfactorized_total_dimension=4)
    b = states._QidShapeSet(unfactorized_total_dimension=6)
    result = a.intersection_subset(b)
    assert result.explicit_qid_shapes == set()
    assert result.unfactorized_total_dimension is None
    assert result.min_qudit_dimensions is None

def test_intersection_subset_min_qudit_length_mismatch_s18_3():
    a = states._QidShapeSet(min_qudit_dimensions=(2, 2))
    b = states._QidShapeSet(min_qudit_dimensions=(2, 2, 2))
    result = a.intersection_subset(b)
    assert result.min_qudit_dimensions is None

def test_intersection_subset_empty_self_explicit_s18_4():
    a = states._QidShapeSet()
    b = states._QidShapeSet(explicit_qid_shapes={(2, 2)}, unfactorized_total_dimension=4, min_qudit_dimensions=(2, 2))
    result = a.intersection_subset(b)
    assert result.explicit_qid_shapes == set()
    assert result.unfactorized_total_dimension is None
    assert result.min_qudit_dimensions is None

def test_intersection_subset_other_empty_explicit_s18_5():
    a = states._QidShapeSet(explicit_qid_shapes={(2, 2)}, unfactorized_total_dimension=4, min_qudit_dimensions=(2, 2))
    b = states._QidShapeSet()
    result = a.intersection_subset(b)
    assert result.explicit_qid_shapes == set()
    assert result.unfactorized_total_dimension is None
    assert result.min_qudit_dimensions is None

# === Segment 19 ===
import numpy as np
import pytest
import cirq
from cirq.qis.states import _qudit_values_to_state_tensor, DEFAULT_COMPLEX_DTYPE

def test_qudit_values_to_state_tensor_default_dtype_s19_1():
    state_vector = np.array([0, 1, 2], dtype=np.int64)
    qid_shape = (2, 3, 4)
    result = _qudit_values_to_state_tensor(state_vector=state_vector, qid_shape=qid_shape, dtype=None)
    assert result.shape == qid_shape
    assert result.dtype == DEFAULT_COMPLEX_DTYPE
    assert result[0, 1, 2] == 1
    assert np.sum(result) == 1

def test_qudit_values_to_state_tensor_explicit_dtype_s19_2():
    state_vector = np.array([1, 0], dtype=np.int32)
    qid_shape = (2, 2)
    result = _qudit_values_to_state_tensor(state_vector=state_vector, qid_shape=qid_shape, dtype=np.complex64)
    assert result.shape == qid_shape
    assert result.dtype == np.complex64
    assert result[1, 0] == 1
    assert np.sum(result) == 1

def test_qudit_values_to_state_tensor_bool_dtype_s19_3():
    state_vector = np.array([True, False], dtype=bool)
    qid_shape = (2, 2)
    result = _qudit_values_to_state_tensor(state_vector=state_vector, qid_shape=qid_shape, dtype=None)
    assert result.shape == qid_shape
    assert result[1, 0] == 1
    assert np.sum(result) == 1

def test_qudit_values_to_state_tensor_out_of_bounds_high_s19_4():
    state_vector = np.array([0, 5], dtype=np.int64)
    qid_shape = (2, 3)
    with pytest.raises(ValueError, match='out of bounds'):
        _qudit_values_to_state_tensor(state_vector=state_vector, qid_shape=qid_shape, dtype=None)

def test_qudit_values_to_state_tensor_out_of_bounds_negative_s19_5():
    state_vector = np.array([-1, 0], dtype=np.int64)
    qid_shape = (2, 3)
    with pytest.raises(ValueError, match='out of bounds'):
        _qudit_values_to_state_tensor(state_vector=state_vector, qid_shape=qid_shape, dtype=None)

def test_qudit_values_to_state_tensor_bad_dtype_s19_6():
    state_vector = np.array([0.0, 1.0], dtype=np.float64)
    qid_shape = (2, 2)
    with pytest.raises(ValueError, match='Expected a bool or int entry'):
        _qudit_values_to_state_tensor(state_vector=state_vector, qid_shape=qid_shape, dtype=None)

# === Segment 20 ===
import pytest
import cirq

def test_qid_shape_from_args_both_none_raises_s20_1():
    with pytest.raises(ValueError, match='Both were None'):
        cirq.qis.states._qid_shape_from_args(num_qubits=None, qid_shape=None)

def test_qid_shape_from_args_both_provided_matching_s20_2():
    result = cirq.qis.states._qid_shape_from_args(num_qubits=3, qid_shape=(2, 3, 4))
    assert result == (2, 3, 4)

def test_qid_shape_from_args_both_provided_mismatch_raises_s20_3():
    with pytest.raises(ValueError, match='num_qubits != len\\(qid_shape\\)'):
        cirq.qis.states._qid_shape_from_args(num_qubits=2, qid_shape=(2, 3, 4))

# === Segment 21 ===
import pytest
import cirq.qis.states as states

def test_raise_value_error_if_ambiguous_min_qudit_dimensions_s21_1():
    """Line 525: min_qudit_dimensions is not None -> raise ValueError."""
    qid_shape_set = states._QidShapeSet(min_qudit_dimensions=(2, 3))
    with pytest.raises(ValueError, match='Qid shape is ambiguous'):
        qid_shape_set._raise_value_error_if_ambiguous()
    with pytest.raises(ValueError, match='Qid shape is ambiguous'):
        qid_shape_set.infer_qid_shape()

def test_raise_value_error_if_ambiguous_multiple_explicit_shapes_s21_2():
    """Line 532: more than one explicit qid shape -> raise ValueError."""
    qid_shape_set = states._QidShapeSet(explicit_qid_shapes={(2, 2), (3, 3)})
    assert len(qid_shape_set.explicit_qid_shapes) > 1
    with pytest.raises(ValueError, match='Qid shape is ambiguous'):
        qid_shape_set._raise_value_error_if_ambiguous()
    with pytest.raises(ValueError, match='Qid shape is ambiguous'):
        qid_shape_set.infer_qid_shape()

def test_raise_value_error_if_ambiguous_explicit_and_unfactorized_s21_3():
    """Lines 536-537: explicit shape plus unfactorized dimension -> raise ValueError."""
    qid_shape_set = states._QidShapeSet(explicit_qid_shapes={(2, 2)}, unfactorized_total_dimension=4)
    assert qid_shape_set.explicit_qid_shapes
    assert qid_shape_set.unfactorized_total_dimension is not None
    with pytest.raises(ValueError, match='Qid shape is ambiguous'):
        qid_shape_set._raise_value_error_if_ambiguous()
    with pytest.raises(ValueError, match='Qid shape is ambiguous'):
        qid_shape_set.infer_qid_shape()

def test_raise_value_error_if_ambiguous_not_ambiguous_s21_4():
    """Sanity check: unambiguous sets do not raise."""
    states._QidShapeSet(explicit_qid_shapes={(2, 2)})._raise_value_error_if_ambiguous()
    states._QidShapeSet(unfactorized_total_dimension=4)._raise_value_error_if_ambiguous()
    states._QidShapeSet()._raise_value_error_if_ambiguous()

# === Segment 22 ===
import pytest
import cirq.qis.states as states

def test_infer_qid_shape_returns_none_when_empty_s22_1():
    """Covers lines 548-549: no unfactorized dimension and empty explicit set."""
    qid_shape_set = states._QidShapeSet()
    assert qid_shape_set.unfactorized_total_dimension is None
    assert len(qid_shape_set.explicit_qid_shapes) == 0
    assert qid_shape_set.infer_qid_shape() is None

def test_infer_qid_shape_pops_single_explicit_shape_s22_2():
    """Covers lines 548 and 550: single explicit shape is popped and returned."""
    qid_shape_set = states._QidShapeSet(explicit_qid_shapes={(2, 3)})
    assert qid_shape_set.unfactorized_total_dimension is None
    assert len(qid_shape_set.explicit_qid_shapes) == 1
    result = qid_shape_set.infer_qid_shape()
    assert result == (2, 3)
    assert len(qid_shape_set.explicit_qid_shapes) == 0
    assert qid_shape_set.infer_qid_shape() is None

def test_infer_qid_shape_ambiguous_raises_before_missing_lines_s22_3():
    """Ensures the ambiguity guard runs before lines 548-550 when applicable."""
    qid_shape_set = states._QidShapeSet(explicit_qid_shapes={(2,), (3,)})
    with pytest.raises(ValueError, match='ambiguous'):
        qid_shape_set.infer_qid_shape()
    assert qid_shape_set.explicit_qid_shapes == {(2,), (3,)}
