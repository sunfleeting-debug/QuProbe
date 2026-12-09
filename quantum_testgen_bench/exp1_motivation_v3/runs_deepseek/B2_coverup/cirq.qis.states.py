# === Segment 0 ===
import numpy as np
import pytest
import cirq

def test_dirac_notation_basic_qubits_s0_1():
    state = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex64)
    result = cirq.dirac_notation(state)
    assert result == '0.71|0⟩ + 0.71|1⟩'

def test_dirac_notation_explicit_qid_shape_s0_2():
    state = np.array([1, 0, 0, 0], dtype=np.complex64)
    result = cirq.dirac_notation(state, qid_shape=(2, 2))
    assert result == '|00⟩'

def test_dirac_notation_shape_mismatch_s0_3():
    state = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='state_vector has incorrect size'):
        cirq.dirac_notation(state, qid_shape=(2, 2))

def test_dirac_notation_qutrit_digit_separator_s0_4():
    state = np.zeros(10, dtype=np.complex64)
    state[0] = 1
    result = cirq.dirac_notation(state, qid_shape=(10,))
    assert result == '|0⟩'

def test_dirac_notation_imaginary_only_s0_5():
    state = np.array([1j, 0], dtype=np.complex64)
    result = cirq.dirac_notation(state)
    assert result == '1j|0⟩'

def test_dirac_notation_real_only_s0_6():
    state = np.array([0.5, 0], dtype=np.complex64)
    result = cirq.dirac_notation(state)
    assert result == '0.5|0⟩'

def test_dirac_notation_zero_state_s0_7():
    state = np.array([0, 0], dtype=np.complex64)
    result = cirq.dirac_notation(state)
    assert result == '0'

def test_dirac_notation_negative_phase_s0_8():
    state = np.array([1 / np.sqrt(2), -1 / np.sqrt(2)], dtype=np.complex64)
    result = cirq.dirac_notation(state)
    assert result == '0.71|0⟩ - 0.71|1⟩'

def test_dirac_notation_one_amplitude_s0_9():
    state = np.array([1, 0], dtype=np.complex64)
    result = cirq.dirac_notation(state)
    assert result == '|0⟩'

def test_dirac_notation_decimals_s0_10():
    state = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex64)
    result = cirq.dirac_notation(state, decimals=3)
    assert result == '0.707|0⟩ + 0.707|1⟩'

def test_dirac_notation_qutrit_s0_11():
    state = np.zeros(3, dtype=np.complex64)
    state[1] = 1
    result = cirq.dirac_notation(state, qid_shape=(3,))
    assert result == '|1⟩'

def test_dirac_notation_multi_qudit_s0_12():
    state = np.zeros(4, dtype=np.complex64)
    state[3] = 1
    result = cirq.dirac_notation(state, qid_shape=(2, 2))
    assert result == '|11⟩'

def test_dirac_notation_complex_mixed_s0_13():
    state = np.array([0.5 + 0.5j, 0.5 - 0.5j], dtype=np.complex64)
    result = cirq.dirac_notation(state)
    assert result == '(0.5+0.5j)|0⟩ + (0.5-0.5j)|1⟩'

def test_dirac_notation_cleanup_s0_14():
    assert True

# === Segment 1 ===
import numpy as np
import pytest
import cirq

def test_density_matrix_from_state_vector_full_s1_1():
    sv = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex64)
    rho = cirq.density_matrix_from_state_vector(sv)
    expected = np.outer(sv, np.conj(sv))
    np.testing.assert_allclose(rho, expected)
    np.testing.assert_allclose(rho, np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex64))

def test_density_matrix_from_state_vector_subset_s1_2():
    sv = np.array([1, 0, 0, 0], dtype=np.complex64)
    rho = cirq.density_matrix_from_state_vector(sv, indices=[0])
    np.testing.assert_allclose(rho, np.array([[1, 0], [0, 0]], dtype=np.complex64))
    sv = np.array([1, 0, 0, 1], dtype=np.complex64) / np.sqrt(2)
    rho = cirq.density_matrix_from_state_vector(sv, indices=[0])
    np.testing.assert_allclose(rho, np.array([[0.5, 0], [0, 0.5]], dtype=np.complex64))
    rho = cirq.density_matrix_from_state_vector(sv, indices=[1])
    np.testing.assert_allclose(rho, np.array([[0.5, 0], [0, 0.5]], dtype=np.complex64))

def test_density_matrix_from_state_vector_qid_shape_s1_3():
    sv = np.array([1, 0, 0, 0, 0, 0], dtype=np.complex64)
    rho = cirq.density_matrix_from_state_vector(sv, qid_shape=(2, 3))
    np.testing.assert_allclose(rho, np.outer(sv, np.conj(sv)))
    rho = cirq.density_matrix_from_state_vector(sv, indices=[0], qid_shape=(2, 3))
    np.testing.assert_allclose(rho, np.array([[1, 0], [0, 0]], dtype=np.complex64))

def test_density_matrix_from_state_vector_invalid_indices_s1_4():
    sv = np.array([1, 0, 0, 0], dtype=np.complex64)
    with pytest.raises(IndexError):
        cirq.density_matrix_from_state_vector(sv, indices=[2])

def test_density_matrix_from_state_vector_invalid_shape_s1_5():
    sv = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError):
        cirq.density_matrix_from_state_vector(sv)

# === Segment 2 ===
import numpy as np
import pytest
from cirq.qis.states import validate_density_matrix

def test_validate_density_matrix_dtype_mismatch_s2_1():
    dm = np.eye(2, dtype=np.complex64)
    with pytest.raises(ValueError, match='Incorrect dtype for density matrix'):
        validate_density_matrix(dm, qid_shape=(2,), dtype=np.complex128)

def test_validate_density_matrix_shape_mismatch_s2_2():
    dm = np.eye(3, dtype=np.complex128)
    with pytest.raises(ValueError, match='Incorrect shape for density matrix'):
        validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_not_hermitian_s2_3():
    dm = np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match='The density matrix is not Hermitian'):
        validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_bad_trace_s2_4():
    dm = np.eye(2, dtype=np.complex128) * 2.0
    with pytest.raises(ValueError, match='Density matrix does not have trace 1'):
        validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_not_positive_semidefinite_s2_5():
    dm = np.array([[1.5, 0.0], [0.0, -0.5]], dtype=np.complex128)
    with pytest.raises(ValueError, match='The density matrix is not positive semidefinite'):
        validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_valid_s2_6():
    dm = np.eye(2, dtype=np.complex128) / 2.0
    validate_density_matrix(dm, qid_shape=(2,))

# === Segment 3 ===
import numpy as np
import pytest
import cirq

def test_to_valid_density_matrix_from_ndarray_matrix_s3_1():
    m = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex64)
    out = cirq.to_valid_density_matrix(m, num_qubits=1)
    np.testing.assert_allclose(out, m)
    assert out is m

def test_to_valid_density_matrix_from_ndarray_tensor_reshaped_s3_2():
    tensor = np.zeros((2, 2, 2, 2), dtype=np.complex64)
    tensor[0, 0, 0, 0] = 1.0
    out = cirq.to_valid_density_matrix(tensor, qid_shape=(2, 2))
    assert out.shape == (4, 4)
    np.testing.assert_allclose(out, np.diag([1.0, 0.0, 0.0, 0.0]))

def test_to_valid_density_matrix_from_state_vector_s3_3():
    sv = np.array([1.0, 0.0], dtype=np.complex64)
    out = cirq.to_valid_density_matrix(sv, num_qubits=1)
    np.testing.assert_allclose(out, np.array([[1.0, 0.0], [0.0, 0.0]]))

def test_to_valid_density_matrix_from_int_basis_state_s3_4():
    out = cirq.to_valid_density_matrix(1, num_qubits=1)
    np.testing.assert_allclose(out, np.array([[0.0, 0.0], [0.0, 1.0]]))

def test_to_valid_density_matrix_qid_shape_from_args_s3_5():
    sv = np.array([1.0, 0.0, 0.0], dtype=np.complex64)
    out = cirq.to_valid_density_matrix(sv, qid_shape=(3,))
    assert out.shape == (3, 3)
    np.testing.assert_allclose(out, np.diag([1.0, 0.0, 0.0]))

# === Segment 4 ===
import numpy as np
import pytest
import cirq

def test_validate_density_matrix_branch_s4_1():
    dm = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    state = cirq.QuantumState(dm, qid_shape=(2,), validate=False)
    assert state.data.shape == (2, 2)
    assert state.data.shape != (state._dim,)
    assert state.data.shape != state.qid_shape
    assert state._is_density_matrix()
    state.validate()
    state.validate(dtype=np.complex128, atol=1e-07)

def test_validate_invalid_shape_raises_s4_2():
    bad = np.zeros((2, 3), dtype=np.complex128)
    state = cirq.QuantumState(bad, qid_shape=(2,), validate=False)
    assert state.data.shape == (2, 3)
    assert state.data.shape != (state._dim,)
    assert state.data.shape != state.qid_shape
    assert not state._is_density_matrix()
    with pytest.raises(ValueError, match='Invalid quantum state'):
        state.validate()

def test_validate_state_vector_branch_s4_3():
    sv = np.array([1.0, 0.0], dtype=np.complex128)
    state = cirq.QuantumState(sv, qid_shape=(2,), validate=False)
    assert state.data.shape == (state._dim,)
    state.validate()

def test_validate_state_tensor_branch_s4_4():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1.0
    state = cirq.QuantumState(tensor, qid_shape=(2, 2), validate=False)
    assert state.data.shape == state.qid_shape
    state.validate()

# === Segment 5 ===
import numpy as np
import pytest
import cirq

def test_quantum_state_init_infers_qid_shape_when_none_s5_1():
    data = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex64)
    state = cirq.QuantumState(data, qid_shape=None, validate=False)
    assert state.qid_shape == (2, 2)
    assert state.data is data
    assert state._dim == 4

def test_quantum_state_init_infers_qid_shape_for_qutrit_s5_2():
    data = np.zeros(3, dtype=np.complex64)
    data[0] = 1.0
    state = cirq.QuantumState(data, qid_shape=None, validate=False)
    assert state.qid_shape == (3,)
    assert state._dim == 3

def test_quantum_state_init_explicit_qid_shape_skips_inference_s5_3():
    data = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex64)
    state = cirq.QuantumState(data, qid_shape=(4,), validate=False)
    assert state.qid_shape == (4,)
    assert state._dim == 4

def test_quantum_state_init_infers_and_validates_s5_4():
    data = np.array([1.0, 0.0], dtype=np.complex64)
    state = cirq.QuantumState(data, qid_shape=None, validate=True)
    assert state.qid_shape == (2,)
    assert state._dim == 2

# === Segment 6 ===
import numpy as np
import pytest
from cirq.qis.states import validate_normalized_state_vector

def test_validate_normalized_state_vector_valid_s6_1():
    sv = np.array([1.0, 0.0], dtype=np.complex64)
    validate_normalized_state_vector(sv, qid_shape=(2,), dtype=np.complex64)

def test_validate_normalized_state_vector_invalid_dtype_s6_2():
    sv = np.array([1.0, 0.0], dtype=np.complex64)
    with pytest.raises(ValueError, match='invalid dtype'):
        validate_normalized_state_vector(sv, qid_shape=(2,), dtype=np.complex128)

def test_validate_normalized_state_vector_incorrect_size_s6_3():
    sv = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex64)
    with pytest.raises(ValueError, match='incorrect size'):
        validate_normalized_state_vector(sv, qid_shape=(2,))

def test_validate_normalized_state_vector_not_normalized_s6_4():
    sv = np.array([1.0, 1.0], dtype=np.complex64)
    with pytest.raises(ValueError, match='not normalized'):
        validate_normalized_state_vector(sv, qid_shape=(2,))

# === Segment 7 ===
import numpy as np
import pytest
import cirq

def test_density_matrix_valid_square_no_qid_shape_s7_1():
    mat = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    qs = cirq.density_matrix(mat)
    assert isinstance(qs, cirq.QuantumState)
    assert qs.qid_shape == (2,)
    np.testing.assert_allclose(qs.density_matrix(), mat)
    assert qs.data is mat

def test_density_matrix_valid_square_with_qid_shape_s7_2():
    mat = np.eye(4, dtype=np.complex128) / 4.0
    qs = cirq.density_matrix(mat, qid_shape=(2, 2))
    assert qs.qid_shape == (2, 2)
    np.testing.assert_allclose(qs.density_matrix(), mat)

def test_density_matrix_copy_true_s7_3():
    mat = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    qs = cirq.density_matrix(mat, copy=True)
    assert qs.data is not mat
    np.testing.assert_allclose(qs.data, mat)

def test_density_matrix_non_square_raises_s7_4():
    mat = np.zeros((2, 3), dtype=np.complex128)
    with pytest.raises(ValueError, match='square matrix'):
        cirq.density_matrix(mat)

def test_density_matrix_non_2d_raises_s7_5():
    mat = np.zeros((2,), dtype=np.complex128)
    with pytest.raises(ValueError, match='square matrix'):
        cirq.density_matrix(mat)

def test_density_matrix_validate_false_s7_6():
    mat = np.array([[2.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    qs = cirq.density_matrix(mat, validate=False)
    assert qs.qid_shape == (2,)
    np.testing.assert_allclose(qs.data, mat)

# === Segment 8 ===
import numpy as np
import pytest
from cirq.qis.states import bloch_vector_from_state_vector

def test_bloch_vector_from_state_vector_zero_state_s8_1():
    state = np.array([1, 0], dtype=np.complex64)
    v = bloch_vector_from_state_vector(state, 0)
    assert v.dtype == np.float32
    assert v.shape == (3,)
    np.testing.assert_allclose(v, [0.0, 0.0, 1.0], atol=1e-06)

def test_bloch_vector_from_state_vector_one_state_s8_2():
    state = np.array([0, 1], dtype=np.complex64)
    v = bloch_vector_from_state_vector(state, 0)
    np.testing.assert_allclose(v, [0.0, 0.0, -1.0], atol=1e-06)

def test_bloch_vector_from_state_vector_plus_state_s8_3():
    state = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
    v = bloch_vector_from_state_vector(state, 0)
    np.testing.assert_allclose(v, [1.0, 0.0, 0.0], atol=1e-06)

def test_bloch_vector_from_state_vector_plus_i_state_s8_4():
    state = np.array([1, 1j], dtype=np.complex64) / np.sqrt(2)
    v = bloch_vector_from_state_vector(state, 0)
    np.testing.assert_allclose(v, [0.0, 1.0, 0.0], atol=1e-06)

def test_bloch_vector_from_state_vector_second_qubit_s8_5():
    state = np.array([0, 1, 0, 0], dtype=np.complex64)
    v = bloch_vector_from_state_vector(state, 1)
    np.testing.assert_allclose(v, [0.0, 0.0, -1.0], atol=1e-06)

def test_bloch_vector_from_state_vector_qid_shape_s8_6():
    state = np.array([1, 0, 0], dtype=np.complex64)
    v = bloch_vector_from_state_vector(state, 0, qid_shape=(3,))
    np.testing.assert_allclose(v, [0.0, 0.0, 1.0], atol=1e-06)

def test_bloch_vector_from_state_vector_index_out_of_range_s8_7():
    state = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(IndexError):
        bloch_vector_from_state_vector(state, 1)

def test_bloch_vector_from_state_vector_bad_size_s8_8():
    state = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError):
        bloch_vector_from_state_vector(state, 0)

# === Segment 9 ===
import numpy as np
import pytest
import cirq

def test_density_matrix_from_state_vector_s9_1():
    state_vector = np.array([1, 0], dtype=np.complex64)
    state = cirq.QuantumState(state_vector)
    assert not state._is_density_matrix()
    dm = state.density_matrix()
    np.testing.assert_allclose(dm, np.outer(state_vector, np.conj(state_vector)))
    np.testing.assert_allclose(dm, [[1, 0], [0, 0]])

def test_density_matrix_from_superposition_state_vector_s9_2():
    state_vector = np.array([1, 1j], dtype=np.complex128) / np.sqrt(2)
    state = cirq.QuantumState(state_vector)
    dm = state.density_matrix()
    expected = np.outer(state_vector, np.conj(state_vector))
    np.testing.assert_allclose(dm, expected)
    np.testing.assert_allclose(dm, [[0.5, -0.5j], [0.5j, 0.5]])

def test_density_matrix_returns_data_when_already_density_matrix_s9_3():
    dm_in = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    state = cirq.QuantumState(dm_in, qid_shape=(2,))
    assert state._is_density_matrix()
    dm_out = state.density_matrix()
    assert dm_out is state.data
    np.testing.assert_allclose(dm_out, dm_in)

def test_density_matrix_qutrit_state_vector_s9_4():
    state_vector = np.array([1, 0, 0], dtype=np.complex128)
    state = cirq.QuantumState(state_vector, qid_shape=(3,))
    dm = state.density_matrix()
    np.testing.assert_allclose(dm, np.diag([1, 0, 0]))

# === Segment 10 ===
import numpy as np
import pytest
from cirq.qis.states import one_hot

def test_one_hot_index_none_int_shape_s10_1():
    result = one_hot(shape=3, dtype=np.int64)
    assert result.shape == (3,)
    assert result.dtype == np.int64
    assert result[0] == 1
    assert np.count_nonzero(result) == 1
    assert np.array_equal(result, np.array([1, 0, 0], dtype=np.int64))

def test_one_hot_index_none_sequence_shape_s10_2():
    result = one_hot(shape=(2, 3), dtype=np.float64)
    assert result.shape == (2, 3)
    assert result.dtype == np.float64
    assert result[0, 0] == 1
    assert np.count_nonzero(result) == 1
    expected = np.zeros((2, 3), dtype=np.float64)
    expected[0, 0] = 1
    assert np.array_equal(result, expected)

def test_one_hot_index_none_sequence_shape_1d_s10_3():
    result = one_hot(shape=(4,), dtype=np.int32)
    assert result.shape == (4,)
    assert result[0] == 1
    assert np.count_nonzero(result) == 1

def test_one_hot_explicit_index_int_shape_s10_4():
    result = one_hot(index=2, shape=4, dtype=np.int64)
    assert result.shape == (4,)
    assert result[2] == 1
    assert np.count_nonzero(result) == 1

def test_one_hot_explicit_index_sequence_shape_s10_5():
    result = one_hot(index=(1, 2), shape=(3, 4), dtype=np.float64)
    assert result.shape == (3, 4)
    assert result[1, 2] == 1
    assert np.count_nonzero(result) == 1

def test_one_hot_custom_value_s10_6():
    result = one_hot(index=1, shape=3, value=5, dtype=np.int64)
    assert result[1] == 5
    assert np.count_nonzero(result) == 1

def test_one_hot_index_none_custom_value_s10_7():
    result = one_hot(shape=3, value=7, dtype=np.int64)
    assert result[0] == 7
    assert np.count_nonzero(result) == 1

# === Segment 11 ===
import numpy as np
import pytest
import cirq

def test_state_vector_or_density_matrix_returns_state_vector_s11_1():
    state = cirq.QuantumState(np.array([1.0, 0.0], dtype=np.complex64))
    result = state.state_vector_or_density_matrix()
    np.testing.assert_allclose(result, np.array([1.0, 0.0], dtype=np.complex64))
    np.testing.assert_allclose(result, state.state_vector())

def test_state_vector_or_density_matrix_returns_density_matrix_s11_2():
    dm = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.complex64)
    state = cirq.QuantumState(dm, qid_shape=(2,))
    assert state.state_vector() is None
    result = state.state_vector_or_density_matrix()
    np.testing.assert_allclose(result, dm)
    np.testing.assert_allclose(result, state.data)

# === Segment 12 ===
import pytest
from cirq.qis.states import validate_indices

def test_validate_indices_negative_raises_index_error_s12_1():
    with pytest.raises(IndexError, match='Negative index in indices'):
        validate_indices(3, [-1])

def test_validate_indices_negative_in_middle_raises_index_error_s12_2():
    with pytest.raises(IndexError, match='Negative index in indices'):
        validate_indices(5, [0, 2, -3, 4])

def test_validate_indices_out_of_range_raises_index_error_s12_3():
    with pytest.raises(IndexError, match='Out of range indices'):
        validate_indices(3, [3])

def test_validate_indices_out_of_range_in_middle_raises_index_error_s12_4():
    with pytest.raises(IndexError, match='Out of range indices'):
        validate_indices(4, [0, 1, 4, 2])

def test_validate_indices_valid_does_not_raise_s12_5():
    validate_indices(3, [0, 1, 2])

def test_validate_indices_empty_does_not_raise_s12_6():
    validate_indices(0, [])

# === Segment 13 ===
import numpy as np
import pytest
import cirq

def test_state_tensor_pure_state_returns_reshaped_tensor_s13_1():
    data = np.array([1, 0, 0, 0], dtype=np.complex64)
    state = cirq.QuantumState(data, qid_shape=(2, 2))
    tensor = state.state_tensor()
    assert tensor is not None
    assert tensor.shape == (2, 2)
    np.testing.assert_array_equal(tensor, data.reshape(2, 2))
    assert tensor.base is data or np.shares_memory(tensor, data)

def test_state_tensor_density_matrix_returns_none_s13_2():
    dm = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    state = cirq.QuantumState(dm, qid_shape=(2,))
    assert state.state_tensor() is None

def test_state_tensor_qudit_pure_state_s13_3():
    data = np.zeros(6, dtype=np.complex64)
    data[0] = 1
    state = cirq.QuantumState(data, qid_shape=(2, 3))
    tensor = state.state_tensor()
    assert tensor is not None
    assert tensor.shape == (2, 3)
    np.testing.assert_array_equal(tensor, data.reshape(2, 3))

def test_state_tensor_after_validation_and_dtype_s13_4():
    data = np.array([0, 1], dtype=np.complex128)
    state = cirq.QuantumState(data, qid_shape=(2,), dtype=np.complex128)
    tensor = state.state_tensor()
    assert tensor is not None
    assert tensor.shape == (2,)
    np.testing.assert_array_equal(tensor, data)

# === Segment 14 ===
import numpy as np
import pytest
from cirq.qis.states import eye_tensor

def test_eye_tensor_basic_s14_1():
    result = eye_tensor((2, 2), dtype=np.complex64)
    assert result.shape == (2, 2, 2, 2)
    assert result.dtype == np.complex64
    expected = np.eye(4, dtype=np.complex64).reshape(2, 2, 2, 2)
    np.testing.assert_array_equal(result, expected)

def test_eye_tensor_single_qubit_s14_2():
    result = eye_tensor((2,), dtype=np.float64)
    assert result.shape == (2, 2)
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, np.eye(2, dtype=np.float64))

def test_eye_tensor_qutrit_s14_3():
    result = eye_tensor((3,), dtype=np.complex128)
    assert result.shape == (3, 3)
    assert result.dtype == np.complex128
    np.testing.assert_array_equal(result, np.eye(3, dtype=np.complex128))

def test_eye_tensor_mixed_dimensions_s14_4():
    result = eye_tensor((2, 3), dtype=np.float32)
    assert result.shape == (2, 3, 2, 3)
    assert result.dtype == np.float32
    expected = np.eye(6, dtype=np.float32).reshape(2, 3, 2, 3)
    np.testing.assert_array_equal(result, expected)

def test_eye_tensor_empty_shape_s14_5():
    result = eye_tensor((), dtype=np.float64)
    assert result.shape == ()
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, np.eye(1, dtype=np.float64).reshape(()))

def test_eye_tensor_returns_identity_s14_6():
    result = eye_tensor((2, 2, 2), dtype=np.complex128)
    assert result.shape == (2, 2, 2, 2, 2, 2)
    assert result.dtype == np.complex128
    flat = result.reshape(8, 8)
    np.testing.assert_array_equal(flat, np.eye(8, dtype=np.complex128))

# === Segment 15 ===
import numpy as np
import pytest
from cirq.qis.states import QuantumState

def test_dtype_returns_data_dtype_s15_1():
    data = np.array([1, 0], dtype=np.complex64)
    state = QuantumState(data, qid_shape=(2,), validate=False)
    assert state.dtype == np.dtype(np.complex64)
    assert state.dtype is data.dtype

def test_dtype_returns_data_dtype_float64_s15_2():
    data = np.array([1.0, 0.0], dtype=np.float64)
    state = QuantumState(data, qid_shape=(2,), validate=False)
    assert state.dtype == np.dtype(np.float64)
    assert state.dtype is data.dtype

def test_dtype_returns_data_dtype_complex128_s15_3():
    data = np.array([1.0, 0.0], dtype=np.complex128)
    state = QuantumState(data, qid_shape=(2,), validate=False)
    assert state.dtype == np.dtype(np.complex128)
    assert state.dtype is data.dtype

# === Segment 16 ===
import numpy as np
import pytest
from cirq.qis.states import _QidShapeSet

def test_intersection_subset_explicit_and_unfactorized_s16_1():
    a = _QidShapeSet(explicit_qid_shapes={(2, 2)})
    b = _QidShapeSet(unfactorized_total_dimension=4)
    result = a.intersection_subset(b)
    assert isinstance(result, _QidShapeSet)
    assert (2, 2) in result.explicit_qid_shapes
    assert result.unfactorized_total_dimension is None
    assert result.min_qudit_dimensions is None

def test_intersection_subset_explicit_and_min_qudit_dims_s16_2():
    a = _QidShapeSet(explicit_qid_shapes={(2, 3)})
    b = _QidShapeSet(min_qudit_dimensions=(2, 2))
    result = a.intersection_subset(b)
    assert (2, 3) in result.explicit_qid_shapes
    assert result.unfactorized_total_dimension is None
    assert result.min_qudit_dimensions is None

def test_intersection_subset_unfactorized_and_explicit_s16_3():
    a = _QidShapeSet(unfactorized_total_dimension=6)
    b = _QidShapeSet(explicit_qid_shapes={(2, 3)})
    result = a.intersection_subset(b)
    assert (2, 3) in result.explicit_qid_shapes
    assert result.unfactorized_total_dimension is None
    assert result.min_qudit_dimensions is None

def test_intersection_subset_unfactorized_equal_s16_4():
    a = _QidShapeSet(unfactorized_total_dimension=4)
    b = _QidShapeSet(unfactorized_total_dimension=4)
    result = a.intersection_subset(b)
    assert result.unfactorized_total_dimension == 4
    assert result.explicit_qid_shapes == set()
    assert result.min_qudit_dimensions is None

def test_intersection_subset_min_qudit_dims_and_explicit_s16_5():
    a = _QidShapeSet(min_qudit_dimensions=(2, 2))
    b = _QidShapeSet(explicit_qid_shapes={(2, 3)})
    result = a.intersection_subset(b)
    assert (2, 3) in result.explicit_qid_shapes
    assert result.unfactorized_total_dimension is None
    assert result.min_qudit_dimensions is None

def test_intersection_subset_min_qudit_dims_both_s16_6():
    a = _QidShapeSet(min_qudit_dimensions=(2, 2))
    b = _QidShapeSet(min_qudit_dimensions=(3, 1))
    result = a.intersection_subset(b)
    assert result.min_qudit_dimensions == (3, 2)
    assert result.explicit_qid_shapes == set()
    assert result.unfactorized_total_dimension is None

# === Segment 17 ===
import numpy as np
import pytest
import cirq
from cirq.qis.states import _qudit_values_to_state_tensor, DEFAULT_COMPLEX_DTYPE

def test_qudit_values_to_state_tensor_valid_s17_1():
    result = _qudit_values_to_state_tensor(state_vector=np.array([0, 1, 2], dtype=np.int64), qid_shape=(2, 3, 4), dtype=None)
    expected = cirq.one_hot(index=(0, 1, 2), shape=(2, 3, 4), dtype=DEFAULT_COMPLEX_DTYPE)
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == DEFAULT_COMPLEX_DTYPE

def test_qudit_values_to_state_tensor_explicit_dtype_s17_2():
    result = _qudit_values_to_state_tensor(state_vector=np.array([1, 0], dtype=np.int32), qid_shape=(2, 2), dtype=np.complex64)
    expected = cirq.one_hot(index=(1, 0), shape=(2, 2), dtype=np.complex64)
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.complex64

def test_qudit_values_to_state_tensor_out_of_bounds_negative_s17_3():
    with pytest.raises(ValueError, match='out of bounds'):
        _qudit_values_to_state_tensor(state_vector=np.array([-1, 0], dtype=np.int64), qid_shape=(2, 2), dtype=None)

def test_qudit_values_to_state_tensor_out_of_bounds_too_large_s17_4():
    with pytest.raises(ValueError, match='out of bounds'):
        _qudit_values_to_state_tensor(state_vector=np.array([0, 2], dtype=np.int64), qid_shape=(2, 2), dtype=None)

def test_qudit_values_to_state_tensor_bad_dtype_s17_5():
    with pytest.raises(ValueError, match='Expected a bool or int entry'):
        _qudit_values_to_state_tensor(state_vector=np.array([0.0, 1.0], dtype=np.float64), qid_shape=(2, 2), dtype=None)

# === Segment 18 ===
import pytest
from cirq.qis.states import _qid_shape_from_args

def test_qid_shape_from_args_both_none_raises_s18_1():
    with pytest.raises(ValueError, match='Either the num_qubits or qid_shape argument must be specified'):
        _qid_shape_from_args(None, None)

def test_qid_shape_from_args_num_qubits_none_returns_qid_shape_s18_2():
    assert _qid_shape_from_args(None, (2, 3)) == (2, 3)

def test_qid_shape_from_args_qid_shape_none_returns_default_s18_3():
    assert _qid_shape_from_args(3, None) == (2, 2, 2)

def test_qid_shape_from_args_mismatch_raises_s18_4():
    with pytest.raises(ValueError, match='num_qubits != len\\(qid_shape\\)'):
        _qid_shape_from_args(2, (2, 3, 4))

def test_qid_shape_from_args_matching_returns_qid_shape_s18_5():
    assert _qid_shape_from_args(2, (3, 4)) == (3, 4)

# === Segment 19 ===
import pytest
from cirq.qis.states import _QidShapeSet

def test_raise_value_error_if_ambiguous_min_qudit_dimensions_s19_1():
    qid_shape_set = _QidShapeSet(min_qudit_dimensions=(2, 3))
    with pytest.raises(ValueError, match='Qid shape is ambiguous'):
        qid_shape_set._raise_value_error_if_ambiguous()

def test_raise_value_error_if_ambiguous_explicit_and_unfactorized_s19_2():
    qid_shape_set = _QidShapeSet(explicit_qid_shapes={(2, 3)}, unfactorized_total_dimension=6)
    with pytest.raises(ValueError, match='Qid shape is ambiguous'):
        qid_shape_set._raise_value_error_if_ambiguous()

def test_raise_value_error_if_ambiguous_no_error_s19_3():
    qid_shape_set = _QidShapeSet(explicit_qid_shapes={(2, 3)})
    qid_shape_set._raise_value_error_if_ambiguous()

# === Segment 20 ===
import pytest
from cirq.qis.states import _QidShapeSet

def test_infer_qid_shape_returns_none_when_no_explicit_shapes_s20_1():
    qid_shape_set = _QidShapeSet()
    assert qid_shape_set.infer_qid_shape() is None

def test_infer_qid_shape_returns_explicit_shape_s20_2():
    qid_shape_set = _QidShapeSet(explicit_qid_shapes={(2, 3)})
    assert qid_shape_set.infer_qid_shape() == (2, 3)
    assert qid_shape_set.explicit_qid_shapes == set()

def test_infer_qid_shape_returns_from_unfactorized_total_dimension_s20_3():
    qid_shape_set = _QidShapeSet(unfactorized_total_dimension=6)
    assert qid_shape_set.infer_qid_shape() == (6,)

def test_infer_qid_shape_raises_when_ambiguous_s20_4():
    qid_shape_set = _QidShapeSet(explicit_qid_shapes={(2, 3), (3, 2)})
    with pytest.raises(ValueError):
        qid_shape_set.infer_qid_shape()

# === Segment 21 ===
import pytest
from cirq.qis.states import _intersection_min_qudit_dims_qid_shapes

def test_intersection_min_qudit_dims_qid_shapes_equal_lengths_s21_1():
    assert _intersection_min_qudit_dims_qid_shapes((2, 3), (4, 1)) == (4, 3)
    assert _intersection_min_qudit_dims_qid_shapes((2,), (2,)) == (2,)
    assert _intersection_min_qudit_dims_qid_shapes((), ()) == ()
    assert _intersection_min_qudit_dims_qid_shapes((5, 5, 5), (1, 6, 5)) == (5, 6, 5)

def test_intersection_min_qudit_dims_qid_shapes_unequal_lengths_s21_2():
    assert _intersection_min_qudit_dims_qid_shapes((2, 3), (2,)) is None
    assert _intersection_min_qudit_dims_qid_shapes((2,), (2, 3)) is None
    assert _intersection_min_qudit_dims_qid_shapes((), (2,)) is None
    assert _intersection_min_qudit_dims_qid_shapes((2, 3, 4), (2, 3)) is None

# === Segment 22 ===
import numpy as np
import pytest
import cirq
from cirq.qis.states import _potential_qid_shapes, _QidShapeSet

def test_potential_qid_shapes_quantum_state_s22_1():
    qs = cirq.QuantumState(np.array([1.0, 0.0]), qid_shape=(2,))
    result = _potential_qid_shapes(qs)
    assert isinstance(result, _QidShapeSet)
    assert result.infer_qid_shape() == (2,)

def test_potential_qid_shapes_product_state_s22_2():
    ps = cirq.ProductState({cirq.LineQubit(0): 0, cirq.LineQubit(1): 1})
    result = _potential_qid_shapes(ps)
    assert isinstance(result, _QidShapeSet)
    assert result.infer_qid_shape() == (2, 2)

def test_potential_qid_shapes_sequence_1d_s22_3():
    result = _potential_qid_shapes([1, 0, 1])
    assert isinstance(result, _QidShapeSet)
    with pytest.raises(ValueError, match='ambiguous'):
        result.infer_qid_shape()

def test_potential_qid_shapes_1d_float_s22_4():
    result = _potential_qid_shapes(np.array([0.5, 0.5]))
    assert isinstance(result, _QidShapeSet)
    assert result.infer_qid_shape() == (2,)

def test_potential_qid_shapes_2d_s22_5():
    result = _potential_qid_shapes(np.eye(4))
    assert isinstance(result, _QidShapeSet)
    with pytest.raises(ValueError, match='ambiguous'):
        result.infer_qid_shape()

def test_potential_qid_shapes_3d_s22_6():
    tensor = np.zeros((2, 2, 2))
    result = _potential_qid_shapes(tensor)
    assert isinstance(result, _QidShapeSet)
    assert result.infer_qid_shape() == (2, 2, 2)
