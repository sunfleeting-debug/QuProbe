# === Segment 0 ===
import numpy as np
import pytest
from cirq.qis.states import dirac_notation

def test_dirac_notation_basic_qubit_s0_1():
    state_vector = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex64)
    assert dirac_notation(state_vector) == '0.71|0⟩ + 0.71|1⟩'

def test_dirac_notation_basis_state_s0_2():
    state_vector = np.array([1, 0], dtype=np.complex64)
    assert dirac_notation(state_vector) == '|0⟩'

def test_dirac_notation_zero_state_s0_3():
    state_vector = np.array([0, 0], dtype=np.complex64)
    assert dirac_notation(state_vector) == '0'

def test_dirac_notation_negative_coefficient_s0_4():
    state_vector = np.array([1 / np.sqrt(2), -1 / np.sqrt(2)], dtype=np.complex64)
    assert dirac_notation(state_vector) == '0.71|0⟩ - 0.71|1⟩'

def test_dirac_notation_imaginary_coefficient_s0_5():
    state_vector = np.array([1j / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex64)
    result = dirac_notation(state_vector)
    assert 'j' in result
    assert '|0⟩' in result
    assert '|1⟩' in result

def test_dirac_notation_decimals_s0_6():
    state_vector = np.array([1 / 3, 2 / 3], dtype=np.complex64)
    assert dirac_notation(state_vector, decimals=3) == '0.333|0⟩ + 0.667|1⟩'

def test_dirac_notation_qid_shape_qudits_s0_7():
    state_vector = np.array([1, 0, 0], dtype=np.complex64)
    assert dirac_notation(state_vector, qid_shape=(3,)) == '|0⟩'

def test_dirac_notation_qid_shape_large_digits_s0_8():
    state_vector = np.zeros(10, dtype=np.complex64)
    state_vector[9] = 1
    result = dirac_notation(state_vector, qid_shape=(10,))
    assert result == '|9⟩'

def test_dirac_notation_qid_shape_multi_qudit_s0_9():
    state_vector = np.zeros(4, dtype=np.complex64)
    state_vector[3] = 1
    assert dirac_notation(state_vector, qid_shape=(2, 2)) == '|11⟩'

def test_dirac_notation_shape_mismatch_raises_s0_10():
    state_vector = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError):
        dirac_notation(state_vector, qid_shape=(2, 2))

def test_dirac_notation_non_power_of_two_raises_s0_11():
    state_vector = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError):
        dirac_notation(state_vector)

def test_dirac_notation_three_qubit_state_s0_12():
    state_vector = np.zeros(8, dtype=np.complex64)
    state_vector[5] = 1
    assert dirac_notation(state_vector) == '|101⟩'

def test_dirac_notation_rounding_to_zero_s0_13():
    state_vector = np.array([1, 1e-06], dtype=np.complex64)
    assert dirac_notation(state_vector, decimals=2) == '|0⟩'

# === Segment 1 ===
import numpy as np
import pytest
from cirq.qis.states import density_matrix_from_state_vector

def test_density_matrix_from_state_vector_full_s1_1():
    state_vector = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex64)
    rho = density_matrix_from_state_vector(state_vector)
    expected = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex64)
    np.testing.assert_allclose(rho, expected, atol=1e-06)

def test_density_matrix_from_state_vector_full_2q_s1_2():
    state_vector = np.array([1, 0, 0, 0], dtype=np.complex64)
    rho = density_matrix_from_state_vector(state_vector)
    expected = np.zeros((4, 4), dtype=np.complex64)
    expected[0, 0] = 1
    np.testing.assert_allclose(rho, expected, atol=1e-06)

def test_density_matrix_from_state_vector_subset_s1_3():
    state_vector = np.array([1, 0, 0, 1], dtype=np.complex64) / np.sqrt(2)
    rho = density_matrix_from_state_vector(state_vector, indices=[0])
    expected = np.array([[0.5, 0], [0, 0.5]], dtype=np.complex64)
    np.testing.assert_allclose(rho, expected, atol=1e-06)

def test_density_matrix_from_state_vector_subset_other_qubit_s1_4():
    state_vector = np.array([1, 0, 0, 1], dtype=np.complex64) / np.sqrt(2)
    rho = density_matrix_from_state_vector(state_vector, indices=[1])
    expected = np.array([[0.5, 0], [0, 0.5]], dtype=np.complex64)
    np.testing.assert_allclose(rho, expected, atol=1e-06)

def test_density_matrix_from_state_vector_qid_shape_s1_5():
    state_vector = np.array([1, 0, 0], dtype=np.complex64)
    rho = density_matrix_from_state_vector(state_vector, qid_shape=(3,))
    expected = np.zeros((3, 3), dtype=np.complex64)
    expected[0, 0] = 1
    np.testing.assert_allclose(rho, expected, atol=1e-06)

def test_density_matrix_from_state_vector_qid_shape_subset_s1_6():
    state_vector = np.zeros(9, dtype=np.complex64)
    state_vector[0] = 1
    rho = density_matrix_from_state_vector(state_vector, indices=[0], qid_shape=(3, 3))
    expected = np.zeros((3, 3), dtype=np.complex64)
    expected[0, 0] = 1
    np.testing.assert_allclose(rho, expected, atol=1e-06)

def test_density_matrix_from_state_vector_invalid_size_s1_7():
    state_vector = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError):
        density_matrix_from_state_vector(state_vector)

def test_density_matrix_from_state_vector_invalid_shape_s1_8():
    state_vector = np.array([1, 0, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError):
        density_matrix_from_state_vector(state_vector, qid_shape=(3,))

def test_density_matrix_from_state_vector_index_out_of_range_s1_9():
    state_vector = np.array([1, 0, 0, 0], dtype=np.complex64)
    with pytest.raises(IndexError):
        density_matrix_from_state_vector(state_vector, indices=[2])

def test_density_matrix_from_state_vector_negative_index_s1_10():
    state_vector = np.array([1, 0, 0, 0], dtype=np.complex64)
    with pytest.raises(IndexError):
        density_matrix_from_state_vector(state_vector, indices=[-1])

def test_density_matrix_from_state_vector_trace_preserved_s1_11():
    rng = np.random.default_rng(1234)
    state_vector = rng.normal(size=8) + 1j * rng.normal(size=8)
    state_vector /= np.linalg.norm(state_vector)
    rho = density_matrix_from_state_vector(state_vector, indices=[0, 2])
    np.testing.assert_allclose(np.trace(rho), 1.0, atol=1e-06)
    np.testing.assert_allclose(rho, rho.conj().T, atol=1e-06)

def test_density_matrix_from_state_vector_hermitian_s1_12():
    state_vector = np.array([1, 1j, 0, 0], dtype=np.complex64) / np.sqrt(2)
    rho = density_matrix_from_state_vector(state_vector)
    np.testing.assert_allclose(rho, rho.conj().T, atol=1e-06)

# === Segment 2 ===
import numpy as np
import pytest
from cirq.qis.states import validate_density_matrix

def test_validate_density_matrix_valid_qubit_s2_1():
    dm = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    validate_density_matrix(dm, qid_shape=(2,), dtype=np.complex128)

def test_validate_density_matrix_valid_mixed_s2_2():
    dm = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_valid_qutrit_s2_3():
    dm = np.zeros((3, 3), dtype=np.complex128)
    dm[0, 0] = 1.0
    validate_density_matrix(dm, qid_shape=(3,))

def test_validate_density_matrix_valid_two_qubits_s2_4():
    dm = np.zeros((4, 4), dtype=np.complex128)
    dm[0, 0] = 1.0
    validate_density_matrix(dm, qid_shape=(2, 2))

def test_validate_density_matrix_valid_maximally_mixed_s2_5():
    dm = np.eye(4, dtype=np.complex128) / 4.0
    validate_density_matrix(dm, qid_shape=(2, 2))

def test_validate_density_matrix_wrong_dtype_s2_6():
    dm = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='Incorrect dtype'):
        validate_density_matrix(dm, qid_shape=(2,), dtype=np.complex128)

def test_validate_density_matrix_wrong_shape_s2_7():
    dm = np.eye(3, dtype=np.complex128) / 3.0
    with pytest.raises(ValueError, match='Incorrect shape'):
        validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_non_square_s2_8():
    dm = np.zeros((2, 4), dtype=np.complex128)
    with pytest.raises(ValueError, match='Incorrect shape'):
        validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_not_hermitian_s2_9():
    dm = np.array([[0.5, 0.5], [0.0, 0.5]], dtype=np.complex128)
    with pytest.raises(ValueError, match='not Hermitian'):
        validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_trace_not_one_s2_10():
    dm = np.array([[0.5, 0.0], [0.0, 0.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match='trace 1'):
        validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_not_psd_s2_11():
    dm = np.array([[1.5, 0.0], [0.0, -0.5]], dtype=np.complex128)
    with pytest.raises(ValueError, match='positive semidefinite'):
        validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_atol_accepts_small_errors_s2_12():
    dm = np.array([[1.0 + 1e-09, 0.0], [0.0, 0.0]], dtype=np.complex128)
    validate_density_matrix(dm, qid_shape=(2,), atol=1e-07)

def test_validate_density_matrix_atol_rejects_large_errors_s2_13():
    dm = np.array([[1.0 + 0.001, 0.0], [0.0, 0.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match='trace 1'):
        validate_density_matrix(dm, qid_shape=(2,), atol=1e-07)

def test_validate_density_matrix_no_dtype_check_when_none_s2_14():
    dm = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex64)
    validate_density_matrix(dm, qid_shape=(2,), dtype=None)

def test_validate_density_matrix_complex_offdiagonal_s2_15():
    dm = np.array([[0.5, 0.5j], [-0.5j, 0.5]], dtype=np.complex128)
    validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_non_hermitian_complex_s2_16():
    dm = np.array([[0.5, 0.5j], [0.5j, 0.5]], dtype=np.complex128)
    with pytest.raises(ValueError, match='not Hermitian'):
        validate_density_matrix(dm, qid_shape=(2,))

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.qis.states import to_valid_density_matrix

def test_to_valid_density_matrix_from_matrix_s3_1():
    mat = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    result = to_valid_density_matrix(mat, num_qubits=1)
    np.testing.assert_allclose(result, mat)
    assert result.shape == (2, 2)

def test_to_valid_density_matrix_from_state_vector_s3_2():
    sv = np.array([1.0, 0.0], dtype=np.complex128)
    result = to_valid_density_matrix(sv, num_qubits=1)
    expected = np.outer(sv, np.conj(sv))
    np.testing.assert_allclose(result, expected)
    assert result.shape == (2, 2)

def test_to_valid_density_matrix_from_int_s3_3():
    result = to_valid_density_matrix(0, num_qubits=1)
    expected = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    np.testing.assert_allclose(result, expected)

def test_to_valid_density_matrix_from_int_1_s3_4():
    result = to_valid_density_matrix(1, num_qubits=1)
    expected = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    np.testing.assert_allclose(result, expected)

def test_to_valid_density_matrix_qid_shape_s3_5():
    sv = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    result = to_valid_density_matrix(sv, qid_shape=(3,))
    expected = np.outer(sv, np.conj(sv))
    np.testing.assert_allclose(result, expected)
    assert result.shape == (3, 3)

def test_to_valid_density_matrix_reshaped_qid_shape_s3_6():
    tensor = np.zeros((2, 2, 2, 2), dtype=np.complex128)
    tensor[0, 0, 0, 0] = 1.0
    result = to_valid_density_matrix(tensor, qid_shape=(2, 2))
    expected = np.zeros((4, 4), dtype=np.complex128)
    expected[0, 0] = 1.0
    np.testing.assert_allclose(result, expected)
    assert result.shape == (4, 4)

def test_to_valid_density_matrix_dtype_s3_7():
    result = to_valid_density_matrix(0, num_qubits=1, dtype=np.complex64)
    assert result.dtype == np.complex64

def test_to_valid_density_matrix_invalid_matrix_s3_8():
    invalid = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    with pytest.raises(ValueError):
        to_valid_density_matrix(invalid, num_qubits=1)

def test_to_valid_density_matrix_invalid_trace_s3_9():
    mat = np.array([[0.5, 0.0], [0.0, 0.0]], dtype=np.complex128)
    with pytest.raises(ValueError):
        to_valid_density_matrix(mat, num_qubits=1)

def test_to_valid_density_matrix_num_qubits_and_qid_shape_conflict_s3_10():
    sv = np.array([1.0, 0.0], dtype=np.complex128)
    result = to_valid_density_matrix(sv, num_qubits=1, qid_shape=(2,))
    expected = np.outer(sv, np.conj(sv))
    np.testing.assert_allclose(result, expected)

# === Segment 4 ===
import numpy as np
import pytest
from cirq.qis.states import QuantumState

def test_init_with_explicit_qid_shape_s4_1():
    data = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex64)
    state = QuantumState(data, qid_shape=(2, 2), validate=False)
    assert state._data is data
    assert state._qid_shape == (2, 2)
    assert state._dim == 4

def test_init_infers_qid_shape_s4_2():
    data = np.array([1.0, 0.0], dtype=np.complex64)
    state = QuantumState(data, validate=False)
    assert state._qid_shape == (2,)
    assert state._dim == 2

def test_init_dim_computed_from_qid_shape_s4_3():
    data = np.zeros(8, dtype=np.complex64)
    state = QuantumState(data, qid_shape=(2, 2, 2), validate=False)
    assert state._dim == 8

def test_init_validate_true_calls_validate_s4_4():
    data = np.array([1.0, 0.0], dtype=np.complex64)
    state = QuantumState(data, qid_shape=(2,), validate=True)
    assert state._qid_shape == (2,)

def test_init_validate_false_skips_validation_s4_5():
    data = np.array([1.0, 1.0], dtype=np.complex64)
    state = QuantumState(data, qid_shape=(2,), validate=False)
    assert state._qid_shape == (2,)

def test_init_validate_true_raises_for_invalid_state_s4_6():
    data = np.array([1.0, 1.0], dtype=np.complex64)
    with pytest.raises(ValueError):
        QuantumState(data, qid_shape=(2,), validate=True)

def test_init_dtype_and_atol_forwarded_s4_7():
    data = np.array([1.0, 0.0], dtype=np.complex64)
    state = QuantumState(data, qid_shape=(2,), dtype=np.complex64, atol=1e-06)
    assert state._qid_shape == (2,)

def test_init_qid_shape_none_inference_failure_s4_8():
    data = np.zeros(3, dtype=np.complex64)
    state = QuantumState(data, qid_shape=None, validate=False)
    assert state._qid_shape == (3,)
    assert state._dim == 3

# === Segment 5 ===
import numpy as np
import pytest
from cirq.qis.states import QuantumState

class _ConcreteQuantumState(QuantumState):
    """Minimal concrete subclass for testing density_matrix."""

    def __init__(self, data, qid_shape=None):
        self._data = np.asarray(data)
        if qid_shape is None:
            qid_shape = (self._data.shape[0],) if self._data.ndim == 1 else (self._data.shape[0],) * 2
        self._qid_shape = qid_shape

    @property
    def data(self):
        return self._data

    def _qid_shape_(self):
        return self._qid_shape

    def _is_density_matrix(self):
        return self._data.ndim == 2

    def state_vector(self):
        if self._data.ndim == 1:
            return self._data
        return None

def test_density_matrix_from_state_vector_s5_1():
    sv = np.array([1, 0], dtype=np.complex128)
    state = _ConcreteQuantumState(sv)
    dm = state.density_matrix()
    expected = np.outer(sv, np.conj(sv))
    np.testing.assert_allclose(dm, expected)
    assert dm.shape == (2, 2)

def test_density_matrix_from_superposition_state_vector_s5_2():
    sv = np.array([1, 1j], dtype=np.complex128) / np.sqrt(2)
    state = _ConcreteQuantumState(sv)
    dm = state.density_matrix()
    expected = np.outer(sv, np.conj(sv))
    np.testing.assert_allclose(dm, expected)
    np.testing.assert_allclose(np.trace(dm), 1.0)
    np.testing.assert_allclose(dm, dm.conj().T)
    eigvals = np.linalg.eigvalsh(dm)
    assert np.all(eigvals >= -1e-12)

def test_density_matrix_returns_data_when_already_density_matrix_s5_3():
    dm_in = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    state = _ConcreteQuantumState(dm_in)
    dm_out = state.density_matrix()
    np.testing.assert_allclose(dm_out, dm_in)
    assert dm_out is state.data

def test_density_matrix_qubit_zero_state_s5_4():
    sv = np.array([1, 0], dtype=np.complex128)
    state = _ConcreteQuantumState(sv)
    dm = state.density_matrix()
    np.testing.assert_allclose(dm, np.array([[1, 0], [0, 0]], dtype=np.complex128))

def test_density_matrix_qubit_one_state_s5_5():
    sv = np.array([0, 1], dtype=np.complex128)
    state = _ConcreteQuantumState(sv)
    dm = state.density_matrix()
    np.testing.assert_allclose(dm, np.array([[0, 0], [0, 1]], dtype=np.complex128))

def test_density_matrix_plus_state_s5_6():
    sv = np.array([1, 1], dtype=np.complex128) / np.sqrt(2)
    state = _ConcreteQuantumState(sv)
    dm = state.density_matrix()
    expected = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    np.testing.assert_allclose(dm, expected)

def test_density_matrix_three_level_state_vector_s5_7():
    sv = np.array([1, 0, 0], dtype=np.complex128)
    state = _ConcreteQuantumState(sv, qid_shape=(3,))
    dm = state.density_matrix()
    assert dm.shape == (3, 3)
    np.testing.assert_allclose(dm, np.diag([1, 0, 0]).astype(np.complex128))

def test_density_matrix_is_hermitian_and_trace_one_s5_8():
    rng = np.random.default_rng(1234)
    sv = rng.normal(size=4) + 1j * rng.normal(size=4)
    sv = sv / np.linalg.norm(sv)
    state = _ConcreteQuantumState(sv)
    dm = state.density_matrix()
    np.testing.assert_allclose(np.trace(dm), 1.0)
    np.testing.assert_allclose(dm, dm.conj().T)
    eigvals = np.linalg.eigvalsh(dm)
    assert np.all(eigvals >= -1e-12)

# === Segment 6 ===
import numpy as np
import pytest
from cirq.qis.states import one_hot

def test_one_hot_default_index_int_shape_s6_1():
    result = one_hot(shape=5, dtype=np.int64)
    expected = np.array([1, 0, 0, 0, 0], dtype=np.int64)
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.int64

def test_one_hot_default_index_tuple_shape_s6_2():
    result = one_hot(shape=(2, 3), dtype=np.float64)
    expected = np.zeros((2, 3), dtype=np.float64)
    expected[0, 0] = 1
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.float64

def test_one_hot_explicit_int_index_s6_3():
    result = one_hot(index=3, shape=5, dtype=np.int32)
    expected = np.array([0, 0, 0, 1, 0], dtype=np.int32)
    np.testing.assert_array_equal(result, expected)

def test_one_hot_explicit_sequence_index_s6_4():
    result = one_hot(index=(1, 2), shape=(3, 4), dtype=np.float32)
    expected = np.zeros((3, 4), dtype=np.float32)
    expected[1, 2] = 1
    np.testing.assert_array_equal(result, expected)

def test_one_hot_custom_value_s6_5():
    result = one_hot(index=2, shape=4, value=7, dtype=np.int64)
    expected = np.array([0, 0, 7, 0], dtype=np.int64)
    np.testing.assert_array_equal(result, expected)

def test_one_hot_custom_value_float_s6_6():
    result = one_hot(index=1, shape=3, value=2.5, dtype=np.float64)
    expected = np.array([0.0, 2.5, 0.0], dtype=np.float64)
    np.testing.assert_array_equal(result, expected)

def test_one_hot_zero_value_s6_7():
    result = one_hot(index=0, shape=3, value=0, dtype=np.int64)
    expected = np.zeros(3, dtype=np.int64)
    np.testing.assert_array_equal(result, expected)

def test_one_hot_negative_index_s6_8():
    result = one_hot(index=-1, shape=4, dtype=np.int64)
    expected = np.array([0, 0, 0, 1], dtype=np.int64)
    np.testing.assert_array_equal(result, expected)

def test_one_hot_returns_ndarray_s6_9():
    result = one_hot(shape=3, dtype=np.int64)
    assert isinstance(result, np.ndarray)

def test_one_hot_shape_one_s6_10():
    result = one_hot(shape=1, dtype=np.int64)
    expected = np.array([1], dtype=np.int64)
    np.testing.assert_array_equal(result, expected)

def test_one_hot_3d_shape_default_index_s6_11():
    result = one_hot(shape=(2, 3, 4), dtype=np.int64)
    expected = np.zeros((2, 3, 4), dtype=np.int64)
    expected[0, 0, 0] = 1
    np.testing.assert_array_equal(result, expected)

def test_one_hot_3d_shape_explicit_index_s6_12():
    result = one_hot(index=(1, 2, 3), shape=(2, 3, 4), dtype=np.int64)
    expected = np.zeros((2, 3, 4), dtype=np.int64)
    expected[1, 2, 3] = 1
    np.testing.assert_array_equal(result, expected)

def test_one_hot_dtype_preserved_s6_13():
    for dtype in [np.int8, np.int16, np.int32, np.int64, np.float32, np.float64]:
        result = one_hot(shape=3, dtype=dtype)
        assert result.dtype == dtype

def test_one_hot_sum_is_value_s6_14():
    result = one_hot(index=2, shape=5, value=3, dtype=np.int64)
    assert result.sum() == 3
    assert np.count_nonzero(result) == 1

def test_one_hot_sequence_index_wrong_length_raises_s6_15():
    with pytest.raises(IndexError):
        one_hot(index=(1, 2, 3), shape=(2, 3), dtype=np.int64)

# === Segment 7 ===
import numpy as np
import pytest
from cirq.qis.states import QuantumState

class _ConcreteQuantumState_s7(QuantumState):
    """Concrete subclass of QuantumState for testing purposes."""

    def __init__(self, data, state_vector=None):
        self._data = np.asarray(data)
        self._state_vector = state_vector

    def state_vector(self):
        return self._state_vector

    @property
    def data(self):
        return self._data

def test_state_vector_or_density_matrix_returns_state_vector_when_available_s7_1():
    state_vector = np.array([1.0, 0.0], dtype=np.complex128)
    density_matrix = np.outer(state_vector, state_vector.conj())
    state = _ConcreteQuantumState_s7(data=density_matrix, state_vector=state_vector)
    result = state.state_vector_or_density_matrix()
    np.testing.assert_array_equal(result, state_vector)
    assert result is state_vector

def test_state_vector_or_density_matrix_returns_density_matrix_when_no_state_vector_s7_2():
    density_matrix = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    state = _ConcreteQuantumState_s7(data=density_matrix, state_vector=None)
    result = state.state_vector_or_density_matrix()
    np.testing.assert_array_equal(result, density_matrix)
    assert result is density_matrix

def test_state_vector_or_density_matrix_returns_data_when_state_vector_is_none_s7_3():
    data = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    state = _ConcreteQuantumState_s7(data=data, state_vector=None)
    result = state.state_vector_or_density_matrix()
    np.testing.assert_array_equal(result, data)

def test_state_vector_or_density_matrix_prefers_state_vector_over_data_s7_4():
    state_vector = np.array([0.0, 1.0], dtype=np.complex128)
    data = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    state = _ConcreteQuantumState_s7(data=data, state_vector=state_vector)
    result = state.state_vector_or_density_matrix()
    np.testing.assert_array_equal(result, state_vector)
    assert not np.array_equal(result, data)

def test_state_vector_or_density_matrix_with_empty_state_vector_s7_5():
    state_vector = np.array([], dtype=np.complex128)
    data = np.array([[1.0]], dtype=np.complex128)
    state = _ConcreteQuantumState_s7(data=data, state_vector=state_vector)
    result = state.state_vector_or_density_matrix()
    assert result is state_vector
    assert result.size == 0

def test_state_vector_or_density_matrix_with_zero_state_vector_s7_6():
    state_vector = np.zeros(4, dtype=np.complex128)
    data = np.eye(4, dtype=np.complex128)
    state = _ConcreteQuantumState_s7(data=data, state_vector=state_vector)
    result = state.state_vector_or_density_matrix()
    np.testing.assert_array_equal(result, state_vector)
    assert result is state_vector

def test_state_vector_or_density_matrix_returns_correct_shape_s7_7():
    state_vector = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    state = _ConcreteQuantumState_s7(data=np.eye(4), state_vector=state_vector)
    result = state.state_vector_or_density_matrix()
    assert result.shape == (4,)

def test_state_vector_or_density_matrix_density_matrix_shape_s7_8():
    density_matrix = np.eye(4, dtype=np.complex128) / 4.0
    state = _ConcreteQuantumState_s7(data=density_matrix, state_vector=None)
    result = state.state_vector_or_density_matrix()
    assert result.shape == (4, 4)
    np.testing.assert_array_equal(result, density_matrix)

# === Segment 8 ===
import numpy as np
import pytest
from cirq.qis.states import QuantumState

class _ConcreteQuantumState_s8(QuantumState):
    """Minimal concrete subclass for testing state_vector."""

    def __init__(self, data, qid_shape=None, is_density=False):
        self._data = np.asarray(data)
        self._qid_shape = qid_shape
        self._is_density = is_density

    @property
    def data(self):
        return self._data

    def _is_density_matrix(self) -> bool:
        return self._is_density

    @property
    def _dim(self) -> int:
        if self._qid_shape is not None:
            return int(np.prod(self._qid_shape))
        return int(self._data.size)

def test_state_vector_returns_1d_array_for_pure_state_s8_1():
    data = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    state = _ConcreteQuantumState_s8(data, qid_shape=(2, 2), is_density=False)
    result = state.state_vector()
    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.ndim == 1
    assert result.shape == (4,)
    np.testing.assert_allclose(result, data)

def test_state_vector_reshapes_multidimensional_data_s8_2():
    data = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    state = _ConcreteQuantumState_s8(data, qid_shape=(2, 2), is_density=False)
    result = state.state_vector()
    assert result is not None
    assert result.ndim == 1
    assert result.shape == (4,)
    np.testing.assert_allclose(result, data.reshape(4))

def test_state_vector_returns_none_for_density_matrix_s8_3():
    data = np.eye(2, dtype=np.complex128) / 2.0
    state = _ConcreteQuantumState_s8(data, qid_shape=(2,), is_density=True)
    assert state.state_vector() is None

def test_state_vector_single_qubit_s8_4():
    data = np.array([1.0, 0.0], dtype=np.complex128)
    state = _ConcreteQuantumState_s8(data, qid_shape=(2,), is_density=False)
    result = state.state_vector()
    assert result is not None
    assert result.shape == (2,)
    np.testing.assert_allclose(result, data)

def test_state_vector_preserves_amplitudes_and_dtype_s8_5():
    data = np.array([0.5, 0.5j, -0.5, -0.5j], dtype=np.complex128)
    state = _ConcreteQuantumState_s8(data, qid_shape=(4,), is_density=False)
    result = state.state_vector()
    assert result is not None
    assert result.dtype == np.complex128
    np.testing.assert_allclose(result, data)

def test_state_vector_returns_view_or_copy_with_correct_values_s8_6():
    data = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    state = _ConcreteQuantumState_s8(data, qid_shape=(2, 2), is_density=False)
    result = state.state_vector()
    assert result is not None
    np.testing.assert_allclose(result, data)
    assert result.shape == (4,)

# === Segment 9 ===
import numpy as np
import pytest
from cirq.qis.states import QuantumState

def test_state_tensor_reaches_density_matrix_check_s9_1():
    """Test that state_tensor reaches the _is_density_matrix() check for density matrices."""
    density_matrix = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    state = QuantumState(density_matrix, qid_shape=(2,))
    assert state._is_density_matrix()
    result = state.state_tensor()
    assert result is None

# === Segment 10 ===
import pytest
from cirq.qis.states import _QidShapeSet

def test_intersection_subset_reaches_explicit_and_unfactorized_branch_s10_1():
    """Exercise the branch at line 484 of `_QidShapeSet.intersection_subset`.

    The controlling condition is:
        if self.explicit_qid_shapes and other.unfactorized_total_dimension is not None:

    To reach it we need:
      * `self` constructed with a non-empty `explicit_qid_shapes` set, and
      * `other` constructed with a non-None `unfactorized_total_dimension`.
    """
    self_set = _QidShapeSet(explicit_qid_shapes={(2,), (3,)})
    assert self_set.explicit_qid_shapes
    other_set = _QidShapeSet(unfactorized_total_dimension=6)
    assert other_set.unfactorized_total_dimension is not None
    result = self_set.intersection_subset(other_set)
    assert isinstance(result, _QidShapeSet)

# === Segment 11 ===
import pytest
from cirq.qis.states import _intersection_min_qudit_dims_qid_shapes

def test_intersection_min_qudit_dims_qid_shapes_same_length_s11_1():
    """Test _intersection_min_qudit_dims_qid_shapes with same-length tuples.

    This test directly calls the function with two tuples of equal length,
    which forces execution of line 577:
        if len(min_qudit_dimensions1) == len(min_qudit_dimensions2):
    """
    result = _intersection_min_qudit_dims_qid_shapes((2, 3), (3, 2))
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert result == (3, 3)
    result_identical = _intersection_min_qudit_dims_qid_shapes((2, 3), (2, 3))
    assert result_identical == (2, 3)
    result_single = _intersection_min_qudit_dims_qid_shapes((5,), (3,))
    assert result_single == (5,)
    result_three = _intersection_min_qudit_dims_qid_shapes((2, 3, 4), (4, 2, 3))
    assert result_three == (4, 3, 4)
    result_empty = _intersection_min_qudit_dims_qid_shapes((), ())
    assert result_empty == ()

# === Segment 12 ===
import numpy as np
import pytest
from cirq.qis.states import quantum_state, QuantumState

def test_quantum_state_mismatched_qid_shape_raises_s12_1():
    """Test that quantum_state raises ValueError when a QuantumState is passed
    with a qid_shape that differs from the state's own qid_shape."""
    qs = quantum_state([1, 0, 0, 0], qid_shape=(4,))
    assert isinstance(qs, QuantumState)
    assert qs.qid_shape == (4,)
    same = quantum_state(qs, qid_shape=(4,))
    assert same.qid_shape == (4,)
    with pytest.raises(ValueError, match='The specified qid shape must be the same'):
        quantum_state(qs, qid_shape=(2, 2))
    with pytest.raises(ValueError) as exc_info:
        quantum_state(qs, qid_shape=(2, 2))
    msg = str(exc_info.value)
    assert 'Specified shape: (2, 2)' in msg
    assert 'Shape of state: (4,)' in msg
    qs2 = quantum_state([1, 0], qid_shape=(2,))
    assert qs2.qid_shape == (2,)
    with pytest.raises(ValueError, match='The specified qid shape must be the same'):
        quantum_state(qs2, qid_shape=(2, 2))

# === Segment 13 ===
import numpy as np
import pytest
from unittest.mock import patch
from cirq.qis.states import quantum_state, QuantumState, infer_qid_shape

def test_quantum_state_infers_qid_shape_when_none_s13_1():
    """Verify that quantum_state calls infer_qid_shape when qid_shape is None.

    This test directly exercises line 273:
        qid_shape = infer_qid_shape(state)

    To reach that line, the input must:
      - not be a QuantumState instance,
      - not be a value.ProductState instance,
      - not be an int,
      - and qid_shape must be None (the default).
    A plain numpy state vector satisfies all of these conditions.
    """
    state_vector = np.array([1, 0], dtype=np.complex64)
    with patch('cirq.qis.states.infer_qid_shape', wraps=infer_qid_shape) as mock_infer:
        qs = quantum_state(state_vector)
        mock_infer.assert_called_once()
    assert isinstance(qs, QuantumState)
    assert qs.qid_shape == (2,)

def test_quantum_state_infers_qid_shape_various_lengths_s13_2():
    """Check inferred qid_shape for state vectors of different lengths."""
    qs = quantum_state(np.array([1, 0], dtype=np.complex64))
    assert qs.qid_shape == (2,)
    qs = quantum_state(np.array([1, 0, 0, 0], dtype=np.complex64))
    assert qs.qid_shape == (2, 2)
    qs = quantum_state(np.array([1, 0, 0], dtype=np.complex64))
    assert qs.qid_shape == (3,)
    qs = quantum_state(np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.complex64))
    assert qs.qid_shape == (2, 2, 2)

def test_quantum_state_does_not_infer_when_qid_shape_given_s13_3():
    """When qid_shape is provided, infer_qid_shape must NOT be called."""
    state_vector = np.array([1, 0], dtype=np.complex64)
    with patch('cirq.qis.states.infer_qid_shape', wraps=infer_qid_shape) as mock_infer:
        qs = quantum_state(state_vector, qid_shape=(2,))
        mock_infer.assert_not_called()
    assert qs.qid_shape == (2,)

# === Segment 14 ===
import numpy as np
import pytest
from cirq.qis.states import density_matrix, QuantumState

def test_density_matrix_infers_qid_shape_when_none_s14_1():
    """Test that density_matrix infers qid_shape when qid_shape is None.

    This test specifically exercises the branch at line 324:
        qid_shape = _infer_qid_shape_from_dimension(dim)

    To reach this line, we need:
    1. state.ndim == 2 (2-dimensional array)
    2. state.shape[0] == state.shape[1] (square matrix)
    3. qid_shape is None (not provided)
    """
    state = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex64)
    result = density_matrix(state)
    assert isinstance(result, QuantumState)
    assert result.qid_shape == (2,)
    np.testing.assert_allclose(result.data, state)

def test_density_matrix_infers_qid_shape_for_4x4_s14_2():
    """Test that density_matrix infers qid_shape for a 4x4 matrix.

    A 4x4 matrix corresponds to dimension 4 = 2^2, so qid_shape should be (2, 2).
    """
    state = np.zeros((4, 4), dtype=np.complex64)
    state[0, 0] = 1.0
    result = density_matrix(state)
    assert isinstance(result, QuantumState)
    assert result.qid_shape == (2, 2)
    np.testing.assert_allclose(result.data, state)

def test_density_matrix_infers_qid_shape_for_3x3_s14_3():
    """Test that density_matrix infers qid_shape for a 3x3 matrix.

    A 3x3 matrix corresponds to dimension 3, so qid_shape should be (3,).
    """
    state = np.zeros((3, 3), dtype=np.complex64)
    state[0, 0] = 1.0
    result = density_matrix(state)
    assert isinstance(result, QuantumState)
    assert result.qid_shape == (3,)
    np.testing.assert_allclose(result.data, state)

# === Segment 15 ===
import numpy as np
import pytest
from cirq.qis.states import infer_qid_shape

def test_infer_qid_shape_integer_too_high_s15_1():
    """Reaches the ValueError at line 407 when an integer state index exceeds
    the Hilbert-space dimension implied by the other (non-integer) states."""
    with pytest.raises(ValueError, match='too high'):
        infer_qid_shape(5, np.array([0.5, 0.5]))
    with pytest.raises(ValueError) as exc_info:
        infer_qid_shape(5, np.array([0.5, 0.5]))
    msg = str(exc_info.value)
    assert 'too high' in msg
    assert '5' in msg
    assert '(2,)' in msg

# === Segment 16 ===
import numpy as np
from cirq.qis.states import _potential_qid_shapes

def test_potential_qid_shapes_ndim_3_s16_1():
    """A 3D numpy array should reach the final return statement (line 443)."""
    state = np.zeros((2, 2, 2), dtype=np.complex64)
    result = _potential_qid_shapes(state)
    assert result.explicit_qid_shapes == {(2, 2, 2)}
    assert result.unfactorized_total_dimension is None
    assert result.min_qudit_dimensions is None

def test_potential_qid_shapes_ndim_4_s16_2():
    """A 4D numpy array should also reach the final return statement (line 443)."""
    state = np.zeros((2, 3, 4, 5), dtype=np.complex64)
    result = _potential_qid_shapes(state)
    assert result.explicit_qid_shapes == {(2, 3, 4, 5)}
    assert result.unfactorized_total_dimension is None
    assert result.min_qudit_dimensions is None

def test_potential_qid_shapes_nested_sequence_ndim_3_s16_3():
    """A nested sequence that becomes a 3D array should reach line 443."""
    state = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]
    result = _potential_qid_shapes(state)
    assert result.explicit_qid_shapes == {(2, 2, 2)}
    assert result.unfactorized_total_dimension is None
    assert result.min_qudit_dimensions is None

# === Segment 17 ===
def test_intersection_subset_same_unfactorized_total_dimension_s17_1():
    from cirq.qis.states import _QidShapeSet
    set1 = _QidShapeSet(unfactorized_total_dimension=4)
    set2 = _QidShapeSet(unfactorized_total_dimension=4)
    result = set1.intersection_subset(set2)
    assert result.unfactorized_total_dimension == 4

# === Segment 18 ===
import pytest
from cirq.qis.states import _QidShapeSet

def test_raise_value_error_if_ambiguous_with_multiple_explicit_shapes_s18_1():
    """Reaching line 537: min_qudit_dimensions is None, but there are
    multiple explicit qid shapes, so the shape set is ambiguous."""
    shape_set = _QidShapeSet(explicit_qid_shapes={(2, 2), (4,)})
    assert shape_set.min_qudit_dimensions is None
    assert len(shape_set.explicit_qid_shapes) > 1
    with pytest.raises(ValueError, match='ambiguous'):
        shape_set._raise_value_error_if_ambiguous()

# === Segment 19 ===
import numpy as np
import pytest
from cirq.qis.states import bloch_vector_from_state_vector

def test_bloch_vector_from_state_vector_reaches_line_614_s19_1():
    """Test that reaches line 614 in bloch_vector_from_state_vector."""
    state_vector = np.array([1, 0], dtype=np.complex64)
    result = bloch_vector_from_state_vector(state_vector, 0, (2,))
    np.testing.assert_allclose(result, [0, 0, 1], atol=1e-06)
    state_vector = np.array([0, 1], dtype=np.complex64)
    result = bloch_vector_from_state_vector(state_vector, 0, (2,))
    np.testing.assert_allclose(result, [0, 0, -1], atol=1e-06)
    state_vector = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex64)
    result = bloch_vector_from_state_vector(state_vector, 0, (2,))
    np.testing.assert_allclose(result, [1, 0, 0], atol=1e-06)
    state_vector = np.array([1 / np.sqrt(2), -1 / np.sqrt(2)], dtype=np.complex64)
    result = bloch_vector_from_state_vector(state_vector, 0, (2,))
    np.testing.assert_allclose(result, [-1, 0, 0], atol=1e-06)
    state_vector = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=np.complex64)
    result = bloch_vector_from_state_vector(state_vector, 0, (2,))
    np.testing.assert_allclose(result, [0, 1, 0], atol=1e-06)
    state_vector = np.array([1 / np.sqrt(2), -1j / np.sqrt(2)], dtype=np.complex64)
    result = bloch_vector_from_state_vector(state_vector, 0, (2,))
    np.testing.assert_allclose(result, [0, -1, 0], atol=1e-06)

# === Segment 20 ===
def test_to_valid_state_vector_infer_qid_shape_s20_1():
    import numpy as np
    from cirq.qis.states import to_valid_state_vector
    state = np.array([1, 0], dtype=np.complex64)
    result = to_valid_state_vector(state)
    assert result.shape == (2,)
    assert np.allclose(result, [1, 0])
    state2 = [1 + 0j, 0 + 0j]
    result2 = to_valid_state_vector(state2)
    assert result2.shape == (2,)
    assert np.allclose(result2, [1, 0])
    state3 = np.array([1, 0, 0, 0], dtype=np.complex64)
    result3 = to_valid_state_vector(state3)
    assert result3.shape == (4,)
    assert np.allclose(result3, [1, 0, 0, 0])

# === Segment 21 ===
import numpy as np
import pytest
from cirq.qis.states import quantum_state, QuantumState

def test_quantum_state_dtype_mismatch_executes_line_226_s21_1():
    """Test that quantum_state executes line 226 when a QuantumState is passed
    with a dtype that differs from the state's dtype.

    Line 225 is:  if copy or dtype and dtype != state.dtype:
    Line 226 is:      if dtype and dtype != state.dtype:

    To reach line 226, we must enter the outer block at line 225, which
    requires either `copy=True` or a `dtype` that differs from the state's
    dtype.
    """
    qs = quantum_state([1, 0, 0, 0], qid_shape=(4,), dtype=np.complex64)
    assert isinstance(qs, QuantumState)
    assert qs.dtype == np.complex64
    assert qs.qid_shape == (4,)
    new_qs = quantum_state(qs, dtype=np.complex128)
    assert isinstance(new_qs, QuantumState)
    assert new_qs.dtype == np.complex128
    assert new_qs.qid_shape == (4,)
    copied_qs = quantum_state(qs, copy=True)
    assert isinstance(copied_qs, QuantumState)
    assert copied_qs.qid_shape == (4,)
    both_qs = quantum_state(qs, copy=True, dtype=np.complex128)
    assert isinstance(both_qs, QuantumState)
    assert both_qs.dtype == np.complex128
    assert both_qs.qid_shape == (4,)

# === Segment 22 ===
import numpy as np
import pytest
import cirq
from cirq.qis.states import quantum_state

def test_quantum_state_int_out_of_range_high_s22_1():
    """Integer state >= product(qid_shape) should raise ValueError at line 259."""
    with pytest.raises(ValueError, match='Computational basis state is out of range'):
        quantum_state(5, qid_shape=(2,))

def test_quantum_state_int_out_of_range_negative_s22_2():
    """Negative integer state should raise ValueError at line 259."""
    with pytest.raises(ValueError, match='Computational basis state is out of range'):
        quantum_state(-1, qid_shape=(2,))

def test_quantum_state_int_out_of_range_multi_qubit_s22_3():
    """Out-of-range int for a 2-qubit system (dim=4)."""
    with pytest.raises(ValueError, match='Computational basis state is out of range'):
        quantum_state(4, qid_shape=(2, 2))

# === Segment 23 ===
import numpy as np
import pytest
from cirq.qis.states import quantum_state, QuantumState

def test_quantum_state_copy_non_quantum_state_executes_line_293_s23_1():
    """Test that quantum_state executes line 293 when a non-QuantumState
    is passed with copy=True and no dtype (or matching dtype).

    Line 289: if copy or dtype and dtype != data.dtype:
    Line 290:     if dtype and dtype != data.dtype:
    Line 291:         data = data.astype(dtype, casting='unsafe', copy=True)
    Line 292:     else:
    Line 293:         data = data.copy()   <-- TARGET LINE

    To reach line 293, we need:
    1. state is NOT a QuantumState (so we skip lines 217-235)
    2. copy=True OR (dtype is provided AND dtype != data.dtype) at line 289
    3. NOT (dtype is provided AND dtype != data.dtype) at line 290
       - This means either dtype is None, or dtype == data.dtype
    """
    arr = np.array([1, 0, 0, 0], dtype=np.complex64)
    qs = quantum_state(arr, qid_shape=(4,), copy=True)
    assert isinstance(qs, QuantumState)
    assert qs.qid_shape == (4,)
    assert qs.dtype == np.complex64
    assert qs.data is not arr
    qs2 = quantum_state([1 + 0j, 0 + 0j, 0 + 0j, 0 + 0j], qid_shape=(4,), copy=True)
    assert isinstance(qs2, QuantumState)
    assert qs2.qid_shape == (4,)
    arr3 = np.array([1, 0, 0, 0], dtype=np.complex64)
    qs3 = quantum_state(arr3, qid_shape=(4,), copy=True, dtype=np.complex64)
    assert isinstance(qs3, QuantumState)
    assert qs3.qid_shape == (4,)
    assert qs3.dtype == np.complex64
    assert qs3.data is not arr3

# === Segment 24 ===
import numpy as np
import pytest
from cirq.qis.states import infer_qid_shape

def test_infer_qid_shape_with_multiple_states_s24_1():
    """Test that infer_qid_shape executes line 396 (intersection_subset).

    Line 396 is inside the loop `for state in non_integer_states[1:]`, which
    only runs when at least two non-integer states are passed. The provided
    test cases all pass a single state (via QuantumState), so the loop body
    is never reached. Here we pass two state vectors directly to
    infer_qid_shape, forcing the loop to execute and the intersection_subset
    call to be evaluated.
    """
    state1 = np.array([1.0, 0.0], dtype=np.complex64)
    state2 = np.array([1.0, 0.0], dtype=np.complex64)
    result = infer_qid_shape(state1, state2)
    assert result == (2,)

def test_infer_qid_shape_with_multiple_states_dim4_s24_2():
    """Additional coverage: two dimension-4 states exercise intersection_subset
    with multiple candidate shapes."""
    state1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex64)
    state2 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex64)
    result = infer_qid_shape(state1, state2)
    assert isinstance(result, tuple)
    assert np.prod(result) == 4

# === Segment 25 ===
import numpy as np
import pytest
from cirq.qis.states import infer_qid_shape

def test_infer_qid_shape_from_integer_array_s25_1():
    """Line 430 executes when a 1-D integer-typed array is passed to
    _potential_qid_shapes via infer_qid_shape.

    A 1-D integer array is ambiguous: it could be per-qudit computational
    basis values (giving shape (1, 2)) or a full big-endian state index
    (giving shape (2,)).  Since the ambiguity cannot be resolved, the
    function raises a ValueError.
    """
    data = np.array([0, 1], dtype=np.int64)
    with pytest.raises(ValueError):
        infer_qid_shape(data)

# === Segment 26 ===
import pytest
from cirq.qis.states import _QidShapeSet

def test_intersection_subset_reaches_unfactorized_and_explicit_branch_s26_1():
    """Exercise the branch at line 495 of `_QidShapeSet.intersection_subset`.

    The controlling condition is:
        if self.unfactorized_total_dimension is not None and other.explicit_qid_shapes:

    To reach it we need:
      * `self` constructed with a non-None `unfactorized_total_dimension`, and
      * `other` constructed with a non-empty `explicit_qid_shapes` set.
    """
    self_set = _QidShapeSet(unfactorized_total_dimension=6)
    assert self_set.unfactorized_total_dimension is not None
    other_set = _QidShapeSet(explicit_qid_shapes={(2,), (3,)})
    assert other_set.explicit_qid_shapes
    result = self_set.intersection_subset(other_set)
    assert isinstance(result, _QidShapeSet)

# === Segment 27 ===
import pytest
from cirq.qis.states import _intersection_explicit_with_min_qudit_dims_qid_shapes

def test_intersection_explicit_with_min_qudit_dims_qid_shapes_s27_1():
    """Executes line 566: the `return {` of the intersection helper.

    The helper filters `explicit_qid_shapes` down to those shapes that
    (a) have the same number of qudits as `min_qudit_dimensions`, and
    (b) are component-wise >= `min_qudit_dimensions`.
    """
    explicit_qid_shapes = {(2, 2), (3, 3), (2, 3), (4,)}
    min_qudit_dimensions = (2, 2)
    result = _intersection_explicit_with_min_qudit_dims_qid_shapes(explicit_qid_shapes, min_qudit_dimensions)
    assert result == {(2, 2), (3, 3), (2, 3)}

def test_intersection_explicit_with_min_qudit_dims_qid_shapes_empty_s27_2():
    """Line 566 is also executed when the intersection is empty."""
    explicit_qid_shapes = {(2, 2), (3, 3)}
    min_qudit_dimensions = (4, 4)
    result = _intersection_explicit_with_min_qudit_dims_qid_shapes(explicit_qid_shapes, min_qudit_dimensions)
    assert result == set()

# === Segment 28 ===
import numpy as np
import pytest
from cirq.qis.states import to_valid_state_vector

def test_to_valid_state_vector_num_qubits_only_s28_1():
    """Test that to_valid_state_vector infers qid_shape from num_qubits.

    This specifically exercises line 818:
        qid_shape = (2,) * cast(int, num_qubits)
    by passing num_qubits=1 and leaving qid_shape=None.
    """
    sv = np.array([1.0, 0.0], dtype=np.complex128)
    result = to_valid_state_vector(sv, num_qubits=1)
    np.testing.assert_allclose(result, sv)
    assert result.shape == (2,)

def test_to_valid_state_vector_num_qubits_two_s28_2():
    """Test with two qubits to ensure the multiplication works for num_qubits > 1."""
    sv = np.zeros(4, dtype=np.complex128)
    sv[0] = 1.0
    result = to_valid_state_vector(sv, num_qubits=2)
    np.testing.assert_allclose(result, sv)
    assert result.shape == (4,)

# === Segment 29 ===
import numpy as np
import pytest
from cirq.qis.states import quantum_state

def test_qudit_values_out_of_range_raises_s29_1():
    """A qudit value >= its dimension should raise ValueError.

    This exercises `_qudit_values_to_state_tensor` (line 842) by passing
    per-qudit computational basis values where one value (3) is out of
    range for its dimension (3).  The call path is:

        quantum_state([0, 1, 3], qid_shape=(3, 3, 3))
          -> data = np.asarray([0, 1, 3])   # ndim==1, dtype.kind != 'c'
          -> len(qid_shape)=3 != prod(qid_shape)=27  (no ambiguity error)
          -> data.shape == (len(qid_shape),)  -> call
             _qudit_values_to_state_tensor(state_vector=data,
                                           qid_shape=(3,3,3), dtype=None)
          -> value 3 is not in [0, 3)  -> raise ValueError (line 842)
    """
    with pytest.raises(ValueError):
        quantum_state([0, 1, 3], qid_shape=(3, 3, 3))
