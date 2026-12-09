import numpy as np
import pytest

import cirq
from cirq.qis.states import (
    QuantumState,
    quantum_state,
    density_matrix,
    infer_qid_shape,
    bloch_vector_from_state_vector,
    density_matrix_from_state_vector,
    dirac_notation,
    to_valid_state_vector,
    validate_normalized_state_vector,
    validate_qid_shape,
    validate_indices,
    to_valid_density_matrix,
    validate_density_matrix,
    one_hot,
    eye_tensor,
    DEFAULT_COMPLEX_DTYPE,
)


# ---------------------------------------------------------------------------
# QuantumState
# ---------------------------------------------------------------------------

def test_quantum_state_state_vector_basic():
    data = np.array([1, 0], dtype=np.complex64)
    qs = QuantumState(data)
    assert qs.qid_shape == (2,)
    assert qs.dtype == np.complex64
    np.testing.assert_array_equal(qs.state_vector(), data)
    assert qs.state_tensor() is not None
    np.testing.assert_array_equal(qs.state_tensor(), data.reshape((2,)))
    np.testing.assert_allclose(qs.density_matrix(), np.outer(data, np.conj(data)))
    np.testing.assert_array_equal(qs.state_vector_or_density_matrix(), data)


def test_quantum_state_density_matrix_basic():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    qs = QuantumState(rho, qid_shape=(2,))
    assert qs.qid_shape == (2,)
    assert qs.state_vector() is None
    assert qs.state_tensor() is None
    np.testing.assert_array_equal(qs.density_matrix(), rho)
    np.testing.assert_array_equal(qs.state_vector_or_density_matrix(), rho)


def test_quantum_state_explicit_qid_shape():
    data = np.zeros(4, dtype=np.complex64)
    data[0] = 1
    qs = QuantumState(data, qid_shape=(4,))
    assert qs.qid_shape == (4,)
    assert qs.state_tensor().shape == (4,)


def test_quantum_state_validate_false_skips_validation():
    data = np.array([1, 1], dtype=np.complex64)  # not normalized
    qs = QuantumState(data, validate=False)
    assert qs.data is data


def test_quantum_state_validate_raises_on_bad_norm():
    data = np.array([1, 1], dtype=np.complex64)
    with pytest.raises(ValueError, match='not normalized'):
        QuantumState(data)


def test_quantum_state_validate_raises_on_bad_shape():
    data = np.zeros((3, 3), dtype=np.complex64)
    with pytest.raises(ValueError, match='Invalid quantum state'):
        QuantumState(data, qid_shape=(2,))


def test_quantum_state_validate_dtype_mismatch():
    data = np.array([1, 0], dtype=np.complex64)
    qs = QuantumState(data, validate=False)
    with pytest.raises(ValueError, match='invalid dtype'):
        qs.validate(dtype=np.complex128)


def test_quantum_state_validate_density_matrix_errors():
    rho = np.array([[0.5, 0], [0, 0.4]], dtype=np.complex64)
    qs = QuantumState(rho, qid_shape=(2,), validate=False)
    with pytest.raises(ValueError, match='trace'):
        qs.validate()


def test_quantum_state_validate_non_hermitian_density_matrix():
    rho = np.array([[0.5, 0.5j], [0.5j, 0.5]], dtype=np.complex64)
    qs = QuantumState(rho, qid_shape=(2,), validate=False)
    with pytest.raises(ValueError, match='Hermitian'):
        qs.validate()


# ---------------------------------------------------------------------------
# quantum_state
# ---------------------------------------------------------------------------

def test_quantum_state_from_int():
    qs = quantum_state(1, qid_shape=(2,))
    np.testing.assert_array_equal(qs.state_vector(), np.array([0, 1], dtype=np.complex64))


def test_quantum_state_from_int_requires_qid_shape():
    with pytest.raises(ValueError, match='ambiguous'):
        quantum_state(1)


def test_quantum_state_from_int_out_of_range():
    with pytest.raises(ValueError, match='out of range'):
        quantum_state(2, qid_shape=(2,))


def test_quantum_state_from_quantum_state_identity():
    qs = quantum_state(np.array([1, 0], dtype=np.complex64))
    qs2 = quantum_state(qs)
    assert qs2 is qs


def test_quantum_state_from_quantum_state_copy():
    qs = quantum_state(np.array([1, 0], dtype=np.complex64))
    qs2 = quantum_state(qs, copy=True)
    assert qs2 is not qs
    np.testing.assert_array_equal(qs2.data, qs.data)


def test_quantum_state_from_quantum_state_dtype_change():
    qs = quantum_state(np.array([1, 0], dtype=np.complex64))
    qs2 = quantum_state(qs, dtype=np.complex128)
    assert qs2.dtype == np.complex128


def test_quantum_state_from_quantum_state_qid_shape_mismatch():
    qs = quantum_state(np.array([1, 0], dtype=np.complex64))
    with pytest.raises(ValueError, match='qid shape'):
        quantum_state(qs, qid_shape=(4,))


def test_quantum_state_from_product_state():
    ps = cirq.KET_PLUS
    qs = quantum_state(ps)
    assert qs.qid_shape == (2,)
    np.testing.assert_allclose(qs.state_vector(), np.array([1, 1], dtype=np.complex64) / np.sqrt(2))


def test_quantum_state_from_product_state_qid_shape_mismatch():
    ps = cirq.KET_PLUS
    with pytest.raises(ValueError, match='qid shape'):
        quantum_state(ps, qid_shape=(4,))


def test_quantum_state_from_sequence():
    qs = quantum_state([1, 0], qid_shape=(2,))
    np.testing.assert_array_equal(qs.state_vector(), np.array([1, 0]))


def test_quantum_state_ambiguous_int_sequence():
    # For (1,), len=1, prod=1 -> ambiguous
    with pytest.raises(ValueError, match='ambiguous'):
        quantum_state(np.array([0]), qid_shape=(1,))


def test_quantum_state_qudit_values_to_state_tensor():
    # state of length len(qid_shape) with int dtype -> per-qudit values
    qs = quantum_state(np.array([1, 0]), qid_shape=(2, 2))
    expected = np.zeros(4, dtype=np.complex64)
    expected[2] = 1
    np.testing.assert_array_equal(qs.state_vector(), expected)


def test_quantum_state_qudit_values_out_of_bounds():
    with pytest.raises(ValueError, match='out of bounds'):
        quantum_state(np.array([2, 0]), qid_shape=(2, 2))


def test_quantum_state_copy_sequence():
    data = np.array([1, 0], dtype=np.complex64)
    qs = quantum_state(data, copy=True)
    assert qs.data is not data


def test_quantum_state_dtype_conversion():
    data = np.array([1, 0], dtype=np.complex64)
    qs = quantum_state(data, dtype=np.complex128)
    assert qs.dtype == np.complex128


# ---------------------------------------------------------------------------
# density_matrix
# ---------------------------------------------------------------------------

def test_density_matrix_basic():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    qs = density_matrix(rho)
    assert qs.qid_shape == (2,)
    np.testing.assert_array_equal(qs.density_matrix(), rho)


def test_density_matrix_non_square():
    with pytest.raises(ValueError, match='square'):
        density_matrix(np.zeros((2, 3), dtype=np.complex64))


def test_density_matrix_copy():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    qs = density_matrix(rho, copy=True)
    assert qs.data is not rho


def test_density_matrix_explicit_qid_shape():
    rho = np.eye(4, dtype=np.complex64) / 4
    qs = density_matrix(rho, qid_shape=(2, 2))
    assert qs.qid_shape == (2, 2)


# ---------------------------------------------------------------------------
# infer_qid_shape
# ---------------------------------------------------------------------------

def test_infer_qid_shape_no_states():
    with pytest.raises(ValueError, match='No states'):
        infer_qid_shape()


def test_infer_qid_shape_from_int():
    assert infer_qid_shape(3) == (4,)


def test_infer_qid_shape_from_state_vector():
    assert infer_qid_shape(np.zeros(4, dtype=np.complex64)) == (2, 2)


def test_infer_qid_shape_from_non_power_of_two():
    assert infer_qid_shape(np.zeros(3, dtype=np.complex64)) == (3,)


def test_infer_qid_shape_from_density_matrix():
    assert infer_qid_shape(np.zeros((4, 4), dtype=np.complex64)) == (2, 2)


def test_infer_qid_shape_from_quantum_state():
    qs = quantum_state(np.zeros(4, dtype=np.complex64), qid_shape=(4,))
    assert infer_qid_shape(qs) == (4,)


def test_infer_qid_shape_from_product_state():
    assert infer_qid_shape(cirq.KET_PLUS) == (2,)


def test_infer_qid_shape_multiple_states():
    assert infer_qid_shape(np.zeros(4, dtype=np.complex64), np.zeros(4, dtype=np.complex64)) == (2, 2)


def test_infer_qid_shape_int_too_high():
    with pytest.raises(ValueError, match='too high'):
        infer_qid_shape(10, np.zeros(4, dtype=np.complex64))


def test_infer_qid_shape_ambiguous():
    # A 1D int array of length 2 with qid_shape (2,2) is ambiguous
    with pytest.raises(ValueError):
        infer_qid_shape(np.array([0, 1]))


# ---------------------------------------------------------------------------
# bloch_vector_from_state_vector
# ---------------------------------------------------------------------------

def test_bloch_vector_zero_state():
    v = bloch_vector_from_state_vector(np.array([1, 0], dtype=np.complex64), 0)
    np.testing.assert_allclose(v, [0, 0, 1], atol=1e-6)


def test_bloch_vector_one_state():
    v = bloch_vector_from_state_vector(np.array([0, 1], dtype=np.complex64), 0)
    np.testing.assert_allclose(v, [0, 0, -1], atol=1e-6)


def test_bloch_vector_plus_state():
    v = bloch_vector_from_state_vector(
        np.array([1, 1], dtype=np.complex64) / np.sqrt(2), 0
    )
    np.testing.assert_allclose(v, [1, 0, 0], atol=1e-6)


def test_bloch_vector_second_qubit():
    state = np.zeros(4, dtype=np.complex64)
    state[0] = 1
    v = bloch_vector_from_state_vector(state, 1)
    np.testing.assert_allclose(v, [0, 0, 1], atol=1e-6)


# ---------------------------------------------------------------------------
# density_matrix_from_state_vector
# ---------------------------------------------------------------------------

def test_density_matrix_from_state_vector_full():
    sv = np.array([1, 0], dtype=np.complex64)
    rho = density_matrix_from_state_vector(sv)
    np.testing.assert_allclose(rho, np.outer(sv, np.conj(sv)))


def test_density_matrix_from_state_vector_indices():
    sv = np.array([1, 0, 0, 0], dtype=np.complex64)
    rho = density_matrix_from_state_vector(sv, [0])
    np.testing.assert_allclose(rho, [[1, 0], [0, 0]])


def test_density_matrix_from_state_vector_bad_indices():
    sv = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(IndexError):
        density_matrix_from_state_vector(sv, [5])


def test_density_matrix_from_state_vector_negative_index():
    sv = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(IndexError):
        density_matrix_from_state_vector(sv, [-1])


# ---------------------------------------------------------------------------
# dirac_notation
# ---------------------------------------------------------------------------

def test_dirac_notation_basic():
    s = dirac_notation(np.array([1, 0], dtype=np.complex64))
    assert s == '|0⟩'


def test_dirac_notation_superposition():
    s = dirac_notation(np.array([1, 1], dtype=np.complex64) / np.sqrt(2))
    assert '|0⟩' in s
    assert '|1⟩' in s


def test_dirac_notation_zero():
    s = dirac_notation(np.array([0, 0], dtype=np.complex64))
    assert s == '0'


def test_dirac_notation_wrong_size():
    with pytest.raises(ValueError, match='incorrect size'):
        dirac_notation(np.array([1, 0, 0], dtype=np.complex64), qid_shape=(2,))


def test_dirac_notation_imaginary():
    s = dirac_notation(np.array([1j, 0], dtype=np.complex64))
    assert 'j' in s


def test_dirac_notation_negative():
    s = dirac_notation(np.array([1, -1], dtype=np.complex64) / np.sqrt(2))
    assert ' - ' in s


def test_dirac_notation_qutrit():
    s = dirac_notation(np.array([1, 0, 0], dtype=np.complex64), qid_shape=(3,))
    assert s == '|0⟩'


# ---------------------------------------------------------------------------
# to_valid_state_vector
# ---------------------------------------------------------------------------

def test_to_valid_state_vector_basic():
    sv = to_valid_state_vector(np.array([1, 0], dtype=np.complex64), 1)
    np.testing.assert_array_equal(sv, [1, 0])


def test_to_valid_state_vector_from_int():
    sv = to_valid_state_vector(1, 1)
    np.testing.assert_array_equal(sv, [0, 1])


def test_to_valid_state_vector_qid_shape():
    sv = to_valid_state_vector(np.array([1, 0, 0], dtype=np.complex64), qid_shape=(3,))
    np.testing.assert_array_equal(sv, [1, 0, 0])


def test_to_valid_state_vector_num_qubits_mismatch():
    with pytest.raises(ValueError, match='num_qubits'):
        to_valid_state_vector(np.array([1, 0], dtype=np.complex64), 2)


def test_to_valid_state_vector_no_shape():
    with pytest.raises(ValueError, match='Failed to infer'):
        to_valid_state_vector(np.array([1, 0, 0, 0, 0], dtype=np.complex64))


def test_to_valid_state_vector_product_state():
    sv = to_valid_state_vector(cirq.KET_PLUS)
    np.testing.assert_allclose(sv, [1, 1] / np.sqrt(2), atol=1e-6)


def test_to_valid_state_vector_copies_ndarray():
    data = np.array([1, 0], dtype=np.complex64)
    sv = to_valid_state_vector(data, 1)
    assert sv is not data


# ---------------------------------------------------------------------------
# validate_normalized_state_vector
# ---------------------------------------------------------------------------

def test_validate_normalized_state_vector_ok():
    validate_normalized_state_vector(np.array([1, 0], dtype=np.complex64), qid_shape=(2,))


def test_validate_normalized_state_vector_bad_norm():
    with pytest.raises(ValueError, match='not normalized'):
        validate_normalized_state_vector(np.array([1, 1], dtype=np.complex64), qid_shape=(2,))


def test_validate_normalized_state_vector_bad_size():
    with pytest.raises(ValueError, match='incorrect size'):
        validate_normalized_state_vector(np.array([1, 0], dtype=np.complex64), qid_shape=(3,))


def test_validate_normalized_state_vector_bad_dtype():
    with pytest.raises(ValueError, match='invalid dtype'):
        validate_normalized_state_vector(
            np.array([1, 0], dtype=np.complex64), qid_shape=(2,), dtype=np.complex128
        )


# ---------------------------------------------------------------------------
# validate_qid_shape
# ---------------------------------------------------------------------------

def test_validate_qid_shape_none():
    assert validate_qid_shape(np.zeros(4), None) == (2, 2)


def test_validate_qid_shape_explicit():
    assert validate_qid_shape(np.zeros(3), (3,)) == (3,)


def test_validate_qid_shape_mismatch():
    with pytest.raises(ValueError, match='not a power of two'):
        validate_qid_shape(np.zeros(3), (2,))


# ---------------------------------------------------------------------------
# validate_indices
# ---------------------------------------------------------------------------

def test_validate_indices_ok():
    validate_indices(3, [0, 1, 2])


def test_validate_indices_negative():
    with pytest.raises(IndexError, match='Negative'):
        validate_indices(3, [-1])


def test_validate_indices_out_of_range():
    with pytest.raises(IndexError, match='Out of range'):
        validate_indices(3, [3])


# ---------------------------------------------------------------------------
# to_valid_density_matrix
# ---------------------------------------------------------------------------

def test_to_valid_density_matrix_from_matrix():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    out = to_valid_density_matrix(rho, 1)
    np.testing.assert_array_equal(out, rho)


def test_to_valid_density_matrix_from_state_vector():
    sv = np.array([1, 0], dtype=np.complex64)
    out = to_valid_density_matrix(sv, 1)
    np.testing.assert_allclose(out, np.outer(sv, np.conj(sv)))


def test_to_valid_density_matrix_from_int():
    out = to_valid_density_matrix(0, 1)
    np.testing.assert_allclose(out, [[1, 0], [0, 0]])


def test_to_valid_density_matrix_tensor_shape():
    rho = np.zeros((2, 2, 2, 2), dtype=np.complex64)
    rho[0, 0, 0, 0] = 1
    out = to_valid_density_matrix(rho, qid_shape=(2, 2))
    assert out.shape == (4, 4)


def test_to_valid_density_matrix_no_shape():
    with pytest.raises(ValueError, match='num_qubits or qid_shape'):
        to_valid_density_matrix(np.array([[1, 0], [0, 0]], dtype=np.complex64))


# ---------------------------------------------------------------------------
# validate_density_matrix
# ---------------------------------------------------------------------------

def test_validate_density_matrix_ok():
    validate_density_matrix(np.array([[1, 0], [0, 0]], dtype=np.complex64), qid_shape=(2,))


def test_validate_density_matrix_bad_shape():
    with pytest.raises(ValueError, match='Incorrect shape'):
        validate_density_matrix(np.zeros((3, 3), dtype=np.complex64), qid_shape=(2,))


def test_validate_density_matrix_bad_trace():
    with pytest.raises(ValueError, match='trace'):
        validate_density_matrix(np.array([[0.5, 0], [0, 0.4]], dtype=np.complex64), qid_shape=(2,))


def test_validate_density_matrix_not_hermitian():
    with pytest.raises(ValueError, match='Hermitian'):
        validate_density_matrix(
            np.array([[0.5, 0.5j], [0.5j, 0.5]], dtype=np.complex64), qid_shape=(2,)
        )


def test_validate_density_matrix_not_psd():
    with pytest.raises(ValueError, match='positive semidefinite'):
        validate_density_matrix(
            np.array([[1.5, 0], [0, -0.5]], dtype=np.complex64), qid_shape=(2,)
        )


def test_validate_density_matrix_bad_dtype():
    with pytest.raises(ValueError, match='Incorrect dtype'):
        validate_density_matrix(
            np.array([[1, 0], [0, 0]], dtype=np.complex64),
            qid_shape=(2,),
            dtype=np.complex128,
        )


# ---------------------------------------------------------------------------
# one_hot
# ---------------------------------------------------------------------------

def test_one_hot_int_shape():
    out = one_hot(index=1, shape=3, dtype=np.complex64)
    np.testing.assert_array_equal(out, [0, 1, 0])


def test_one_hot_default_index():
    out = one_hot(shape=3, dtype=np.complex64)
    np.testing.assert_array_equal(out, [1, 0, 0])


def test_one_hot_tuple_shape():
    out = one_hot(index=(1, 0), shape=(2, 2), dtype=np.complex64)
    expected = np.zeros((2, 2), dtype=np.complex64)
    expected[1, 0] = 1
    np.testing.assert_array_equal(out, expected)


def test_one_hot_default_tuple_index():
    out = one_hot(shape=(2, 2), dtype=np.complex64)
    expected = np.zeros((2, 2), dtype=np.complex64)
    expected[0, 0] = 1
    np.testing.assert_array_equal(out, expected)


def test_one_hot_custom_value():
    out = one_hot(index=0, shape=2, value=5, dtype=np.int64)
    np.testing.assert_array_equal(out, [5, 0])


# ---------------------------------------------------------------------------
# eye_tensor
# ---------------------------------------------------------------------------

def test_eye_tensor_basic():
    out = eye_tensor((2,), dtype=np.complex64)
    assert out.shape == (2, 2)
    np.testing.assert_array_equal(out, np.eye(2, dtype=np.complex64))


def test_eye_tensor_multi():
    out = eye_tensor((2, 2), dtype=np.complex64)
    assert out.shape == (2, 2, 2, 2)
    np.testing.assert_array_equal(out.reshape(4, 4), np.eye(4, dtype=np.complex64))


def test_eye_tensor_qutrit():
    out = eye_tensor((3,), dtype=np.complex64)
    assert out.shape == (3, 3)
    np.testing.assert_array_equal(out, np.eye(3, dtype=np.complex64))


# ---------------------------------------------------------------------------
# DEFAULT_COMPLEX_DTYPE
# ---------------------------------------------------------------------------

def test_default_complex_dtype():
    assert DEFAULT_COMPLEX_DTYPE == np.complex64