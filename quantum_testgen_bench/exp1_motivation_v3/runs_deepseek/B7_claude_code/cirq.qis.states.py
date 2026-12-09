"""Deterministic unit tests for the installed module ``cirq.qis.states``."""

import numpy as np
import pytest

import cirq
from cirq import value
from cirq.qis import states
from cirq.qis.states import (
    QuantumState,
    quantum_state,
    density_matrix,
    infer_qid_shape,
    bloch_vector_from_state_vector,
    density_matrix_from_state_vector,
    dirac_notation,
    to_valid_state_vector,
    to_valid_density_matrix,
    validate_normalized_state_vector,
    validate_density_matrix,
    validate_qid_shape,
    validate_indices,
    one_hot,
    eye_tensor,
)


# --------------------------------------------------------------------------- helpers


def _bell():
    """A 2-qubit Bell state as a complex64 state vector."""
    return (np.array([1, 1, 0, 0]) / np.sqrt(2)).astype(np.complex64)


def _bell_psi_plus():
    """(|00> + |11>) / sqrt(2)."""
    return (np.array([1, 0, 0, 1]) / np.sqrt(2)).astype(np.complex64)


def _product_zero_state():
    q = cirq.LineQubit.range(2)
    return value.ProductState({q[0]: value.KET_ZERO, q[1]: value.KET_ZERO})


def _product_plus_state():
    q = cirq.LineQubit.range(2)
    return value.ProductState({q[0]: value.KET_PLUS, q[1]: value.KET_ZERO})


# --------------------------------------------------------------------------- QuantumState


def test_quantum_state_init_infers_shape_and_dtype():
    sv = _bell_psi_plus()
    qs = QuantumState(sv)
    assert qs.qid_shape == (2, 2)
    assert qs.data is sv
    assert qs.dtype == np.dtype(np.complex64)


def test_quantum_state_explicit_shape():
    qs = QuantumState(_bell_psi_plus(), (2, 2))
    assert qs.qid_shape == (2, 2)


def test_quantum_state_dim_property():
    assert QuantumState(np.zeros(8, dtype=np.complex64), (2, 2, 2))._dim == 8


def test_quantum_state_validate_false_allows_unnormalized():
    qs = QuantumState(np.array([1.0, 1.0], dtype=np.complex64), validate=False)
    assert qs.qid_shape == (2,)


def test_quantum_state_invalid_shape_raises_value_error():
    with pytest.raises(ValueError, match='Invalid quantum state'):
        QuantumState(np.zeros((3, 4), dtype=np.complex64), (4, 4))


def test_quantum_state_ambiguous_shape_raises():
    with pytest.raises(ValueError, match='ambiguous'):
        QuantumState(np.zeros((2, 2), dtype=np.complex64))


def test_quantum_state_state_vector_matches_input():
    sv = _bell_psi_plus()
    np.testing.assert_allclose(QuantumState(sv).state_vector(), sv, atol=1e-6)


def test_quantum_state_state_tensor_matches_input():
    sv = _bell_psi_plus()
    np.testing.assert_allclose(QuantumState(sv).state_tensor(), sv.reshape(2, 2), atol=1e-6)


def test_quantum_state_state_tensor_shape():
    assert QuantumState(_bell_psi_plus()).state_tensor().shape == (2, 2)


def test_quantum_state_density_matrix_from_state_vector():
    sv = _bell_psi_plus()
    rho = QuantumState(sv).density_matrix()
    np.testing.assert_allclose(rho, np.outer(sv, np.conj(sv)), atol=1e-6)
    assert rho.shape == (4, 4)


def test_quantum_state_density_matrix_input():
    sv = _bell_psi_plus()
    rho = (np.outer(sv, np.conj(sv))).astype(np.complex64)
    qs = QuantumState(rho, (2, 2))
    assert qs._is_density_matrix()
    assert qs.state_vector() is None
    assert qs.state_tensor() is None
    assert qs.density_matrix() is rho


def test_quantum_state_state_vector_or_density_matrix_pure():
    sv = _bell_psi_plus()
    np.testing.assert_allclose(
        QuantumState(sv).state_vector_or_density_matrix(), sv, atol=1e-6
    )


def test_quantum_state_state_vector_or_density_matrix_mixed():
    sv = _bell_psi_plus()
    rho = np.outer(sv, np.conj(sv)).astype(np.complex64)
    np.testing.assert_allclose(
        QuantumState(rho, (2, 2)).state_vector_or_density_matrix(), rho, atol=1e-6
    )


def test_quantum_state_validate_dtype_mismatch():
    qs = QuantumState(np.array([1, 0], dtype=np.complex64))
    with pytest.raises(ValueError, match='invalid dtype'):
        qs.validate(dtype=np.complex128)


def test_quantum_state_validate_not_normalized():
    qs = QuantumState(np.array([1.0, 1.0], dtype=np.complex64), validate=False)
    with pytest.raises(ValueError, match='not normalized'):
        qs.validate()


def test_quantum_state_is_density_matrix_private_pure():
    assert not QuantumState(_bell_psi_plus())._is_density_matrix()


def test_quantum_state_is_density_matrix_private_mixed():
    sv = _bell_psi_plus()
    rho = np.outer(sv, np.conj(sv)).astype(np.complex64)
    assert QuantumState(rho, (2, 2))._is_density_matrix()


def test_quantum_state_tensor_input():
    tensor = _bell_psi_plus().reshape(2, 2)
    qs = QuantumState(tensor, (2, 2))
    assert qs.qid_shape == (2, 2)
    np.testing.assert_allclose(qs.state_vector(), _bell_psi_plus(), atol=1e-6)


# --------------------------------------------------------------------------- quantum_state


def test_quantum_state_from_int():
    qs = quantum_state(1, qid_shape=(2,))
    np.testing.assert_allclose(qs.state_vector(), np.array([0, 1], dtype=np.complex64))


def test_quantum_state_from_int_default_dtype():
    qs = quantum_state(0, qid_shape=(2,))
    assert qs.data.dtype == np.dtype(np.complex64)


def test_quantum_state_from_int_no_shape_is_ambiguous():
    with pytest.raises(ValueError, match='ambiguous'):
        quantum_state(1)


def test_quantum_state_from_int_out_of_range():
    with pytest.raises(ValueError, match='out of range'):
        quantum_state(4, qid_shape=(2,))


def test_quantum_state_from_int_negative_is_out_of_range():
    with pytest.raises(ValueError, match='out of range'):
        quantum_state(-1, qid_shape=(2,))


def test_quantum_state_from_quantum_state_returns_same_object():
    qs = QuantumState(_bell_psi_plus())
    assert quantum_state(qs) is qs


def test_quantum_state_from_quantum_state_shape_mismatch():
    qs = QuantumState(_bell_psi_plus())
    with pytest.raises(ValueError, match='must be the same'):
        quantum_state(qs, (2,))


def test_quantum_state_from_quantum_state_copy():
    qs = QuantumState(_bell_psi_plus())
    out = quantum_state(qs, copy=True)
    assert out is not qs
    np.testing.assert_allclose(out.data, qs.data, atol=1e-6)


def test_quantum_state_from_quantum_state_dtype_cast():
    out = quantum_state(QuantumState(_bell_psi_plus()), dtype=np.complex128)
    assert out.data.dtype == np.dtype(np.complex128)


def test_quantum_state_from_product_state():
    out = quantum_state(_product_zero_state())
    np.testing.assert_allclose(out.state_vector(), np.array([1, 0, 0, 0], dtype=np.complex64))


def test_quantum_state_from_product_state_default_dtype():
    assert quantum_state(_product_zero_state()).data.dtype == np.dtype(np.complex64)


def test_quantum_state_product_state_shape_mismatch():
    with pytest.raises(ValueError, match='must be the same'):
        quantum_state(_product_zero_state(), (2, 2, 2))


def test_quantum_state_from_per_qudit_values():
    out = quantum_state([0, 1], qid_shape=(2, 2))
    np.testing.assert_allclose(out.state_vector(), np.array([0, 1, 0, 0], dtype=np.complex64))


def test_quantum_state_len_equals_product_is_ambiguous():
    with pytest.raises(ValueError, match='ambiguous'):
        quantum_state([0, 1], qid_shape=(2, 1))


def test_quantum_state_per_qudit_values_out_of_bounds():
    with pytest.raises(ValueError, match='out of bounds'):
        quantum_state([0, 3], qid_shape=(2, 2))


def test_quantum_state_from_ndarray_copy_does_not_alias():
    sv = _bell_psi_plus()
    assert quantum_state(sv, copy=True).data is not sv


def test_quantum_state_from_ndarray_no_copy_aliases():
    sv = _bell_psi_plus()
    assert quantum_state(sv).data is sv


def test_quantum_state_from_ndarray_dtype_match_keeps_object():
    sv = _bell_psi_plus()
    assert quantum_state(sv, dtype=np.complex64).data is sv


def test_quantum_state_validate_false_skips_check():
    qs = quantum_state(np.array([1.0, 1.0], dtype=np.complex64), (2,), validate=False)
    assert qs.qid_shape == (2,)


# --------------------------------------------------------------------------- density_matrix


def test_density_matrix_basic():
    sv = _bell_psi_plus()
    rho = np.outer(sv, np.conj(sv)).astype(np.complex64)
    qs = density_matrix(rho, (2, 2))
    assert qs.qid_shape == (2, 2)
    np.testing.assert_allclose(qs.density_matrix(), rho, atol=1e-6)


def test_density_matrix_infers_shape_power_of_two():
    rho = (np.eye(4) / 4).astype(np.complex64)
    assert density_matrix(rho).qid_shape == (2, 2)


def test_density_matrix_not_square_raises():
    with pytest.raises(ValueError, match='square matrix'):
        density_matrix(np.zeros((2, 4), dtype=np.complex64))


def test_density_matrix_not_2d_raises():
    with pytest.raises(ValueError, match='square matrix'):
        density_matrix(np.zeros(3, dtype=np.complex64))


def test_density_matrix_copy_does_not_alias():
    rho = (np.eye(4) / 4).astype(np.complex64)
    assert density_matrix(rho, copy=True).data is not rho


def test_density_matrix_no_copy_aliases():
    rho = (np.eye(4) / 4).astype(np.complex64)
    assert density_matrix(rho).data is rho


def test_density_matrix_qid_shape_qutrit():
    assert density_matrix((np.eye(3) / 3).astype(np.complex64)).qid_shape == (3,)


def test_density_matrix_validate_false():
    qs = density_matrix(np.eye(2, dtype=np.complex64) * 5, (2,), validate=False)
    assert qs.qid_shape == (2,)

