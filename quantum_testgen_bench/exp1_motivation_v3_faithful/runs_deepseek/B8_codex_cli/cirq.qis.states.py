"""Deterministic pytest suite for the installed ``cirq.qis.states`` module."""

import numpy as np
import pytest

import cirq
import cirq.qis.states as states


def _ps_01():
    """Two-qubit product state |01>."""
    q = cirq.LineQubit
    return cirq.ProductState({q(0): cirq.KET_ZERO, q(1): cirq.KET_ONE})


# ---------------------------------------------------------------------------
# Constants / module surface
# ---------------------------------------------------------------------------

def test_default_complex_dtype():
    assert states.DEFAULT_COMPLEX_DTYPE == np.complex64
    assert np.dtype(states.DEFAULT_COMPLEX_DTYPE) == np.dtype(np.complex64)


def test_public_symbols_exist():
    for name in [
        "QuantumState",
        "quantum_state",
        "density_matrix",
        "infer_qid_shape",
        "bloch_vector_from_state_vector",
        "density_matrix_from_state_vector",
        "dirac_notation",
        "to_valid_state_vector",
        "to_valid_density_matrix",
        "validate_normalized_state_vector",
        "validate_density_matrix",
        "validate_qid_shape",
        "validate_indices",
        "one_hot",
        "eye_tensor",
    ]:
        assert hasattr(states, name), name


# ---------------------------------------------------------------------------
# one_hot / eye_tensor
# ---------------------------------------------------------------------------

def test_one_hot_default_index_int_shape():
    r = states.one_hot(shape=4, dtype=np.complex64)
    assert r.shape == (4,)
    assert r.dtype == np.complex64
    np.testing.assert_array_equal(r, [1, 0, 0, 0])


def test_one_hot_explicit_index_and_value():
    r = states.one_hot(index=2, shape=4, value=5, dtype=np.int64)
    np.testing.assert_array_equal(r, [0, 0, 5, 0])


def test_one_hot_tuple_shape_default_index():
    r = states.one_hot(shape=(2, 3), dtype=np.int32)
    assert r.shape == (2, 3)
    assert r[0, 0] == 1
    assert r.sum() == 1


def test_one_hot_tuple_index():
    r = states.one_hot(index=(1, 2), shape=(2, 3), dtype=np.int32)
    assert r[1, 2] == 1
    assert r.sum() == 1


def test_one_hot_index_out_of_bounds_raises():
    with pytest.raises(IndexError):
        states.one_hot(index=5, shape=3, dtype=np.complex64)


def test_eye_tensor_qubits():
    t = states.eye_tensor((2, 2), dtype=np.complex64)
    assert t.shape == (2, 2, 2, 2)
    assert t.dtype == np.complex64
    assert t[0, 0, 0, 0] == 1
    assert t[1, 1, 1, 1] == 1
    assert t[0, 1, 0, 1] == 1
    assert t[0, 1, 1, 0] == 0


def test_eye_tensor_single_qudit():
    t = states.eye_tensor((3,), dtype=np.float64)
    np.testing.assert_array_equal(t, np.eye(3))


# ---------------------------------------------------------------------------
# _infer_qid_shape_from_dimension / _qid_shape_from_args
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "dim,expected",
    [(1, ()), (2, (2,)), (4, (2, 2)), (8, (2, 2, 2)), (3, (3,)), (6, (6,)), (0, (0,))],
)
def test_infer_qid_shape_from_dimension(dim, expected):
    assert states._infer_qid_shape_from_dimension(dim) == expected


def test_qid_shape_from_args_both_none():
    with pytest.raises(ValueError, match="Both were None"):
        states._qid_shape_from_args(None, None)


def test_qid_shape_from_args_num_qubits_only():
    assert states._qid_shape_from_args(3, None) == (2, 2, 2)


def test_qid_shape_from_args_qid_shape_only():
    assert states._qid_shape_from_args(None, (2, 3)) == (2, 3)


def test_qid_shape_from_args_agreeing():
    assert states._qid_shape_from_args(2, (3, 3)) == (3, 3)


def test_qid_shape_from_args_mismatch():
    with pytest.raises(ValueError, match="num_qubits != len\\(qid_shape\\)"):
        states._qid_shape_from_args(3, (2, 2))


# ---------------------------------------------------------------------------
# infer_qid_shape
# ---------------------------------------------------------------------------

def test_infer_qid_shape_no_states():
    with pytest.raises(ValueError, match="No states were specified"):
        states.infer_qid_shape()


def test_infer_qid_shape_all_ints():
    assert states.infer_qid_shape(0, 3, 1) == (4,)


def test_infer_qid_shape_single_int():
    assert states.infer_qid_shape(7) == (8,)


def test_infer_qid_shape_power_of_two_vector():
    assert states.infer_qid_shape(np.zeros(4, dtype=np.complex64)) == (2, 2)


def test_infer_qid_shape_non_power_of_two_vector():
    assert states.infer_qid_shape(np.zeros(3, dtype=np.complex64)) == (3,)


def test_infer_qid_shape_state_tensor():
    assert states.infer_qid_shape(np.zeros((2, 2, 2), dtype=np.complex64)) == (2, 2, 2)


def test_infer_qid_shape_int_vector_is_ambiguous():
    with pytest.raises(ValueError, match="ambiguous"):
        states.infer_qid_shape(np.array([0, 1]))


def test_infer_qid_shape_2d_matrix_ambiguous():
    with pytest.raises(ValueError, match="ambiguous"):
        states.infer_qid_shape(np.zeros((2, 3), dtype=np.complex64))


def test_infer_qid_shape_from_quantum_state():
    sv = states.to_valid_state_vector(0, qid_shape=(2, 3))
    qs = states.quantum_state(sv, qid_shape=(2, 3))
    assert states.infer_qid_shape(qs) == (2, 3)


def test_infer_qid_shape_int_too_high_for_other_states():
    with pytest.raises(ValueError, match="too high"):
        states.infer_qid_shape(7, np.zeros(4, dtype=np.complex64))


def test_infer_qid_shape_int_compatible():
    assert states.infer_qid_shape(3, np.zeros(4, dtype=np.complex64)) == (2, 2)


def test_infer_qid_shape_from_product_state():
    ps = _ps_01()
    assert states.infer_qid_shape(ps) == (2, 2)


# ---------------------------------------------------------------------------
# QuantumState
# ---------------------------------------------------------------------------

def test_quantum_state_basic_state_vector():
    qs = states.quantum_state(np.array([1, 0], dtype=np.complex64))
    assert qs.qid_shape == (2,)
    assert qs.dtype == np.complex64
    np.testing.assert_array_equal(qs.state_vector(), [1, 0])


def test_quantum_state_infers_qid_shape_from_vector():
    data = np.zeros(4, dtype=np.complex64)
    data[0] = 1
    qs = states.quantum_state(data)
    assert qs.qid_shape == (2, 2)


def test_quantum_state_state_tensor_and_vector_shapes():
    data = np.zeros(4, dtype=np.complex64)
    data[0] = 1
    qs = states.quantum_state(data)
    assert qs.state_tensor().shape == (2, 2)
    assert qs.state_vector().shape == (4,)


def test_quantum_state_from_int():
    qs = states.quantum_state(3, qid_shape=(2, 2))
    assert qs.dtype == np.complex64
    np.testing.assert_array_equal(qs.state_vector(), [0, 0, 0, 1])


def test_quantum_state_int_requires_shape():
    with pytest.raises(ValueError, match="ambiguous"):
        states.quantum_state(3)


def test_quantum_state_int_out_of_range():
    with pytest.raises(ValueError, match="out of range"):
        states.quantum_state(4, qid_shape=(2, 2))


def test_quantum_state_int_negative_out_of_range():
    with pytest.raises(ValueError, match="out of range"):
        states.quantum_state(-1, qid_shape=(2,))


def test_quantum_state_qid_shape_mismatch():
    qs = states.quantum_state(np.array([1, 0], dtype=np.complex64))
    with pytest.raises(ValueError, match="must be the same"):
        states.quantum_state(qs, qid_shape=(2, 2))


def test_quantum_state_passthrough_identity():
    qs = states.quantum_state(np.array([1, 0], dtype=np.complex64))
    assert states.quantum_state(qs) is qs


def test_quantum_state_copy_creates_new_data():
    data = np.array([1, 0], dtype=np.complex64)
    qs = states.quantum_state(states.quantum_state(data))
    qs2 = states.quantum_state(qs, copy=True)
    assert qs2 is not qs
    assert not np.shares_memory(qs2.data, qs.data)
    np.testing.assert_array_equal(qs2.data, qs.data)


def test_quantum_state_dtype_conversion():
    qs = states.quantum_state(np.array([1, 0], dtype=np.complex64))
    qs2 = states.quantum_state(qs, dtype=np.complex128)
    assert qs2.dtype == np.complex128
    assert qs.dtype == np.complex64


def test_quantum_state_no_validate_allows_invalid():
    qs = states.quantum_state(np.array([2, 0], dtype=np.complex64), validate=False)
    assert qs.qid_shape == (2,)


def test_quantum_state_off_diagonal_not_normalized():
    with pytest.raises(ValueError, match="normalized"):
        states.quantum_state(np.array([0, 0], dtype=np.complex64))


def test_quantum_state_qudit_values_to_tensor():
    qs = states.quantum_state(np.array([0, 1]), qid_shape=(2, 2))
    tensor = qs.state_tensor()
    assert tensor.shape == (2, 2)
    assert tensor[0, 1] == 1
    assert tensor.sum() == 1


def test_quantum_state_qudit_values_out_of_bounds():
    with pytest.raises(ValueError, match="out of bounds"):
        states.quantum_state(np.array([0, 5]), qid_shape=(2, 2))


def test_quantum_state_product_state():
    qs = states.quantum_state(_ps_01())
    assert qs.qid_shape == (2, 2)
    assert qs.dtype == np.complex64


def test_quantum_state_product_state_shape_mismatch():
    with pytest.raises(ValueError, match="must be the same"):
        states.quantum_state(_ps_01(), qid_shape=(2,))


def test_quantum_state_density_matrix_data():
    dm = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex64)
    qs = states.quantum_state(dm, qid_shape=(2,))
    assert qs.state_vector() is None
    assert qs.state_tensor() is None
    np.testing.assert_allclose(qs.density_matrix(), dm)
    np.testing.assert_allclose(qs.state_vector_or_density_matrix(), dm)


def test_quantum_state_state_vector_or_density_matrix_pure():
    qs = states.quantum_state(np.array([1, 0], dtype=np.complex64))
    np.testing.assert_array_equal(qs.state_vector_or_density_matrix(), [1, 0])


def test_quantum_state_density_matrix_from_vector():
    qs = states.quantum_state(np.array([1, 0], dtype=np.complex64))
    np.testing.assert_allclose(qs.density_matrix(), [[1, 0], [0, 0]])


def test_quantum_state_validate_incompatible_shape():
    qs = states.QuantumState(np.zeros(3, dtype=np.complex64), qid_shape=(2, 2), validate=False)
    with pytest.raises(ValueError, match="Invalid quantum state"):
        qs.validate()


def test_quantum_state_validate_dtype_mismatch():
    qs = states.quantum_state(np.array([1, 0], dtype=np.complex64), validate=False)
    with pytest.raises(ValueError, match="invalid dtype"):
        qs.validate(dtype=np.complex128)


def test_quantum_state_is_density_matrix_flag():
    pure = states.quantum_state(np.array([1, 0], dtype=np.complex64))
    mixed = states.quantum_state(np.eye(2, dtype=np.complex64) / 2, qid_shape=(2,))
    assert not pure._is_density_matrix()
    assert mixed._is_density_matrix()


# ---------------------------------------------------------------------------
# density_matrix()
# ---------------------------------------------------------------------------

def test_density_matrix_from_matrix_infers_shape():
    qs = states.density_matrix(np.eye(4, dtype=np.complex64) / 4)
    assert qs.qid_shape == (2, 2)


def test_density_matrix_non_square_raises():
    with pytest.raises(ValueError, match="square matrix"):
        states.density_matrix(np.zeros((2, 3), dtype=np.complex64))


def test_density_matrix_copy():
    dm = np.eye(2, dtype=np.complex64) / 2
    qs = states.density_matrix(dm, qid_shape=(2,), copy=True)
    assert not np.shares_memory(qs.data, dm)


def test_density_matrix_no_copy_shares_memory():
    dm = np.eye(2, dtype=np.complex64) / 2
    qs = states.density_matrix(dm, qid_shape=(2,))
    assert np.shares_memory(qs.data, dm)


def test_density_matrix_invalid_trace():
    with pytest.raises(ValueError, match="trace 1"):
        states.density_matrix(np.eye(2, dtype=np.complex64), qid_shape=(2,))


# ---------------------------------------------------------------------------
# validate_normalized_state_vector
# ---------------------------------------------------------------------------

def test_validate_normalized_state_vector_ok():
    states.validate_normalized_state_vector(
        np.array([1, 0], dtype=np.complex64), qid_shape=(2,)
    )


def test_validate_normalized_state_vector_dtype():
    with pytest.raises(ValueError, match="invalid dtype"):
        states.validate_normalized_state_vector(
            np.array([1, 0], dtype=np.complex64), qid_shape=(2,), dtype=np.complex128
        )


def test_validate_normalized_state_vector_size():
    with pytest.raises(ValueError, match="incorrect size"):
        states.validate_normalized_state_vector(
            np.array([1, 0], dtype=np.complex64), qid_shape=(2, 2)
        )


def test_validate_normalized_state_vector_norm():
    with pytest.raises(ValueError, match="not normalized"):
        states.validate_normalized_state_vector(
            np.array([1, 1], dtype=np.complex64), qid_shape=(2,)
        )


def test_validate_normalized_state_vector_atol():
    states.validate_normalized_state_vector(
        np.array([1, 0], dtype=np.complex64), qid_shape=(2,), atol=1e-3
    )


# ---------------------------------------------------------------------------
# validate_density_matrix
# ---------------------------------------------------------------------------

def test_validate_density_matrix_ok():
    states.validate_density_matrix(np.eye(2, dtype=np.complex64) / 2, qid_shape=(2,))


def test_validate_density_matrix_dtype_error():
    with pytest.raises(ValueError, match="Incorrect dtype"):
        states.validate_density_matrix(
            np.eye(2, dtype=np.complex128) / 2, qid_shape=(2,), dtype=np.complex64
        )


def test_validate_density_matrix_shape_error():
    with pytest.raises(ValueError, match="Incorrect shape"):
        states.validate_density_matrix(np.eye(3, dtype=np.complex64) / 3, qid_shape=(2,))


def test_validate_density_matrix_not_hermitian():
    m = np.array([[0.5, 0.5], [0.0, 0.5]], dtype=np.complex64)
    with pytest.raises(ValueError, match="not Hermitian"):
        states.validate_density_matrix(m, qid_shape=(2,))


def test_validate_density_matrix_trace_error():
    with pytest.raises(ValueError, match="trace 1"):
        states.validate_density_matrix(np.eye(2, dtype=np.complex64), qid_shape=(2,))


def test_validate_density_matrix_not_psd():
    m = np.array([[2.0, 0.0], [0.0, -1.0]], dtype=np.complex64)
    with pytest.raises(ValueError, match="positive semidefinite"):
        states.validate_density_matrix(m, qid_shape=(2,))


# ---------------------------------------------------------------------------
# validate_qid_shape / validate_indices
# ---------------------------------------------------------------------------

def test_validate_qid_shape_infers():
    assert states.validate_qid_shape(np.zeros(4), None) == (2, 2)


def test_validate_qid_shape_non_power_of_two():
    with pytest.raises(ValueError, match="power of two"):
        states.validate_qid_shape(np.zeros(3), None)


def test_validate_qid_shape_given():
    assert states.validate_qid_shape(np.zeros(6), (2, 3)) == (2, 3)


def test_validate_qid_shape_mismatch():
    with pytest.raises(ValueError, match="not a product"):
        states.validate_qid_shape(np.zeros(6), (2, 2))


def test_validate_indices_ok():
    states.validate_indices(3, [0, 1, 2])


@pytest.mark.parametrize("indices", [[-1], [0, -3]])
def test_validate_indices_negative(indices):
    with pytest.raises(IndexError, match="Negative index"):
        states.validate_indices(3, indices)


def test_validate_indices_out_of_range():
    with pytest.raises(IndexError, match="Out of range"):
        states.validate_indices(3, [3])


# ---------------------------------------------------------------------------
# to_valid_state_vector
# ---------------------------------------------------------------------------

def test_to_valid_state_vector_int_num_qubits():
    v = states.to_valid_state_vector(1, 2)
    np.testing.assert_array_equal(v, [0, 1, 0, 0])


def test_to_valid_state_vector_int_qid_shape():
    v = states.to_valid_state_vector(0, qid_shape=(3,))
    np.testing.assert_array_equal(v, [1, 0, 0])


def test_to_valid_state_vector_from_array():
    v = states.to_valid_state_vector(np.array([1, 0], dtype=np.complex64), 1)
    np.testing.assert_array_equal(v, [1, 0])


def test_to_valid_state_vector_copies_input():
    src = np.array([1, 0], dtype=np.complex64)
    v = states.to_valid_state_vector(src, 1)
    src[0] = 0
    np.testing.assert_array_equal(v, [1, 0])


def test_to_valid_state_vector_num_qubits_none_infers():
    v = states.to_valid_state_vector(np.array([1, 0], dtype=np.complex64))
    np.testing.assert_array_equal(v, [1, 0])


def test_to_valid_state_vector_both_none_uninferable():
    with pytest.raises(ValueError, match="Please specify the qid shape"):
        states.to_valid_state_vector(np.array([0, 1]))


def test_to_valid_state_vector_num_qubits_shape_mismatch():
    with pytest.raises(ValueError, match="num_qubits != len"):
        states.to_valid_state_vector(2, 3, qid_shape=(2, 2))


def test_to_valid_state_vector_product_state():
    v = states.to_valid_state_vector(_ps_01())
    assert v.shape == (4,)


# ---------------------------------------------------------------------------
# to_valid_density_matrix
# ---------------------------------------------------------------------------

def test_to_valid_density_matrix_from_int():
    dm = states.to_valid_density_matrix(3, 2)
    assert dm.shape == (4, 4)
    assert dm[3, 3] == 1
    assert np.trace(dm) == pytest.approx(1)


def test_to_valid_density_matrix_from_matrix():
    m = np.eye(2, dtype=np.complex64) / 2
    dm = states.to_valid_density_matrix(m, 1)
    np.testing.assert_array_equal(dm, m)
    assert np.shares_memory(dm, m)


def test_to_valid_density_matrix_from_state_vector():
    dm = states.to_valid_density_matrix(np.array([1, 0], dtype=np.complex64), 1)
    np.testing.assert_allclose(dm, [[1, 0], [0, 0]])


def test_to_valid_density_matrix_qudit_tensor_reshaped():
    sv = states.to_valid_state_vector(1, qid_shape=(2, 3))
    tensor = np.outer(sv, np.conj(sv)).reshape((2, 3, 2, 3))
    dm = states.to_valid_density_matrix(tensor, qid_shape=(2, 3))
    assert dm.shape == (6, 6)
    np.testing.assert_allclose(dm, np.outer(sv, np.conj(sv)))


def test_to_valid_density_matrix_requires_shape():
    with pytest.raises(ValueError, match="Both were None"):
        states.to_valid_density_matrix(np.eye(2, dtype=np.complex64))


# ---------------------------------------------------------------------------
# bloch_vector_from_state_vector
# ---------------------------------------------------------------------------

def test_bloch_zero_state():
    v = states.bloch_vector_from_state_vector(np.array([1, 0], dtype=np.complex64), 0)
    assert v.dtype == np.float32
    np.testing.assert_allclose(v, [0, 0, 1], atol=1e-6)


def test_bloch_one_state():
    v = states.bloch_vector_from_state_vector(np.array([0, 1], dtype=np.complex64), 0)
    np.testing.assert_allclose(v, [0, 0, -1], atol=1e-6)


def test_bloch_plus_state():
    v = states.bloch_vector_from_state_vector(
        np.array([1, 1], dtype=np.complex64) / np.sqrt(2), 0
    )
    np.testing.assert_allclose(v, [1, 0, 0], atol=1e-6)


def test_bloch_plus_i_state():
    v = states.bloch_vector_from_state_vector(
        np.array([1, 1j], dtype=np.complex64) / np.sqrt(2), 0
    )
    np.testing.assert_allclose(v, [0, 1, 0], atol=1e-6)


def test_bloch_second_qubit_index():
    # |01> : qubit 0 = |0>, qubit 1 = |1>
    sv = np.zeros(4, dtype=np.complex64)
    sv[1] = 1
    v0 = states.bloch_vector_from_state_vector(sv, 0)
    v1 = states.bloch_vector_from_state_vector(sv, 1)
    np.testing.assert_allclose(v0, [0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(v1, [0, 0, -1], atol=1e-6)


def test_bloch_index_out_of_range():
    with pytest.raises(IndexError):
        states.bloch_vector_from_state_vector(np.array([1, 0], dtype=np.complex64), 1)


# ---------------------------------------------------------------------------
# density_matrix_from_state_vector
# ---------------------------------------------------------------------------

def test_density_matrix_from_state_vector_full():
    sv = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex64)
    rho = states.density_matrix_from_state_vector(sv)
    np.testing.assert_allclose(rho, [[0.5, 0.5], [0.5, 0.5]], atol=1e-6)


def test_density_matrix_from_state_vector_bell_partial_trace():
    bell = np.zeros(4, dtype=np.complex64)
    bell[0] = 1 / np.sqrt(2)
    bell[3] = 1 / np.sqrt(2)
    rho0 = states.density_matrix_from_state_vector(bell, [0])
    np.testing.assert_allclose(rho0, np.eye(2) / 2, atol=1e-6)


def test_density_matrix_from_state_vector_qudit_shape():
    sv = np.zeros(6, dtype=np.complex64)
    sv[0] = 1
    rho = states.density_matrix_from_state_vector(sv, qid_shape=(2, 3))
    assert rho.shape == (6, 6)


def test_density_matrix_from_state_vector_bad_shape():
    with pytest.raises(ValueError):
        states.density_matrix_from_state_vector(np.zeros(3, dtype=np.complex64))


def test_density_matrix_from_state_vector_indices_out_of_range():
    with pytest.raises(IndexError):
        states.density_matrix_from_state_vector(
            np.array([1, 0], dtype=np.complex64), [2]
        )


# ---------------------------------------------------------------------------
# dirac_notation
# ---------------------------------------------------------------------------

def test_dirac_notation_ket_zero():
    assert states.dirac_notation(np.array([1, 0], dtype=np.complex64)) == "|0⟩"


def test_dirac_notation_superposition():
    sv = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex64)
    assert states.dirac_notation(sv) == "0.71|0⟩ + 0.71|1⟩"


def test_dirac_notation_all_zero():
    assert states.dirac_notation(np.array([0, 0], dtype=np.complex64)) == "0"


def test_dirac_notation_decimals():
    sv = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex64)
    assert states.dirac_notation(sv, decimals=3) == "0.707|0⟩ + 0.707|1⟩"


def test_dirac_notation_qudit_shape():
    assert states.dirac_notation(np.array([1, 0, 0], dtype=np.complex64), qid_shape=(3,)) == "|0⟩"


def test_dirac_notation_size_mismatch():
    with pytest.raises(ValueError, match="incorrect size"):
        states.dirac_notation(np.array([1, 0], dtype=np.complex64), qid_shape=(3,))


def test_dirac_notation_separator_for_large_qudits():
    sv = np.zeros(11, dtype=np.complex64)
    sv[10] = 1
    assert states.dirac_notation(sv, qid_shape=(11,)) == "|10⟩"


# ---------------------------------------------------------------------------
# Internal helpers: _QidShapeSet and intersections
# ---------------------------------------------------------------------------

def test_qid_shape_set_init_defaults():
    s = states._QidShapeSet()
    assert s.explicit_qid_shapes == set()
    assert s.unfactorized_total_dimension is None
    assert s.min_qudit_dimensions is None


def test_qid_shape_set_infer_explicit():
    s = states._QidShapeSet(explicit_qid_shapes={(2, 3)})
    assert s.infer_qid_shape() == (2, 3)


def test_qid_shape_set_infer_unfactorized():
    s = states._QidShapeSet(unfactorized_total_dimension=6)
    assert s.infer_qid_shape() == (6,)


def test_qid_shape_set_infer_empty_returns_none():
    assert states._QidShapeSet().infer_qid_shape() is None


def test_qid_shape_set_ambiguous_min_dims():
    s = states._QidShapeSet(min_qudit_dimensions=(2, 2))
    with pytest.raises(ValueError, match="ambiguous"):
        s.infer_qid_shape()


def test_qid_shape_set_ambiguous_explicit_and_unfactorized():
    s = states._QidShapeSet(explicit_qid_shapes={(2, 3)}, unfactorized_total_dimension=6)
    with pytest.raises(ValueError, match="ambiguous"):
        s.infer_qid_shape()


def test_potential_qid_shapes_vector():
    s = states._potential_qid_shapes(np.zeros(4, dtype=np.complex64))
    assert s.unfactorized_total_dimension == 4


def test_potential_qid_shapes_int_vector():
    s = states._potential_qid_shapes(np.array([0, 1, 1]))
    assert s.unfactorized_total_dimension == 3
    assert s.min_qudit_dimensions == (1, 2, 2)


def test_potential_qid_shapes_matrix():
    s = states._potential_qid_shapes(np.zeros((2, 3), dtype=np.complex64))
    assert s.explicit_qid_shapes == {(2, 3)}
    assert s.unfactorized_total_dimension == 2


def test_potential_qid_shapes_tensor():
    s = states._potential_qid_shapes(np.zeros((2, 2, 2), dtype=np.complex64))
    assert s.explicit_qid_shapes == {(2, 2, 2)}


def test_intersection_explicit_with_unfactorized():
    got = states._intersection_explicit_with_unfactorized_qid_shapes({(2, 2), (3,)}, 4)
    assert got == {(2, 2)}


def test_intersection_explicit_with_min_dims():
    got = states._intersection_explicit_with_min_qudit_dims_qid_shapes(
        {(2, 2), (2, 3), (3, 3)}, (2, 2)
    )
    assert got == {(2, 2), (2, 3), (3, 3)}


def test_intersection_min_dims_same_length():
    assert states._intersection_min_qudit_dims_qid_shapes((2, 2), (1, 3)) == (2, 3)


def test_intersection_min_dims_different_length():
    assert states._intersection_min_qudit_dims_qid_shapes((2, 2), (2,)) is None


def test_qid_shape_set_intersection_subset():
    a = states._QidShapeSet(explicit_qid_shapes={(2, 2)})
    b = states._QidShapeSet(unfactorized_total_dimension=4)
    got = a.intersection_subset(b)
    assert got.explicit_qid_shapes == {(2, 2)}


def test_qid_shape_set_intersection_empty():
    a = states._QidShapeSet(explicit_qid_shapes={(2, 2)})
    b = states._QidShapeSet(explicit_qid_shapes={(3, 3)})
    got = a.intersection_subset(b)
    assert got.explicit_qid_shapes == set()
    assert got.infer_qid_shape() is None


def test_qudit_values_to_state_tensor():
    t = states._qudit_values_to_state_tensor(
        state_vector=np.array([1, 0]), qid_shape=(2, 2), dtype=np.complex64
    )
    assert t.shape == (2, 2)
    assert t[1, 0] == 1


def test_qudit_values_to_state_tensor_out_of_bounds():
    with pytest.raises(ValueError, match="out of bounds"):
        states._qudit_values_to_state_tensor(
            state_vector=np.array([0, 5]), qid_shape=(2, 2), dtype=np.complex64
        )


# ---------------------------------------------------------------------------
# Invariant properties
# ---------------------------------------------------------------------------

def test_density_matrix_trace_one_invariant():
    rng = np.random.default_rng(1234)
    m = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    m = m @ m.conj().T
    m = m / np.trace(m)
    dm = states.to_valid_density_matrix(m.astype(np.complex64), 2)
    assert np.trace(dm) == pytest.approx(1, abs=1e-5)


def test_pure_state_density_matrix_is_rank_one():
    sv = np.array([0.5, 0.5, -0.5, 0.5], dtype=np.complex64)
    qs = states.quantum_state(sv)
    assert np.linalg.matrix_rank(qs.density_matrix()) == 1


def test_partial_trace_reduces_shape_consistently():
    sv = np.zeros(8, dtype=np.complex64)
    sv[0] = 1 / np.sqrt(2)
    sv[7] = 1 / np.sqrt(2)
    rho = states.density_matrix_from_state_vector(sv, [0, 1])
    assert rho.shape == (4, 4)
    assert np.trace(rho) == pytest.approx(1, abs=1e-6)


def test_bloch_traced_single_qubit_purity():
    # product |0+> has bloch vectors on each qubit
    sv = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
    sv = np.kron(np.array([1, 0], dtype=np.complex64), sv)
    b0 = states.bloch_vector_from_state_vector(sv, 0)
    b1 = states.bloch_vector_from_state_vector(sv, 1)
    np.testing.assert_allclose(b0, [0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(b1, [1, 0, 0], atol=1e-6)


# ---------------------------------------------------------------------------
# Refinement pass: additional edge cases and strict value assertions
# ---------------------------------------------------------------------------

def test_dirac_notation_negative_first_component():
    sv = np.array([-1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex64)
    assert states.dirac_notation(sv) == "-0.71|0⟩ + 0.71|1⟩"


def test_dirac_notation_negative_second_component_uses_minus_sign():
    sv = np.array([1 / np.sqrt(2), -1 / np.sqrt(2)], dtype=np.complex64)
    assert states.dirac_notation(sv) == "0.71|0⟩ - 0.71|1⟩"


def test_dirac_notation_pure_imaginary_component():
    sv = np.array([1j / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex64)
    assert states.dirac_notation(sv) == "0.71j|0⟩ + 0.71|1⟩"


def test_dirac_notation_general_complex_components():
    sv = np.array([0.5 + 0.5j, 0.5 - 0.5j], dtype=np.complex64)
    assert states.dirac_notation(sv) == "(0.5+0.5j)|0⟩ + (0.5-0.5j)|1⟩"


def test_dirac_notation_skips_zero_amplitudes():
    sv = np.array([1, 0], dtype=np.complex64)
    assert states.dirac_notation(sv) == "|0⟩"
    assert "0" not in states.dirac_notation(sv).replace("|0⟩", "")


def test_quantum_state_ambiguous_len_equals_product():
    with pytest.raises(ValueError, match="ambiguous whether"):
        states.quantum_state(np.array([0]), qid_shape=(1,))


def test_quantum_state_default_shape_inference_from_matrix_is_ambiguous():
    with pytest.raises(ValueError, match="ambiguous"):
        states.QuantumState(np.zeros((2, 2), dtype=np.complex64))


def test_quantum_state_from_list_of_complex():
    qs = states.quantum_state([1 + 0j, 0 + 0j])
    np.testing.assert_array_equal(qs.state_vector(), [1, 0])


def test_quantum_state_copy_true_does_not_share_memory():
    src = np.array([1, 0], dtype=np.complex64)
    qs = states.quantum_state(src, copy=True)
    assert not np.shares_memory(qs.data, src)


def test_quantum_state_ndarray_dtype_conversion_creates_new_array():
    src = np.array([1, 0], dtype=np.complex64)
    qs = states.quantum_state(src, dtype=np.complex128)
    assert qs.dtype == np.complex128
    assert not np.shares_memory(qs.data, src)


def test_quantum_state_constructor_dtype_validation():
    with pytest.raises(ValueError, match="invalid dtype"):
        states.QuantumState(
            np.array([1, 0], dtype=np.complex64), qid_shape=(2,), dtype=np.complex128
        )


def test_density_matrix_non_2d_raises():
    with pytest.raises(ValueError, match="square matrix"):
        states.density_matrix(np.zeros((2, 2, 2), dtype=np.complex64))


def test_density_matrix_swaps_in_with_validate_false_then_fails_validate():
    qs = states.density_matrix(
        np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.complex64), qid_shape=(2,), validate=False
    )
    with pytest.raises(ValueError, match="trace 1"):
        qs.validate()


def test_infer_qid_shape_conflicting_quantum_states():
    a = states.quantum_state(states.to_valid_state_vector(0, qid_shape=(2, 2)), qid_shape=(2, 2))
    b = states.quantum_state(states.to_valid_state_vector(0, qid_shape=(3, 3)), qid_shape=(3, 3))
    with pytest.raises(ValueError, match="Failed to infer"):
        states.infer_qid_shape(a, b)


def test_infer_qid_shape_matching_quantum_states():
    a = states.quantum_state(states.to_valid_state_vector(0, qid_shape=(2, 3)), qid_shape=(2, 3))
    b = states.quantum_state(states.to_valid_state_vector(0, qid_shape=(2, 3)), qid_shape=(2, 3))
    assert states.infer_qid_shape(a, b) == (2, 3)


def test_to_valid_state_vector_qid_shape_accepts_list():
    v = states.to_valid_state_vector(0, qid_shape=[2, 3])
    assert v.shape == (6,)
    assert v[0] == 1


def test_to_valid_state_vector_qudit_values_converted():
    v = states.to_valid_state_vector(np.array([1, 2]), qid_shape=(2, 3))
    tensor = v.reshape((2, 3))
    assert tensor[1, 2] == 1


def test_qid_shape_set_intersection_of_min_dims():
    a = states._QidShapeSet(min_qudit_dimensions=(2, 2))
    b = states._QidShapeSet(min_qudit_dimensions=(1, 3))
    got = a.intersection_subset(b)
    assert got.min_qudit_dimensions == (2, 3)


def test_qid_shape_set_intersection_min_dims_different_length_drops_them():
    a = states._QidShapeSet(min_qudit_dimensions=(2, 2))
    b = states._QidShapeSet(min_qudit_dimensions=(2,))
    got = a.intersection_subset(b)
    assert got.min_qudit_dimensions is None


def test_qid_shape_set_intersection_keeps_common_unfactorized():
    a = states._QidShapeSet(unfactorized_total_dimension=6)
    b = states._QidShapeSet(unfactorized_total_dimension=6)
    got = a.intersection_subset(b)
    assert got.unfactorized_total_dimension == 6
    assert got.infer_qid_shape() == (6,)


def test_to_valid_density_matrix_from_state_vector_matches_outer():
    sv = states.to_valid_state_vector(1, qid_shape=(3,))
    dm = states.to_valid_density_matrix(1, qid_shape=(3,))
    np.testing.assert_allclose(dm, np.outer(sv, np.conj(sv)))


def test_validate_density_matrix_loose_atol_accepts_slightly_invalid():
    m = np.array([[1.0, 0.0], [0.0, 1e-9]], dtype=np.complex64)
    # trace is ~1 and PSD within a loose tolerance
    states.validate_density_matrix(m, qid_shape=(2,), atol=1e-6)


def test_bloch_vector_qid_shape_argument():
    sv = states.to_valid_state_vector(0, qid_shape=(2, 3))
    v = states.bloch_vector_from_state_vector(sv, 0, qid_shape=(2, 3))
    np.testing.assert_allclose(v, [0, 0, 1], atol=1e-6)


def test_eye_tensor_single_qubit():
    t = states.eye_tensor((2,), dtype=np.complex64)
    np.testing.assert_array_equal(t, np.eye(2))


def test_one_hot_with_complex_value():
    r = states.one_hot(index=1, shape=2, value=1j, dtype=np.complex64)
    np.testing.assert_array_equal(r, [0, 1j])


# ---------------------------------------------------------------------------
# Final refinement pass: dtype propagation, wider product states, invariants
# ---------------------------------------------------------------------------

def test_to_valid_density_matrix_dtype_mismatch():
    m = np.eye(2, dtype=np.complex128) / 2
    with pytest.raises(ValueError, match="Incorrect dtype"):
        states.to_valid_density_matrix(m, 1, dtype=np.complex64)


def test_to_valid_density_matrix_rejects_invalid_matrix():
    m = np.array([[0.5, 0.5], [0.0, 0.5]], dtype=np.complex64)
    with pytest.raises(ValueError, match="not Hermitian"):
        states.to_valid_density_matrix(m, 1)


def test_infer_qid_shape_single_zero():
    assert states.infer_qid_shape(0) == (1,)


def test_product_state_three_qubits():
    q = cirq.LineQubit
    ps = cirq.ProductState({q(0): cirq.KET_ZERO, q(1): cirq.KET_ZERO, q(2): cirq.KET_ONE})
    assert states.infer_qid_shape(ps) == (2, 2, 2)
    qs = states.quantum_state(ps)
    assert qs.qid_shape == (2, 2, 2)
    t = qs.state_tensor()
    assert t.shape == (2, 2, 2)
    assert t[0, 0, 1] == 1


def test_bloch_vector_returns_length_three_float32():
    v = states.bloch_vector_from_state_vector(np.array([1, 0], dtype=np.complex128), 0)
    assert v.shape == (3,)
    assert v.dtype == np.float32


def test_validate_qid_shape_accepts_sequence():
    assert states.validate_qid_shape(np.zeros(6), [2, 3]) == [2, 3]


def test_validate_indices_empty_ok():
    states.validate_indices(2, [])


def test_density_matrix_from_state_vector_accepts_tuple_indices():
    bell = np.zeros(4, dtype=np.complex64)
    bell[0] = 1 / np.sqrt(2)
    bell[3] = 1 / np.sqrt(2)
    rho = states.density_matrix_from_state_vector(bell, (1,))
    np.testing.assert_allclose(rho, np.eye(2) / 2, atol=1e-6)


def test_density_matrix_from_state_vector_output_is_hermitian_trace_one():
    sv = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.complex64)
    rho = states.density_matrix_from_state_vector(sv, [0, 1])
    np.testing.assert_allclose(rho, rho.conj().T, atol=1e-6)
    assert np.trace(rho) == pytest.approx(1, abs=1e-6)


def test_quantum_state_validate_false_skips_checks():
    qs = states.quantum_state(np.array([3, 0], dtype=np.complex64), validate=False)
    np.testing.assert_array_equal(qs.state_vector(), [3, 0])


def test_eye_tensor_complex128_identity_on_diagonal():
    t = states.eye_tensor((2, 3), dtype=np.complex128)
    assert t.shape == (2, 3, 2, 3)
    flat = t.reshape((6, 6))
    np.testing.assert_array_equal(flat, np.eye(6, dtype=np.complex128))


def test_dirac_notation_rounds_tiny_imaginary_to_real():
    sv = np.array([1 + 1e-12j, 0j], dtype=np.complex128)
    assert states.dirac_notation(sv) == "|0⟩"
