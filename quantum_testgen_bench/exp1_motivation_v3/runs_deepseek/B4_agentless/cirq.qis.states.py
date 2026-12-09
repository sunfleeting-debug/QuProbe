# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.qis import states
from cirq.qis.states import QuantumState, quantum_state, density_matrix, infer_qid_shape, bloch_vector_from_state_vector, density_matrix_from_state_vector, dirac_notation, to_valid_state_vector, validate_normalized_state_vector, validate_qid_shape, validate_indices, to_valid_density_matrix, validate_density_matrix, one_hot, eye_tensor

def _bell_state():
    return np.array([1, 0, 0, 1], dtype=np.complex64) / np.sqrt(2)

def _plus_state():
    return np.array([1, 1], dtype=np.complex64) / np.sqrt(2)

def test_quantum_state_infer_shape_and_properties_s0_1():
    v = _plus_state()
    qs = QuantumState(v)
    assert qs.qid_shape == (2,)
    assert qs.dtype == v.dtype
    assert qs.data is v
    np.testing.assert_allclose(qs.state_vector(), v)
    np.testing.assert_allclose(qs.state_tensor(), v.reshape(2))
    np.testing.assert_allclose(qs.state_vector_or_density_matrix(), v)
    assert not qs._is_density_matrix()
    rho = qs.density_matrix()
    np.testing.assert_allclose(rho, np.outer(v, np.conj(v)))

def test_quantum_state_density_matrix_paths_s0_2():
    v = _plus_state()
    rho = np.outer(v, np.conj(v))
    qs = QuantumState(rho, qid_shape=(2,))
    assert qs._is_density_matrix()
    assert qs.state_vector() is None
    assert qs.state_tensor() is None
    assert qs.density_matrix() is rho
    assert qs.state_vector_or_density_matrix() is rho

def test_quantum_state_tensor_shape_roundtrip_s0_3():
    v = _bell_state()
    tensor = v.reshape(2, 2)
    qs = QuantumState(tensor, qid_shape=(2, 2))
    assert qs.state_vector() is not None
    np.testing.assert_allclose(qs.state_vector(), v)
    np.testing.assert_allclose(qs.state_tensor(), tensor)

def test_quantum_state_validate_bad_shape_s0_4():
    with pytest.raises(ValueError, match='Invalid quantum state'):
        QuantumState(np.zeros(3, dtype=np.complex64), qid_shape=(2, 2))

def test_quantum_state_validate_unnormalized_s0_5():
    with pytest.raises(ValueError, match='not normalized'):
        QuantumState(np.array([1, 1], dtype=np.complex64), qid_shape=(2,))

def test_quantum_state_validate_density_matrix_bad_trace_s0_6():
    rho = np.eye(2, dtype=np.complex64) * 2
    with pytest.raises(ValueError, match='trace'):
        QuantumState(rho, qid_shape=(2,))

def test_quantum_state_validate_non_hermitian_density_matrix_s0_7():
    rho = np.array([[1, 1j], [1j, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='Hermitian'):
        QuantumState(rho, qid_shape=(2,))

def test_quantum_state_validate_not_psd_s0_8():
    rho2 = np.array([[1.5, 0.0], [0.0, -0.5]], dtype=np.complex64)
    with pytest.raises(ValueError, match='positive semidefinite'):
        validate_density_matrix(rho2, qid_shape=(2,))

def test_quantum_state_from_quantum_state_identity_s0_9():
    v = _plus_state()
    qs = QuantumState(v)
    qs2 = quantum_state(qs)
    assert qs2 is qs

def test_quantum_state_from_quantum_state_copy_s0_10():
    v = _plus_state()
    qs = QuantumState(v)
    qs2 = quantum_state(qs, copy=True)
    assert qs2 is not qs
    np.testing.assert_allclose(qs2.data, qs.data)
    assert qs2.data is not qs.data

def test_quantum_state_from_quantum_state_shape_mismatch_s0_11():
    qs = QuantumState(_plus_state())
    with pytest.raises(ValueError, match='qid shape'):
        quantum_state(qs, qid_shape=(2, 2))

def test_quantum_state_from_int_requires_shape_s0_12():
    with pytest.raises(ValueError, match='ambiguous'):
        quantum_state(0)

def test_quantum_state_from_int_out_of_range_s0_13():
    with pytest.raises(ValueError, match='out of range'):
        quantum_state(4, qid_shape=(2, 2))

def test_quantum_state_from_int_one_hot_s0_14():
    qs = quantum_state(2, qid_shape=(2, 2))
    expected = np.zeros(4, dtype=np.complex64)
    expected[2] = 1
    np.testing.assert_allclose(qs.state_vector(), expected)

def test_quantum_state_from_product_state_shape_mismatch_s0_15():
    ps = cirq.KET_PLUS
    with pytest.raises(ValueError, match='qid shape'):
        quantum_state(ps, qid_shape=(2, 2))

def test_quantum_state_from_qudit_values_s0_16():
    qs = quantum_state(np.array([0, 1, 0], dtype=np.int64), qid_shape=(2, 2, 2))
    expected = np.zeros(8, dtype=np.complex64)
    expected[0 * 4 + 1 * 2 + 0] = 1
    np.testing.assert_allclose(qs.state_vector(), expected)

def test_quantum_state_qudit_values_out_of_bounds_s0_17():
    with pytest.raises(ValueError, match='out of bounds'):
        quantum_state(np.array([0, 5], dtype=np.int64), qid_shape=(2, 2))

def test_quantum_state_array_copy_s0_18():
    v = _plus_state()
    qs = quantum_state(v, copy=True)
    assert qs.data is not v
    np.testing.assert_allclose(qs.data, v)

def test_quantum_state_array_dtype_cast_s0_19():
    v = _plus_state()
    qs = quantum_state(v, dtype=np.complex128)
    assert qs.dtype == np.complex128

def test_density_matrix_basic_s0_20():
    v = _plus_state()
    rho = np.outer(v, np.conj(v))
    qs = density_matrix(rho)
    assert qs.qid_shape == (2,)
    np.testing.assert_allclose(qs.density_matrix(), rho)

def test_density_matrix_non_square_s0_21():
    with pytest.raises(ValueError, match='square'):
        density_matrix(np.zeros((2, 3), dtype=np.complex64))

def test_density_matrix_copy_s0_22():
    v = _plus_state()
    rho = np.outer(v, np.conj(v))
    qs = density_matrix(rho, copy=True)
    assert qs.data is not rho

def test_density_matrix_infer_shape_from_dim_s0_23():
    rho = np.eye(4, dtype=np.complex64) / 4
    qs = density_matrix(rho)
    assert qs.qid_shape == (2, 2)

def test_density_matrix_infer_shape_non_power_of_two_s0_24():
    rho = np.eye(3, dtype=np.complex64) / 3
    qs = density_matrix(rho)
    assert qs.qid_shape == (3,)

def test_infer_qid_shape_empty_s0_25():
    with pytest.raises(ValueError, match='No states'):
        infer_qid_shape()

def test_infer_qid_shape_ints_s0_26():
    assert infer_qid_shape(0, 3) == (4,)

def test_infer_qid_shape_single_vector_s0_27():
    assert infer_qid_shape(np.zeros(4, dtype=np.complex64)) == (2, 2)

def test_infer_qid_shape_single_vector_non_power_two_s0_28():
    assert infer_qid_shape(np.zeros(3, dtype=np.complex64)) == (3,)

def test_infer_qid_shape_intersection_consistent_s0_29():
    v = np.zeros(4, dtype=np.complex64)
    t = np.zeros((2, 2), dtype=np.complex64)
    assert infer_qid_shape(v, t) == (2, 2)

def test_infer_qid_shape_int_out_of_range_s0_30():
    v = np.zeros(2, dtype=np.complex64)
    with pytest.raises(ValueError, match='too high'):
        infer_qid_shape(v, 5)

def test_infer_qid_shape_quantum_state_s0_31():
    qs = QuantumState(_plus_state())
    assert infer_qid_shape(qs) == (2,)

def test_infer_qid_shape_min_qudit_dims_ambiguous_s0_32():
    a = np.array([0, 1], dtype=np.int64)
    b = np.array([0, 1, 0], dtype=np.int64)
    with pytest.raises(ValueError, match='ambiguous'):
        infer_qid_shape(a, b)

def test_infer_qid_shape_ambiguous_explicit_and_unfactorized_s0_33():
    t = np.zeros((2, 2), dtype=np.complex64)
    v = np.zeros(4, dtype=np.complex64)
    assert infer_qid_shape(t, v) == (2, 2)

def test_bloch_vector_zero_state_s0_34():
    v = np.array([1, 0], dtype=np.complex64)
    b = bloch_vector_from_state_vector(v, 0)
    assert b.dtype == np.float32
    np.testing.assert_allclose(b, [0, 0, 1], atol=1e-06)

def test_bloch_vector_plus_state_s0_35():
    v = _plus_state()
    b = bloch_vector_from_state_vector(v, 0)
    np.testing.assert_allclose(b, [1, 0, 0], atol=1e-06)

def test_bloch_vector_y_state_s0_36():
    v = np.array([1, 1j], dtype=np.complex64) / np.sqrt(2)
    b = bloch_vector_from_state_vector(v, 0)
    np.testing.assert_allclose(b, [0, 1, 0], atol=1e-06)

def test_bloch_vector_indexed_qubit_s0_37():
    v = np.zeros(4, dtype=np.complex64)
    v[1] = 1
    b1 = bloch_vector_from_state_vector(v, 1, qid_shape=(2, 2))
    np.testing.assert_allclose(b1, [0, 0, -1], atol=1e-06)
    b0 = bloch_vector_from_state_vector(v, 0, qid_shape=(2, 2))
    np.testing.assert_allclose(b0, [0, 0, 1], atol=1e-06)

def test_density_matrix_from_state_vector_full_s0_38():
    v = _plus_state()
    rho = density_matrix_from_state_vector(v)
    np.testing.assert_allclose(rho, np.outer(v, np.conj(v)))

def test_density_matrix_from_state_vector_partial_trace_s0_39():
    v = _bell_state()
    rho0 = density_matrix_from_state_vector(v, [0], qid_shape=(2, 2))
    np.testing.assert_allclose(rho0, np.eye(2) / 2, atol=1e-06)

def test_density_matrix_from_state_vector_single_index_s0_40():
    v = _bell_state()
    rho1 = density_matrix_from_state_vector(v, [1], qid_shape=(2, 2))
    np.testing.assert_allclose(rho1, np.eye(2) / 2, atol=1e-06)

def test_density_matrix_from_state_vector_bad_index_s0_41():
    v = _bell_state()
    with pytest.raises(IndexError):
        density_matrix_from_state_vector(v, [2], qid_shape=(2, 2))

def test_density_matrix_from_state_vector_negative_index_s0_42():
    v = _bell_state()
    with pytest.raises(IndexError):
        density_matrix_from_state_vector(v, [-1], qid_shape=(2, 2))

def test_density_matrix_from_state_vector_qid_shape_mismatch_s0_43():
    v = _bell_state()
    with pytest.raises(ValueError):
        density_matrix_from_state_vector(v, [0], qid_shape=(2, 2, 2))

def test_dirac_notation_basic_s0_44():
    v = np.array([1, 0], dtype=np.complex64)
    s = dirac_notation(v)
    assert '|0⟩' in s

def test_dirac_notation_superposition_s0_45():
    v = _plus_state()
    s = dirac_notation(v)
    assert '|0⟩' in s and '|1⟩' in s

def test_dirac_notation_all_zero_s0_46():
    v = np.zeros(2, dtype=np.complex64)
    assert dirac_notation(v) == '0'

def test_dirac_notation_imaginary_s0_47():
    v = np.array([1j, 0], dtype=np.complex64)
    s = dirac_notation(v)
    assert 'j' in s

def test_dirac_notation_negative_s0_48():
    v = np.array([1, -1], dtype=np.complex64) / np.sqrt(2)
    s = dirac_notation(v)
    assert ' - ' in s

def test_dirac_notation_qudits_s0_49():
    v = np.zeros(9, dtype=np.complex64)
    v[0] = 1
    s = dirac_notation(v, qid_shape=(3, 3))
    assert '|00⟩' in s

def test_dirac_notation_bad_size_s0_50():
    v = np.zeros(3, dtype=np.complex64)
    with pytest.raises(ValueError, match='incorrect size'):
        dirac_notation(v, qid_shape=(2, 2))

def test_dirac_notation_large_dims_separator_s0_51():
    v = np.zeros(100, dtype=np.complex64)
    v[0] = 1
    s = dirac_notation(v, qid_shape=(10, 10))
    assert ',' in s

def test_to_valid_state_vector_basic_s0_52():
    v = _plus_state()
    out = to_valid_state_vector(v, 1)
    np.testing.assert_allclose(out, v)
    assert out.shape == (2,)

def test_to_valid_state_vector_qid_shape_s0_53():
    v = _bell_state()
    out = to_valid_state_vector(v, qid_shape=(2, 2))
    np.testing.assert_allclose(out, v)

def test_to_valid_state_vector_num_qubits_mismatch_s0_54():
    v = _bell_state()
    with pytest.raises(ValueError, match='num_qubits != len'):
        to_valid_state_vector(v, 1, qid_shape=(2, 2))

def test_to_valid_state_vector_from_int_s0_55():
    out = to_valid_state_vector(1, 1)
    np.testing.assert_allclose(out, [0, 1])

def test_to_valid_state_vector_copies_ndarray_s0_56():
    v = _plus_state()
    out = to_valid_state_vector(v, 1)
    out[0] = 99
    assert v[0] != 99

def test_validate_normalized_state_vector_ok_s0_57():
    validate_normalized_state_vector(_plus_state(), qid_shape=(2,))

def test_validate_normalized_state_vector_bad_size_s0_58():
    with pytest.raises(ValueError, match='incorrect size'):
        validate_normalized_state_vector(_plus_state(), qid_shape=(2, 2))

def test_validate_normalized_state_vector_bad_norm_s0_59():
    with pytest.raises(ValueError, match='not normalized'):
        validate_normalized_state_vector(np.array([1, 1], dtype=np.complex64), qid_shape=(2,))

def test_validate_qid_shape_none_infers_s0_60():
    v = np.zeros(4, dtype=np.complex64)
    assert validate_qid_shape(v, None) == (2, 2)

def test_validate_qid_shape_explicit_s0_61():
    v = np.zeros(4, dtype=np.complex64)
    assert validate_qid_shape(v, (2, 2)) == (2, 2)

def test_validate_qid_shape_mismatch_s0_62():
    v = np.zeros(3, dtype=np.complex64)
    with pytest.raises(ValueError, match='not a power of two'):
        validate_qid_shape(v, (2, 2))

def test_validate_indices_ok_s0_63():
    validate_indices(3, [0, 1, 2])

def test_validate_indices_negative_s0_64():
    with pytest.raises(IndexError, match='Negative'):
        validate_indices(3, [-1])

def test_validate_indices_out_of_range_s0_65():
    with pytest.raises(IndexError, match='Out of range'):
        validate_indices(3, [3])

def test_to_valid_density_matrix_from_dm_s0_66():
    v = _plus_state()
    rho = np.outer(v, np.conj(v))
    out = to_valid_density_matrix(rho, 1)
    np.testing.assert_allclose(out, rho)

def test_to_valid_density_matrix_from_state_vector_s0_67():
    v = _plus_state()
    out = to_valid_density_matrix(v, 1)
    np.testing.assert_allclose(out, np.outer(v, np.conj(v)), atol=1e-06)

def test_to_valid_density_matrix_tensor_shaped_s0_68():
    v = _bell_state()
    rho = np.outer(v, np.conj(v)).reshape((2, 2, 2, 2))
    out = to_valid_density_matrix(rho, qid_shape=(2, 2))
    np.testing.assert_allclose(out, np.outer(v, np.conj(v)), atol=1e-06)

def test_to_valid_density_matrix_requires_shape_s0_69():
    with pytest.raises(ValueError, match='num_qubits or qid_shape'):
        to_valid_density_matrix(_plus_state())

def test_to_valid_density_matrix_qid_shape_mismatch_s0_70():
    with pytest.raises(ValueError, match='num_qubits != len'):
        to_valid_density_matrix(_plus_state(), 1, qid_shape=(2, 2))

def test_validate_density_matrix_ok_s0_71():
    rho = np.eye(2, dtype=np.complex64) / 2
    validate_density_matrix(rho, qid_shape=(2,))

def test_validate_density_matrix_bad_shape_s0_72():
    rho = np.eye(3, dtype=np.complex64) / 3
    with pytest.raises(ValueError, match='Incorrect shape'):
        validate_density_matrix(rho, qid_shape=(2,))

def test_validate_density_matrix_bad_dtype_s0_73():
    rho = np.eye(2, dtype=np.complex64) / 2
    with pytest.raises(ValueError, match='Incorrect dtype'):
        validate_density_matrix(rho, qid_shape=(2,), dtype=np.complex128)

def test_one_hot_int_shape_default_index_s0_74():
    out = one_hot(shape=3, dtype=np.complex64)
    np.testing.assert_allclose(out, [1, 0, 0])

def test_one_hot_int_shape_explicit_index_s0_75():
    out = one_hot(index=2, shape=3, dtype=np.complex64)
    np.testing.assert_allclose(out, [0, 0, 1])

def test_one_hot_tuple_shape_default_index_s0_76():
    out = one_hot(shape=(2, 2), dtype=np.complex64)
    np.testing.assert_allclose(out, [[1, 0], [0, 0]])

def test_one_hot_tuple_shape_explicit_index_s0_77():
    out = one_hot(index=(1, 1), shape=(2, 2), dtype=np.complex64)
    np.testing.assert_allclose(out, [[0, 0], [0, 1]])

def test_one_hot_value_s0_78():
    out = one_hot(index=0, shape=2, value=5, dtype=np.int64)
    np.testing.assert_allclose(out, [5, 0])

def test_eye_tensor_qubits_s0_79():
    out = eye_tensor((2, 2), dtype=np.complex64)
    assert out.shape == (2, 2, 2, 2)
    np.testing.assert_allclose(out.reshape(4, 4), np.eye(4))

def test_eye_tensor_qudits_s0_80():
    out = eye_tensor((2, 3), dtype=np.complex64)
    assert out.shape == (2, 3, 2, 3)
    np.testing.assert_allclose(out.reshape(6, 6), np.eye(6))

def test_eye_tensor_single_s0_81():
    out = eye_tensor((3,), dtype=np.complex64)
    assert out.shape == (3, 3)
    np.testing.assert_allclose(out, np.eye(3))

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.qis.states import QuantumState, quantum_state, density_matrix, infer_qid_shape, bloch_vector_from_state_vector, density_matrix_from_state_vector, dirac_notation, to_valid_state_vector, validate_normalized_state_vector, validate_qid_shape, validate_indices, to_valid_density_matrix, validate_density_matrix, one_hot, eye_tensor

def _make_product_state():
    """Construct a 2-qubit ProductState using whatever API is available."""
    try:
        return cirq.ProductState.one(['0', '1'])
    except AttributeError:
        pass
    try:
        return cirq.ProductState(qubits=[cirq.LineQubit(0), cirq.LineQubit(1)], states=['0', '1'])
    except Exception:
        pass
    from cirq.value import ProductState
    for attr in ('one', 'from_state_vector', 'full'):
        if hasattr(ProductState, attr):
            try:
                if attr == 'one':
                    return ProductState.one(['0', '1'])
                if attr == 'full':
                    return ProductState.full(2, '0')
            except Exception:
                continue
    v = np.zeros(4, dtype=np.complex64)
    v[0] = 1
    return ProductState.from_state_vector(v)

def test_quantum_state_valid_state_vector_s1_1():
    v = np.array([1, 0], dtype=np.complex64)
    qs = QuantumState(v)
    assert qs.qid_shape == (2,)
    assert qs.dtype == np.complex64
    np.testing.assert_allclose(qs.state_vector(), v)
    np.testing.assert_allclose(qs.state_tensor(), v.reshape(2))
    np.testing.assert_allclose(qs.density_matrix(), np.outer(v, np.conj(v)))
    np.testing.assert_allclose(qs.state_vector_or_density_matrix(), v)
    assert not qs._is_density_matrix()

def test_quantum_state_valid_density_matrix_s1_2():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    qs = QuantumState(rho, qid_shape=(2,))
    assert qs._is_density_matrix()
    assert qs.state_vector() is None
    assert qs.state_tensor() is None
    np.testing.assert_allclose(qs.density_matrix(), rho)
    np.testing.assert_allclose(qs.state_vector_or_density_matrix(), rho)

def test_quantum_state_invalid_shape_raises_s1_3():
    with pytest.raises(ValueError, match='Invalid quantum state'):
        QuantumState(np.zeros(3, dtype=np.complex64), qid_shape=(2,))

def test_quantum_state_unnormalized_raises_s1_4():
    with pytest.raises(ValueError, match='not normalized'):
        QuantumState(np.array([1, 1], dtype=np.complex64))

def test_quantum_state_validate_false_skips_s1_5():
    qs = QuantumState(np.array([1, 1], dtype=np.complex64), validate=False)
    assert qs.qid_shape == (2,)

def test_quantum_state_dtype_mismatch_raises_s1_6():
    with pytest.raises(ValueError, match='dtype'):
        QuantumState(np.array([1, 0], dtype=np.complex64), dtype=np.complex128)

def test_quantum_state_qid_shape_inference_none_s1_7():
    v = np.zeros(4, dtype=np.complex64)
    v[0] = 1
    qs = QuantumState(v)
    assert qs.qid_shape == (2, 2)

def test_quantum_state_data_property_s1_8():
    v = np.array([1, 0], dtype=np.complex64)
    qs = QuantumState(v)
    assert qs.data is v

def test_quantum_state_validate_method_directly_s1_9():
    qs = QuantumState(np.array([1, 0], dtype=np.complex64), validate=False)
    qs.validate()
    with pytest.raises(ValueError):
        qs.validate(dtype=np.complex128)

def test_quantum_state_non_square_2d_raises_s1_10():
    with pytest.raises(ValueError):
        QuantumState(np.zeros((2, 3), dtype=np.complex64), qid_shape=(2,))

def test_quantum_state_from_int_requires_shape_s1_11():
    with pytest.raises(ValueError, match='ambiguous'):
        quantum_state(0)

def test_quantum_state_from_int_ok_s1_12():
    qs = quantum_state(1, qid_shape=(2,))
    np.testing.assert_allclose(qs.state_vector(), np.array([0, 1], dtype=np.complex64))

def test_quantum_state_from_int_out_of_range_s1_13():
    with pytest.raises(ValueError, match='out of range'):
        quantum_state(2, qid_shape=(2,))

def test_quantum_state_from_int_negative_s1_14():
    with pytest.raises(ValueError, match='out of range'):
        quantum_state(-1, qid_shape=(2,))

def test_quantum_state_from_quantum_state_same_shape_s1_15():
    qs = QuantumState(np.array([1, 0], dtype=np.complex64))
    qs2 = quantum_state(qs)
    assert qs2 is qs

def test_quantum_state_from_quantum_state_wrong_shape_s1_16():
    qs = QuantumState(np.array([1, 0], dtype=np.complex64))
    with pytest.raises(ValueError, match='qid shape'):
        quantum_state(qs, qid_shape=(4,))

def test_quantum_state_copy_s1_17():
    qs = QuantumState(np.array([1, 0], dtype=np.complex64))
    qs2 = quantum_state(qs, copy=True)
    assert qs2 is not qs
    np.testing.assert_allclose(qs2.data, qs.data)

def test_quantum_state_ambiguous_int_like_vector_s1_18():
    with pytest.raises(ValueError, match='ambiguous'):
        quantum_state(np.array([0]), qid_shape=(1,))

def test_quantum_state_qudit_value_out_of_bounds_s1_19():
    with pytest.raises(ValueError, match='out of bounds'):
        quantum_state(np.array([0, 5]), qid_shape=(2, 2))

def test_quantum_state_invalid_norm_validate_s1_20():
    with pytest.raises(ValueError):
        quantum_state(np.array([1, 1], dtype=np.complex64))

def test_quantum_state_validate_false_s1_21():
    qs = quantum_state(np.array([1, 1], dtype=np.complex64), validate=False)
    assert qs is not None

def test_density_matrix_valid_s1_22():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    qs = density_matrix(rho)
    assert qs._is_density_matrix()
    assert qs.qid_shape == (2,)

def test_density_matrix_non_square_raises_s1_23():
    with pytest.raises(ValueError, match='square'):
        density_matrix(np.zeros((2, 3), dtype=np.complex64))

def test_density_matrix_1d_raises_s1_24():
    with pytest.raises(ValueError, match='square'):
        density_matrix(np.zeros(4, dtype=np.complex64))

def test_density_matrix_copy_s1_25():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    qs = density_matrix(rho, copy=True)
    assert qs.data is not rho

def test_density_matrix_qid_shape_inference_s1_26():
    rho = np.eye(4, dtype=np.complex64) / 4
    qs = density_matrix(rho)
    assert qs.qid_shape == (2, 2)

def test_infer_qid_shape_empty_s1_27():
    with pytest.raises(ValueError, match='No states'):
        infer_qid_shape()

def test_infer_qid_shape_all_ints_s1_28():
    assert infer_qid_shape(0, 1, 2) == (3,)

def test_infer_qid_shape_single_int_s1_29():
    assert infer_qid_shape(0) == (1,)

def test_infer_qid_shape_int_too_high_s1_30():
    v = np.array([1, 0, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='too high'):
        infer_qid_shape(v, 10)

def test_infer_qid_shape_from_vector_s1_31():
    v = np.array([1, 0, 0, 0], dtype=np.complex64)
    assert infer_qid_shape(v) == (2, 2)

def test_infer_qid_shape_from_quantum_state_s1_32():
    qs = QuantumState(np.array([1, 0], dtype=np.complex64))
    assert infer_qid_shape(qs) == (2,)

def test_infer_qid_shape_ambiguous_min_dims_s1_33():
    with pytest.raises(ValueError):
        infer_qid_shape(np.array([0, 1]), np.array([0, 1, 2]))

def test_bloch_vector_zero_state_s1_34():
    v = np.array([1, 0], dtype=np.complex64)
    bv = bloch_vector_from_state_vector(v, 0)
    np.testing.assert_allclose(bv, [0, 0, 1], atol=1e-06)

def test_bloch_vector_one_state_s1_35():
    v = np.array([0, 1], dtype=np.complex64)
    bv = bloch_vector_from_state_vector(v, 0)
    np.testing.assert_allclose(bv, [0, 0, -1], atol=1e-06)

def test_bloch_vector_plus_state_s1_36():
    v = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
    bv = bloch_vector_from_state_vector(v, 0)
    np.testing.assert_allclose(bv, [1, 0, 0], atol=1e-06)

def test_bloch_vector_invalid_index_s1_37():
    v = np.array([1, 0, 0, 0], dtype=np.complex64)
    with pytest.raises(IndexError):
        bloch_vector_from_state_vector(v, 5)

def test_bloch_vector_negative_index_s1_38():
    v = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(IndexError):
        bloch_vector_from_state_vector(v, -1)

def test_bloch_vector_wrong_size_s1_39():
    v = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError):
        bloch_vector_from_state_vector(v, 0)

def test_density_matrix_from_state_vector_full_s1_40():
    v = np.array([1, 0], dtype=np.complex64)
    rho = density_matrix_from_state_vector(v)
    np.testing.assert_allclose(rho, np.outer(v, np.conj(v)))

def test_density_matrix_from_state_vector_partial_s1_41():
    v = np.zeros(4, dtype=np.complex64)
    v[0] = 1
    rho = density_matrix_from_state_vector(v, [0], qid_shape=(2, 2))
    assert rho.shape == (2, 2)
    np.testing.assert_allclose(rho, np.array([[1, 0], [0, 0]]))

def test_density_matrix_from_state_vector_negative_index_s1_42():
    v = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(IndexError):
        density_matrix_from_state_vector(v, [-1])

def test_density_matrix_from_state_vector_out_of_range_s1_43():
    v = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(IndexError):
        density_matrix_from_state_vector(v, [5])

def test_density_matrix_from_state_vector_bad_size_s1_44():
    v = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError):
        density_matrix_from_state_vector(v, [0])

def test_dirac_notation_zero_state_s1_45():
    v = np.array([1, 0], dtype=np.complex64)
    assert dirac_notation(v) == '|0⟩'

def test_dirac_notation_one_state_s1_46():
    v = np.array([0, 1], dtype=np.complex64)
    assert dirac_notation(v) == '|1⟩'

def test_dirac_notation_all_zero_s1_47():
    v = np.array([0, 0], dtype=np.complex64)
    assert dirac_notation(v) == '0'

def test_dirac_notation_superposition_s1_48():
    v = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
    s = dirac_notation(v)
    assert '|0⟩' in s
    assert '|1⟩' in s

def test_dirac_notation_wrong_size_s1_49():
    v = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='incorrect size'):
        dirac_notation(v, qid_shape=(2,))

def test_dirac_notation_qudits_s1_50():
    v = np.zeros(3, dtype=np.complex64)
    v[0] = 1
    s = dirac_notation(v, qid_shape=(3,))
    assert s == '|0⟩'

def test_dirac_notation_imaginary_s1_51():
    v = np.array([1j, 0], dtype=np.complex64)
    s = dirac_notation(v)
    assert 'j' in s

def test_to_valid_state_vector_basic_s1_52():
    v = np.array([1, 0], dtype=np.complex64)
    out = to_valid_state_vector(v, 1)
    np.testing.assert_allclose(out, v)

def test_to_valid_state_vector_from_int_s1_53():
    out = to_valid_state_vector(1, 1)
    np.testing.assert_allclose(out, np.array([0, 1], dtype=np.complex64))

def test_to_valid_state_vector_num_qubits_mismatch_s1_54():
    with pytest.raises(ValueError, match='num_qubits != len'):
        to_valid_state_vector(np.zeros(4, dtype=np.complex64), 1, qid_shape=(2, 2))

def test_to_valid_state_vector_infer_failure_s1_55():
    with pytest.raises(ValueError, match='Failed to infer'):
        to_valid_state_vector(np.array([0, 1]))

def test_to_valid_state_vector_unnormalized_s1_56():
    with pytest.raises(ValueError):
        to_valid_state_vector(np.array([1, 1], dtype=np.complex64), 1)

def test_to_valid_state_vector_copies_ndarray_s1_57():
    v = np.array([1, 0], dtype=np.complex64)
    out = to_valid_state_vector(v, 1)
    assert out is not v

def test_validate_normalized_state_vector_ok_s1_58():
    v = np.array([1, 0], dtype=np.complex64)
    validate_normalized_state_vector(v, qid_shape=(2,))

def test_validate_normalized_state_vector_bad_dtype_s1_59():
    v = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='dtype'):
        validate_normalized_state_vector(v, qid_shape=(2,), dtype=np.complex128)

def test_validate_normalized_state_vector_bad_size_s1_60():
    v = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='size'):
        validate_normalized_state_vector(v, qid_shape=(2,))

def test_validate_normalized_state_vector_not_normalized_s1_61():
    v = np.array([1, 1], dtype=np.complex64)
    with pytest.raises(ValueError, match='not normalized'):
        validate_normalized_state_vector(v, qid_shape=(2,))

def test_validate_qid_shape_explicit_s1_62():
    v = np.zeros(4, dtype=np.complex64)
    assert validate_qid_shape(v, (2, 2)) == (2, 2)

def test_validate_qid_shape_inferred_s1_63():
    v = np.zeros(4, dtype=np.complex64)
    assert validate_qid_shape(v, None) == (2, 2)

def test_validate_qid_shape_mismatch_s1_64():
    v = np.zeros(3, dtype=np.complex64)
    with pytest.raises(ValueError, match='not a power of two'):
        validate_qid_shape(v, (2, 2))

def test_validate_qid_shape_non_power_of_two_none_s1_65():
    v = np.zeros(3, dtype=np.complex64)
    with pytest.raises(ValueError):
        validate_qid_shape(v, None)

def test_validate_indices_ok_s1_66():
    validate_indices(3, [0, 1, 2])

def test_validate_indices_empty_s1_67():
    validate_indices(0, [])

def test_validate_indices_negative_s1_68():
    with pytest.raises(IndexError, match='Negative index'):
        validate_indices(3, [-1])

def test_validate_indices_out_of_range_s1_69():
    with pytest.raises(IndexError, match='Out of range'):
        validate_indices(3, [3])

def test_to_valid_density_matrix_from_matrix_s1_70():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    out = to_valid_density_matrix(rho, 1)
    np.testing.assert_allclose(out, rho)

def test_to_valid_density_matrix_from_state_vector_s1_71():
    v = np.array([1, 0], dtype=np.complex64)
    out = to_valid_density_matrix(v, 1)
    np.testing.assert_allclose(out, np.outer(v, np.conj(v)))

def test_to_valid_density_matrix_from_int_s1_72():
    out = to_valid_density_matrix(1, 1)
    np.testing.assert_allclose(out, np.array([[0, 0], [0, 1]], dtype=np.complex64))

def test_to_valid_density_matrix_bad_shape_s1_73():
    with pytest.raises(ValueError):
        to_valid_density_matrix(np.zeros((3, 3), dtype=np.complex64), 1)

def test_to_valid_density_matrix_tensor_shape_s1_74():
    rho = np.eye(4, dtype=np.complex64).reshape(2, 2, 2, 2) / 4
    out = to_valid_density_matrix(rho, qid_shape=(2, 2))
    assert out.shape == (4, 4)

def test_to_valid_density_matrix_no_shape_args_s1_75():
    with pytest.raises(ValueError, match='num_qubits or qid_shape'):
        to_valid_density_matrix(np.eye(2, dtype=np.complex64))

def test_to_valid_density_matrix_shape_mismatch_args_s1_76():
    with pytest.raises(ValueError, match='num_qubits != len'):
        to_valid_density_matrix(np.eye(4, dtype=np.complex64), 1, qid_shape=(2, 2))

def test_validate_density_matrix_ok_s1_77():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    validate_density_matrix(rho, qid_shape=(2,))

def test_validate_density_matrix_bad_dtype_s1_78():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='dtype'):
        validate_density_matrix(rho, qid_shape=(2,), dtype=np.complex128)

def test_validate_density_matrix_bad_shape_s1_79():
    rho = np.eye(3, dtype=np.complex64) / 3
    with pytest.raises(ValueError, match='shape'):
        validate_density_matrix(rho, qid_shape=(2,))

def test_validate_density_matrix_not_hermitian_s1_80():
    rho = np.array([[0.5, 0.5], [0.0, 0.5]], dtype=np.complex64)
    with pytest.raises(ValueError, match='Hermitian'):
        validate_density_matrix(rho, qid_shape=(2,))

def test_validate_density_matrix_bad_trace_s1_81():
    rho = np.array([[0.5, 0], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='trace'):
        validate_density_matrix(rho, qid_shape=(2,))

def test_validate_density_matrix_not_psd_s1_82():
    rho = np.array([[1.5, 0], [0, -0.5]], dtype=np.complex64)
    with pytest.raises(ValueError, match='positive semidefinite'):
        validate_density_matrix(rho, qid_shape=(2,))

def test_one_hot_default_index_int_shape_s1_83():
    out = one_hot(shape=3, dtype=np.complex64)
    np.testing.assert_allclose(out, np.array([1, 0, 0], dtype=np.complex64))

def test_one_hot_default_index_tuple_shape_s1_84():
    out = one_hot(shape=(2, 2), dtype=np.float32)
    expected = np.zeros((2, 2), dtype=np.float32)
    expected[0, 0] = 1
    np.testing.assert_allclose(out, expected)

def test_one_hot_explicit_index_s1_85():
    out = one_hot(index=2, shape=3, dtype=np.complex64)
    np.testing.assert_allclose(out, np.array([0, 0, 1], dtype=np.complex64))

def test_one_hot_tuple_index_s1_86():
    out = one_hot(index=(1, 1), shape=(2, 2), dtype=np.float32)
    expected = np.zeros((2, 2), dtype=np.float32)
    expected[1, 1] = 1
    np.testing.assert_allclose(out, expected)

def test_one_hot_custom_value_s1_87():
    out = one_hot(index=0, shape=3, value=5, dtype=np.int64)
    np.testing.assert_allclose(out, np.array([5, 0, 0]))

def test_one_hot_out_of_range_index_s1_88():
    with pytest.raises(IndexError):
        one_hot(index=5, shape=3, dtype=np.complex64)

def test_eye_tensor_basic_s1_89():
    out = eye_tensor((2,), dtype=np.complex64)
    assert out.shape == (2, 2)
    np.testing.assert_allclose(out, np.eye(2, dtype=np.complex64))

def test_eye_tensor_multi_qudit_s1_90():
    out = eye_tensor((2, 2), dtype=np.complex64)
    assert out.shape == (2, 2, 2, 2)
    np.testing.assert_allclose(out.reshape(4, 4), np.eye(4, dtype=np.complex64))

def test_eye_tensor_qudits_s1_91():
    out = eye_tensor((3,), dtype=np.complex64)
    assert out.shape == (3, 3)
    np.testing.assert_allclose(out, np.eye(3, dtype=np.complex64))

def test_eye_tensor_dtype_s1_92():
    out = eye_tensor((2,), dtype=np.float32)
    assert out.dtype == np.float32

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from cirq.qis.states import QuantumState, quantum_state, density_matrix, infer_qid_shape, bloch_vector_from_state_vector, density_matrix_from_state_vector, dirac_notation, to_valid_state_vector, validate_normalized_state_vector, validate_qid_shape, validate_indices, to_valid_density_matrix, validate_density_matrix, one_hot, eye_tensor

def test_quantum_state_basic_state_vector_s2_1():
    v = np.array([1, 0], dtype=np.complex64)
    qs = QuantumState(v)
    assert qs.qid_shape == (2,)
    assert qs.dtype == np.complex64
    np.testing.assert_array_equal(qs.state_vector(), v)
    np.testing.assert_array_equal(qs.state_tensor(), v.reshape(2))
    rho = qs.density_matrix()
    np.testing.assert_allclose(rho, np.outer(v, np.conj(v)))
    np.testing.assert_array_equal(qs.state_vector_or_density_matrix(), v)
    assert not qs._is_density_matrix()

def test_quantum_state_no_validate_s2_2():
    v = np.array([1, 1], dtype=np.complex64)
    qs = QuantumState(v, validate=False)
    np.testing.assert_array_equal(qs.state_vector(), v)

def test_quantum_state_density_matrix_s2_3():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    qs = QuantumState(rho, qid_shape=(2,))
    assert qs._is_density_matrix()
    assert qs.state_vector() is None
    assert qs.state_tensor() is None
    np.testing.assert_array_equal(qs.density_matrix(), rho)
    np.testing.assert_array_equal(qs.state_vector_or_density_matrix(), rho)

def test_quantum_state_explicit_qid_shape_s2_4():
    v = np.array([1, 0, 0, 0], dtype=np.complex64)
    qs = QuantumState(v, qid_shape=(4,))
    assert qs.qid_shape == (4,)
    assert qs._dim == 4
    np.testing.assert_array_equal(qs.state_tensor(), v.reshape(4))

def test_quantum_state_invalid_shape_s2_5():
    v = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='Invalid quantum state'):
        QuantumState(v, qid_shape=(2, 2))

def test_quantum_state_invalid_norm_s2_6():
    v = np.array([1, 1], dtype=np.complex64)
    with pytest.raises(ValueError, match='not normalized'):
        QuantumState(v)

def test_quantum_state_dtype_validation_s2_7():
    v = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='invalid dtype'):
        QuantumState(v, dtype=np.complex128)

def test_quantum_state_state_tensor_reshape_s2_8():
    v = np.array([1, 0, 0, 0], dtype=np.complex64)
    qs = QuantumState(v, qid_shape=(2, 2))
    assert qs.state_tensor().shape == (2, 2)

def test_quantum_state_function_from_array_s2_9():
    v = np.array([1, 0], dtype=np.complex64)
    qs = quantum_state(v)
    np.testing.assert_array_equal(qs.state_vector(), v)

def test_quantum_state_function_from_int_s2_10():
    qs = quantum_state(1, qid_shape=(2,))
    np.testing.assert_array_equal(qs.state_vector(), np.array([0, 1], dtype=np.complex64))

def test_quantum_state_function_int_no_shape_s2_11():
    with pytest.raises(ValueError, match='ambiguous'):
        quantum_state(0)

def test_quantum_state_function_int_out_of_range_s2_12():
    with pytest.raises(ValueError, match='out of range'):
        quantum_state(2, qid_shape=(2,))

def test_quantum_state_function_from_quantum_state_same_s2_13():
    v = np.array([1, 0], dtype=np.complex64)
    qs = QuantumState(v)
    qs2 = quantum_state(qs)
    assert qs2 is qs

def test_quantum_state_function_from_quantum_state_copy_s2_14():
    v = np.array([1, 0], dtype=np.complex64)
    qs = QuantumState(v)
    qs2 = quantum_state(qs, copy=True)
    assert qs2 is not qs
    np.testing.assert_array_equal(qs2.data, qs.data)

def test_quantum_state_function_from_quantum_state_dtype_cast_s2_15():
    v = np.array([1, 0], dtype=np.complex64)
    qs = QuantumState(v)
    qs2 = quantum_state(qs, dtype=np.complex128)
    assert qs2.dtype == np.complex128
    assert qs2 is not qs

def test_quantum_state_function_from_quantum_state_shape_mismatch_s2_16():
    v = np.array([1, 0], dtype=np.complex64)
    qs = QuantumState(v)
    with pytest.raises(ValueError, match='qid shape must be the same'):
        quantum_state(qs, qid_shape=(4,))

def test_quantum_state_function_qudit_values_valid_s2_17():
    qs = quantum_state(np.array([0, 1]), qid_shape=(2, 3))
    expected = np.zeros(6, dtype=np.complex64)
    expected[0 * 3 + 1] = 1
    np.testing.assert_allclose(qs.state_vector(), expected)

def test_quantum_state_function_qudit_value_out_of_bounds_s2_18():
    with pytest.raises(ValueError, match='out of bounds'):
        quantum_state(np.array([0, 5]), qid_shape=(2, 3))

def test_density_matrix_basic_s2_19():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    qs = density_matrix(rho)
    assert qs._is_density_matrix()
    np.testing.assert_array_equal(qs.data, rho)

def test_density_matrix_copy_s2_20():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    qs = density_matrix(rho, copy=True)
    assert qs.data is not rho

def test_density_matrix_non_square_s2_21():
    rho = np.array([[1, 0, 0], [0, 0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='square matrix'):
        density_matrix(rho)

def test_density_matrix_1d_s2_22():
    rho = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='square matrix'):
        density_matrix(rho)

def test_density_matrix_qid_shape_inference_power_of_two_s2_23():
    rho = np.eye(4, dtype=np.complex64) / 4
    qs = density_matrix(rho)
    assert qs.qid_shape == (2, 2)

def test_density_matrix_qid_shape_inference_non_power_of_two_s2_24():
    rho = np.eye(3, dtype=np.complex64) / 3
    qs = density_matrix(rho)
    assert qs.qid_shape == (3,)

def test_infer_qid_shape_empty_s2_25():
    with pytest.raises(ValueError, match='No states'):
        infer_qid_shape()

def test_infer_qid_shape_all_ints_s2_26():
    assert infer_qid_shape(0, 1, 3) == (4,)

def test_infer_qid_shape_single_int_s2_27():
    assert infer_qid_shape(5) == (6,)

def test_infer_qid_shape_state_vector_s2_28():
    v = np.array([1, 0], dtype=np.complex64)
    assert infer_qid_shape(v) == (2,)

def test_infer_qid_shape_quantum_state_s2_29():
    qs = QuantumState(np.array([1, 0], dtype=np.complex64))
    assert infer_qid_shape(qs) == (2,)

def test_infer_qid_shape_int_out_of_range_s2_30():
    v = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='too high'):
        infer_qid_shape(v, 5)

def test_infer_qid_shape_ambiguous_s2_31():
    with pytest.raises(ValueError, match='ambiguous'):
        infer_qid_shape(np.array([0, 1]))

def test_infer_qid_shape_mixed_consistent_s2_32():
    v = np.array([1, 0, 0, 0], dtype=np.complex64)
    assert infer_qid_shape(v, 3) == (2, 2)

def test_bloch_vector_zero_state_s2_33():
    v = np.array([1, 0], dtype=np.complex64)
    b = bloch_vector_from_state_vector(v, 0)
    np.testing.assert_allclose(b, [0, 0, 1], atol=1e-06)
    assert b.dtype == np.float32

def test_bloch_vector_one_state_s2_34():
    v = np.array([0, 1], dtype=np.complex64)
    b = bloch_vector_from_state_vector(v, 0)
    np.testing.assert_allclose(b, [0, 0, -1], atol=1e-06)

def test_bloch_vector_plus_state_s2_35():
    v = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
    b = bloch_vector_from_state_vector(v, 0)
    np.testing.assert_allclose(b, [1, 0, 0], atol=1e-06)

def test_bloch_vector_y_state_s2_36():
    v = np.array([1, 1j], dtype=np.complex64) / np.sqrt(2)
    b = bloch_vector_from_state_vector(v, 0)
    np.testing.assert_allclose(b, [0, 1, 0], atol=1e-06)

def test_bloch_vector_index_out_of_range_s2_37():
    v = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(IndexError):
        bloch_vector_from_state_vector(v, 1)

def test_bloch_vector_negative_index_s2_38():
    v = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(IndexError):
        bloch_vector_from_state_vector(v, -1)

def test_density_matrix_from_state_vector_full_s2_39():
    v = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
    rho = density_matrix_from_state_vector(v)
    np.testing.assert_allclose(rho, np.outer(v, np.conj(v)))

def test_density_matrix_from_state_vector_partial_s2_40():
    v = np.array([1, 0, 0, 0], dtype=np.complex64)
    rho = density_matrix_from_state_vector(v, [0], qid_shape=(2, 2))
    np.testing.assert_allclose(rho, [[1, 0], [0, 0]], atol=1e-06)

def test_density_matrix_from_state_vector_partial_second_qubit_s2_41():
    v = np.array([1, 0, 0, 0], dtype=np.complex64)
    rho = density_matrix_from_state_vector(v, [1], qid_shape=(2, 2))
    np.testing.assert_allclose(rho, [[1, 0], [0, 0]], atol=1e-06)

def test_density_matrix_from_state_vector_bell_state_s2_42():
    v = np.array([1, 0, 0, 1], dtype=np.complex64) / np.sqrt(2)
    rho = density_matrix_from_state_vector(v, [0], qid_shape=(2, 2))
    np.testing.assert_allclose(rho, [[0.5, 0], [0, 0.5]], atol=1e-06)

def test_density_matrix_from_state_vector_invalid_index_s2_43():
    v = np.array([1, 0, 0, 0], dtype=np.complex64)
    with pytest.raises(IndexError):
        density_matrix_from_state_vector(v, [2], qid_shape=(2, 2))

def test_density_matrix_from_state_vector_size_mismatch_s2_44():
    v = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError):
        density_matrix_from_state_vector(v, [0], qid_shape=(2, 2))

def test_dirac_notation_zero_state_s2_45():
    v = np.array([1, 0], dtype=np.complex64)
    assert dirac_notation(v) == '|0⟩'

def test_dirac_notation_one_state_s2_46():
    v = np.array([0, 1], dtype=np.complex64)
    assert dirac_notation(v) == '|1⟩'

def test_dirac_notation_superposition_s2_47():
    v = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
    s = dirac_notation(v)
    assert '|0⟩' in s
    assert '|1⟩' in s

def test_dirac_notation_all_zero_s2_48():
    v = np.array([0, 0], dtype=np.complex64)
    assert dirac_notation(v) == '0'

def test_dirac_notation_imaginary_s2_49():
    v = np.array([1j, 0], dtype=np.complex64)
    s = dirac_notation(v)
    assert 'j' in s

def test_dirac_notation_negative_s2_50():
    v = np.array([-1, 0], dtype=np.complex64)
    s = dirac_notation(v)
    assert '-' in s

def test_dirac_notation_wrong_size_s2_51():
    v = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='incorrect size'):
        dirac_notation(v, qid_shape=(2, 2))

def test_dirac_notation_decimals_s2_52():
    v = np.array([0.123456, 0], dtype=np.complex64)
    s = dirac_notation(v, decimals=1)
    assert '0.1' in s

def test_to_valid_state_vector_basic_s2_53():
    v = np.array([1, 0], dtype=np.complex64)
    out = to_valid_state_vector(v)
    np.testing.assert_array_equal(out, v)

def test_to_valid_state_vector_num_qubits_s2_54():
    v = np.array([1, 0, 0, 0], dtype=np.complex64)
    out = to_valid_state_vector(v, num_qubits=2)
    assert out.shape == (4,)

def test_to_valid_state_vector_qid_shape_s2_55():
    v = np.array([1, 0, 0, 0], dtype=np.complex64)
    out = to_valid_state_vector(v, qid_shape=(2, 2))
    assert out.shape == (4,)

def test_to_valid_state_vector_num_qubits_mismatch_s2_56():
    v = np.array([1, 0, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='num_qubits != len'):
        to_valid_state_vector(v, num_qubits=1, qid_shape=(2, 2))

def test_to_valid_state_vector_infer_fails_s2_57():
    with pytest.raises(ValueError, match='Failed to infer'):
        to_valid_state_vector(np.array([0, 1]))

def test_to_valid_state_vector_from_int_s2_58():
    out = to_valid_state_vector(1, num_qubits=1)
    np.testing.assert_array_equal(out, np.array([0, 1], dtype=np.complex64))

def test_to_valid_state_vector_dtype_s2_59():
    v = np.array([1, 0], dtype=np.complex64)
    out = to_valid_state_vector(v, num_qubits=1, dtype=np.complex128)
    assert out.dtype == np.complex128

def test_to_valid_state_vector_copies_ndarray_s2_60():
    v = np.array([1, 0], dtype=np.complex64)
    out = to_valid_state_vector(v, num_qubits=1)
    assert out is not v

def test_validate_normalized_state_vector_ok_s2_61():
    v = np.array([1, 0], dtype=np.complex64)
    validate_normalized_state_vector(v, qid_shape=(2,))

def test_validate_normalized_state_vector_wrong_dtype_s2_62():
    v = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='invalid dtype'):
        validate_normalized_state_vector(v, qid_shape=(2,), dtype=np.complex128)

def test_validate_normalized_state_vector_wrong_size_s2_63():
    v = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='incorrect size'):
        validate_normalized_state_vector(v, qid_shape=(2,))

def test_validate_normalized_state_vector_not_normalized_s2_64():
    v = np.array([1, 1], dtype=np.complex64)
    with pytest.raises(ValueError, match='not normalized'):
        validate_normalized_state_vector(v, qid_shape=(2,))

def test_validate_normalized_state_vector_atol_s2_65():
    v = np.array([1, 0.0001], dtype=np.complex64)
    validate_normalized_state_vector(v, qid_shape=(2,), atol=0.01)

def test_validate_qid_shape_none_s2_66():
    v = np.zeros(4, dtype=np.complex64)
    assert validate_qid_shape(v, None) == (2, 2)

def test_validate_qid_shape_explicit_s2_67():
    v = np.zeros(4, dtype=np.complex64)
    assert validate_qid_shape(v, (4,)) == (4,)

def test_validate_qid_shape_mismatch_s2_68():
    v = np.zeros(3, dtype=np.complex64)
    with pytest.raises(ValueError, match='not a power of two'):
        validate_qid_shape(v, (2, 2))

def test_validate_indices_ok_s2_69():
    validate_indices(3, [0, 1, 2])

def test_validate_indices_negative_s2_70():
    with pytest.raises(IndexError, match='Negative index'):
        validate_indices(3, [-1])

def test_validate_indices_out_of_range_s2_71():
    with pytest.raises(IndexError, match='Out of range'):
        validate_indices(3, [3])

def test_to_valid_density_matrix_basic_s2_72():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    out = to_valid_density_matrix(rho, num_qubits=1)
    np.testing.assert_array_equal(out, rho)

def test_to_valid_density_matrix_from_state_vector_s2_73():
    v = np.array([1, 0], dtype=np.complex64)
    out = to_valid_density_matrix(v, num_qubits=1)
    np.testing.assert_allclose(out, np.outer(v, np.conj(v)))

def test_to_valid_density_matrix_tensor_shape_s2_74():
    rho = np.zeros((2, 2, 2, 2), dtype=np.complex64)
    rho[0, 0, 0, 0] = 1
    out = to_valid_density_matrix(rho, qid_shape=(2, 2))
    assert out.shape == (4, 4)

def test_to_valid_density_matrix_no_args_s2_75():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='Either the num_qubits or qid_shape'):
        to_valid_density_matrix(rho)

def test_to_valid_density_matrix_num_qubits_mismatch_s2_76():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='num_qubits != len'):
        to_valid_density_matrix(rho, num_qubits=2, qid_shape=(2,))

def test_validate_density_matrix_ok_s2_77():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    validate_density_matrix(rho, qid_shape=(2,))

def test_validate_density_matrix_wrong_dtype_s2_78():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='Incorrect dtype'):
        validate_density_matrix(rho, qid_shape=(2,), dtype=np.complex128)

def test_validate_density_matrix_wrong_shape_s2_79():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='Incorrect shape'):
        validate_density_matrix(rho, qid_shape=(2, 2))

def test_validate_density_matrix_not_hermitian_s2_80():
    rho = np.array([[1, 1], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='not Hermitian'):
        validate_density_matrix(rho, qid_shape=(2,))

def test_validate_density_matrix_trace_not_one_s2_81():
    rho = np.array([[0.5, 0], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='trace 1'):
        validate_density_matrix(rho, qid_shape=(2,))

def test_validate_density_matrix_not_psd_s2_82():
    rho = np.array([[1.1, 0], [0, -0.1]], dtype=np.complex64)
    with pytest.raises(ValueError, match='positive semidefinite'):
        validate_density_matrix(rho, qid_shape=(2,))

def test_one_hot_default_index_int_shape_s2_83():
    out = one_hot(shape=3, dtype=np.complex64)
    np.testing.assert_array_equal(out, [1, 0, 0])

def test_one_hot_default_index_tuple_shape_s2_84():
    out = one_hot(shape=(2, 2), dtype=np.complex64)
    np.testing.assert_array_equal(out, [[1, 0], [0, 0]])

def test_one_hot_explicit_index_s2_85():
    out = one_hot(index=2, shape=3, dtype=np.complex64)
    np.testing.assert_array_equal(out, [0, 0, 1])

def test_one_hot_tuple_index_s2_86():
    out = one_hot(index=(1, 1), shape=(2, 2), dtype=np.complex64)
    np.testing.assert_array_equal(out, [[0, 0], [0, 1]])

def test_one_hot_value_s2_87():
    out = one_hot(index=0, shape=3, value=5, dtype=np.int64)
    np.testing.assert_array_equal(out, [5, 0, 0])

def test_one_hot_dtype_s2_88():
    out = one_hot(shape=3, dtype=np.float64)
    assert out.dtype == np.float64

def test_eye_tensor_qubit_s2_89():
    out = eye_tensor((2,), dtype=np.complex64)
    assert out.shape == (2, 2)
    np.testing.assert_array_equal(out, np.eye(2, dtype=np.complex64))

def test_eye_tensor_two_qubits_s2_90():
    out = eye_tensor((2, 2), dtype=np.complex64)
    assert out.shape == (2, 2, 2, 2)
    assert out.dtype == np.complex64

def test_eye_tensor_qudit_s2_91():
    out = eye_tensor((3,), dtype=np.complex64)
    assert out.shape == (3, 3)
    np.testing.assert_array_equal(out, np.eye(3, dtype=np.complex64))

def test_eye_tensor_trace_s2_92():
    out = eye_tensor((2, 2), dtype=np.complex64)
    reshaped = out.reshape(4, 4)
    np.testing.assert_allclose(reshaped, np.eye(4, dtype=np.complex64))

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.qis import states
from cirq.qis.states import QuantumState, quantum_state, density_matrix, infer_qid_shape, bloch_vector_from_state_vector, density_matrix_from_state_vector, dirac_notation, to_valid_state_vector, validate_normalized_state_vector, validate_qid_shape, validate_indices, to_valid_density_matrix, validate_density_matrix, one_hot, eye_tensor

def _product_state(values):
    """Construct a ProductState from a sequence of qudit values."""
    return cirq.ProductState({i: v for i, v in enumerate(values)})

def test_quantum_state_basic_state_vector_s3_1():
    v = np.array([1, 0], dtype=np.complex64)
    qs = QuantumState(v)
    assert qs.qid_shape == (2,)
    assert qs.dtype == np.complex64
    np.testing.assert_array_equal(qs.data, v)
    np.testing.assert_array_equal(qs.state_vector(), v)
    np.testing.assert_array_equal(qs.state_tensor(), v.reshape((2,)))
    assert not qs._is_density_matrix()

def test_quantum_state_explicit_qid_shape_s3_2():
    v = np.zeros(4, dtype=np.complex64)
    v[0] = 1
    qs = QuantumState(v, qid_shape=(2, 2))
    assert qs.qid_shape == (2, 2)
    np.testing.assert_array_equal(qs.state_tensor(), v.reshape((2, 2)))

def test_quantum_state_state_tensor_input_s3_3():
    t = np.zeros((2, 2), dtype=np.complex64)
    t[0, 0] = 1
    qs = QuantumState(t, qid_shape=(2, 2))
    np.testing.assert_array_equal(qs.state_vector(), t.reshape(4))
    np.testing.assert_array_equal(qs.state_tensor(), t)

def test_quantum_state_density_matrix_s3_4():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    qs = QuantumState(rho, qid_shape=(2,))
    assert qs._is_density_matrix()
    assert qs.state_vector() is None
    assert qs.state_tensor() is None
    np.testing.assert_array_equal(qs.density_matrix(), rho)
    np.testing.assert_array_equal(qs.state_vector_or_density_matrix(), rho)

def test_quantum_state_density_matrix_from_vector_s3_5():
    v = np.array([1, 0], dtype=np.complex64)
    qs = QuantumState(v)
    expected = np.outer(v, np.conj(v))
    np.testing.assert_allclose(qs.density_matrix(), expected)
    np.testing.assert_array_equal(qs.state_vector_or_density_matrix(), v)

def test_quantum_state_validate_bad_shape_s3_6():
    v = np.zeros(3, dtype=np.complex64)
    with pytest.raises(ValueError):
        QuantumState(v, qid_shape=(2,))

def test_quantum_state_validate_unnormalized_s3_7():
    v = np.array([1, 1], dtype=np.complex64)
    with pytest.raises(ValueError):
        QuantumState(v)

def test_quantum_state_validate_false_skips_s3_8():
    v = np.array([1, 1], dtype=np.complex64)
    qs = QuantumState(v, validate=False)
    assert qs.qid_shape == (2,)

def test_quantum_state_validate_dtype_mismatch_s3_9():
    v = np.array([1, 0], dtype=np.complex64)
    qs = QuantumState(v, validate=False)
    with pytest.raises(ValueError):
        qs.validate(dtype=np.complex128)

def test_quantum_state_validate_density_matrix_bad_trace_s3_10():
    rho = np.array([[2, 0], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError):
        QuantumState(rho, qid_shape=(2,))

def test_quantum_state_from_quantum_state_identity_s3_11():
    v = np.array([1, 0], dtype=np.complex64)
    qs = QuantumState(v)
    qs2 = quantum_state(qs)
    assert qs2 is qs

def test_quantum_state_from_quantum_state_copy_s3_12():
    v = np.array([1, 0], dtype=np.complex64)
    qs = QuantumState(v)
    qs2 = quantum_state(qs, copy=True)
    assert qs2 is not qs
    np.testing.assert_array_equal(qs2.data, qs.data)

def test_quantum_state_from_quantum_state_dtype_change_s3_13():
    v = np.array([1, 0], dtype=np.complex64)
    qs = QuantumState(v)
    qs2 = quantum_state(qs, dtype=np.complex128)
    assert qs2.dtype == np.complex128

def test_quantum_state_from_quantum_state_shape_mismatch_s3_14():
    v = np.array([1, 0], dtype=np.complex64)
    qs = QuantumState(v)
    with pytest.raises(ValueError):
        quantum_state(qs, qid_shape=(2, 2))

def test_quantum_state_from_int_s3_15():
    qs = quantum_state(1, qid_shape=(2,))
    expected = np.array([0, 1], dtype=np.complex64)
    np.testing.assert_array_equal(qs.state_vector(), expected)

def test_quantum_state_from_int_no_shape_s3_16():
    with pytest.raises(ValueError):
        quantum_state(1)

def test_quantum_state_from_int_out_of_range_s3_17():
    with pytest.raises(ValueError):
        quantum_state(2, qid_shape=(2,))

def test_quantum_state_from_array_s3_18():
    v = np.array([1, 0], dtype=np.complex64)
    qs = quantum_state(v)
    np.testing.assert_array_equal(qs.state_vector(), v)

def test_quantum_state_from_array_copy_s3_19():
    v = np.array([1, 0], dtype=np.complex64)
    qs = quantum_state(v, copy=True)
    assert qs.data is not v

def test_quantum_state_from_product_state_shape_mismatch_s3_20():
    ps = _product_state((0, 1))
    with pytest.raises(ValueError):
        quantum_state(ps, qid_shape=(2,))

def test_quantum_state_ambiguous_int_array_s3_21():
    with pytest.raises(ValueError):
        quantum_state(np.array([0, 1]))

def test_quantum_state_qudit_values_to_tensor_s3_22():
    qs = quantum_state(np.array([1, 2]), qid_shape=(3, 3))
    assert qs.qid_shape == (3, 3)
    expected = np.zeros((3, 3), dtype=states.DEFAULT_COMPLEX_DTYPE)
    expected[1, 2] = 1
    np.testing.assert_array_equal(qs.state_tensor(), expected)

def test_quantum_state_qudit_values_out_of_bounds_s3_23():
    with pytest.raises(ValueError):
        quantum_state(np.array([1, 5]), qid_shape=(3, 3))

def test_density_matrix_basic_s3_24():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    qs = density_matrix(rho)
    assert qs.qid_shape == (2,)
    np.testing.assert_array_equal(qs.density_matrix(), rho)

def test_density_matrix_copy_s3_25():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    qs = density_matrix(rho, copy=True)
    assert qs.data is not rho

def test_density_matrix_non_square_s3_26():
    rho = np.zeros((2, 3), dtype=np.complex64)
    with pytest.raises(ValueError):
        density_matrix(rho)

def test_density_matrix_explicit_shape_s3_27():
    rho = np.eye(4, dtype=np.complex64) / 4
    qs = density_matrix(rho, qid_shape=(2, 2))
    assert qs.qid_shape == (2, 2)

def test_density_matrix_infer_qutrit_s3_28():
    rho = np.eye(3, dtype=np.complex64) / 3
    qs = density_matrix(rho)
    assert qs.qid_shape == (3,)

def test_infer_qid_shape_empty_s3_29():
    with pytest.raises(ValueError):
        infer_qid_shape()

def test_infer_qid_shape_all_ints_s3_30():
    assert infer_qid_shape(0, 1, 2) == (3,)

def test_infer_qid_shape_single_int_s3_31():
    assert infer_qid_shape(5) == (6,)

def test_infer_qid_shape_from_vector_s3_32():
    v = np.zeros(4, dtype=np.complex64)
    assert infer_qid_shape(v) == (2, 2)

def test_infer_qid_shape_from_qutrit_vector_s3_33():
    v = np.zeros(3, dtype=np.complex64)
    assert infer_qid_shape(v) == (3,)

def test_infer_qid_shape_from_quantum_state_s3_34():
    v = np.zeros(4, dtype=np.complex64)
    v[0] = 1
    qs = QuantumState(v, qid_shape=(2, 2))
    assert infer_qid_shape(qs) == (2, 2)

def test_infer_qid_shape_from_product_state_s3_35():
    ps = _product_state((0, 1, 0))
    assert infer_qid_shape(ps) == (2, 2, 2)

def test_infer_qid_shape_int_too_high_s3_36():
    v = np.zeros(4, dtype=np.complex64)
    with pytest.raises(ValueError):
        infer_qid_shape(v, 10)

def test_infer_qid_shape_mixed_consistent_s3_37():
    v = np.zeros(4, dtype=np.complex64)
    assert infer_qid_shape(v, 3) == (2, 2)

def test_bloch_vector_zero_state_s3_38():
    v = np.array([1, 0], dtype=np.complex64)
    b = bloch_vector_from_state_vector(v, 0)
    assert b.dtype == np.float32
    np.testing.assert_allclose(b, [0, 0, 1], atol=1e-06)

def test_bloch_vector_one_state_s3_39():
    v = np.array([0, 1], dtype=np.complex64)
    b = bloch_vector_from_state_vector(v, 0)
    np.testing.assert_allclose(b, [0, 0, -1], atol=1e-06)

def test_bloch_vector_plus_state_s3_40():
    v = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
    b = bloch_vector_from_state_vector(v, 0)
    np.testing.assert_allclose(b, [1, 0, 0], atol=1e-06)

def test_bloch_vector_plus_i_state_s3_41():
    v = np.array([1, 1j], dtype=np.complex64) / np.sqrt(2)
    b = bloch_vector_from_state_vector(v, 0)
    np.testing.assert_allclose(b, [0, 1, 0], atol=1e-06)

def test_bloch_vector_second_qubit_s3_42():
    v = np.zeros(4, dtype=np.complex64)
    v[1] = 1
    b = bloch_vector_from_state_vector(v, 1)
    np.testing.assert_allclose(b, [0, 0, -1], atol=1e-06)

def test_density_matrix_from_state_vector_full_s3_43():
    v = np.array([1, 0], dtype=np.complex64)
    rho = density_matrix_from_state_vector(v)
    np.testing.assert_allclose(rho, np.outer(v, np.conj(v)))

def test_density_matrix_from_state_vector_partial_s3_44():
    v = np.zeros(4, dtype=np.complex64)
    v[0] = 1
    rho = density_matrix_from_state_vector(v, [0])
    np.testing.assert_allclose(rho, [[1, 0], [0, 0]], atol=1e-06)

def test_density_matrix_from_state_vector_partial_second_s3_45():
    v = np.zeros(4, dtype=np.complex64)
    v[1] = 1
    rho = density_matrix_from_state_vector(v, [1])
    np.testing.assert_allclose(rho, [[0, 0], [0, 1]], atol=1e-06)

def test_density_matrix_from_state_vector_bell_s3_46():
    v = np.array([1, 0, 0, 1], dtype=np.complex64) / np.sqrt(2)
    rho = density_matrix_from_state_vector(v, [0])
    np.testing.assert_allclose(rho, [[0.5, 0], [0, 0.5]], atol=1e-06)

def test_density_matrix_from_state_vector_bad_index_s3_47():
    v = np.zeros(4, dtype=np.complex64)
    v[0] = 1
    with pytest.raises(IndexError):
        density_matrix_from_state_vector(v, [2])

def test_density_matrix_from_state_vector_negative_index_s3_48():
    v = np.zeros(4, dtype=np.complex64)
    v[0] = 1
    with pytest.raises(IndexError):
        density_matrix_from_state_vector(v, [-1])

def test_dirac_notation_zero_state_s3_49():
    v = np.array([1, 0], dtype=np.complex64)
    assert dirac_notation(v) == '|0⟩'

def test_dirac_notation_one_state_s3_50():
    v = np.array([0, 1], dtype=np.complex64)
    assert dirac_notation(v) == '|1⟩'

def test_dirac_notation_superposition_s3_51():
    v = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
    s = dirac_notation(v)
    assert '|0⟩' in s
    assert '|1⟩' in s

def test_dirac_notation_all_zero_s3_52():
    v = np.zeros(2, dtype=np.complex64)
    assert dirac_notation(v) == '0'

def test_dirac_notation_bad_size_s3_53():
    v = np.zeros(3, dtype=np.complex64)
    with pytest.raises(ValueError):
        dirac_notation(v, qid_shape=(2,))

def test_dirac_notation_two_qubits_s3_54():
    v = np.zeros(4, dtype=np.complex64)
    v[0] = 1
    assert dirac_notation(v) == '|00⟩'

def test_dirac_notation_qutrit_s3_55():
    v = np.zeros(3, dtype=np.complex64)
    v[2] = 1
    assert dirac_notation(v, qid_shape=(3,)) == '|2⟩'

def test_to_valid_state_vector_basic_s3_56():
    v = np.array([1, 0], dtype=np.complex64)
    out = to_valid_state_vector(v, 1)
    np.testing.assert_array_equal(out, v)

def test_to_valid_state_vector_from_int_s3_57():
    out = to_valid_state_vector(1, 1)
    np.testing.assert_array_equal(out, [0, 1])

def test_to_valid_state_vector_qid_shape_s3_58():
    out = to_valid_state_vector(1, qid_shape=(2, 2))
    assert out.shape == (4,)
    np.testing.assert_array_equal(out, [0, 1, 0, 0])

def test_to_valid_state_vector_num_qubits_mismatch_s3_59():
    v = np.zeros(4, dtype=np.complex64)
    v[0] = 1
    with pytest.raises(ValueError):
        to_valid_state_vector(v, 1, qid_shape=(2, 2))

def test_to_valid_state_vector_copies_ndarray_s3_60():
    v = np.array([1, 0], dtype=np.complex64)
    out = to_valid_state_vector(v, 1)
    assert out is not v

def test_to_valid_state_vector_infer_failure_s3_61():
    with pytest.raises(ValueError):
        to_valid_state_vector(np.array([0, 1]))

def test_validate_normalized_state_vector_ok_s3_62():
    v = np.array([1, 0], dtype=np.complex64)
    validate_normalized_state_vector(v, qid_shape=(2,))

def test_validate_normalized_state_vector_bad_norm_s3_63():
    v = np.array([1, 1], dtype=np.complex64)
    with pytest.raises(ValueError):
        validate_normalized_state_vector(v, qid_shape=(2,))

def test_validate_normalized_state_vector_bad_size_s3_64():
    v = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError):
        validate_normalized_state_vector(v, qid_shape=(2,))

def test_validate_normalized_state_vector_bad_dtype_s3_65():
    v = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(ValueError):
        validate_normalized_state_vector(v, qid_shape=(2,), dtype=np.complex128)

def test_validate_qid_shape_explicit_s3_66():
    v = np.zeros(4, dtype=np.complex64)
    assert validate_qid_shape(v, (2, 2)) == (2, 2)

def test_validate_qid_shape_inferred_s3_67():
    v = np.zeros(4, dtype=np.complex64)
    assert validate_qid_shape(v, None) == (2, 2)

def test_validate_qid_shape_mismatch_s3_68():
    v = np.zeros(4, dtype=np.complex64)
    with pytest.raises(ValueError):
        validate_qid_shape(v, (3,))

def test_validate_indices_ok_s3_69():
    validate_indices(3, [0, 1, 2])

def test_validate_indices_negative_s3_70():
    with pytest.raises(IndexError):
        validate_indices(3, [-1])

def test_validate_indices_out_of_range_s3_71():
    with pytest.raises(IndexError):
        validate_indices(3, [3])

def test_to_valid_density_matrix_from_matrix_s3_72():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    out = to_valid_density_matrix(rho, 1)
    np.testing.assert_array_equal(out, rho)

def test_to_valid_density_matrix_from_state_vector_s3_73():
    v = np.array([1, 0], dtype=np.complex64)
    out = to_valid_density_matrix(v, 1)
    np.testing.assert_allclose(out, np.outer(v, np.conj(v)))

def test_to_valid_density_matrix_from_int_s3_74():
    out = to_valid_density_matrix(1, 1)
    np.testing.assert_allclose(out, [[0, 0], [0, 1]])

def test_to_valid_density_matrix_tensor_shape_s3_75():
    rho = np.zeros((2, 2, 2, 2), dtype=np.complex64)
    rho[0, 0, 0, 0] = 1
    out = to_valid_density_matrix(rho, qid_shape=(2, 2))
    assert out.shape == (4, 4)

def test_to_valid_density_matrix_no_shape_s3_76():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError):
        to_valid_density_matrix(rho)

def test_validate_density_matrix_ok_s3_77():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    validate_density_matrix(rho, qid_shape=(2,))

def test_validate_density_matrix_bad_shape_s3_78():
    rho = np.eye(3, dtype=np.complex64) / 3
    with pytest.raises(ValueError):
        validate_density_matrix(rho, qid_shape=(2,))

def test_validate_density_matrix_not_hermitian_s3_79():
    rho = np.array([[1, 1], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError):
        validate_density_matrix(rho, qid_shape=(2,))

def test_validate_density_matrix_bad_trace_s3_80():
    rho = np.array([[2, 0], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError):
        validate_density_matrix(rho, qid_shape=(2,))

def test_validate_density_matrix_not_psd_s3_81():
    rho = np.array([[1, 0], [0, -1]], dtype=np.complex64)
    with pytest.raises(ValueError):
        validate_density_matrix(rho, qid_shape=(2,))

def test_validate_density_matrix_bad_dtype_s3_82():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError):
        validate_density_matrix(rho, qid_shape=(2,), dtype=np.complex128)

def test_one_hot_default_index_int_shape_s3_83():
    out = one_hot(shape=3, dtype=np.complex64)
    np.testing.assert_array_equal(out, [1, 0, 0])

def test_one_hot_default_index_tuple_shape_s3_84():
    out = one_hot(shape=(2, 2), dtype=np.complex64)
    expected = np.zeros((2, 2), dtype=np.complex64)
    expected[0, 0] = 1
    np.testing.assert_array_equal(out, expected)

def test_one_hot_explicit_index_s3_85():
    out = one_hot(index=2, shape=3, dtype=np.complex64)
    np.testing.assert_array_equal(out, [0, 0, 1])

def test_one_hot_tuple_index_s3_86():
    out = one_hot(index=(1, 1), shape=(2, 2), dtype=np.complex64)
    expected = np.zeros((2, 2), dtype=np.complex64)
    expected[1, 1] = 1
    np.testing.assert_array_equal(out, expected)

def test_one_hot_custom_value_s3_87():
    out = one_hot(index=1, shape=3, value=5, dtype=np.int64)
    np.testing.assert_array_equal(out, [0, 5, 0])

def test_one_hot_dtype_s3_88():
    out = one_hot(shape=2, dtype=np.float32)
    assert out.dtype == np.float32

def test_eye_tensor_single_qubit_s3_89():
    out = eye_tensor((2,), dtype=np.complex64)
    assert out.shape == (2, 2)
    np.testing.assert_array_equal(out, np.eye(2, dtype=np.complex64))

def test_eye_tensor_two_qubits_s3_90():
    out = eye_tensor((2, 2), dtype=np.complex64)
    assert out.shape == (2, 2, 2, 2)
    np.testing.assert_array_equal(out.reshape(4, 4), np.eye(4, dtype=np.complex64))

def test_eye_tensor_qutrit_s3_91():
    out = eye_tensor((3,), dtype=np.complex64)
    assert out.shape == (3, 3)
    np.testing.assert_array_equal(out, np.eye(3, dtype=np.complex64))

def test_eye_tensor_dtype_s3_92():
    out = eye_tensor((2,), dtype=np.complex128)
    assert out.dtype == np.complex128
