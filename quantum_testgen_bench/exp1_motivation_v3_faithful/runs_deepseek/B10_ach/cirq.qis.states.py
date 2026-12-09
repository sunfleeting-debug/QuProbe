# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.qis import states

def test_quantum_state_initialization_state_vector_s0_1_s0_1_s0_1_s0_1():
    data = np.array([1, 0], dtype=np.complex64)
    state = states.QuantumState(data)
    assert state.qid_shape == (2,)
    assert state.dtype == np.complex64
    np.testing.assert_array_equal(state.data, data)

def test_quantum_state_initialization_density_matrix_s0_2_s0_2_s0_2_s0_2():
    data = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    state = states.QuantumState(data, qid_shape=(2,))
    assert state.qid_shape == (2,)
    np.testing.assert_array_equal(state.data, data)

def test_quantum_state_properties_s0_3_s0_3_s0_3_s0_3():
    data = np.array([1, 0, 0, 0], dtype=np.complex64)
    state = states.QuantumState(data, qid_shape=(2, 2))
    assert state.qid_shape == (2, 2)
    assert state.dtype == np.complex64
    assert state.data is data

def test_quantum_state_state_vector_s0_4_s0_4_s0_4_s0_4():
    data = np.array([1, 0], dtype=np.complex64)
    state = states.QuantumState(data)
    sv = state.state_vector()
    np.testing.assert_array_equal(sv, data)

def test_quantum_state_state_vector_density_matrix_returns_none_s0_5_s0_5_s0_5_s0_5():
    data = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    state = states.QuantumState(data, qid_shape=(2,))
    assert state.state_vector() is None

def test_quantum_state_state_tensor_s0_6_s0_6_s0_6_s0_6():
    data = np.array([1, 0, 0, 0], dtype=np.complex64)
    state = states.QuantumState(data, qid_shape=(2, 2))
    tensor = state.state_tensor()
    assert tensor.shape == (2, 2)
    np.testing.assert_array_equal(tensor.reshape(-1), data)

def test_quantum_state_state_tensor_density_matrix_returns_none_s0_7_s0_7_s0_7_s0_7():
    data = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    state = states.QuantumState(data, qid_shape=(2,))
    assert state.state_tensor() is None

def test_quantum_state_density_matrix_from_state_vector_s0_8_s0_8_s0_8_s0_8():
    data = np.array([1, 0], dtype=np.complex64)
    state = states.QuantumState(data)
    dm = state.density_matrix()
    expected = np.outer(data, np.conj(data))
    np.testing.assert_allclose(dm, expected)

def test_quantum_state_density_matrix_from_density_matrix_s0_9_s0_9_s0_9_s0_9():
    data = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    state = states.QuantumState(data, qid_shape=(2,))
    dm = state.density_matrix()
    np.testing.assert_array_equal(dm, data)

def test_quantum_state_state_vector_or_density_matrix_s0_10_s0_10_s0_10_s0_10():
    data = np.array([1, 0], dtype=np.complex64)
    state = states.QuantumState(data)
    result = state.state_vector_or_density_matrix()
    np.testing.assert_array_equal(result, data)

def test_quantum_state_state_vector_or_density_matrix_dm_s0_11_s0_11_s0_11_s0_11():
    data = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    state = states.QuantumState(data, qid_shape=(2,))
    result = state.state_vector_or_density_matrix()
    np.testing.assert_array_equal(result, data)

def test_quantum_state_validate_state_vector_s0_12_s0_12_s0_12_s0_12():
    data = np.array([1, 0], dtype=np.complex64)
    state = states.QuantumState(data)
    state.validate()

def test_quantum_state_validate_density_matrix_s0_13_s0_13_s0_13_s0_13():
    data = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    state = states.QuantumState(data, qid_shape=(2,))
    state.validate()

def test_quantum_state_validate_invalid_shape_s0_14_s0_14_s0_14_s0_14():
    data = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='Invalid quantum state'):
        states.QuantumState(data, qid_shape=(2,))

def test_quantum_state_validate_unnormalized_s0_15_s0_15_s0_15_s0_15():
    data = np.array([1, 1], dtype=np.complex64)
    with pytest.raises(ValueError, match='not normalized'):
        states.QuantumState(data)

def test_quantum_state_validate_false_skips_validation_s0_16_s0_16_s0_16_s0_16():
    data = np.array([1, 1], dtype=np.complex64)
    state = states.QuantumState(data, validate=False)
    assert state.qid_shape == (2,)

def test_quantum_state_infer_qid_shape_s0_17_s0_17_s0_17_s0_17():
    data = np.array([1, 0, 0, 0], dtype=np.complex64)
    state = states.QuantumState(data)
    assert state.qid_shape == (2, 2)

def test_quantum_state_function_from_state_vector_s0_18_s0_18_s0_18_s0_18():
    data = np.array([1, 0], dtype=np.complex64)
    state = states.quantum_state(data)
    assert isinstance(state, states.QuantumState)
    np.testing.assert_array_equal(state.data, data)

def test_quantum_state_function_from_int_s0_19_s0_19_s0_19_s0_19():
    state = states.quantum_state(0, qid_shape=(2,))
    assert state.qid_shape == (2,)
    np.testing.assert_array_equal(state.data, np.array([1, 0], dtype=np.complex64))

def test_quantum_state_function_from_int_out_of_range_s0_20_s0_20_s0_20_s0_20():
    with pytest.raises(ValueError, match='out of range'):
        states.quantum_state(2, qid_shape=(2,))

def test_quantum_state_function_from_int_no_shape_s0_21_s0_21_s0_21_s0_21():
    with pytest.raises(ValueError, match='ambiguous'):
        states.quantum_state(0)

def test_quantum_state_function_from_quantum_state_s0_22_s0_22_s0_22_s0_22():
    data = np.array([1, 0], dtype=np.complex64)
    original = states.QuantumState(data)
    state = states.quantum_state(original)
    assert state is original

def test_quantum_state_function_from_quantum_state_copy_s0_23_s0_23_s0_23_s0_23():
    data = np.array([1, 0], dtype=np.complex64)
    original = states.QuantumState(data)
    state = states.quantum_state(original, copy=True)
    assert state is not original
    np.testing.assert_array_equal(state.data, original.data)

def test_quantum_state_function_from_quantum_state_shape_mismatch_s0_24_s0_24_s0_24_s0_24():
    data = np.array([1, 0], dtype=np.complex64)
    original = states.QuantumState(data)
    with pytest.raises(ValueError, match='qid shape'):
        states.quantum_state(original, qid_shape=(2, 2))

def test_quantum_state_function_dtype_conversion_s0_25_s0_25_s0_25_s0_25():
    data = np.array([1, 0], dtype=np.complex64)
    state = states.quantum_state(data, dtype=np.complex128)
    assert state.dtype == np.complex128

def test_density_matrix_function_s0_26_s0_26_s0_26_s0_26():
    dm = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    state = states.density_matrix(dm)
    assert isinstance(state, states.QuantumState)
    assert state.qid_shape == (2,)
    np.testing.assert_array_equal(state.data, dm)

def test_density_matrix_function_copy_s0_27_s0_27_s0_27_s0_27():
    dm = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    state = states.density_matrix(dm, copy=True)
    assert state.data is not dm
    np.testing.assert_array_equal(state.data, dm)

def test_density_matrix_function_non_square_s0_28_s0_28_s0_28_s0_28():
    dm = np.array([[1, 0, 0], [0, 0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='square matrix'):
        states.density_matrix(dm)

def test_density_matrix_function_qid_shape_s0_29_s0_29_s0_29_s0_29():
    dm = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.complex64)
    state = states.density_matrix(dm, qid_shape=(2, 2))
    assert state.qid_shape == (2, 2)

def test_infer_qid_shape_from_int_s0_30_s0_30_s0_30_s0_30():
    assert states.infer_qid_shape(0) == (1,)
    assert states.infer_qid_shape(1) == (2,)
    assert states.infer_qid_shape(3) == (4,)

def test_infer_qid_shape_from_state_vector_s0_31_s0_31_s0_31_s0_31():
    data = np.array([1, 0, 0, 0], dtype=np.complex64)
    assert states.infer_qid_shape(data) == (2, 2)

def test_infer_qid_shape_from_quantum_state_s0_32_s0_32_s0_32_s0_32():
    data = np.array([1, 0], dtype=np.complex64)
    state = states.QuantumState(data)
    assert states.infer_qid_shape(state) == (2,)

def test_infer_qid_shape_no_states_s0_33_s0_33_s0_33_s0_33():
    with pytest.raises(ValueError, match='No states'):
        states.infer_qid_shape()

def test_infer_qid_shape_multiple_states_s0_34_s0_34_s0_34_s0_34():
    data1 = np.array([1, 0, 0, 0], dtype=np.complex64)
    data2 = np.array([1, 0, 0, 0], dtype=np.complex64)
    assert states.infer_qid_shape(data1, data2) == (2, 2)

def test_bloch_vector_from_state_vector_s0_35_s0_35_s0_35_s0_35():
    sv = np.array([1, 0], dtype=np.complex64)
    bv = states.bloch_vector_from_state_vector(sv, 0)
    np.testing.assert_allclose(bv, [0, 0, 1], atol=1e-06)

def test_bloch_vector_from_state_vector_plus_s0_36_s0_36_s0_36_s0_36():
    sv = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
    bv = states.bloch_vector_from_state_vector(sv, 0)
    np.testing.assert_allclose(bv, [1, 0, 0], atol=1e-06)

def test_density_matrix_from_state_vector_full_s0_37_s0_37_s0_37_s0_37():
    sv = np.array([1, 0], dtype=np.complex64)
    dm = states.density_matrix_from_state_vector(sv)
    expected = np.outer(sv, np.conj(sv))
    np.testing.assert_allclose(dm, expected)

def test_density_matrix_from_state_vector_indices_s0_38_s0_38_s0_38_s0_38():
    sv = np.array([1, 0, 0, 0], dtype=np.complex64)
    dm = states.density_matrix_from_state_vector(sv, [0])
    np.testing.assert_allclose(dm, [[1, 0], [0, 0]])

def test_density_matrix_from_state_vector_qid_shape_s0_39_s0_39_s0_39_s0_39():
    sv = np.array([1, 0, 0, 0], dtype=np.complex64)
    dm = states.density_matrix_from_state_vector(sv, qid_shape=(2, 2))
    assert dm.shape == (4, 4)

def test_dirac_notation_basic_s0_40_s0_40_s0_40_s0_40():
    sv = np.array([1, 0], dtype=np.complex64)
    result = states.dirac_notation(sv)
    assert '|0⟩' in result

def test_dirac_notation_superposition_s0_41_s0_41_s0_41_s0_41():
    sv = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
    result = states.dirac_notation(sv)
    assert '|0⟩' in result
    assert '|1⟩' in result

def test_dirac_notation_zero_s0_42_s0_42_s0_42_s0_42():
    sv = np.array([0, 0], dtype=np.complex64)
    result = states.dirac_notation(sv)
    assert result == '0'

def test_dirac_notation_wrong_size_s0_43_s0_43_s0_43_s0_43():
    sv = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='incorrect size'):
        states.dirac_notation(sv, qid_shape=(2,))

def test_dirac_notation_qid_shape_s0_44_s0_44_s0_44_s0_44():
    sv = np.array([1, 0, 0, 0], dtype=np.complex64)
    result = states.dirac_notation(sv, qid_shape=(2, 2))
    assert '|00⟩' in result

def test_to_valid_state_vector_from_array_s0_45_s0_45_s0_45_s0_45():
    sv = np.array([1, 0], dtype=np.complex64)
    result = states.to_valid_state_vector(sv, num_qubits=1)
    np.testing.assert_array_equal(result, sv)

def test_to_valid_state_vector_from_int_s0_46_s0_46_s0_46_s0_46():
    result = states.to_valid_state_vector(0, num_qubits=1)
    np.testing.assert_array_equal(result, np.array([1, 0], dtype=np.complex64))

def test_to_valid_state_vector_qid_shape_s0_47_s0_47_s0_47_s0_47():
    result = states.to_valid_state_vector(0, qid_shape=(2,))
    np.testing.assert_array_equal(result, np.array([1, 0], dtype=np.complex64))

def test_to_valid_state_vector_num_qubits_mismatch_s0_48_s0_48_s0_48_s0_48():
    with pytest.raises(ValueError, match='num_qubits != len'):
        states.to_valid_state_vector(0, num_qubits=2, qid_shape=(2,))

def test_validate_normalized_state_vector_s0_49_s0_49_s0_49_s0_49():
    sv = np.array([1, 0], dtype=np.complex64)
    states.validate_normalized_state_vector(sv, qid_shape=(2,))

def test_validate_normalized_state_vector_unnormalized_s0_50_s0_50_s0_50_s0_50():
    sv = np.array([1, 1], dtype=np.complex64)
    with pytest.raises(ValueError, match='not normalized'):
        states.validate_normalized_state_vector(sv, qid_shape=(2,))

def test_validate_normalized_state_vector_wrong_size_s0_51_s0_51_s0_51_s0_51():
    sv = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='incorrect size'):
        states.validate_normalized_state_vector(sv, qid_shape=(2,))

def test_validate_normalized_state_vector_wrong_dtype_s0_52_s0_52_s0_52_s0_52():
    sv = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='invalid dtype'):
        states.validate_normalized_state_vector(sv, qid_shape=(2,), dtype=np.complex128)

def test_validate_qid_shape_s0_53_s0_53_s0_53_s0_53():
    sv = np.array([1, 0, 0, 0], dtype=np.complex64)
    assert states.validate_qid_shape(sv, (2, 2)) == (2, 2)

def test_validate_qid_shape_none_s0_54_s0_54_s0_54_s0_54():
    sv = np.array([1, 0, 0, 0], dtype=np.complex64)
    assert states.validate_qid_shape(sv, None) == (2, 2)

def test_validate_qid_shape_mismatch_s0_55_s0_55_s0_55_s0_55():
    sv = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='not a power of two'):
        states.validate_qid_shape(sv, (2,))

def test_validate_indices_s0_56_s0_56_s0_56_s0_56():
    states.validate_indices(3, [0, 1, 2])

def test_validate_indices_negative_s0_57_s0_57_s0_57_s0_57():
    with pytest.raises(IndexError, match='Negative index'):
        states.validate_indices(3, [-1])

def test_validate_indices_out_of_range_s0_58_s0_58_s0_58_s0_58():
    with pytest.raises(IndexError, match='Out of range'):
        states.validate_indices(3, [3])

def test_to_valid_density_matrix_from_dm_s0_59_s0_59_s0_59_s0_59():
    dm = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    result = states.to_valid_density_matrix(dm, num_qubits=1)
    np.testing.assert_array_equal(result, dm)

def test_to_valid_density_matrix_from_state_vector_s0_60_s0_60_s0_60_s0_60():
    sv = np.array([1, 0], dtype=np.complex64)
    result = states.to_valid_density_matrix(sv, num_qubits=1)
    expected = np.outer(sv, np.conj(sv))
    np.testing.assert_allclose(result, expected)

def test_to_valid_density_matrix_from_int_s0_61_s0_61_s0_61_s0_61():
    result = states.to_valid_density_matrix(0, num_qubits=1)
    expected = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    np.testing.assert_allclose(result, expected)

def test_to_valid_density_matrix_qid_shape_s0_62_s0_62_s0_62_s0_62():
    dm = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    result = states.to_valid_density_matrix(dm, qid_shape=(2,))
    np.testing.assert_array_equal(result, dm)

def test_to_valid_density_matrix_no_shape_s0_63_s0_63_s0_63_s0_63():
    dm = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='num_qubits or qid_shape'):
        states.to_valid_density_matrix(dm)

def test_validate_density_matrix_s0_64_s0_64_s0_64_s0_64():
    dm = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    states.validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_not_hermitian_s0_65_s0_65_s0_65_s0_65():
    dm = np.array([[1, 1], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='not Hermitian'):
        states.validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_trace_not_one_s0_66_s0_66_s0_66_s0_66():
    dm = np.array([[0.5, 0], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='trace 1'):
        states.validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_not_psd_s0_67_s0_67_s0_67_s0_67():
    dm = np.array([[1.5, 0], [0, -0.5]], dtype=np.complex64)
    with pytest.raises(ValueError, match='positive semidefinite'):
        states.validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_wrong_shape_s0_68_s0_68_s0_68_s0_68():
    dm = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='Incorrect shape'):
        states.validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_wrong_dtype_s0_69_s0_69_s0_69_s0_69():
    dm = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='Incorrect dtype'):
        states.validate_density_matrix(dm, qid_shape=(2,), dtype=np.complex128)

def test_one_hot_int_shape_s0_70_s0_70_s0_70_s0_70():
    result = states.one_hot(index=1, shape=3, dtype=np.complex64)
    np.testing.assert_array_equal(result, [0, 1, 0])

def test_one_hot_tuple_shape_s0_71_s0_71_s0_71_s0_71():
    result = states.one_hot(index=(0, 1), shape=(2, 2), dtype=np.complex64)
    expected = np.zeros((2, 2), dtype=np.complex64)
    expected[0, 1] = 1
    np.testing.assert_array_equal(result, expected)

def test_one_hot_default_index_s0_72_s0_72_s0_72_s0_72():
    result = states.one_hot(shape=3, dtype=np.complex64)
    np.testing.assert_array_equal(result, [1, 0, 0])

def test_one_hot_default_index_tuple_s0_73_s0_73_s0_73_s0_73():
    result = states.one_hot(shape=(2, 2), dtype=np.complex64)
    expected = np.zeros((2, 2), dtype=np.complex64)
    expected[0, 0] = 1
    np.testing.assert_array_equal(result, expected)

def test_one_hot_custom_value_s0_74_s0_74_s0_74_s0_74():
    result = states.one_hot(index=1, shape=3, value=2, dtype=np.complex64)
    np.testing.assert_array_equal(result, [0, 2, 0])

def test_eye_tensor_s0_75_s0_75_s0_75_s0_75():
    result = states.eye_tensor((2,), dtype=np.complex64)
    expected = np.eye(2, dtype=np.complex64).reshape(2, 2)
    np.testing.assert_array_equal(result, expected)

def test_eye_tensor_two_qubits_s0_76_s0_76_s0_76_s0_76():
    result = states.eye_tensor((2, 2), dtype=np.complex64)
    assert result.shape == (2, 2, 2, 2)
    expected = np.eye(4, dtype=np.complex64).reshape(2, 2, 2, 2)
    np.testing.assert_array_equal(result, expected)

def test_quantum_state_qudit_shape_s0_77_s0_77_s0_77_s0_77():
    data = np.array([1, 0, 0], dtype=np.complex64)
    state = states.QuantumState(data, qid_shape=(3,))
    assert state.qid_shape == (3,)
    assert state.state_vector() is not None

def test_quantum_state_function_qudit_s0_78_s0_78_s0_78_s0_78():
    state = states.quantum_state(0, qid_shape=(3,))
    assert state.qid_shape == (3,)
    np.testing.assert_array_equal(state.data, [1, 0, 0])

def test_quantum_state_function_qudit_values_out_of_bounds_s0_79_s0_79_s0_79_s0_79():
    with pytest.raises(ValueError, match='out of bounds'):
        states.quantum_state([0, 2], qid_shape=(2, 2))

def test_quantum_state_function_ambiguous_int_state_s0_80_s0_80_s0_80_s0_80():
    with pytest.raises(ValueError, match='ambiguous'):
        states.quantum_state(np.array([0, 1]))
import numpy as np
import pytest
import cirq
from cirq.qis import states

def test_quantum_state_validate_false_skips_checks_s1_1_s0_81_s0_81_s0_81():
    data = np.array([1.0, 1.0], dtype=np.complex64)
    qs = states.QuantumState(data, qid_shape=(2,), validate=False)
    assert qs.qid_shape == (2,)
    assert qs.dtype == np.complex64

def test_quantum_state_invalid_shape_raises_s1_2_s0_82_s0_82_s0_82():
    data = np.zeros((3, 3), dtype=np.complex64)
    with pytest.raises(ValueError, match='Invalid quantum state'):
        states.QuantumState(data, qid_shape=(2,))

def test_quantum_state_density_matrix_roundtrip_s1_3_s0_83_s0_83_s0_83():
    sv = np.array([1, 0], dtype=np.complex64)
    qs = states.QuantumState(sv, qid_shape=(2,))
    dm = qs.density_matrix()
    assert dm.shape == (2, 2)
    assert np.isclose(dm[0, 0], 1)
    qs_dm = states.QuantumState(dm, qid_shape=(2,))
    assert qs_dm.state_vector() is None
    assert qs_dm.state_tensor() is None
    assert np.allclose(qs_dm.state_vector_or_density_matrix(), dm)

def test_quantum_state_state_tensor_shape_s1_4_s0_84_s0_84_s0_84():
    sv = np.zeros(4, dtype=np.complex64)
    sv[0] = 1
    qs = states.QuantumState(sv, qid_shape=(2, 2))
    tensor = qs.state_tensor()
    assert tensor.shape == (2, 2)

def test_quantum_state_validate_dtype_mismatch_s1_5_s0_85_s0_85_s0_85():
    sv = np.array([1, 0], dtype=np.complex64)
    qs = states.QuantumState(sv, qid_shape=(2,), validate=False)
    with pytest.raises(ValueError, match='invalid dtype'):
        qs.validate(dtype=np.complex128)

def test_quantum_state_validate_not_normalized_s1_6_s0_86_s0_86_s0_86():
    sv = np.array([1, 1], dtype=np.complex64)
    qs = states.QuantumState(sv, qid_shape=(2,), validate=False)
    with pytest.raises(ValueError, match='not normalized'):
        qs.validate()

def test_quantum_state_validate_wrong_size_s1_7_s0_87_s0_87_s0_87():
    sv = np.array([1, 0, 0], dtype=np.complex64)
    qs = states.QuantumState(sv, qid_shape=(2,), validate=False)
    with pytest.raises(ValueError, match='Invalid quantum state'):
        qs.validate()

def test_quantum_state_function_copy_true_s1_8_s0_88_s0_88_s0_88():
    sv = np.array([1, 0], dtype=np.complex64)
    qs = states.quantum_state(sv, qid_shape=(2,))
    qs2 = states.quantum_state(qs, copy=True)
    assert qs2 is not qs
    assert np.allclose(qs2.data, qs.data)

def test_quantum_state_function_qid_shape_mismatch_s1_9_s0_89_s0_89_s0_89():
    sv = np.array([1, 0], dtype=np.complex64)
    qs = states.quantum_state(sv, qid_shape=(2,))
    with pytest.raises(ValueError, match='qid shape must be the same'):
        states.quantum_state(qs, qid_shape=(4,))

def test_quantum_state_function_dtype_conversion_s1_10_s0_90_s0_90_s0_90():
    sv = np.array([1, 0], dtype=np.complex64)
    qs = states.quantum_state(sv, qid_shape=(2,), dtype=np.complex128)
    assert qs.dtype == np.complex128

def test_quantum_state_function_int_without_shape_raises_s1_11_s0_91_s0_91_s0_91():
    with pytest.raises(ValueError, match='ambiguous'):
        states.quantum_state(0)

def test_quantum_state_function_int_out_of_range_s1_12_s0_92_s0_92_s0_92():
    with pytest.raises(ValueError, match='out of range'):
        states.quantum_state(5, qid_shape=(2,))

def test_quantum_state_function_int_valid_s1_13_s0_93_s0_93_s0_93():
    qs = states.quantum_state(1, qid_shape=(2,))
    assert np.allclose(qs.state_vector(), [0, 1])

def test_quantum_state_function_qudit_values_s1_14_s0_94_s0_94_s0_94():
    qs = states.quantum_state(np.array([1, 2]), qid_shape=(3, 3))
    sv = qs.state_vector()
    assert sv.shape == (9,)
    assert np.isclose(sv[1 * 3 + 2], 1)

def test_quantum_state_function_qudit_value_out_of_bounds_s1_15_s0_95_s0_95_s0_95():
    with pytest.raises(ValueError, match='out of bounds'):
        states.quantum_state(np.array([0, 5]), qid_shape=(3, 3))

def test_density_matrix_function_non_square_raises_s1_16_s0_96_s0_96_s0_96():
    bad = np.zeros((2, 3), dtype=np.complex64)
    with pytest.raises(ValueError, match='square matrix'):
        states.density_matrix(bad)

def test_density_matrix_function_copy_s1_17_s0_97_s0_97_s0_97():
    dm = np.array([[1, 0], [0, 0]], dtype=np.complex64)
    qs = states.density_matrix(dm, copy=True)
    assert qs.data is not dm
    assert np.allclose(qs.data, dm)

def test_infer_qid_shape_no_states_raises_s1_18_s0_98_s0_98_s0_98():
    with pytest.raises(ValueError, match='No states were specified'):
        states.infer_qid_shape()

def test_infer_qid_shape_only_ints_s1_19_s0_99_s0_99_s0_99():
    assert states.infer_qid_shape(0, 3) == (4,)

def test_infer_qid_shape_int_too_high_s1_20_s0_100_s0_100_s0_100():
    sv = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='too high'):
        states.infer_qid_shape(sv, 10)

def test_infer_qid_shape_ambiguous_s1_21_s0_101_s0_101_s0_101():
    with pytest.raises(ValueError, match='ambiguous'):
        states.infer_qid_shape(np.array([0, 1]), np.array([0, 1, 2]))

def test_infer_qid_shape_from_quantum_state_s1_22_s0_102_s0_102_s0_102():
    qs = states.quantum_state(np.array([1, 0], dtype=np.complex64), qid_shape=(2,))
    assert states.infer_qid_shape(qs) == (2,)

def test_infer_qid_shape_failure_s1_23_s0_103_s0_103_s0_103():
    with pytest.raises(ValueError, match='Failed to infer'):
        states.infer_qid_shape(np.array([1, 0, 0], dtype=np.complex64), np.array([1, 0, 0, 0, 0]))

def test_bloch_vector_from_state_vector_s1_24_s0_104_s0_104_s0_104():
    sv = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
    v = states.bloch_vector_from_state_vector(sv, 0)
    assert np.isclose(v[0], 1)
    assert np.isclose(v[1], 0)
    assert np.isclose(v[2], 0)

def test_density_matrix_from_state_vector_no_indices_s1_25_s0_105_s0_105_s0_105():
    sv = np.array([1, 0], dtype=np.complex64)
    dm = states.density_matrix_from_state_vector(sv)
    assert dm.shape == (2, 2)
    assert np.isclose(dm[0, 0], 1)

def test_density_matrix_from_state_vector_with_indices_s1_26_s0_106_s0_106_s0_106():
    sv = np.zeros(4, dtype=np.complex64)
    sv[0] = 1
    dm = states.density_matrix_from_state_vector(sv, [0], qid_shape=(2, 2))
    assert dm.shape == (2, 2)

def test_density_matrix_from_state_vector_negative_index_s1_27_s0_107_s0_107_s0_107():
    sv = np.zeros(4, dtype=np.complex64)
    sv[0] = 1
    with pytest.raises(IndexError, match='Negative index'):
        states.density_matrix_from_state_vector(sv, [-1], qid_shape=(2, 2))

def test_density_matrix_from_state_vector_out_of_range_index_s1_28_s0_108_s0_108_s0_108():
    sv = np.zeros(4, dtype=np.complex64)
    sv[0] = 1
    with pytest.raises(IndexError, match='Out of range'):
        states.density_matrix_from_state_vector(sv, [5], qid_shape=(2, 2))

def test_dirac_notation_basic_s1_29_s0_109_s0_109_s0_109():
    sv = np.array([1, 0], dtype=np.complex64)
    assert states.dirac_notation(sv) == '|0⟩'

def test_dirac_notation_superposition_s1_30_s0_110_s0_110_s0_110():
    sv = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
    s = states.dirac_notation(sv)
    assert '|0⟩' in s
    assert '|1⟩' in s

def test_dirac_notation_wrong_size_s1_31_s0_111_s0_111_s0_111():
    sv = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='incorrect size'):
        states.dirac_notation(sv, qid_shape=(2,))

def test_dirac_notation_zero_s1_32_s0_112_s0_112_s0_112():
    sv = np.zeros(2, dtype=np.complex64)
    assert states.dirac_notation(sv) == '0'

def test_to_valid_state_vector_with_num_qubits_s1_33_s0_113_s0_113_s0_113():
    sv = states.to_valid_state_vector(np.array([1, 0], dtype=np.complex64), num_qubits=1)
    assert sv.shape == (2,)

def test_validate_normalized_state_vector_dtype_mismatch_s1_34_s0_114_s0_114_s0_114():
    sv = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='invalid dtype'):
        states.validate_normalized_state_vector(sv, qid_shape=(2,), dtype=np.complex128)

def test_validate_normalized_state_vector_wrong_size_s1_35_s0_115_s0_115_s0_115():
    sv = np.array([1, 0, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='incorrect size'):
        states.validate_normalized_state_vector(sv, qid_shape=(2,))

def test_validate_normalized_state_vector_not_normalized_s1_36_s0_116_s0_116_s0_116():
    sv = np.array([1, 1], dtype=np.complex64)
    with pytest.raises(ValueError, match='not normalized'):
        states.validate_normalized_state_vector(sv, qid_shape=(2,))

def test_validate_qid_shape_none_s1_37_s0_117_s0_117_s0_117():
    sv = np.zeros(4, dtype=np.complex64)
    assert states.validate_qid_shape(sv, None) == (2, 2)

def test_validate_qid_shape_mismatch_s1_38_s0_118_s0_118_s0_118():
    sv = np.zeros(3, dtype=np.complex64)
    with pytest.raises(ValueError, match='not a power of two'):
        states.validate_qid_shape(sv, (2,))

def test_validate_indices_negative_s1_39_s0_119_s0_119_s0_119():
    with pytest.raises(IndexError, match='Negative index'):
        states.validate_indices(2, [-1])

def test_validate_indices_out_of_range_s1_40_s0_120_s0_120_s0_120():
    with pytest.raises(IndexError, match='Out of range'):
        states.validate_indices(2, [2])

def test_to_valid_density_matrix_from_state_vector_s1_41_s0_121_s0_121_s0_121():
    sv = np.array([1, 0], dtype=np.complex64)
    dm = states.to_valid_density_matrix(sv, num_qubits=1)
    assert dm.shape == (2, 2)
    assert np.isclose(dm[0, 0], 1)

def test_to_valid_density_matrix_tensor_shape_s1_42_s0_122_s0_122_s0_122():
    dm = np.zeros((2, 2, 2, 2), dtype=np.complex64)
    dm[0, 0, 0, 0] = 1
    result = states.to_valid_density_matrix(dm, qid_shape=(2, 2))
    assert result.shape == (4, 4)

def test_to_valid_density_matrix_no_args_raises_s1_43_s0_123_s0_123_s0_123():
    dm = np.eye(2, dtype=np.complex64)
    with pytest.raises(ValueError, match='Either the num_qubits or qid_shape'):
        states.to_valid_density_matrix(dm)

def test_validate_density_matrix_dtype_mismatch_s1_44_s0_124_s0_124_s0_124():
    dm = np.eye(2, dtype=np.complex64)
    with pytest.raises(ValueError, match='Incorrect dtype'):
        states.validate_density_matrix(dm, qid_shape=(2,), dtype=np.complex128)

def test_validate_density_matrix_wrong_shape_s1_45_s0_125_s0_125_s0_125():
    dm = np.eye(3, dtype=np.complex64) / 3
    with pytest.raises(ValueError, match='Incorrect shape'):
        states.validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_not_hermitian_s1_46_s0_126_s0_126_s0_126():
    dm = np.array([[1, 1j], [1j, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='not Hermitian'):
        states.validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_bad_trace_s1_47_s0_127_s0_127_s0_127():
    dm = np.array([[2, 0], [0, 0]], dtype=np.complex64)
    with pytest.raises(ValueError, match='trace 1'):
        states.validate_density_matrix(dm, qid_shape=(2,))

def test_validate_density_matrix_not_psd_s1_48_s0_128_s0_128_s0_128():
    dm = np.array([[1.5, 0], [0, -0.5]], dtype=np.complex64)
    with pytest.raises(ValueError, match='positive semidefinite'):
        states.validate_density_matrix(dm, qid_shape=(2,))

def test_qid_shape_from_args_both_none_s1_49_s0_129_s0_129_s0_129():
    with pytest.raises(ValueError, match='Both were None'):
        states._qid_shape_from_args(None, None)

def test_qid_shape_from_args_mismatch_s1_50_s0_130_s0_130_s0_130():
    with pytest.raises(ValueError, match='num_qubits != len'):
        states._qid_shape_from_args(2, (2,))

def test_qid_shape_from_args_num_qubits_only_s1_51_s0_131_s0_131_s0_131():
    assert states._qid_shape_from_args(3, None) == (2, 2, 2)

def test_qid_shape_from_args_qid_shape_only_s1_52_s0_132_s0_132_s0_132():
    assert states._qid_shape_from_args(None, (3, 3)) == (3, 3)

def test_one_hot_default_index_int_shape_s1_53_s0_133_s0_133_s0_133():
    result = states.one_hot(shape=3, dtype=np.complex64)
    assert result[0] == 1
    assert np.sum(result) == 1

def test_one_hot_default_index_tuple_shape_s1_54_s0_134_s0_134_s0_134():
    result = states.one_hot(shape=(2, 2), dtype=np.complex64)
    assert result[0, 0] == 1

def test_one_hot_custom_value_s1_55_s0_135_s0_135_s0_135():
    result = states.one_hot(index=1, shape=3, value=5, dtype=np.int64)
    assert result[1] == 5

def test_eye_tensor_s1_56_s0_136_s0_136_s0_136():
    result = states.eye_tensor((2, 2), dtype=np.complex64)
    assert result.shape == (2, 2, 2, 2)
    reshaped = result.reshape(4, 4)
    assert np.allclose(reshaped, np.eye(4))

def test_infer_qid_shape_from_dimension_power_of_two_s1_57_s0_137_s0_137_s0_137():
    assert states._infer_qid_shape_from_dimension(4) == (2, 2)
    assert states._infer_qid_shape_from_dimension(8) == (2, 2, 2)

def test_infer_qid_shape_from_dimension_non_power_of_two_s1_58_s0_138_s0_138_s0_138():
    assert states._infer_qid_shape_from_dimension(3) == (3,)
    assert states._infer_qid_shape_from_dimension(6) == (6,)

def test_infer_qid_shape_from_dimension_zero_s1_59_s0_139_s0_139_s0_139():
    assert states._infer_qid_shape_from_dimension(0) == (0,)

def test_quantum_state_function_validate_false_s1_60_s0_140_s0_140_s0_140():
    sv = np.array([1, 1], dtype=np.complex64)
    qs = states.quantum_state(sv, qid_shape=(2,), validate=False)
    assert qs.qid_shape == (2,)

def test_quantum_state_function_copy_and_dtype_s1_61_s0_141_s0_141_s0_141():
    sv = np.array([1, 0], dtype=np.complex64)
    qs = states.quantum_state(sv, qid_shape=(2,))
    qs2 = states.quantum_state(qs, copy=True, dtype=np.complex128)
    assert qs2.dtype == np.complex128
    assert qs2 is not qs
import numpy as np
import pytest
import cirq
from cirq.qis import states

def test_infer_qid_shape_integer_state_equal_to_product_raises_s1_1_s0_142_s0_142():
    sv = np.array([1, 0], dtype=np.complex64)
    with pytest.raises(ValueError, match='too high'):
        states.infer_qid_shape(sv, 2)

def test_infer_qid_shape_integer_state_less_than_product_ok_s1_2_s0_143_s0_143():
    sv = np.array([1, 0], dtype=np.complex64)
    assert states.infer_qid_shape(sv, 1) == (2,)
import numpy as np
import cirq
from cirq.qis import states

def test_to_valid_density_matrix_state_vector_outer_order_s1_1_s0_144():
    sv = np.array([1.0, 1j], dtype=np.complex128) / np.sqrt(2)
    dm = states.to_valid_density_matrix(sv, num_qubits=1)
    expected = np.outer(sv, np.conj(sv))
    assert np.allclose(dm, expected)
    assert np.isclose(dm[0, 1], sv[0] * np.conj(sv[1]))
    assert np.isclose(dm[1, 0], sv[1] * np.conj(sv[0]))

# === Segment 1 ===
import numpy as np
import cirq
from cirq.qis import states

def test_bloch_vector_from_state_vector_imaginary_sign_s1_1():
    sv = np.array([1.0, 1j], dtype=np.complex128) / np.sqrt(2)
    bloch = states.bloch_vector_from_state_vector(sv, 0)
    assert np.isclose(bloch[0], 0.0, atol=1e-06)
    assert np.isclose(bloch[1], 1.0, atol=1e-06)
    assert np.isclose(bloch[2], 0.0, atol=1e-06)

def test_bloch_vector_from_state_vector_imaginary_sign_negative_s1_2():
    sv = np.array([1.0, -1j], dtype=np.complex128) / np.sqrt(2)
    bloch = states.bloch_vector_from_state_vector(sv, 0)
    assert np.isclose(bloch[0], 0.0, atol=1e-06)
    assert np.isclose(bloch[1], -1.0, atol=1e-06)
    assert np.isclose(bloch[2], 0.0, atol=1e-06)
