# === Segment 0 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray

def _make_bit_array(bitstrings, num_bits=None):
    """Helper to build a BitArray from a list of bitstrings."""
    return BitArray.from_samples(bitstrings, num_bits=num_bits)

def test_init_basic_s0_1_s0_1():
    arr = np.array([[160]], dtype=np.uint8)
    ba = BitArray(arr, num_bits=3)
    assert ba.num_bits == 3
    assert ba.num_shots == 1
    assert ba.shape == ()
    assert ba.array is arr

def test_init_multidim_shape_s0_2_s0_2():
    arr = np.zeros((2, 3, 1), dtype=np.uint8)
    ba = BitArray(arr, num_bits=5)
    assert ba.shape == (2,)
    assert ba.num_shots == 3
    assert ba.num_bits == 5

def test_init_type_errors_s0_3_s0_3():
    with pytest.raises(TypeError):
        BitArray([[0]], num_bits=1)
    with pytest.raises(TypeError):
        BitArray(np.array([[0]], dtype=np.int32), num_bits=1)

def test_init_value_errors_s0_4_s0_4():
    with pytest.raises(ValueError):
        BitArray(np.array([0], dtype=np.uint8), num_bits=1)
    with pytest.raises(ValueError):
        BitArray(np.array([[0]], dtype=np.uint8), num_bits=9)

def test_repr_s0_5_s0_5():
    ba = _make_bit_array(['101', '010'])
    r = repr(ba)
    assert 'BitArray' in r
    assert 'num_bits=3' in r
    assert 'num_shots=2' in r

def test_from_bool_array_big_and_little_s0_6_s0_6():
    bools = np.array([[True, False, True], [False, True, False]])
    ba_big = BitArray.from_bool_array(bools, order='big')
    assert ba_big.num_bits == 3
    assert ba_big.num_shots == 2
    assert ba_big.get_bitstrings() == ['101', '010']
    ba_little = BitArray.from_bool_array(bools, order='little')
    assert ba_little.get_bitstrings() == ['101', '010']

def test_from_bool_array_invalid_order_s0_7_s0_7():
    bools = np.array([[True, False]])
    with pytest.raises(ValueError):
        BitArray.from_bool_array(bools, order='middle')

def test_from_bool_array_too_few_dims_s0_8_s0_8():
    with pytest.raises(ValueError):
        BitArray.from_bool_array(np.array([True, False]))

def test_from_samples_bitstrings_s0_9_s0_9():
    ba = BitArray.from_samples(['101', '010', '111'])
    assert ba.num_bits == 3
    assert ba.num_shots == 3
    assert ba.get_bitstrings() == ['101', '010', '111']

def test_from_samples_ints_s0_10_s0_10():
    ba = BitArray.from_samples([5, 2, 7], num_bits=3)
    assert ba.get_bitstrings() == ['101', '010', '111']

def test_from_samples_hex_s0_11_s0_11():
    ba = BitArray.from_samples(['0x5', '0x2'], num_bits=4)
    assert ba.get_bitstrings() == ['0101', '0010']

def test_from_samples_infers_num_bits_s0_12_s0_12():
    ba = BitArray.from_samples([1, 2, 3])
    assert ba.num_bits == 2
    assert ba.get_bitstrings() == ['01', '10', '11']

def test_from_samples_empty_s0_13_s0_13():
    with pytest.raises(ValueError):
        BitArray.from_samples([])

def test_from_counts_single_s0_14_s0_14():
    ba = BitArray.from_counts({'00': 2, '11': 3})
    assert ba.num_bits == 2
    assert ba.num_shots == 5
    assert ba.get_counts() == {'00': 2, '11': 3}

def test_from_counts_multiple_s0_15_s0_15():
    ba = BitArray.from_counts([{'00': 2, '11': 1}, {'01': 3}])
    assert ba.shape == (2,)
    assert ba.num_shots == 3
    assert ba.get_counts(0) == {'00': 2, '11': 1}
    assert ba.get_counts(1) == {'01': 3}

def test_from_counts_empty_s0_16_s0_16():
    with pytest.raises(ValueError):
        BitArray.from_counts([])

def test_to_bool_array_s0_17_s0_17():
    ba = _make_bit_array(['101', '010'])
    bools = ba.to_bool_array()
    expected = np.array([[True, False, True], [False, True, False]])
    assert np.array_equal(bools, expected)
    assert bools.dtype == np.bool_

def test_to_bool_array_little_s0_18_s0_18():
    ba = _make_bit_array(['101', '010'])
    bools = ba.to_bool_array(order='little')
    expected = np.array([[True, False, True], [False, True, False]])
    assert np.array_equal(bools, expected)

def test_to_bool_array_invalid_order_s0_19_s0_19():
    ba = _make_bit_array(['101'])
    with pytest.raises(ValueError):
        ba.to_bool_array(order='bad')

def test_get_counts_s0_20_s0_20():
    ba = _make_bit_array(['00', '00', '11'])
    assert ba.get_counts() == {'00': 2, '11': 1}

def test_get_int_counts_s0_21_s0_21():
    ba = _make_bit_array(['00', '00', '11'])
    assert ba.get_int_counts() == {0: 2, 3: 1}

def test_get_bitstrings_s0_22_s0_22():
    ba = _make_bit_array(['00', '11'])
    assert ba.get_bitstrings() == ['00', '11']

def test_get_counts_with_loc_s0_23_s0_23():
    ba = BitArray.from_counts([{'00': 2, '11': 1}, {'01': 3}])
    assert ba.get_counts(0) == {'00': 2, '11': 1}
    assert ba.get_counts(1) == {'01': 3}

def test_bitcount_s0_24_s0_24():
    ba = _make_bit_array(['101', '000', '111'])
    counts = ba.bitcount()
    assert list(counts) == [2, 0, 3]

def test_bitwise_and_s0_25_s0_25():
    a = _make_bit_array(['101', '110'])
    b = _make_bit_array(['011', '101'])
    c = a & b
    assert c.get_bitstrings() == ['001', '100']

def test_bitwise_or_s0_26_s0_26():
    a = _make_bit_array(['101', '110'])
    b = _make_bit_array(['011', '101'])
    c = a | b
    assert c.get_bitstrings() == ['111', '111']

def test_bitwise_xor_s0_27_s0_27():
    a = _make_bit_array(['101', '110'])
    b = _make_bit_array(['011', '101'])
    c = a ^ b
    assert c.get_bitstrings() == ['110', '011']

def test_bitwise_invert_s0_28_s0_28():
    a = _make_bit_array(['101', '010'])
    c = ~a
    assert c.get_bitstrings() == ['010', '101']

def test_bitwise_num_bits_mismatch_s0_29_s0_29():
    a = _make_bit_array(['101'])
    b = _make_bit_array(['1010'])
    with pytest.raises(ValueError):
        _ = a & b

def test_bitwise_broadcast_s0_30_s0_30():
    a = BitArray.from_counts([{'00': 1, '11': 1}, {'01': 1, '10': 1}])
    b = _make_bit_array(['11', '11'])
    c = a & b
    assert c.shape == (2,)
    assert c.get_bitstrings(0) == ['00', '11']
    assert c.get_bitstrings(1) == ['01', '10']

def test_eq_s0_31_s0_31():
    a = _make_bit_array(['101', '010'])
    b = _make_bit_array(['101', '010'])
    assert a == b
    c = _make_bit_array(['101', '011'])
    assert not a == c

def test_eq_different_num_bits_s0_32_s0_32():
    a = _make_bit_array(['101'])
    b = _make_bit_array(['1010'])
    assert not a == b

def test_getitem_s0_33_s0_33():
    ba = BitArray.from_counts([{'00': 1, '11': 1}, {'01': 1, '10': 1}])
    sub = ba[0]
    assert sub.shape == ()
    assert sub.get_bitstrings() == ['00', '11']

def test_getitem_slice_shots_error_s0_34_s0_34():
    ba = _make_bit_array(['00', '11'])
    with pytest.raises(IndexError):
        _ = ba[:, :]

def test_getitem_slice_bits_error_s0_35_s0_35():
    ba = _make_bit_array(['00', '11'])
    with pytest.raises(IndexError):
        _ = ba[:, :, :]

def test_reshape_s0_36_s0_36():
    ba = _make_bit_array(['00', '11', '01', '10'])
    reshaped = ba.reshape(2, 2)
    assert reshaped.shape == (2,)
    assert reshaped.num_shots == 2
    assert reshaped.get_bitstrings(0) == ['00', '11']

def test_reshape_invalid_size_s0_37_s0_37():
    ba = _make_bit_array(['00', '11'])
    with pytest.raises(ValueError):
        ba.reshape(3)

def test_transpose_s0_38_s0_38():
    ba = BitArray.from_counts([{'00': 1, '11': 1}, {'01': 1, '10': 1}])
    t = ba.transpose()
    assert t.shape == (2,)
    assert t.get_bitstrings(0) == ['00', '11']
    assert t.get_bitstrings(1) == ['01', '10']

def test_transpose_invalid_axes_s0_39_s0_39():
    ba = BitArray.from_counts([{'00': 1, '11': 1}, {'01': 1, '10': 1}])
    with pytest.raises(ValueError):
        ba.transpose(0, 1)

def test_slice_bits_s0_40_s0_40():
    ba = _make_bit_array(['101', '010'])
    sliced = ba.slice_bits([0, 2])
    assert sliced.num_bits == 2
    assert sliced.get_bitstrings() == ['11', '00']

def test_slice_bits_int_s0_41_s0_41():
    ba = _make_bit_array(['101', '010'])
    sliced = ba.slice_bits(1)
    assert sliced.num_bits == 1
    assert sliced.get_bitstrings() == ['0', '1']

def test_slice_bits_out_of_bounds_s0_42_s0_42():
    ba = _make_bit_array(['101'])
    with pytest.raises(IndexError):
        ba.slice_bits(3)

def test_slice_shots_s0_43_s0_43():
    ba = _make_bit_array(['00', '11', '01'])
    sliced = ba.slice_shots([0, 2])
    assert sliced.num_shots == 2
    assert sliced.get_bitstrings() == ['00', '01']

def test_slice_shots_out_of_bounds_s0_44_s0_44():
    ba = _make_bit_array(['00', '11'])
    with pytest.raises(IndexError):
        ba.slice_shots(2)

def test_postselect_length_mismatch_s0_45_s0_45():
    ba = _make_bit_array(['000', '001'])
    with pytest.raises(ValueError):
        ba.postselect([0, 1], [0])

def test_postselect_out_of_bounds_s0_46_s0_46():
    ba = _make_bit_array(['000', '001'])
    with pytest.raises(IndexError):
        ba.postselect(5, 0)

def test_concatenate_s0_47_s0_47():
    a = BitArray.from_counts([{'00': 1, '11': 1}, {'01': 1, '10': 1}])
    b = BitArray.from_counts([{'00': 1, '11': 1}, {'01': 1, '10': 1}])
    c = BitArray.concatenate([a, b], axis=0)
    assert c.shape == (4,)
    assert c.num_shots == 2

def test_concatenate_empty_s0_48_s0_48():
    with pytest.raises(ValueError):
        BitArray.concatenate([])

def test_concatenate_mismatched_bits_s0_49_s0_49():
    a = _make_bit_array(['00', '11'])
    b = _make_bit_array(['000', '111'])
    with pytest.raises(ValueError):
        BitArray.concatenate([a, b])

def test_concatenate_mismatched_shots_s0_50_s0_50():
    a = _make_bit_array(['00', '11'])
    b = _make_bit_array(['00', '11', '01'])
    with pytest.raises(ValueError):
        BitArray.concatenate([a, b])

def test_concatenate_shots_s0_51_s0_51():
    a = _make_bit_array(['00', '11'])
    b = _make_bit_array(['01', '10'])
    c = BitArray.concatenate_shots([a, b])
    assert c.num_shots == 4
    assert c.get_bitstrings() == ['00', '11', '01', '10']

def test_concatenate_shots_empty_s0_52_s0_52():
    with pytest.raises(ValueError):
        BitArray.concatenate_shots([])

def test_concatenate_shots_mismatched_bits_s0_53_s0_53():
    a = _make_bit_array(['00', '11'])
    b = _make_bit_array(['000', '111'])
    with pytest.raises(ValueError):
        BitArray.concatenate_shots([a, b])

def test_concatenate_bits_empty_s0_54_s0_54():
    with pytest.raises(ValueError):
        BitArray.concatenate_bits([])

def test_concatenate_bits_mismatched_shots_s0_55_s0_55():
    a = _make_bit_array(['10', '01'])
    b = _make_bit_array(['11'])
    with pytest.raises(ValueError):
        BitArray.concatenate_bits([a, b])

def test_expectation_values_single_observable_s0_56_s0_56():
    ba = _make_bit_array(['00', '00', '11', '11'])
    expvals = ba.expectation_values('ZZ')
    assert expvals.shape == ()
    assert np.isclose(expvals, 1.0)

def test_expectation_values_broadcast_s0_57_s0_57():
    ba = BitArray.from_counts([{'00': 2, '11': 2}, {'01': 2, '10': 2}])
    expvals = ba.expectation_values(['ZZ', 'ZZ'])
    assert expvals.shape == (2,)
    assert np.allclose(expvals, [1.0, -1.0])
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray, _min_num_bytes, _pack, _unpack

def _make(num_bits, shots, shape=()):
    """Helper to build a BitArray with given num_bits, shots, and leading shape."""
    num_bytes = _min_num_bytes(num_bits)
    rng = np.random.default_rng(1234)
    arr = rng.integers(0, 256, size=shape + (shots, num_bytes), dtype=np.uint8)
    return BitArray(arr, num_bits)

def test_min_num_bytes_edge_cases_s1_1_s0_58():
    assert _min_num_bytes(0) == 0
    assert _min_num_bytes(1) == 1
    assert _min_num_bytes(7) == 1
    assert _min_num_bytes(8) == 1
    assert _min_num_bytes(9) == 2
    assert _min_num_bytes(16) == 2
    assert _min_num_bytes(17) == 3

def test_pack_unpack_roundtrip_various_bit_counts_s1_2_s0_59():
    for num_bits in (1, 3, 7, 8, 9, 15, 16, 17, 24):
        ba = _make(num_bits, shots=5)
        unpacked = _unpack(ba)
        assert unpacked.shape == (5, num_bits)
        repacked, n = _pack(unpacked)
        assert n == num_bits
        assert np.array_equal(_unpack(BitArray(repacked, num_bits)), unpacked)

def test_init_rejects_non_ndarray_s1_3_s0_60():
    with pytest.raises(TypeError):
        BitArray([[1, 2]], 8)

def test_init_rejects_wrong_dtype_s1_4_s0_61():
    arr = np.zeros((2, 1), dtype=np.int32)
    with pytest.raises(TypeError):
        BitArray(arr, 8)

def test_init_rejects_1d_array_s1_5_s0_62():
    arr = np.zeros((1,), dtype=np.uint8)
    with pytest.raises(ValueError):
        BitArray(arr, 8)

def test_init_rejects_wrong_byte_count_s1_6_s0_63():
    arr = np.zeros((2, 2), dtype=np.uint8)
    with pytest.raises(ValueError):
        BitArray(arr, 8)

def test_repr_contains_shape_and_counts_s1_7_s0_64():
    ba = _make(5, shots=3, shape=(2,))
    text = repr(ba)
    assert 'shape=(2,)' in text
    assert 'num_shots=3' in text
    assert 'num_bits=5' in text

def test_getitem_rejects_shots_axis_slice_s1_8_s0_65():
    ba = _make(8, shots=4, shape=(2,))
    with pytest.raises(IndexError):
        ba[0, 0, 0]

def test_getitem_rejects_bits_axis_slice_s1_9_s0_66():
    ba = _make(8, shots=4, shape=(2,))
    with pytest.raises(IndexError):
        ba[0, 0, 0, 0]

def test_getitem_valid_slice_s1_10_s0_67():
    ba = _make(8, shots=4, shape=(2,))
    sub = ba[0]
    assert sub.shape == ()
    assert sub.num_shots == 4

def test_eq_different_num_bits_returns_false_s1_11_s0_68():
    a = _make(8, shots=2)
    b = _make(9, shots=2)
    assert (a == b) is False

def test_eq_ignores_padding_bits_s1_12_s0_69():
    arr_a = np.array([[21]], dtype=np.uint8)
    arr_b = np.array([[245]], dtype=np.uint8)
    a = BitArray(arr_a, 5)
    b = BitArray(arr_b, 5)
    assert a == b

def test_eq_detects_real_difference_s1_13_s0_70():
    arr_a = np.array([[21]], dtype=np.uint8)
    arr_b = np.array([[20]], dtype=np.uint8)
    a = BitArray(arr_a, 5)
    b = BitArray(arr_b, 5)
    assert (a == b) is False

def test_binary_ops_mismatched_num_bits_raises_s1_14_s0_71():
    a = _make(8, shots=2)
    b = _make(9, shots=2)
    for op in (lambda x, y: x & y, lambda x, y: x | y, lambda x, y: x ^ y):
        with pytest.raises(ValueError):
            op(a, b)

def test_binary_ops_incompatible_shapes_raises_s1_15_s0_72():
    a = _make(8, shots=2, shape=(3,))
    b = _make(8, shots=2, shape=(4,))
    with pytest.raises(ValueError):
        _ = a & b

def test_binary_ops_broadcast_s1_16_s0_73():
    a = _make(8, shots=2, shape=(3,))
    b = _make(8, shots=2)
    result = a & b
    assert result.shape == (3,)
    assert result.num_shots == 2

def test_invert_flips_bits_s1_17_s0_74():
    arr = np.array([[0]], dtype=np.uint8)
    ba = BitArray(arr, 8)
    inv = ~ba
    assert inv.array[0, 0] == 255

def test_bitcount_with_padding_s1_18_s0_75():
    arr = np.array([[255]], dtype=np.uint8)
    ba = BitArray(arr, 5)
    assert ba.bitcount()[0] == 5

def test_bitcount_exact_byte_s1_19_s0_76():
    arr = np.array([[170]], dtype=np.uint8)
    ba = BitArray(arr, 8)
    assert ba.bitcount()[0] == 4

def test_from_bool_array_invalid_order_s1_20_s0_77():
    arr = np.zeros((2, 4), dtype=bool)
    with pytest.raises(ValueError):
        BitArray.from_bool_array(arr, order='middle')

def test_from_bool_array_too_few_dims_s1_21_s0_78():
    arr = np.zeros((4,), dtype=bool)
    with pytest.raises(ValueError):
        BitArray.from_bool_array(arr)

def test_from_bool_array_little_order_roundtrip_s1_22_s0_79():
    arr = np.array([[True, False, True, False]], dtype=bool)
    ba = BitArray.from_bool_array(arr, order='little')
    back = ba.to_bool_array(order='little')
    assert np.array_equal(back, arr)

def test_to_bool_array_invalid_order_s1_23_s0_80():
    ba = _make(4, shots=2)
    with pytest.raises(ValueError):
        ba.to_bool_array(order='nope')

def test_from_samples_empty_raises_s1_24_s0_81():
    with pytest.raises(ValueError):
        BitArray.from_samples([])

def test_from_samples_hex_strings_s1_25_s0_82():
    ba = BitArray.from_samples(['0x1', '0x2', '0x3'], num_bits=4)
    assert ba.num_shots == 3
    assert ba.num_bits == 4
    assert ba.get_int_counts() == {1: 1, 2: 1, 3: 1}

def test_from_samples_infers_num_bits_s1_26_s0_83():
    ba = BitArray.from_samples([0, 1, 2, 3])
    assert ba.num_bits == 2

def test_from_samples_all_zero_infers_one_bit_s1_27_s0_84():
    ba = BitArray.from_samples([0, 0, 0])
    assert ba.num_bits == 1

def test_from_counts_empty_iterable_raises_s1_28_s0_85():
    with pytest.raises(ValueError):
        BitArray.from_counts([])

def test_from_counts_multiple_mismatched_shots_raises_s1_29_s0_86():
    with pytest.raises(ValueError):
        BitArray.from_counts([{'0': 2}, {'0': 3}])

def test_from_counts_multiple_mappings_s1_30_s0_87():
    ba = BitArray.from_counts([{'0': 2, '1': 1}, {'0': 1, '1': 2}], num_bits=1)
    assert ba.shape == (2,)
    assert ba.num_shots == 3

def test_get_counts_with_loc_s1_31_s0_88():
    ba = BitArray.from_samples(['00', '01', '10', '11'], num_bits=2)
    ba = ba.reshape(2, 2)
    counts = ba.get_counts(loc=0)
    assert counts == {'00': 1, '01': 1}

def test_get_int_counts_with_loc_s1_32_s0_89():
    ba = BitArray.from_samples(['00', '01', '10', '11'], num_bits=2)
    ba = ba.reshape(2, 2)
    counts = ba.get_int_counts(loc=1)
    assert counts == {2: 1, 3: 1}

def test_get_bitstrings_with_loc_s1_33_s0_90():
    ba = BitArray.from_samples(['00', '01', '10', '11'], num_bits=2)
    ba = ba.reshape(2, 2)
    strings = ba.get_bitstrings(loc=0)
    assert strings == ['00', '01']

def test_reshape_invalid_size_raises_s1_34_s0_91():
    ba = _make(8, shots=4, shape=(2,))
    with pytest.raises(ValueError):
        ba.reshape(3)

def test_reshape_preserves_shots_s1_35_s0_92():
    ba = _make(8, shots=4, shape=(2, 3))
    reshaped = ba.reshape(6)
    assert reshaped.shape == (6,)
    assert reshaped.num_shots == 4

def test_transpose_wrong_axes_count_raises_s1_36_s0_93():
    ba = _make(8, shots=2, shape=(2, 3))
    with pytest.raises(ValueError):
        ba.transpose(0)

def test_transpose_out_of_bounds_raises_s1_37_s0_94():
    ba = _make(8, shots=2, shape=(2, 3))
    with pytest.raises(ValueError):
        ba.transpose(0, 5)

def test_transpose_negative_axis_s1_38_s0_95():
    ba = _make(8, shots=2, shape=(2, 3))
    t = ba.transpose(-1, -2)
    assert t.shape == (3, 2)

def test_slice_bits_out_of_bounds_raises_s1_39_s0_96():
    ba = _make(8, shots=2)
    with pytest.raises(IndexError):
        ba.slice_bits(8)
    with pytest.raises(IndexError):
        ba.slice_bits(-1)

def test_slice_bits_single_int_s1_40_s0_97():
    ba = BitArray.from_samples(['1010'], num_bits=4)
    sliced = ba.slice_bits(0)
    assert sliced.num_bits == 1
    assert sliced.get_bitstrings() == ['0']

def test_slice_shots_out_of_bounds_raises_s1_41_s0_98():
    ba = _make(8, shots=2)
    with pytest.raises(IndexError):
        ba.slice_shots(2)
    with pytest.raises(IndexError):
        ba.slice_shots(-1)

def test_slice_shots_single_int_s1_42_s0_99():
    ba = BitArray.from_samples(['00', '01', '10'], num_bits=2)
    sliced = ba.slice_shots(1)
    assert sliced.num_shots == 1
    assert sliced.get_bitstrings() == ['01']

def test_postselect_length_mismatch_raises_s1_43_s0_100():
    ba = _make(8, shots=4)
    with pytest.raises(ValueError):
        ba.postselect([0, 1], [True])

def test_postselect_index_out_of_bounds_raises_s1_44_s0_101():
    ba = _make(4, shots=4)
    with pytest.raises(IndexError):
        ba.postselect([5], [True])
    with pytest.raises(IndexError):
        ba.postselect([-5], [True])

def test_postselect_empty_indices_returns_flattened_s1_45_s0_102():
    ba = _make(8, shots=4, shape=(2,))
    result = ba.postselect([], [])
    assert result.shape == ()
    assert result.num_shots == 8

def test_postselect_conflicting_selection_returns_empty_s1_46_s0_103():
    ba = _make(8, shots=4)
    result = ba.postselect([0, 0], [True, False])
    assert result.num_shots == 0

def test_postselect_basic_s1_47_s0_104():
    ba = BitArray.from_samples(['00', '01', '10', '11'], num_bits=2)
    result = ba.postselect(0, 1)
    assert result.num_shots == 2
    assert set(result.get_bitstrings()) == {'01', '11'}

def test_concatenate_empty_raises_s1_48_s0_105():
    with pytest.raises(ValueError):
        BitArray.concatenate([])

def test_concatenate_zero_dim_raises_s1_49_s0_106():
    ba = _make(8, shots=2)
    with pytest.raises(ValueError):
        BitArray.concatenate([ba, ba])

def test_concatenate_mismatched_num_bits_raises_s1_50_s0_107():
    a = _make(8, shots=2, shape=(2,))
    b = _make(9, shots=2, shape=(2,))
    with pytest.raises(ValueError):
        BitArray.concatenate([a, b])

def test_concatenate_mismatched_shots_raises_s1_51_s0_108():
    a = _make(8, shots=2, shape=(2,))
    b = _make(8, shots=3, shape=(2,))
    with pytest.raises(ValueError):
        BitArray.concatenate([a, b])

def test_concatenate_mismatched_ndim_raises_s1_52_s0_109():
    a = _make(8, shots=2, shape=(2,))
    b = _make(8, shots=2, shape=(2, 3))
    with pytest.raises(ValueError):
        BitArray.concatenate([a, b])

def test_concatenate_axis_out_of_bounds_raises_s1_53_s0_110():
    a = _make(8, shots=2, shape=(2,))
    with pytest.raises(ValueError):
        BitArray.concatenate([a, a], axis=5)

def test_concatenate_shots_empty_raises_s1_54_s0_111():
    with pytest.raises(ValueError):
        BitArray.concatenate_shots([])

def test_concatenate_shots_mismatched_num_bits_raises_s1_55_s0_112():
    a = _make(8, shots=2, shape=(2,))
    b = _make(9, shots=2, shape=(2,))
    with pytest.raises(ValueError):
        BitArray.concatenate_shots([a, b])

def test_concatenate_shots_mismatched_shape_raises_s1_56_s0_113():
    a = _make(8, shots=2, shape=(2,))
    b = _make(8, shots=2, shape=(3,))
    with pytest.raises(ValueError):
        BitArray.concatenate_shots([a, b])

def test_concatenate_shots_basic_s1_57_s0_114():
    a = _make(8, shots=2, shape=(2,))
    b = _make(8, shots=3, shape=(2,))
    result = BitArray.concatenate_shots([a, b])
    assert result.shape == (2,)
    assert result.num_shots == 5

def test_concatenate_bits_empty_raises_s1_58_s0_115():
    with pytest.raises(ValueError):
        BitArray.concatenate_bits([])

def test_concatenate_bits_mismatched_shots_raises_s1_59_s0_116():
    a = _make(8, shots=2, shape=(2,))
    b = _make(8, shots=3, shape=(2,))
    with pytest.raises(ValueError):
        BitArray.concatenate_bits([a, b])

def test_concatenate_bits_mismatched_shape_raises_s1_60_s0_117():
    a = _make(8, shots=2, shape=(2,))
    b = _make(8, shots=2, shape=(3,))
    with pytest.raises(ValueError):
        BitArray.concatenate_bits([a, b])

def test_concatenate_bits_basic_s1_61_s0_118():
    a = BitArray.from_samples(['10'], num_bits=2)
    b = BitArray.from_samples(['01'], num_bits=2)
    result = BitArray.concatenate_bits([a, b])
    assert result.num_bits == 4
    assert result.get_bitstrings() == ['0110']

def test_expectation_values_basic_s1_62_s0_119():
    ba = BitArray.from_samples(['00', '00', '11', '11'], num_bits=2)
    ev = ba.expectation_values({'ZZ': 1.0})
    assert ev.shape == ()
    assert np.isclose(ev, 1.0)

def test_expectation_values_broadcast_shape_s1_63_s0_120():
    ba = BitArray.from_samples(['00', '00', '11', '11'], num_bits=2).reshape(2, 2)
    ev = ba.expectation_values([{'ZZ': 1.0}, {'ZZ': -1.0}])
    assert ev.shape == (2,)
    assert np.isclose(ev[0], 1.0)
    assert np.isclose(ev[1], -1.0)

# === Segment 1 ===
import numpy as np
from qiskit.primitives.containers.bit_array import BitArray

def test_postselect_requires_all_selected_bits_to_match_s1_1():
    ba = BitArray.from_samples(['00', '01', '10', '11'], num_bits=2)
    result = ba.postselect([0, 1], [0, 0])
    assert result.get_bitstrings() == ['00']
    result = ba.postselect([0, 1], [1, 0])
    assert result.get_bitstrings() == ['01']
    result = ba.postselect([0, 1], [0, 1])
    assert result.get_bitstrings() == ['10']
    result = ba.postselect([0, 1], [1, 1])
    assert result.get_bitstrings() == ['11']

def test_postselect_all_bytes_must_match_not_any_s1_2():
    ba = BitArray.from_samples(['0000000000000000', '0000000000000001', '0000000100000000', '0000000100000001'], num_bits=16)
    result = ba.postselect([0, 8], [0, 0])
    assert result.get_bitstrings() == ['0000000000000000']
    result = ba.postselect([0, 8], [1, 1])
    assert result.get_bitstrings() == ['0000000100000001']
    result = ba.postselect([0, 8], [1, 0])
    assert result.get_bitstrings() == ['0000000000000001']
    result = ba.postselect([0, 8], [0, 1])
    assert result.get_bitstrings() == ['0000000100000000']
