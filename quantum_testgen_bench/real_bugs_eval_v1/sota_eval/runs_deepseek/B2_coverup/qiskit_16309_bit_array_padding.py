# === Segment 0 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray

def _make_bit_array():
    bools = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 1], [0, 0, 0, 1, 0], [0, 0, 0, 1, 1]], dtype=bool)
    return BitArray.from_bool_array(bools)

def test_postselect_basic_single_int_index_and_selection_s0_1():
    ba = _make_bit_array()
    result = ba.postselect(0, 1)
    assert result.shape == ()
    assert result.num_bits == 5
    assert result.num_shots == 2
    bools = result.to_bool_array()
    assert bools.shape == (2, 5)
    assert np.array_equal(bools, np.array([[0, 0, 0, 0, 1], [0, 0, 0, 1, 1]], dtype=bool))

def test_postselect_basic_single_int_index_and_bool_selection_s0_2():
    ba = _make_bit_array()
    result = ba.postselect(1, True)
    assert result.shape == ()
    assert result.num_bits == 5
    assert result.num_shots == 2
    bools = result.to_bool_array()
    assert np.array_equal(bools, np.array([[0, 0, 0, 1, 0], [0, 0, 0, 1, 1]], dtype=bool))

def test_postselect_multiple_indices_and_selection_s0_3():
    ba = _make_bit_array()
    result = ba.postselect([0, 1], [1, 0])
    assert result.shape == ()
    assert result.num_bits == 5
    assert result.num_shots == 1
    bools = result.to_bool_array()
    assert np.array_equal(bools, np.array([[0, 0, 0, 0, 1]], dtype=bool))

def test_postselect_negative_indices_s0_4():
    ba = _make_bit_array()
    result = ba.postselect(-1, 0)
    assert result.shape == ()
    assert result.num_bits == 5
    assert result.num_shots == 4
    result2 = ba.postselect(-5, 1)
    assert result2.num_shots == 2

def test_postselect_empty_indices_returns_flattened_s0_5():
    ba = _make_bit_array()
    result = ba.postselect([], [])
    assert result.shape == ()
    assert result.num_bits == 5
    assert result.num_shots == 4
    assert np.array_equal(result.to_bool_array(), ba.to_bool_array())

def test_postselect_contradictory_conditions_returns_empty_s0_6():
    ba = _make_bit_array()
    result = ba.postselect([0, 0], [1, 0])
    assert result.shape == ()
    assert result.num_bits == 5
    assert result.num_shots == 0
    assert result.to_bool_array().shape == (0, 5)

def test_postselect_length_mismatch_raises_value_error_s0_7():
    ba = _make_bit_array()
    with pytest.raises(ValueError, match='Lengths of indices and selection do not match'):
        ba.postselect([0, 1], [1])

def test_postselect_index_out_of_bounds_high_raises_s0_8():
    ba = _make_bit_array()
    with pytest.raises(IndexError, match='out of bounds'):
        ba.postselect(5, 1)

def test_postselect_index_out_of_bounds_low_raises_s0_9():
    ba = _make_bit_array()
    with pytest.raises(IndexError, match='out of bounds'):
        ba.postselect(-6, 1)

def test_postselect_with_shape_axes_flattens_s0_10():
    bools = np.array([[[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], [[0, 0, 1, 1], [0, 1, 0, 0], [0, 1, 0, 1]]], dtype=bool)
    ba = BitArray.from_bool_array(bools)
    assert ba.shape == (2,)
    assert ba.num_shots == 3
    result = ba.postselect(0, 1)
    assert result.shape == ()
    assert result.num_bits == 4
    assert result.num_shots == 3
    bools_out = result.to_bool_array()
    assert bools_out.shape == (3, 4)
    assert np.array_equal(bools_out, np.array([[0, 0, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1]], dtype=bool))

def test_postselect_multiple_bytes_bitmask_s0_11():
    bools = np.array([[0] * 16, [0] * 15 + [1], [1] + [0] * 15, [1] + [0] * 14 + [1]], dtype=bool)
    ba = BitArray.from_bool_array(bools)
    assert ba.num_bits == 16
    result = ba.postselect([0, 15], [1, 1])
    assert result.num_shots == 1
    assert np.array_equal(result.to_bool_array(), np.array([[1] + [0] * 14 + [1]], dtype=bool))

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray

def test_from_samples_empty_raises_s1_1():
    with pytest.raises(ValueError, match='At least one sample is required.'):
        BitArray.from_samples([])

def test_from_samples_bitstrings_inferred_num_bits_s1_2():
    ba = BitArray.from_samples(['101', '010', '111'])
    assert ba.num_bits == 3
    assert ba.shape == ()
    assert ba.array.shape == (3, 1)
    assert ba.array.dtype == np.uint8
    np.testing.assert_array_equal(ba.array[:, 0], [5, 2, 7])
    np.testing.assert_array_equal(ba.to_bool_array(), [[True, False, True], [False, True, False], [True, True, True]])

def test_from_samples_hexstrings_inferred_num_bits_s1_3():
    ba = BitArray.from_samples(['0x1', '0x2', '0x3'])
    assert ba.num_bits == 2
    assert ba.shape == ()
    assert ba.array.shape == (3, 1)
    np.testing.assert_array_equal(ba.array[:, 0], [1, 2, 3])

def test_from_samples_hexstrings_explicit_num_bits_s1_4():
    ba = BitArray.from_samples(['0x1', '0x2', '0x3'], num_bits=8)
    assert ba.num_bits == 8
    assert ba.shape == ()
    assert ba.array.shape == (3, 1)
    np.testing.assert_array_equal(ba.array[:, 0], [1, 2, 3])

def test_from_samples_ints_inferred_num_bits_s1_5():
    ba = BitArray.from_samples([1, 2, 3])
    assert ba.num_bits == 2
    assert ba.shape == ()
    assert ba.array.shape == (3, 1)
    np.testing.assert_array_equal(ba.array[:, 0], [1, 2, 3])

def test_from_samples_ints_explicit_num_bits_s1_6():
    ba = BitArray.from_samples([1, 2, 3], num_bits=16)
    assert ba.num_bits == 16
    assert ba.shape == ()
    assert ba.array.shape == (3, 2)
    np.testing.assert_array_equal(ba.array, [[0, 1], [0, 2], [0, 3]])

def test_from_samples_single_zero_uses_one_bit_s1_7():
    ba = BitArray.from_samples([0])
    assert ba.num_bits == 1
    assert ba.shape == ()
    assert ba.array.shape == (1, 1)
    np.testing.assert_array_equal(ba.array, [[0]])

def test_from_samples_single_zero_bitstring_uses_one_bit_s1_8():
    ba = BitArray.from_samples(['0'])
    assert ba.num_bits == 1
    assert ba.shape == ()
    assert ba.array.shape == (1, 1)
    np.testing.assert_array_equal(ba.array, [[0]])

def test_from_samples_generator_input_s1_9():
    ba = BitArray.from_samples((x for x in [1, 2, 3]))
    assert ba.num_bits == 2
    assert ba.shape == ()
    np.testing.assert_array_equal(ba.array[:, 0], [1, 2, 3])

def test_from_samples_generator_input_explicit_num_bits_s1_10():
    ba = BitArray.from_samples((x for x in [1, 2, 3]), num_bits=8)
    assert ba.num_bits == 8
    assert ba.shape == ()
    np.testing.assert_array_equal(ba.array[:, 0], [1, 2, 3])

def test_from_samples_large_values_multiple_bytes_s1_11():
    ba = BitArray.from_samples([4660, 22136])
    assert ba.num_bits == 15
    assert ba.shape == ()
    assert ba.array.shape == (2, 2)
    np.testing.assert_array_equal(ba.array, [[18, 52], [86, 120]])

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray
from qiskit.result import Counts

def test_from_counts_singleton_mapping_s2_1():
    counts = {'00': 2, '11': 3}
    bit_array = BitArray.from_counts(counts)
    assert bit_array.shape == ()
    assert bit_array.num_shots == 5
    assert bit_array.num_bits == 2
    bool_array = bit_array.to_bool_array()
    assert bool_array.shape == (5, 2)
    assert bool_array.sum() == 6

def test_from_counts_singleton_counts_object_s2_2():
    counts = Counts({'00': 2, '11': 3})
    bit_array = BitArray.from_counts(counts)
    assert bit_array.shape == ()
    assert bit_array.num_shots == 5
    assert bit_array.num_bits == 2
    assert bit_array.to_bool_array().sum() == 6

def test_from_counts_iterable_of_mappings_s2_3():
    counts = [{'00': 2, '11': 3}, {'01': 1, '10': 4}]
    bit_array = BitArray.from_counts(counts)
    assert bit_array.shape == (2,)
    assert bit_array.num_shots == 5
    assert bit_array.num_bits == 2
    bool_array = bit_array.to_bool_array()
    assert bool_array.shape == (2, 5, 2)
    assert bool_array[0].sum() == 6
    assert bool_array[1].sum() == 5

def test_from_counts_iterable_of_counts_objects_s2_4():
    counts = [Counts({'00': 2, '11': 3}), Counts({'01': 1, '10': 4})]
    bit_array = BitArray.from_counts(counts)
    assert bit_array.shape == (2,)
    assert bit_array.num_shots == 5
    assert bit_array.num_bits == 2
    bool_array = bit_array.to_bool_array()
    assert bool_array.shape == (2, 5, 2)
    assert bool_array[0].sum() == 6
    assert bool_array[1].sum() == 5

def test_from_counts_empty_iterable_raises_s2_5():
    with pytest.raises(ValueError, match='At least one counts mapping expected.'):
        BitArray.from_counts([])

def test_from_counts_mismatched_shots_raises_s2_6():
    counts = [{'00': 2, '11': 3}, {'01': 1, '10': 3}]
    with pytest.raises(ValueError, match='All of your mappings need to have the same number of shots.'):
        BitArray.from_counts(counts)

def test_from_counts_with_num_bits_s2_7():
    counts = {'0': 2, '1': 3}
    bit_array = BitArray.from_counts(counts, num_bits=4)
    assert bit_array.num_bits == 4
    assert bit_array.num_shots == 5
    assert bit_array.shape == ()
    bool_array = bit_array.to_bool_array()
    assert bool_array.shape == (5, 4)
    assert bool_array.sum() == 3

def test_from_counts_integer_keys_s2_8():
    counts = {0: 2, 3: 3}
    bit_array = BitArray.from_counts(counts)
    assert bit_array.shape == ()
    assert bit_array.num_shots == 5
    assert bit_array.num_bits == 2
    assert bit_array.to_bool_array().sum() == 6

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray

def _make_bit_array_s3(shape=(2, 3), num_bits=5):
    rng = np.random.default_rng(1234)
    bools = rng.integers(0, 2, size=shape + (num_bits,)).astype(bool)
    return BitArray.from_bool_array(bools)

def test_transpose_no_axes_reverses_all_axes_s3_1():
    ba = _make_bit_array_s3(shape=(2, 3), num_bits=5)
    assert ba.ndim == 1
    transposed = ba.transpose()
    assert transposed.shape == (2,)
    assert transposed.num_bits == ba.num_bits
    np.testing.assert_array_equal(transposed.to_bool_array(), ba.to_bool_array())

def test_transpose_single_sequence_argument_s3_2():
    ba = _make_bit_array_s3(shape=(2, 3), num_bits=5)
    transposed = ba.transpose((0,))
    assert transposed.shape == (2,)
    assert transposed.num_bits == ba.num_bits
    np.testing.assert_array_equal(transposed.to_bool_array(), ba.to_bool_array())

def test_transpose_single_list_argument_s3_3():
    ba = _make_bit_array_s3(shape=(2, 3), num_bits=5)
    transposed = ba.transpose([0])
    assert transposed.shape == (2,)
    np.testing.assert_array_equal(transposed.to_bool_array(), ba.to_bool_array())

def test_transpose_multiple_int_arguments_s3_4():
    ba = _make_bit_array_s3(shape=(2, 3), num_bits=5)
    transposed = ba.transpose(0)
    assert transposed.shape == (2,)
    np.testing.assert_array_equal(transposed.to_bool_array(), ba.to_bool_array())

def test_transpose_negative_axes_s3_5():
    ba = _make_bit_array_s3(shape=(2, 3), num_bits=5)
    transposed = ba.transpose(-1)
    assert transposed.shape == (2,)
    np.testing.assert_array_equal(transposed.to_bool_array(), ba.to_bool_array())

def test_transpose_wrong_number_of_axes_raises_s3_6():
    ba = _make_bit_array_s3(shape=(2, 3), num_bits=5)
    with pytest.raises(ValueError, match="axes don't match bit array"):
        ba.transpose(0, 0)
    with pytest.raises(ValueError, match="axes don't match bit array"):
        ba.transpose(())

def test_transpose_out_of_bounds_positive_axis_raises_s3_7():
    ba = _make_bit_array_s3(shape=(2, 3), num_bits=5)
    with pytest.raises(ValueError, match='axis 1 is out of bounds'):
        ba.transpose(1)

def test_transpose_out_of_bounds_negative_axis_raises_s3_8():
    ba = _make_bit_array_s3(shape=(2, 3), num_bits=5)
    with pytest.raises(ValueError, match='axis -2 is out of bounds'):
        ba.transpose(-2)

def test_transpose_identity_axes_s3_9():
    ba = _make_bit_array_s3(shape=(2, 3), num_bits=5)
    transposed = ba.transpose(0)
    assert transposed.shape == (2,)
    np.testing.assert_array_equal(transposed.to_bool_array(), ba.to_bool_array())

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray

def test_bit_array_init_rejects_non_ndarray_s4_1():
    with pytest.raises(TypeError, match='Input must be a numpy.ndarray'):
        BitArray([[0]], num_bits=8)

def test_bit_array_init_rejects_wrong_dtype_s4_2():
    array = np.zeros((2, 1), dtype=np.int16)
    with pytest.raises(TypeError, match='Input array must have dtype uint8'):
        BitArray(array, num_bits=8)

def test_bit_array_init_rejects_too_few_axes_s4_3():
    array = np.zeros(1, dtype=np.uint8)
    with pytest.raises(ValueError, match='at least two axes'):
        BitArray(array, num_bits=8)

def test_bit_array_init_rejects_wrong_last_axis_size_s4_4():
    array = np.zeros((2, 2), dtype=np.uint8)
    with pytest.raises(ValueError, match='expected to have 1 bytes per shot'):
        BitArray(array, num_bits=8)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray

def test_from_bool_array_raises_on_1d_input_s5_1():
    """Line 231: array.ndim < 2 must raise ValueError."""
    arr = np.array([True, False, True], dtype=bool)
    with pytest.raises(ValueError, match='at least two dimensions'):
        BitArray.from_bool_array(arr)

def test_from_bool_array_raises_on_0d_input_s5_2():
    """Line 231: scalar input (ndim == 0) must also raise ValueError."""
    arr = np.array(True, dtype=bool)
    with pytest.raises(ValueError, match='at least two dimensions'):
        BitArray.from_bool_array(arr)

def test_from_bool_array_little_order_reverses_bits_s5_3():
    """Line 235: order='little' reverses the last axis before packing."""
    arr = np.array([[True, False, False, False], [False, False, False, True]], dtype=bool)
    ba = BitArray.from_bool_array(arr, order='little')
    assert ba.num_bits == 4
    np.testing.assert_array_equal(ba.to_bool_array(order='little'), arr)
    np.testing.assert_array_equal(ba.to_bool_array(order='big'), arr[..., ::-1])

def test_from_bool_array_little_order_matches_big_of_reversed_s5_4():
    """Line 235: little order result equals big order of reversed input."""
    arr = np.array([[True, True, False, True, False], [False, True, True, False, True]], dtype=bool)
    ba_little = BitArray.from_bool_array(arr, order='little')
    ba_big_reversed = BitArray.from_bool_array(arr[..., ::-1], order='big')
    np.testing.assert_array_equal(ba_little.array, ba_big_reversed.array)
    assert ba_little.num_bits == ba_big_reversed.num_bits == 5

def test_from_bool_array_raises_on_invalid_order_s5_5():
    """Line 237: unknown order value must raise ValueError."""
    arr = np.array([[True, False], [False, True]], dtype=bool)
    with pytest.raises(ValueError, match='unknown value for order'):
        BitArray.from_bool_array(arr, order='middle')

def test_from_bool_array_raises_on_invalid_order_other_string_s5_6():
    """Line 237: any non-'big'/'little' string must raise ValueError."""
    arr = np.array([[True, False, True], [False, True, False]], dtype=bool)
    with pytest.raises(ValueError, match='unknown value for order'):
        BitArray.from_bool_array(arr, order='BIG')

def test_from_bool_array_big_order_padding_and_roundtrip_s5_7():
    """Sanity check: big order with non-multiple-of-8 bits pads correctly."""
    arr = np.array([[True, False, True], [False, True, True]], dtype=bool)
    ba = BitArray.from_bool_array(arr, order='big')
    assert ba.num_bits == 3
    np.testing.assert_array_equal(ba.to_bool_array(order='big'), arr)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray

def test_concatenate_bits_empty_raises_s6_1():
    with pytest.raises(ValueError, match='Need at least one bit array to stack'):
        BitArray.concatenate_bits([])

def test_concatenate_bits_mismatched_num_shots_raises_s6_2():
    ba1 = BitArray.from_bool_array(np.array([[True, False], [False, True]]))
    ba2 = BitArray.from_bool_array(np.array([[True, False]]))
    with pytest.raises(ValueError, match='same number of shots'):
        BitArray.concatenate_bits([ba1, ba2])

def test_concatenate_bits_mismatched_shape_raises_s6_3():
    ba1 = BitArray.from_bool_array(np.array([[True, False], [False, True]]))
    ba2 = BitArray.from_bool_array(np.array([[[True, False], [False, True]], [[True, True], [False, False]]]))
    with pytest.raises(ValueError, match='same shape'):
        BitArray.concatenate_bits([ba1, ba2])

def test_concatenate_bits_success_s6_4():
    ba1 = BitArray.from_bool_array(np.array([[True, False], [False, True]]))
    ba2 = BitArray.from_bool_array(np.array([[True, True], [False, False]]))
    result = BitArray.concatenate_bits([ba1, ba2])
    assert result.num_shots == 2
    assert result.num_bits == 4
    assert result.shape == ()
    expected = np.array([[True, True, True, False], [False, False, False, True]])
    np.testing.assert_array_equal(result.to_bool_array(), expected)

def test_concatenate_bits_single_s6_5():
    ba = BitArray.from_bool_array(np.array([[True, False], [False, True]]))
    result = BitArray.concatenate_bits([ba])
    assert result.num_shots == 2
    assert result.num_bits == 2
    np.testing.assert_array_equal(result.to_bool_array(), ba.to_bool_array())

def test_concatenate_bits_multidimensional_shape_s6_6():
    arr1 = np.array([[[True, False], [False, True]], [[True, True], [False, False]]])
    arr2 = np.array([[[False, False], [True, True]], [[True, False], [False, True]]])
    ba1 = BitArray.from_bool_array(arr1)
    ba2 = BitArray.from_bool_array(arr2)
    result = BitArray.concatenate_bits([ba1, ba2])
    assert result.shape == (2,)
    assert result.num_shots == 2
    assert result.num_bits == 4
    expected = np.array([[[False, False, True, False], [True, True, False, True]], [[True, False, True, True], [False, True, False, False]]])
    np.testing.assert_array_equal(result.to_bool_array(), expected)

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray

def test_concatenate_shots_empty_raises_s7_1():
    with pytest.raises(ValueError, match='Need at least one bit array to stack'):
        BitArray.concatenate_shots([])

def test_concatenate_shots_mismatched_num_bits_raises_s7_2():
    ba1 = BitArray.from_bool_array(np.array([[True, False, True], [False, True, False]]))
    ba2 = BitArray.from_bool_array(np.array([[True, False], [False, True]]))
    with pytest.raises(ValueError, match='same number of bits'):
        BitArray.concatenate_shots([ba1, ba2])

def test_concatenate_shots_mismatched_shape_raises_s7_3():
    ba1 = BitArray.from_bool_array(np.array([[True, False, True], [False, True, False]]))
    ba2 = BitArray.from_bool_array(np.array([[[True, False, True], [False, True, False]]]))
    with pytest.raises(ValueError, match='same shape'):
        BitArray.concatenate_shots([ba1, ba2])

def test_concatenate_shots_success_s7_4():
    arr1 = np.array([[True, False, True], [False, True, False]])
    arr2 = np.array([[True, True, False], [False, False, True]])
    ba1 = BitArray.from_bool_array(arr1)
    ba2 = BitArray.from_bool_array(arr2)
    result = BitArray.concatenate_shots([ba1, ba2])
    assert result.num_bits == ba1.num_bits
    assert result.shape == ba1.shape
    assert result.num_shots == ba1.num_shots + ba2.num_shots
    expected = np.concatenate([arr1, arr2], axis=0)
    np.testing.assert_array_equal(result.to_bool_array(), expected)

def test_concatenate_shots_single_s7_5():
    arr = np.array([[True, False, True], [False, True, False]])
    ba = BitArray.from_bool_array(arr)
    result = BitArray.concatenate_shots([ba])
    assert result.num_bits == ba.num_bits
    assert result.shape == ba.shape
    np.testing.assert_array_equal(result.to_bool_array(), arr)

# === Segment 8 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray

def test_slice_bits_int_index_s8_1():
    bools = np.array([[True, False, True, False, True, False, True, False]])
    ba = BitArray.from_bool_array(bools)
    sliced = ba.slice_bits(0)
    assert sliced.num_bits == 1
    assert sliced.shape == ()
    assert sliced.to_bool_array().tolist() == [[False]]

def test_slice_bits_sequence_indices_s8_2():
    bools = np.array([[True, False, True, False, True, False, True, False], [False, True, False, True, False, True, False, True]])
    ba = BitArray.from_bool_array(bools)
    sliced = ba.slice_bits([0, 2, 4])
    assert sliced.num_bits == 3
    assert sliced.shape == ()
    assert sliced.to_bool_array().tolist() == [[False, False, False], [True, True, True]]

def test_slice_bits_negative_index_raises_s8_3():
    bools = np.array([[True, False, True, False]])
    ba = BitArray.from_bool_array(bools)
    with pytest.raises(IndexError, match='out of bounds'):
        ba.slice_bits(-1)

def test_slice_bits_out_of_range_index_raises_s8_4():
    bools = np.array([[True, False, True, False]])
    ba = BitArray.from_bool_array(bools)
    with pytest.raises(IndexError, match='out of bounds'):
        ba.slice_bits(4)

def test_slice_bits_sequence_with_invalid_index_raises_s8_5():
    bools = np.array([[True, False, True, False]])
    ba = BitArray.from_bool_array(bools)
    with pytest.raises(IndexError, match='out of bounds'):
        ba.slice_bits([0, 5])

def test_slice_bits_multidimensional_shape_s8_6():
    bools = np.array([[[True, False, True, False], [False, True, False, True]], [[True, True, False, False], [False, False, True, True]]])
    ba = BitArray.from_bool_array(bools)
    sliced = ba.slice_bits([1, 3])
    assert sliced.num_bits == 2
    assert sliced.shape == (2,)
    assert sliced.to_bool_array().tolist() == [[[True, True], [False, False]], [[True, False], [False, True]]]
