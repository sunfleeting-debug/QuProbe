# === Segment 0 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray, _min_num_bytes, _pack, _unpack
from qiskit.primitives.containers.observables_array import ObservablesArray
from qiskit.result import Counts

def test_min_num_bytes_s0_1():
    assert _min_num_bytes(0) == 0
    assert _min_num_bytes(1) == 1
    assert _min_num_bytes(8) == 1
    assert _min_num_bytes(9) == 2
    assert _min_num_bytes(16) == 2
    assert _min_num_bytes(17) == 3

def test_pack_unpack_roundtrip_s0_2():
    rng = np.random.default_rng(42)
    for num_bits in (1, 3, 8, 9, 16, 17):
        arr = rng.integers(0, 2, size=(4, num_bits), dtype=np.uint8)
        packed, nb = _pack(arr)
        assert nb == num_bits
        ba = BitArray(packed, num_bits)
        unpacked = _unpack(ba)
        assert np.array_equal(unpacked, arr)

def test_init_validation_s0_3():
    with pytest.raises(TypeError):
        BitArray([[1, 2]], 8)
    with pytest.raises(TypeError):
        BitArray(np.array([[1, 2]], dtype=np.int32), 8)
    with pytest.raises(ValueError):
        BitArray(np.array([1, 2], dtype=np.uint8), 8)
    with pytest.raises(ValueError):
        BitArray(np.array([[1, 2, 3]], dtype=np.uint8), 8)

def test_properties_s0_4():
    arr = np.array([[[170]], [[240]]], dtype=np.uint8)
    ba = BitArray(arr, 8)
    assert ba.num_bits == 8
    assert ba.num_shots == 1
    assert ba.shape == (2,)
    assert ba.ndim == 1
    assert ba.size == 2
    assert np.array_equal(ba.array, arr)
    assert 'num_bits=8' in repr(ba)

def test_bitwise_ops_s0_5():
    a = BitArray.from_samples(['1010', '0101'], num_bits=4)
    b = BitArray.from_samples(['1100', '0011'], num_bits=4)
    assert (a & b).get_bitstrings() == ['1000', '0001']
    assert (a | b).get_bitstrings() == ['1110', '0111']
    assert (a ^ b).get_bitstrings() == ['0110', '0110']
    assert (~a).get_bitstrings() == ['0101', '1010']

def test_bitwise_mismatch_s0_6():
    a = BitArray.from_samples(['1010'], num_bits=4)
    b = BitArray.from_samples(['10101'], num_bits=5)
    with pytest.raises(ValueError):
        a & b

def test_eq_s0_7():
    a = BitArray.from_samples(['1010', '0101'], num_bits=4)
    b = BitArray.from_samples(['1010', '0101'], num_bits=4)
    c = BitArray.from_samples(['1010', '0111'], num_bits=4)
    d = BitArray.from_samples(['10101'], num_bits=5)
    assert a == b
    assert not a == c
    assert not a == d

def test_from_bool_array_s0_8():
    arr = np.array([[True, False, True, False], [False, True, False, True]])
    ba = BitArray.from_bool_array(arr)
    assert ba.num_bits == 4
    assert ba.get_bitstrings() == ['1010', '0101']
    ba_little = BitArray.from_bool_array(arr, order='little')
    assert ba_little.get_bitstrings() == ['0101', '1010']
    with pytest.raises(ValueError):
        BitArray.from_bool_array(np.array([True, False]))
    with pytest.raises(ValueError):
        BitArray.from_bool_array(arr, order='bad')

def test_from_bool_array_padding_s0_9():
    arr = np.array([[True, False, True]])
    ba = BitArray.from_bool_array(arr)
    assert ba.num_bits == 3
    assert ba.get_bitstrings() == ['101']

def test_from_counts_s0_10():
    counts = {'00': 2, '11': 3}
    ba = BitArray.from_counts(counts)
    assert ba.num_bits == 2
    assert ba.num_shots == 5
    assert ba.get_counts() == {'00': 2, '11': 3}
    counts_list = [{'0': 1, '1': 1}, {'0': 2, '1': 0}]
    ba2 = BitArray.from_counts(counts_list)
    assert ba2.shape == (2,)
    assert ba2.num_shots == 2
    with pytest.raises(ValueError):
        BitArray.from_counts([])
    with pytest.raises(ValueError):
        BitArray.from_counts([{'0': 1}, {'0': 1, '1': 1}])

def test_from_counts_qiskit_counts_s0_11():
    counts = Counts({'00': 2, '11': 3})
    ba = BitArray.from_counts(counts)
    assert ba.get_counts() == {'00': 2, '11': 3}

def test_from_samples_s0_12():
    ba = BitArray.from_samples(['1010', '0101'])
    assert ba.num_bits == 4
    assert ba.get_bitstrings() == ['1010', '0101']
    ba2 = BitArray.from_samples([10, 5], num_bits=4)
    assert ba2.get_bitstrings() == ['1010', '0101']
    ba3 = BitArray.from_samples(['0xa', '0x5'], num_bits=4)
    assert ba3.get_bitstrings() == ['1010', '0101']
    with pytest.raises(ValueError):
        BitArray.from_samples([])

def test_from_samples_zero_s0_13():
    ba = BitArray.from_samples([0, 0])
    assert ba.num_bits == 1
    assert ba.get_bitstrings() == ['0', '0']

def test_to_bool_array_s0_14():
    ba = BitArray.from_samples(['1010', '0101'], num_bits=4)
    arr = ba.to_bool_array()
    expected = np.array([[True, False, True, False], [False, True, False, True]])
    assert np.array_equal(arr, expected)
    arr_little = ba.to_bool_array(order='little')
    assert np.array_equal(arr_little, expected[:, ::-1])
    with pytest.raises(ValueError):
        ba.to_bool_array(order='bad')

def test_bitcount_s0_15():
    ba = BitArray.from_samples(['1010', '1111', '0000'], num_bits=4)
    assert np.array_equal(ba.bitcount(), np.array([2, 4, 0], dtype=np.uint64))
    ba2 = BitArray.from_samples(['101', '111'], num_bits=3)
    assert np.array_equal(ba2.bitcount(), np.array([2, 3], dtype=np.uint64))

def test_get_counts_s0_16():
    ba = BitArray.from_samples(['1010', '0101', '1010'], num_bits=4)
    assert ba.get_counts() == {'1010': 2, '0101': 1}
    ba2 = ba.reshape(3, 1)
    assert ba2.get_counts(0) == {'1010': 1}
    assert ba2.get_counts((0, 0)) == {'1010': 1}

def test_get_int_counts_s0_17():
    ba = BitArray.from_samples(['1010', '0101', '1010'], num_bits=4)
    assert ba.get_int_counts() == {10: 2, 5: 1}

def test_get_bitstrings_s0_18():
    ba = BitArray.from_samples(['1010', '0101'], num_bits=4)
    assert ba.get_bitstrings() == ['1010', '0101']
    ba2 = ba.reshape(2, 1)
    assert ba2.get_bitstrings(0) == ['1010']

def test_slice_shots_s0_19():
    ba = BitArray.from_samples(['1010', '0101', '1111'], num_bits=4)
    sliced = ba.slice_shots(0)
    assert sliced.num_shots == 1
    assert sliced.get_bitstrings() == ['1010']
    sliced2 = ba.slice_shots([0, 2])
    assert sliced2.num_shots == 2
    assert sliced2.get_bitstrings() == ['1010', '1111']
    with pytest.raises(IndexError):
        ba.slice_shots(3)
    with pytest.raises(IndexError):
        ba.slice_shots(-1)

def test_postselect_conflict_s0_20():
    ba = BitArray.from_samples(['1010', '0101'], num_bits=4)
    result = ba.postselect([0, 0], [1, 0])
    assert result.num_shots == 0

def test_expectation_values_single_s0_21():
    ba = BitArray.from_samples(['00', '00', '00', '00'], num_bits=2)
    obs = ObservablesArray.coerce('ZZ')
    ev = ba.expectation_values(obs)
    assert np.isclose(ev, 1.0)

def test_concatenate_zero_dim_s0_22():
    a = BitArray.from_samples(['10'], num_bits=2).reshape(())
    b = BitArray.from_samples(['01'], num_bits=2).reshape(())
    with pytest.raises(ValueError):
        BitArray.concatenate([a, b])

def test_concatenate_shots_s0_23():
    a = BitArray.from_samples(['10', '01'], num_bits=2)
    b = BitArray.from_samples(['11', '00'], num_bits=2)
    c = BitArray.concatenate_shots([a, b])
    assert c.num_shots == 4
    assert c.get_bitstrings() == ['10', '01', '11', '00']
    with pytest.raises(ValueError):
        BitArray.concatenate_shots([])
    with pytest.raises(ValueError):
        BitArray.concatenate_shots([a, BitArray.from_samples(['101'], num_bits=3)])

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray

def test_slice_bits_s1_1():
    ba = BitArray.from_samples(['1010', '0101'], num_bits=4)
    sliced = ba.slice_bits(0)
    assert sliced.num_bits == 1
    assert sliced.get_bitstrings() == ['0', '1']
    sliced2 = ba.slice_bits([0, 2])
    assert sliced2.num_bits == 2
    assert sliced2.get_bitstrings() == ['00', '11']

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray

def _make_bit_array(bitstrings, num_bits):
    """Helper: build a BitArray from a list of bitstring strings."""
    return BitArray.from_samples(bitstrings, num_bits=num_bits)

def test_postselect_multiple_indices_int_selection_s2_1():
    ba = _make_bit_array(['000', '001', '010', '011', '100', '101', '110', '111'], num_bits=3)
    result = ba.postselect([0, 2], [1, 0])
    result2 = ba.postselect([0, 2], [True, False])
    assert result.get_bitstrings() == result2.get_bitstrings()

def test_postselect_length_mismatch_raises_s2_2():
    ba = _make_bit_array(['00', '01', '10', '11'], num_bits=2)
    with pytest.raises(ValueError):
        ba.postselect([0, 1], [1])

def test_concatenate_empty_raises_s2_3():
    with pytest.raises(ValueError):
        BitArray.concatenate([])

def test_concatenate_mismatched_num_bits_raises_s2_4():
    ba1 = _make_bit_array(['00', '01'], num_bits=2)
    ba2 = _make_bit_array(['000', '001'], num_bits=3)
    with pytest.raises(ValueError):
        BitArray.concatenate([ba1, ba2], axis=0)

def test_concatenate_mismatched_num_shots_raises_s2_5():
    ba1 = _make_bit_array(['00', '01'], num_bits=2)
    ba2 = _make_bit_array(['00', '01', '10'], num_bits=2)
    with pytest.raises(ValueError):
        BitArray.concatenate([ba1, ba2], axis=0)

def test_concatenate_mismatched_ndim_raises_s2_6():
    ba1 = _make_bit_array(['00', '01', '10', '11'], num_bits=2).reshape(2, 2)
    ba2 = _make_bit_array(['00', '01', '10', '11'], num_bits=2)
    with pytest.raises(ValueError):
        BitArray.concatenate([ba1, ba2], axis=0)

def test_concatenate_mismatched_shape_raises_s2_7():
    ba1 = _make_bit_array(['00', '01', '10', '11'], num_bits=2).reshape(2, 2)
    ba2 = _make_bit_array(['00', '01', '10', '11'], num_bits=2).reshape(4, 1)
    with pytest.raises(ValueError):
        BitArray.concatenate([ba1, ba2], axis=0)

def test_concatenate_bits_empty_raises_s2_8():
    with pytest.raises(ValueError):
        BitArray.concatenate_bits([])

def test_concatenate_bits_mismatched_num_shots_raises_s2_9():
    ba1 = _make_bit_array(['00', '01'], num_bits=2)
    ba2 = _make_bit_array(['10', '11', '00'], num_bits=2)
    with pytest.raises(ValueError):
        BitArray.concatenate_bits([ba1, ba2])

def test_concatenate_bits_mismatched_shape_raises_s2_10():
    ba1 = _make_bit_array(['00', '01', '10', '11'], num_bits=2).reshape(2, 2)
    ba2 = _make_bit_array(['00', '01', '10', '11'], num_bits=2)
    with pytest.raises(ValueError):
        BitArray.concatenate_bits([ba1, ba2])

def test_concatenate_bits_single_element_s2_11():
    ba = _make_bit_array(['00', '01'], num_bits=2)
    result = BitArray.concatenate_bits([ba])
    assert result.num_bits == 2
    assert result.get_bitstrings() == ['00', '01']

def test_concatenate_bits_roundtrip_with_slice_bits_s2_12():
    ba1 = _make_bit_array(['00', '01'], num_bits=2)
    ba2 = _make_bit_array(['10', '11'], num_bits=2)
    combined = BitArray.concatenate_bits([ba1, ba2])
    first = combined.slice_bits([0, 1])
    assert first.get_bitstrings() == ba1.get_bitstrings()
    second = combined.slice_bits([2, 3])
    assert second.get_bitstrings() == ba2.get_bitstrings()

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray

def _make_bit_array_s3(bitstrings, num_bits):
    """Helper: build a BitArray from a list of bitstring strings."""
    return BitArray.from_samples(bitstrings, num_bits=num_bits)

def test_postselect_single_index_single_value_s3_1():
    ba = _make_bit_array_s3(['00', '01', '10', '11'], num_bits=2)
    result = ba.postselect(0, 1)
    assert result.num_shots == 2
    assert result.num_bits == 2
    assert result.get_bitstrings() == ['01', '11']

def test_postselect_single_index_zero_s3_2():
    ba = _make_bit_array_s3(['00', '01', '10', '11'], num_bits=2)
    result = ba.postselect(0, 0)
    assert result.get_bitstrings() == ['00', '10']

def test_postselect_negative_index_s3_3():
    ba = _make_bit_array_s3(['00', '01', '10', '11'], num_bits=2)
    result = ba.postselect(-1, 1)
    assert result.get_bitstrings() == ['10', '11']

def test_postselect_multiple_indices_int_selection_s3_4():
    ba = _make_bit_array_s3(['000', '001', '010', '011', '100', '101', '110', '111'], num_bits=3)
    result = ba.postselect([0, 2], [1, 0])
    result2 = ba.postselect([0, 2], [True, False])
    assert result.get_bitstrings() == result2.get_bitstrings()

def test_postselect_length_mismatch_raises_s3_5():
    ba = _make_bit_array_s3(['00', '01', '10', '11'], num_bits=2)
    with pytest.raises(ValueError):
        ba.postselect([0, 1], [1])

def test_concatenate_empty_raises_s3_6():
    with pytest.raises(ValueError):
        BitArray.concatenate([])

def test_concatenate_mismatched_num_bits_raises_s3_7():
    ba1 = _make_bit_array_s3(['00', '01'], num_bits=2)
    ba2 = _make_bit_array_s3(['000', '001'], num_bits=3)
    with pytest.raises(ValueError):
        BitArray.concatenate([ba1, ba2], axis=0)

def test_concatenate_mismatched_num_shots_raises_s3_8():
    ba1 = _make_bit_array_s3(['00', '01'], num_bits=2)
    ba2 = _make_bit_array_s3(['00', '01', '10'], num_bits=2)
    with pytest.raises(ValueError):
        BitArray.concatenate([ba1, ba2], axis=0)

def test_concatenate_mismatched_ndim_raises_s3_9():
    ba1 = _make_bit_array_s3(['00', '01', '10', '11'], num_bits=2).reshape(2, 2)
    ba2 = _make_bit_array_s3(['00', '01', '10', '11'], num_bits=2)
    with pytest.raises(ValueError):
        BitArray.concatenate([ba1, ba2], axis=0)

def test_concatenate_mismatched_shape_raises_s3_10():
    ba1 = _make_bit_array_s3(['00', '01', '10', '11'], num_bits=2).reshape(2, 2)
    ba2 = _make_bit_array_s3(['00', '01', '10', '11'], num_bits=2).reshape(4, 1)
    with pytest.raises(ValueError):
        BitArray.concatenate([ba1, ba2], axis=0)

def test_concatenate_bits_empty_raises_s3_11():
    with pytest.raises(ValueError):
        BitArray.concatenate_bits([])

def test_concatenate_bits_mismatched_num_shots_raises_s3_12():
    ba1 = _make_bit_array_s3(['00', '01'], num_bits=2)
    ba2 = _make_bit_array_s3(['10', '11', '00'], num_bits=2)
    with pytest.raises(ValueError):
        BitArray.concatenate_bits([ba1, ba2])

def test_concatenate_bits_mismatched_shape_raises_s3_13():
    ba1 = _make_bit_array_s3(['00', '01', '10', '11'], num_bits=2).reshape(2, 2)
    ba2 = _make_bit_array_s3(['00', '01', '10', '11'], num_bits=2)
    with pytest.raises(ValueError):
        BitArray.concatenate_bits([ba1, ba2])

def test_concatenate_bits_single_element_s3_14():
    ba = _make_bit_array_s3(['00', '01'], num_bits=2)
    result = BitArray.concatenate_bits([ba])
    assert result.num_bits == 2
    assert result.get_bitstrings() == ['00', '01']

def test_concatenate_bits_roundtrip_with_slice_bits_s3_15():
    ba1 = _make_bit_array_s3(['00', '01'], num_bits=2)
    ba2 = _make_bit_array_s3(['10', '11'], num_bits=2)
    combined = BitArray.concatenate_bits([ba1, ba2])
    first = combined.slice_bits([0, 1])
    assert first.get_bitstrings() == ba1.get_bitstrings()
    second = combined.slice_bits([2, 3])
    assert second.get_bitstrings() == ba2.get_bitstrings()

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray

def _make_bit_array_s4(bitstrings, num_bits):
    """Helper: build a BitArray from a list of bitstrings."""
    return BitArray.from_samples(bitstrings, num_bits=num_bits)

def test_transpose_out_of_bounds_axis_raises_s4_1():
    ba = BitArray.from_samples(['00', '01', '10', '11', '00', '11'], num_bits=2)
    ba = ba.reshape(2, 3)
    with pytest.raises(ValueError):
        ba.transpose(0, 5)

def test_transpose_negative_out_of_bounds_axis_raises_s4_2():
    ba = BitArray.from_samples(['00', '01', '10', '11', '00', '11'], num_bits=2)
    ba = ba.reshape(2, 3)
    with pytest.raises(ValueError):
        ba.transpose(0, -5)

def test_getitem_tuple_slicing_bits_axis_raises_s4_3():
    ba = BitArray.from_samples(['00', '01', '10', '11'], num_bits=2)
    ba = ba.reshape(2, 2)
    with pytest.raises(IndexError, match='bits axis'):
        ba[0, 0, 0, 0]

def test_concatenate_empty_raises_s4_4():
    with pytest.raises(ValueError, match='at least one bit array'):
        BitArray.concatenate([])

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray

def _make_bit_array_s5(bitstrings, num_bits):
    """Helper: build a BitArray from a list of bitstring strings."""
    return BitArray.from_samples(bitstrings, num_bits=num_bits)

def test_transpose_out_of_bounds_axis_raises_s5_1():
    ba = BitArray.from_samples(['0000', '0001', '0010', '0011'], num_bits=4).reshape(2, 2)
    with pytest.raises(ValueError):
        ba.transpose(0, 5)

def test_transpose_negative_out_of_bounds_axis_raises_s5_2():
    ba = BitArray.from_samples(['0000', '0001', '0010', '0011'], num_bits=4).reshape(2, 2)
    with pytest.raises(ValueError):
        ba.transpose(0, -3)

def test_concatenate_empty_raises_s5_3():
    with pytest.raises(ValueError, match='Need at least one bit array to concatenate'):
        BitArray.concatenate([])

def test_concatenate_mismatched_num_bits_raises_s5_4():
    ba1 = BitArray.from_samples(['0000', '0001'], num_bits=4).reshape(1, 2)
    ba2 = BitArray.from_samples(['000', '001'], num_bits=3).reshape(1, 2)
    with pytest.raises(ValueError):
        BitArray.concatenate([ba1, ba2], axis=0)

def test_concatenate_mismatched_num_shots_raises_s5_5():
    ba1 = BitArray.from_samples(['0000', '0001'], num_bits=4).reshape(1, 2)
    ba2 = BitArray.from_samples(['0010', '0011', '0100'], num_bits=4).reshape(1, 3)
    with pytest.raises(ValueError):
        BitArray.concatenate([ba1, ba2], axis=0)

def test_concatenate_mismatched_ndim_raises_s5_6():
    ba1 = BitArray.from_samples(['0000', '0001'], num_bits=4).reshape(1, 2)
    ba2 = BitArray.from_samples(['0010', '0011'], num_bits=4).reshape(2)
    with pytest.raises(ValueError):
        BitArray.concatenate([ba1, ba2], axis=0)
