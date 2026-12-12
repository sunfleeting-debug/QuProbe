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

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray, _min_num_bytes, _pack, _unpack
from qiskit.primitives.containers.observables_array import ObservablesArray
from qiskit.result import Counts

def _make_bit_array_s6(bitstrings, num_bits=None):
    """Build a BitArray from a list of bitstrings (deterministic)."""
    return BitArray.from_samples(bitstrings, num_bits=num_bits)

def test_qsc_r1_transpose_errors_s6_1():
    """transpose must raise ValueError on wrong number of axes / out-of-bounds."""
    ba = BitArray.from_samples(['00', '11'], num_bits=2).reshape(2)
    with pytest.raises(ValueError):
        ba.transpose(0, 1)
    with pytest.raises(ValueError):
        ba.transpose(5)
    with pytest.raises(ValueError):
        ba.transpose(-5)

def test_qsc_r1_min_num_bytes_exact_s6_2():
    assert _min_num_bytes(0) == 0
    assert _min_num_bytes(1) == 1
    assert _min_num_bytes(7) == 1
    assert _min_num_bytes(8) == 1
    assert _min_num_bytes(9) == 2
    assert _min_num_bytes(16) == 2
    assert _min_num_bytes(17) == 3

def test_qsc_r1_pack_unpack_roundtrip_exact_s6_3():
    arr = np.array([[1, 0, 1, 0, 1], [0, 1, 1, 0, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 1]], dtype=np.uint8)
    packed, num_bits = _pack(arr)
    assert num_bits == 5
    assert packed.shape == (4, 1)
    ba = BitArray(packed, num_bits=5)
    unpacked = _unpack(ba)
    np.testing.assert_array_equal(unpacked, arr)

def test_qsc_r1_pack_padding_exact_s6_4():
    arr = np.array([[1, 0, 1]], dtype=np.uint8)
    packed, num_bits = _pack(arr)
    assert num_bits == 3
    assert packed.shape == (1, 1)
    assert int(packed[0, 0]) == 5

def test_qsc_r1_init_type_and_shape_errors_s6_5():
    with pytest.raises(TypeError):
        BitArray([[1, 2]], num_bits=8)
    with pytest.raises(TypeError):
        BitArray(np.array([[1, 2]], dtype=np.int64), num_bits=8)
    with pytest.raises(ValueError):
        BitArray(np.array([1, 2], dtype=np.uint8), num_bits=8)
    with pytest.raises(ValueError):
        BitArray(np.array([[1, 2]], dtype=np.uint8), num_bits=8)

def test_qsc_r1_repr_exact_s6_6():
    ba = BitArray.from_samples(['00', '11'], num_bits=2)
    assert repr(ba) == 'BitArray(<shape=(), num_shots=2, num_bits=2>)'

def test_qsc_r1_bitwise_ops_exact_s6_7():
    a = BitArray.from_samples(['1010', '0101'], num_bits=4)
    b = BitArray.from_samples(['1100', '0011'], num_bits=4)
    np.testing.assert_array_equal((a & b).to_bool_array(), np.array([[True, False, False, False], [False, False, False, True]]))
    np.testing.assert_array_equal((a | b).to_bool_array(), np.array([[True, True, True, False], [False, True, True, True]]))
    np.testing.assert_array_equal((a ^ b).to_bool_array(), np.array([[False, True, True, False], [False, True, True, False]]))
    np.testing.assert_array_equal((~a).to_bool_array(), np.array([[False, True, False, True], [True, False, True, False]]))

def test_qsc_r1_bitwise_num_bits_mismatch_s6_8():
    a = BitArray.from_samples(['10'], num_bits=2)
    b = BitArray.from_samples(['101'], num_bits=3)
    with pytest.raises(ValueError):
        a & b
    with pytest.raises(ValueError):
        a | b
    with pytest.raises(ValueError):
        a ^ b

def test_qsc_r1_eq_exact_s6_9():
    a = BitArray.from_samples(['1010', '0101'], num_bits=4)
    b = BitArray.from_samples(['1010', '0101'], num_bits=4)
    c = BitArray.from_samples(['1010', '0111'], num_bits=4)
    assert a == b
    assert not a == c
    d = BitArray.from_samples(['1010', '0101'], num_bits=5)
    assert not a == d

def test_qsc_r1_eq_masks_padding_bits_s6_10():
    arr1 = np.array([[5]], dtype=np.uint8)
    arr2 = np.array([[253]], dtype=np.uint8)
    a = BitArray(arr1, num_bits=3)
    b = BitArray(arr2, num_bits=3)
    assert a == b

def test_qsc_r1_getitem_errors_s6_11():
    ba = BitArray.from_samples(['00', '01'], num_bits=2).reshape(2)
    with pytest.raises(IndexError):
        ba[0, 0]
    with pytest.raises(IndexError):
        ba[0, 0, 0]

def test_qsc_r1_bool_array_roundtrip_big_little_s6_12():
    arr = np.array([[True, False, True, False, True], [False, True, False, True, False]])
    ba_big = BitArray.from_bool_array(arr, order='big')
    np.testing.assert_array_equal(ba_big.to_bool_array(order='big'), arr)
    ba_little = BitArray.from_bool_array(arr, order='little')
    np.testing.assert_array_equal(ba_little.to_bool_array(order='little'), arr)
    np.testing.assert_array_equal(ba_little.to_bool_array(order='big'), arr[..., ::-1])

def test_qsc_r1_bool_array_errors_s6_13():
    with pytest.raises(ValueError):
        BitArray.from_bool_array(np.array([True, False]))
    with pytest.raises(ValueError):
        BitArray.from_bool_array(np.array([[True, False]]), order='bad')
    ba = BitArray.from_samples(['00'], num_bits=2)
    with pytest.raises(ValueError):
        ba.to_bool_array(order='bad')

def test_qsc_r1_from_samples_bitstrings_exact_s6_14():
    ba = BitArray.from_samples(['101', '011', '110'], num_bits=3)
    assert ba.num_bits == 3
    assert ba.num_shots == 3
    np.testing.assert_array_equal(ba.to_bool_array(), np.array([[True, False, True], [False, True, True], [True, True, False]]))

def test_qsc_r1_from_samples_hex_exact_s6_15():
    ba = BitArray.from_samples(['0x1', '0x2', '0x3'], num_bits=4)
    assert ba.num_bits == 4
    np.testing.assert_array_equal(ba.to_bool_array(), np.array([[False, False, False, True], [False, False, True, False], [False, False, True, True]]))

def test_qsc_r1_from_samples_ints_infer_num_bits_s6_16():
    ba = BitArray.from_samples([0, 1, 2, 3])
    assert ba.num_bits == 2
    np.testing.assert_array_equal(ba.to_bool_array(), np.array([[False, False], [False, True], [True, False], [True, True]]))

def test_qsc_r1_from_samples_empty_raises_s6_17():
    with pytest.raises(ValueError):
        BitArray.from_samples([])

def test_qsc_r1_from_samples_all_zero_infers_one_bit_s6_18():
    ba = BitArray.from_samples([0, 0, 0])
    assert ba.num_bits == 1
    np.testing.assert_array_equal(ba.to_bool_array(), np.zeros((3, 1), dtype=bool))

def test_qsc_r1_from_counts_singleton_exact_s6_19():
    ba = BitArray.from_counts({'00': 2, '11': 3}, num_bits=2)
    assert ba.num_shots == 5
    assert ba.num_bits == 2
    counts = ba.get_counts()
    assert counts == {'00': 2, '11': 3}

def test_qsc_r1_from_counts_multiple_exact_s6_20():
    ba = BitArray.from_counts([{'00': 1, '11': 1}, {'01': 2}], num_bits=2)
    assert ba.shape == (2,)
    assert ba.num_shots == 2
    assert ba.num_bits == 2
    np.testing.assert_array_equal(ba.to_bool_array(), np.array([[[False, False], [True, True]], [[False, True], [False, True]]]))

def test_qsc_r1_from_counts_empty_raises_s6_21():
    with pytest.raises(ValueError):
        BitArray.from_counts([])

def test_qsc_r1_from_counts_uneven_shots_raises_s6_22():
    with pytest.raises(ValueError):
        BitArray.from_counts([{'00': 1}, {'01': 1, '10': 1}], num_bits=2)

def test_qsc_r1_from_counts_with_Counts_object_s6_23():
    c = Counts({'00': 2, '11': 1})
    ba = BitArray.from_counts(c, num_bits=2)
    assert ba.num_shots == 3
    assert ba.get_counts() == {'00': 2, '11': 1}

def test_qsc_r1_get_counts_exact_s6_24():
    ba = BitArray.from_samples(['00', '00', '11', '01'], num_bits=2)
    assert ba.get_counts() == {'00': 2, '11': 1, '01': 1}
    assert ba.get_int_counts() == {0: 2, 3: 1, 1: 1}
    assert ba.get_bitstrings() == ['00', '00', '11', '01']

def test_qsc_r1_get_counts_with_loc_s6_25():
    ba = BitArray.from_samples(['00', '11', '01', '10'], num_bits=2).reshape(2, 2)
    assert ba.get_counts(0) == {'00': 1, '11': 1}
    assert ba.get_counts(1) == {'01': 1, '10': 1}
    assert ba.get_int_counts(0) == {0: 1, 3: 1}
    assert ba.get_bitstrings(1) == ['01', '10']

def test_qsc_r1_get_counts_masks_padding_s6_26():
    arr = np.array([[253], [2]], dtype=np.uint8)
    ba = BitArray(arr, num_bits=3)
    assert ba.get_int_counts() == {5: 1, 2: 1}
    assert ba.get_counts() == {'101': 1, '010': 1}

def test_qsc_r1_bitcount_exact_s6_27():
    ba = BitArray.from_samples(['0000', '1111', '1010', '0101'], num_bits=4)
    np.testing.assert_array_equal(ba.bitcount(), np.array([0, 4, 2, 2]))

def test_qsc_r1_reshape_errors_s6_28():
    ba = BitArray.from_samples(['00', '01'], num_bits=2)
    with pytest.raises(ValueError):
        ba.reshape(3)

def test_qsc_r1_slice_bits_errors_s6_29():
    ba = BitArray.from_samples(['1010'], num_bits=4)
    with pytest.raises(IndexError):
        ba.slice_bits(4)
    with pytest.raises(IndexError):
        ba.slice_bits(-1)

def test_qsc_r1_slice_shots_exact_s6_30():
    ba = BitArray.from_samples(['00', '01', '10', '11'], num_bits=2)
    s = ba.slice_shots(0)
    assert s.num_shots == 1
    np.testing.assert_array_equal(s.to_bool_array(), np.array([[False, False]]))
    s2 = ba.slice_shots([1, 3])
    assert s2.num_shots == 2
    np.testing.assert_array_equal(s2.to_bool_array(), np.array([[False, True], [True, True]]))

def test_qsc_r1_slice_shots_errors_s6_31():
    ba = BitArray.from_samples(['00', '01'], num_bits=2)
    with pytest.raises(IndexError):
        ba.slice_shots(2)
    with pytest.raises(IndexError):
        ba.slice_shots(-1)

def test_qsc_r1_postselect_exact_s6_32():
    ba = BitArray.from_samples(['00', '01', '10', '11'], num_bits=2)
    out = ba.postselect(0, 1)
    assert out.num_shots == 2
    np.testing.assert_array_equal(out.to_bool_array(), np.array([[False, True], [True, True]]))

def test_qsc_r1_postselect_empty_indices_s6_33():
    ba = BitArray.from_samples(['00', '01'], num_bits=2)
    out = ba.postselect([], [])
    assert out.num_shots == 2

def test_qsc_r1_postselect_contradiction_returns_empty_s6_34():
    ba = BitArray.from_samples(['00', '01'], num_bits=2)
    out = ba.postselect([0, 0], [0, 1])
    assert out.num_shots == 0

def test_qsc_r1_postselect_errors_s6_35():
    ba = BitArray.from_samples(['00', '01'], num_bits=2)
    with pytest.raises(ValueError):
        ba.postselect([0, 1], [1])
    with pytest.raises(IndexError):
        ba.postselect(5, 1)
    with pytest.raises(IndexError):
        ba.postselect(-5, 1)

def test_qsc_r1_expectation_values_exact_s6_36():
    ba = BitArray.from_samples(['00'] * 4 + ['11'] * 4, num_bits=2)
    obs = ObservablesArray.coerce('ZZ')
    ev = ba.expectation_values(obs)
    np.testing.assert_allclose(ev, 1.0, rtol=1e-12, atol=1e-12)
    obs2 = ObservablesArray.coerce('ZI')
    ev2 = ba.expectation_values(obs2)
    np.testing.assert_allclose(ev2, 0.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_concatenate_errors_s6_37():
    a = BitArray.from_samples(['00', '01'], num_bits=2).reshape(2)
    b = BitArray.from_samples(['10', '11'], num_bits=3).reshape(2)
    with pytest.raises(ValueError):
        BitArray.concatenate([a, b], axis=0)
    with pytest.raises(ValueError):
        BitArray.concatenate([], axis=0)
    with pytest.raises(ValueError):
        BitArray.concatenate([a], axis=5)
    z = BitArray.from_samples(['00'], num_bits=2)
    with pytest.raises(ValueError):
        BitArray.concatenate([z], axis=0)

def test_qsc_r1_concatenate_shots_errors_s6_38():
    a = BitArray.from_samples(['00', '01'], num_bits=2).reshape(2)
    b = BitArray.from_samples(['10', '11'], num_bits=3).reshape(2)
    with pytest.raises(ValueError):
        BitArray.concatenate_shots([a, b])
    with pytest.raises(ValueError):
        BitArray.concatenate_shots([])
    c = BitArray.from_samples(['00', '01'], num_bits=2).reshape(1, 2)
    with pytest.raises(ValueError):
        BitArray.concatenate_shots([a, c])

def test_qsc_r1_prepare_broadcastable_errors_s6_39():
    a = BitArray.from_samples(['00'], num_bits=2)
    b = BitArray.from_samples(['101'], num_bits=3)
    with pytest.raises(ValueError):
        a._prepare_broadcastable(b)
    c = BitArray.from_samples(['00', '01', '10'], num_bits=2).reshape(3)
    d = BitArray.from_samples(['00', '01'], num_bits=2).reshape(2)
    with pytest.raises(ValueError):
        c._prepare_broadcastable(d)

def test_qsc_r1_bytes_converters_exact_s6_40():
    data = 10 .to_bytes(1, 'big')
    assert BitArray._bytes_to_bitstring(data, num_bits=4, mask=15) == '1010'
    assert BitArray._bytes_to_int(data, mask=15) == 10
    data2 = 250 .to_bytes(1, 'big')
    assert BitArray._bytes_to_bitstring(data2, num_bits=4, mask=15) == '1010'
    assert BitArray._bytes_to_int(data2, mask=15) == 10

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray, _min_num_bytes, _pack, _unpack

def _make_bit_array_s7(bitstrings, num_bits=None):
    """Build a BitArray from a list of bitstrings (deterministic)."""
    return BitArray.from_samples(bitstrings, num_bits=num_bits)

def test_qsc_r2_concatenate_axis_out_of_bounds_raises_s7_1():
    """concatenate with out-of-bounds axis raises ValueError (L703-704)."""
    a = _make_bit_array_s7(['0000', '0001', '0010', '0011'], num_bits=4).reshape(2, 2)
    b = _make_bit_array_s7(['0100', '0101', '0110', '0111'], num_bits=4).reshape(2, 2)
    with pytest.raises(ValueError, match='out of bounds'):
        BitArray.concatenate([a, b], axis=2)
    with pytest.raises(ValueError, match='out of bounds'):
        BitArray.concatenate([a, b], axis=-1)

def test_qsc_r2_concatenate_empty_raises_s7_2():
    with pytest.raises(ValueError, match='at least one'):
        BitArray.concatenate([])

def test_qsc_r2_concatenate_zero_dim_raises_s7_3():
    ba = _make_bit_array_s7(['0000', '0001'], num_bits=4)
    assert ba.ndim == 0
    with pytest.raises(ValueError, match='Zero-dimensional'):
        BitArray.concatenate([ba, ba])

def test_qsc_r2_concatenate_mismatched_bits_raises_s7_4():
    a = _make_bit_array_s7(['0000', '0001'], num_bits=4).reshape(1, 2)
    b = _make_bit_array_s7(['00000', '00001'], num_bits=5).reshape(1, 2)
    with pytest.raises(ValueError, match='same number of bits'):
        BitArray.concatenate([a, b])

def test_qsc_r2_concatenate_mismatched_shots_raises_s7_5():
    a = _make_bit_array_s7(['0000', '0001'], num_bits=4).reshape(1, 2)
    b = _make_bit_array_s7(['0000', '0001', '0010'], num_bits=4).reshape(1, 3)
    with pytest.raises(ValueError, match='same number of shots'):
        BitArray.concatenate([a, b])

def test_qsc_r2_getitem_slice_shots_axis_raises_s7_6():
    """Slicing along the shots axis raises IndexError (L151-154)."""
    samples = [f'{i:04b}' for i in range(8)]
    ba = _make_bit_array_s7(samples, num_bits=4).reshape(2, 4)
    with pytest.raises(IndexError, match='shots axis'):
        ba[0, 0]

def test_qsc_r2_getitem_slice_bits_axis_raises_s7_7():
    """Slicing along the bits axis raises IndexError (L155-158)."""
    samples = [f'{i:04b}' for i in range(8)]
    ba = _make_bit_array_s7(samples, num_bits=4).reshape(2, 4)
    with pytest.raises(IndexError, match='bits axis'):
        ba[0, 0, 0]

def test_qsc_r2_concatenate_shots_exact_s7_8():
    """concatenate_shots joins along the shots axis with exact check."""
    a = _make_bit_array_s7(['0000', '0001'], num_bits=4)
    b = _make_bit_array_s7(['0010', '0011'], num_bits=4)
    c = BitArray.concatenate_shots([a, b])
    assert c.num_shots == 4
    assert c.num_bits == 4
    assert c.get_bitstrings() == ['0000', '0001', '0010', '0011']

def test_qsc_r2_getitem_consistency_with_slice_shots_s7_9():
    """__getitem__ on logical axes must agree with slice_shots on shots axis."""
    samples = [f'{i:04b}' for i in range(8)]
    ba = _make_bit_array_s7(samples, num_bits=4).reshape(2, 4)
    sub = ba[0]
    assert sub.num_shots == 4
    shot0 = ba.slice_shots(0)
    assert shot0.num_shots == 1
    assert sub.get_bitstrings()[0] == shot0.get_bitstrings()[0]

# === Segment 8 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray, _min_num_bytes, _pack, _unpack

def _make_bit_array_s8(bitstrings, num_bits=None):
    """Build a BitArray from a list of bitstrings (deterministic)."""
    return BitArray.from_samples(bitstrings, num_bits=num_bits)

def test_qsc_r2_transpose_axis_out_of_bounds_raises_s8_1():
    """transpose with out-of-bounds axis raises ValueError."""
    samples = [f'{i:04b}' for i in range(24)]
    ba = _make_bit_array_s8(samples, num_bits=4).reshape(2, 3, 4)
    with pytest.raises(ValueError):
        ba.transpose(0, 1, 3)
    with pytest.raises(ValueError):
        ba.transpose(0, 1, -4)
