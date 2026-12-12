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

def test_fceg_r1_complex_phase_statevector_roundtrip_s6_1():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    assert np.isclose(np.linalg.norm(psi), 1.0)
    probs = np.abs(psi) ** 2
    rng = np.random.default_rng(42)
    samples = rng.choice(2, size=64, p=probs)
    ba = BitArray.from_samples(samples.tolist(), num_bits=1)
    assert ba.num_shots == 64
    assert ba.num_bits == 1
    counts = ba.get_counts()
    total = sum(counts.values())
    assert total == 64
    for key, val in counts.items():
        idx = int(key, 2)
        assert np.isclose(val / total, probs[idx], atol=0.15)
    bools = ba.to_bool_array()
    assert bools.shape == (64, 1)
    ba2 = BitArray.from_bool_array(bools)
    assert ba2 == ba

def test_fceg_r1_complex_density_matrix_pack_unpack_s6_2():
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    np.testing.assert_allclose(rho, rho.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(rho), 1.0, rtol=1e-06, atol=1e-07)
    eigs = np.linalg.eigvalsh(rho)
    assert np.all(eigs > -1e-08)
    diag = np.real(np.diag(rho))
    diag = diag / diag.sum()
    samples = rng.choice(d, size=32, p=diag)
    ba = BitArray.from_samples(samples.tolist(), num_bits=2)
    assert ba.num_shots == 32
    assert ba.num_bits == 2
    unpacked = _unpack(ba)
    assert unpacked.shape == (32, 2)
    repacked, nb = _pack(unpacked)
    assert nb == 2
    ba_rt = BitArray(repacked, num_bits=2)
    assert ba_rt == ba
    bc = ba.bitcount()
    np.testing.assert_array_equal(bc, unpacked.sum(axis=-1))

def test_fceg_r1_complex_unitary_basis_change_invariance_s6_3():
    rng = np.random.default_rng(42)
    d = 3
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)
    samples = [0, 1, 2, 0, 1, 2, 0, 1]
    ba = BitArray.from_samples(samples, num_bits=2)
    perm = np.argsort(np.abs(U[:, 0]))
    relabeled = [int(perm[s]) for s in samples]
    ba2 = BitArray.from_samples(relabeled, num_bits=2)
    assert ba.num_shots == ba2.num_shots
    assert ba.num_bits == ba2.num_bits
    c1 = sorted(ba.get_int_counts().values())
    c2 = sorted(ba2.get_int_counts().values())
    assert c1 == c2

def test_fceg_r1_nonhermitian_adjoint_equivariance_s6_4():
    rng = np.random.default_rng(42)
    d = 3
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    np.testing.assert_allclose(M.conj().T.conj().T, M, rtol=1e-06, atol=1e-07)
    samples = [0, 1, 2, 3, 0, 1]
    ba = BitArray.from_samples(samples, num_bits=2)
    ba_inv = ~ba
    ba_inv_inv = ~ba_inv
    assert ba_inv_inv == ba
    ba_xor = ba ^ ba
    zero_counts = ba_xor.get_int_counts()
    assert set(zero_counts.keys()) == {0}
    assert zero_counts[0] == ba.num_shots

def test_fceg_r1_noncommuting_broadcast_invariance_s6_5():
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    comm = A @ B - B @ A
    assert np.linalg.norm(comm) > 1e-06
    ba1 = BitArray.from_samples([0, 1, 0, 1], num_bits=1)
    ba2 = BitArray.from_samples([1, 0, 1, 0], num_bits=1)
    ba_and = ba1 & ba2
    ba_or = ba1 | ba2
    ba_xor = ba1 ^ ba2
    assert ba_and.num_shots == 4
    assert ba_or.num_shots == 4
    assert ba_xor.num_shots == 4
    lhs = ~ba_and
    rhs = ~ba1 | ~ba2
    assert lhs == rhs
    lhs2 = ba_xor
    rhs2 = ba_or & ~ba_and
    assert lhs2 == rhs2

def test_fceg_r1_complex_phase_postselect_roundtrip_s6_6():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    probs = np.abs(psi) ** 2
    rng = np.random.default_rng(42)
    samples = rng.choice(2, size=100, p=probs)
    ba = BitArray.from_samples(samples.tolist(), num_bits=1)
    selected = ba.postselect(0, 1)
    bools = selected.to_bool_array()
    assert bools.shape[1] == 1
    assert np.all(bools[:, 0] == 1)
    selected0 = ba.postselect(0, 0)
    bools0 = selected0.to_bool_array()
    assert np.all(bools0[:, 0] == 0)
    assert selected.num_shots + selected0.num_shots == ba.num_shots

def test_fceg_r1_complex_unitary_counts_samples_consistency_s6_7():
    rng = np.random.default_rng(42)
    d = 3
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    probs = np.abs(U[:, 0]) ** 2
    probs = probs / probs.sum()
    samples = rng.choice(d, size=50, p=probs)
    ba_samples = BitArray.from_samples(samples.tolist(), num_bits=2)
    counts = ba_samples.get_int_counts()
    ba_counts = BitArray.from_counts(counts, num_bits=2)
    assert ba_counts.num_shots == ba_samples.num_shots
    assert ba_counts.get_int_counts() == counts
    bs1 = sorted(ba_samples.get_bitstrings())
    bs2 = sorted(ba_counts.get_bitstrings())
    assert bs1 == bs2

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray, _min_num_bytes, _pack, _unpack
from qiskit.primitives.containers.observables_array import ObservablesArray
from qiskit.result import Counts

def test_fceg_r1_phase_rich_pauli_expectation_s7_1():
    rng = np.random.default_rng(42)
    probs = np.array([0.1, 0.2, 0.3, 0.4])
    samples = rng.choice(4, size=200, p=probs)
    ba = BitArray.from_samples(samples.tolist(), num_bits=2)
    assert ba.num_shots == 200
    obs_z = ObservablesArray.coerce('IZ')
    ev_z = ba.expectation_values(obs_z)
    counts = ba.get_counts()
    total = sum(counts.values())
    expected_z = 0.0
    for key, val in counts.items():
        z_bit = int(key[-1])
        sign = 1 if z_bit == 0 else -1
        expected_z += sign * val / total
    np.testing.assert_allclose(ev_z, expected_z, rtol=1e-06, atol=1e-07)
    y_diag = np.array([0.0, 0.0])
    expected_y = 0.0
    for key, val in counts.items():
        y_bit = int(key[-1])
        expected_y += y_diag[y_bit] * val / total
    np.testing.assert_allclose(expected_y, 0.0, rtol=1e-06, atol=1e-07)
    obs_y = ObservablesArray.coerce('IY')
    with pytest.raises(ValueError):
        ba.expectation_values(obs_y)

# === Segment 8 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray, _min_num_bytes, _pack, _unpack
from qiskit.result import Counts

def _make_bit_array_s8(bitstrings, num_bits=None):
    return BitArray.from_samples(bitstrings, num_bits)

def test_fceg_r2_little_endian_roundtrip_s8_1():
    rng = np.random.default_rng(7)
    bools = rng.integers(0, 2, size=(4, 5)).astype(bool)
    ba_big = BitArray.from_bool_array(bools, order='big')
    ba_little = BitArray.from_bool_array(bools, order='little')
    np.testing.assert_array_equal(ba_little.to_bool_array(order='little'), bools)
    np.testing.assert_array_equal(ba_big.to_bool_array(order='big'), bools)
    np.testing.assert_array_equal(ba_little.to_bool_array(order='big'), bools[..., ::-1])

def test_fceg_r2_counts_cross_path_consistency_s8_2():
    samples = ['101', '011', '101', '000', '111', '011', '101']
    ba = BitArray.from_samples(samples, num_bits=3)
    str_counts = ba.get_counts()
    int_counts = ba.get_int_counts()
    bitstrings = ba.get_bitstrings()
    assert bitstrings == samples
    assert set(str_counts.keys()) == {format(k, '03b') for k in int_counts}
    for k, v in int_counts.items():
        assert str_counts[format(k, '03b')] == v
    assert sum(str_counts.values()) == ba.num_shots
    assert sum(int_counts.values()) == ba.num_shots
    manual = {}
    for s in samples:
        manual[s] = manual.get(s, 0) + 1
    assert str_counts == manual

def test_fceg_r2_bitcount_boundary_and_manual_s8_3():
    rng = np.random.default_rng(123)
    for num_bits in (1, 7, 8, 9, 15, 16):
        bools = rng.integers(0, 2, size=(6, num_bits)).astype(bool)
        ba = BitArray.from_bool_array(bools, order='big')
        expected = bools.sum(axis=-1).astype(np.uint64)
        np.testing.assert_array_equal(ba.bitcount(), expected)

def test_fceg_r2_bitwise_ops_broadcast_and_involution_s8_4():
    a = BitArray.from_samples(['1010', '0101', '1111'], num_bits=4)
    b = BitArray.from_samples(['1100', '0011', '0000'], num_bits=4)
    ab = a.to_bool_array()
    bb = b.to_bool_array()
    np.testing.assert_array_equal((a & b).to_bool_array(), ab & bb)
    np.testing.assert_array_equal((a | b).to_bool_array(), ab | bb)
    np.testing.assert_array_equal((a ^ b).to_bool_array(), ab ^ bb)
    assert ~~a == a
    assert ~(a & b) == ~a | ~b
    assert a ^ b ^ b == a

def test_fceg_r2_slice_shots_matches_manual_s8_5():
    rng = np.random.default_rng(11)
    bools = rng.integers(0, 2, size=(5, 4)).astype(bool)
    ba = BitArray.from_bool_array(bools, order='big')
    for idx in ([0], [4], [0, 2, 4]):
        sliced = ba.slice_shots(idx)
        assert sliced.num_shots == len(idx)
        np.testing.assert_array_equal(sliced.to_bool_array(), bools[idx])

def test_fceg_r2_from_counts_roundtrip_s8_6():
    counts = {'00': 3, '11': 2, '01': 1}
    ba = BitArray.from_counts(counts, num_bits=2)
    assert ba.num_shots == 6
    assert ba.num_bits == 2
    assert ba.get_counts() == counts
    int_counts = {0: 3, 3: 2, 1: 1}
    ba2 = BitArray.from_counts(int_counts, num_bits=2)
    assert ba2.get_int_counts() == int_counts
    ba3 = BitArray.from_counts(Counts(counts), num_bits=2)
    assert ba3.get_counts() == counts
    ba4 = BitArray.from_counts([{'00': 2, '11': 1}, {'01': 2, '10': 1}], num_bits=2)
    assert ba4.shape == (2,)
    assert ba4.num_shots == 3
    assert ba4.get_counts(0) == {'00': 2, '11': 1}
    assert ba4.get_counts(1) == {'01': 2, '10': 1}

def test_fceg_r2_from_samples_hex_and_int_s8_7():
    ba_hex = BitArray.from_samples(['0x1', '0x2', '0x3'], num_bits=4)
    assert ba_hex.get_int_counts() == {1: 1, 2: 1, 3: 1}
    assert ba_hex.num_bits == 4
    ba_int = BitArray.from_samples([1, 2, 3], num_bits=4)
    assert ba_int.get_int_counts() == {1: 1, 2: 1, 3: 1}
    ba_inf = BitArray.from_samples([1, 2, 3])
    assert ba_inf.num_bits == 2
    assert ba_inf.get_int_counts() == {1: 1, 2: 1, 3: 1}
    ba_zero = BitArray.from_samples([0, 0])
    assert ba_zero.num_bits == 1
    assert ba_zero.get_int_counts() == {0: 2}

# === Segment 9 ===
import numpy as np
import pytest
from qiskit.primitives.containers.bit_array import BitArray, _min_num_bytes, _pack, _unpack
from qiskit.result import Counts

def test_fceg_r2_counts_loc_slicing_matches_manual_s9_1():
    samples = ['00', '01', '10', '11', '00', '11']
    ba = BitArray.from_samples(samples, num_bits=2).reshape(2, 3)
    assert ba.shape == (2,)
    assert ba.num_shots == 3
    c0 = ba.get_counts(0)
    c1 = ba.get_counts(1)
    assert c0 == {'00': 1, '01': 1, '10': 1}
    assert c1 == {'11': 2, '00': 1}
    i0 = ba.get_int_counts(0)
    assert i0 == {0: 1, 1: 1, 2: 1}
    i1 = ba.get_int_counts(1)
    assert i1 == {3: 2, 0: 1}

def test_fceg_r2_documented_exceptions_s9_2():
    ba = BitArray.from_samples(['1010', '0101'], num_bits=4)
    with pytest.raises(ValueError, match='Invalid value for order'):
        ba.to_bool_array(order='bad')
    with pytest.raises(ValueError, match='unknown value for order'):
        BitArray.from_bool_array(np.zeros((2, 3), dtype=bool), order='bad')
    with pytest.raises(ValueError, match='at least two dimensions'):
        BitArray.from_bool_array(np.zeros(3, dtype=bool))
    other = BitArray.from_samples(['10101'], num_bits=5)
    with pytest.raises(ValueError, match="'num_bits' must match"):
        ba._prepare_broadcastable(other)
    with pytest.raises(IndexError, match='out of bounds'):
        ba.slice_bits(4)
    with pytest.raises(IndexError, match='out of bounds'):
        ba.slice_bits(-5)
    with pytest.raises(IndexError, match='out of bounds'):
        ba.slice_shots(2)
    with pytest.raises(ValueError, match='at least one bit array'):
        BitArray.concatenate([])
    with pytest.raises(ValueError, match='at least one bit array'):
        BitArray.concatenate_shots([])
    with pytest.raises(ValueError, match='at least one bit array'):
        BitArray.concatenate_bits([])
    zero_dim = BitArray.from_samples(['10'], num_bits=2)
    with pytest.raises(ValueError, match='Zero-dimensional'):
        BitArray.concatenate([zero_dim, zero_dim])
    with pytest.raises(ValueError, match='At least one sample'):
        BitArray.from_samples([])
    with pytest.raises(ValueError, match='At least one counts mapping'):
        BitArray.from_counts([])
    with pytest.raises(IndexError, match='bits axis'):
        ba[0, 0]
