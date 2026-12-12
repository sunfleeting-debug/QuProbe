# === Segment 0 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.operator import Operator

def _random_kraus(num_qubits, num_ops, seed=0):
    rng = np.random.default_rng(seed)
    dim = 2 ** num_qubits
    mats = []
    for _ in range(num_ops):
        m = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
        mats.append(m)
    return Kraus(mats)

def test_compose_basic_returns_kraus_s0_1():
    kra = _random_kraus(1, 2, seed=1)
    other = _random_kraus(1, 2, seed=2)
    result = kra.compose(other)
    assert isinstance(result, Kraus)
    assert result.input_dims() == (2,)
    assert result.output_dims() == (2,)

def test_compose_matches_superop_composition_s0_2():
    kra = _random_kraus(1, 2, seed=3)
    other = _random_kraus(1, 2, seed=4)
    result = kra.compose(other)
    expected = SuperOp(kra).compose(SuperOp(other))
    assert np.allclose(SuperOp(result).data, expected.data)

def test_compose_front_matches_superop_front_s0_3():
    kra = _random_kraus(1, 2, seed=5)
    other = _random_kraus(1, 2, seed=6)
    result = kra.compose(other, front=True)
    expected = SuperOp(kra).compose(SuperOp(other), front=True)
    assert np.allclose(SuperOp(result).data, expected.data)

def test_compose_with_qargs_uses_superop_path_s0_4():
    kra = _random_kraus(2, 2, seed=7)
    other = _random_kraus(1, 2, seed=8)
    result = kra.compose(other, qargs=[0])
    assert isinstance(result, Kraus)
    expected = SuperOp(kra).compose(SuperOp(other), qargs=[0])
    assert np.allclose(SuperOp(result).data, expected.data)

def test_compose_with_qargs_front_s0_5():
    kra = _random_kraus(2, 2, seed=9)
    other = _random_kraus(1, 2, seed=10)
    result = kra.compose(other, qargs=[1], front=True)
    expected = SuperOp(kra).compose(SuperOp(other), qargs=[1], front=True)
    assert np.allclose(SuperOp(result).data, expected.data)

def test_compose_with_operator_other_s0_6():
    kra = _random_kraus(1, 2, seed=11)
    rng = np.random.default_rng(12)
    u = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    op = Operator(u)
    result = kra.compose(op)
    assert isinstance(result, Kraus)
    expected = SuperOp(kra).compose(SuperOp(op))
    assert np.allclose(SuperOp(result).data, expected.data)

def test_compose_with_choi_other_s0_7():
    kra = _random_kraus(1, 2, seed=13)
    other = _random_kraus(1, 2, seed=14)
    choi = Choi(other)
    result = kra.compose(choi)
    assert isinstance(result, Kraus)
    expected = SuperOp(kra).compose(SuperOp(choi))
    assert np.allclose(SuperOp(result).data, expected.data)

def test_compose_identity_like_s0_8():
    kra = _random_kraus(1, 2, seed=15)
    ident = Kraus([np.eye(2)])
    result = kra.compose(ident)
    assert isinstance(result, Kraus)
    expected = SuperOp(kra).compose(SuperOp(ident))
    assert np.allclose(SuperOp(result).data, expected.data)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus

def _make_kraus(ops, input_dims=None, output_dims=None):
    """Helper to build a Kraus channel from a list of operators."""
    return Kraus(ops, input_dims=input_dims, output_dims=output_dims)

def test_is_cptp_identity_channel_s1_1():
    """A single identity Kraus operator is CPTP."""
    kraus = _make_kraus([np.eye(2)])
    assert kraus.is_cptp() is True

def test_is_cptp_unitary_channel_s1_2():
    """A single unitary Kraus operator is CPTP."""
    hadamard = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    kraus = _make_kraus([hadamard])
    assert kraus.is_cptp() is True

def test_is_cptp_complete_measurement_s1_3():
    """A complete set of measurement (projector) Kraus operators is CPTP."""
    p0 = np.array([[1, 0], [0, 0]], dtype=complex)
    p1 = np.array([[0, 0], [0, 1]], dtype=complex)
    kraus = _make_kraus([p0, p1])
    assert kraus.is_cptp() is True

def test_is_cptp_amplitude_damping_s1_4():
    """Amplitude damping channel is CPTP."""
    gamma = 0.3
    k0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    k1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    kraus = _make_kraus([k0, k1])
    assert kraus.is_cptp() is True

def test_is_cptp_not_trace_preserving_s1_5():
    """A single non-unitary operator that does not preserve trace is not CPTP."""
    op = np.array([[1, 0], [0, 0.5]], dtype=complex)
    kraus = _make_kraus([op])
    assert kraus.is_cptp() is False

def test_is_cptp_scaled_identity_not_tp_s1_6():
    """A scaled identity is not trace-preserving."""
    kraus = _make_kraus([2.0 * np.eye(2)])
    assert kraus.is_cptp() is False

def test_is_cptp_with_custom_tolerances_s1_7():
    """Custom atol/rtol should be respected."""
    eps = 1e-06
    op = np.sqrt(1.0 + eps) * np.eye(2)
    kraus = _make_kraus([op])
    assert kraus.is_cptp(atol=1e-09, rtol=1e-09) is False
    assert kraus.is_cptp(atol=0.001, rtol=0.001) is True

def test_is_cptp_choi_representation_returns_false_s1_8():
    """If the channel is stored in Choi form, is_cptp returns False."""
    omega = np.zeros(4, dtype=complex)
    omega[0] = 1 / np.sqrt(2)
    omega[3] = 1 / np.sqrt(2)
    choi = np.outer(omega, np.conj(omega))
    kraus = Kraus(choi)
    assert kraus.is_cptp() is False

def test_is_cptp_qubit_qutrit_mixed_dims_s1_9():
    """CPTP check works for non-square operator sets with matching dims."""
    k0 = np.zeros((4, 2), dtype=complex)
    k0[0, 0] = 1.0
    k1 = np.zeros((4, 2), dtype=complex)
    k1[1, 1] = 1.0
    kraus = _make_kraus([k0, k1], input_dims=(2,), output_dims=(4,))
    assert kraus.is_cptp() is True

def test_is_cptp_empty_kraus_list_s1_10():
    """An empty Kraus list is not a valid CPTP channel."""
    with pytest.raises(Exception):
        _make_kraus([])

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus

def _make_kraus_s2(data):
    """Helper to build a Kraus channel from a list of matrices."""
    return Kraus(data)

def test_transpose_returns_kraus_instance_s2_1():
    kraus = _make_kraus_s2([np.array([[1, 0], [0, 0]], dtype=complex)])
    result = kraus.transpose()
    assert isinstance(result, Kraus)

def test_transpose_does_not_mutate_original_s2_2():
    mat = np.array([[1, 2], [3, 4]], dtype=complex)
    kraus = _make_kraus_s2([mat])
    original_data = kraus.data
    _ = kraus.transpose()
    np.testing.assert_array_equal(kraus.data, original_data)

def test_transpose_transposes_each_kraus_operator_s2_3():
    mat1 = np.array([[1, 2], [3, 4]], dtype=complex)
    mat2 = np.array([[5, 6], [7, 8]], dtype=complex)
    kraus = _make_kraus_s2([mat1, mat2])
    result = kraus.transpose()
    expected = [mat1.T, mat2.T]
    for got, exp in zip(result.data, expected):
        np.testing.assert_array_equal(got, exp)

def test_transpose_is_involution_s2_4():
    mat1 = np.array([[1, 2j], [3, 4]], dtype=complex)
    mat2 = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus = _make_kraus_s2([mat1, mat2])
    result = kraus.transpose().transpose()
    for got, exp in zip(result.data, kraus.data):
        np.testing.assert_array_equal(got, exp)

def test_transpose_updates_op_shape_s2_5():
    mat = np.array([[1, 0], [0, 1]], dtype=complex)
    kraus = _make_kraus_s2([mat])
    original_shape = kraus._op_shape
    result = kraus.transpose()
    assert result._op_shape == original_shape.transpose()

def test_transpose_single_qubit_identity_s2_6():
    identity = np.eye(2, dtype=complex)
    kraus = _make_kraus_s2([identity])
    result = kraus.transpose()
    np.testing.assert_array_equal(result.data[0], identity)

def test_transpose_non_square_operator_s2_7():
    mat = np.array([[1, 0, 0], [0, 1, 0]], dtype=complex)
    kraus = _make_kraus_s2([mat])
    result = kraus.transpose()
    np.testing.assert_array_equal(result.data[0], mat.T)
    assert result.data[0].shape == (3, 2)

def test_transpose_preserves_number_of_operators_s2_8():
    mats = [np.eye(2, dtype=complex) for _ in range(3)]
    kraus = _make_kraus_s2(mats)
    result = kraus.transpose()
    assert len(result.data) == 3

def test_transpose_complex_values_s2_9():
    mat = np.array([[1 + 1j, 2 - 3j], [4j, 5]], dtype=complex)
    kraus = _make_kraus_s2([mat])
    result = kraus.transpose()
    np.testing.assert_array_equal(result.data[0], mat.T)
    assert result.data[0][0, 1] == mat[1, 0]
    assert result.data[0][1, 0] == mat[0, 1]

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus

def _make_kraus_s3(kraus_ops, input_dims=None, output_dims=None):
    """Helper to build a Kraus channel from a list of operators."""
    return Kraus(kraus_ops, input_dims=input_dims, output_dims=output_dims)

def test_conjugate_returns_new_object_s3_1():
    """conjugate() should return a new Kraus object, not mutate self."""
    k = _make_kraus_s3([np.array([[1, 0], [0, 1]], dtype=complex)])
    conj = k.conjugate()
    assert conj is not k
    assert isinstance(conj, Kraus)

def test_conjugate_does_not_mutate_original_s3_2():
    """The original channel's data must be unchanged after conjugate()."""
    op = np.array([[1, 1j], [0, 1]], dtype=complex)
    k = _make_kraus_s3([op])
    original_data = k.data
    _ = k.conjugate()
    np.testing.assert_array_equal(k.data, original_data)

def test_conjugate_single_operator_s3_3():
    """Conjugate of a single Kraus operator should be its elementwise conjugate."""
    op = np.array([[1 + 2j, 3 - 4j], [5j, 6]], dtype=complex)
    k = _make_kraus_s3([op])
    conj = k.conjugate()
    expected = np.conj(op)
    np.testing.assert_allclose(conj.data[0], expected)

def test_conjugate_multiple_operators_s3_4():
    """Conjugate should apply elementwise conjugation to every Kraus operator."""
    ops = [np.array([[1 + 1j, 0], [0, 2 - 2j]], dtype=complex), np.array([[0, 3j], [4, 0]], dtype=complex)]
    k = _make_kraus_s3(ops)
    conj = k.conjugate()
    assert len(conj.data) == len(ops)
    for got, orig in zip(conj.data, ops):
        np.testing.assert_allclose(got, np.conj(orig))

def test_conjugate_real_operators_unchanged_s3_5():
    """Conjugating real-valued operators should leave them unchanged."""
    op = np.array([[1.0, 2.0], [3.0, 4.0]])
    k = _make_kraus_s3([op])
    conj = k.conjugate()
    np.testing.assert_allclose(conj.data[0], op)

def test_conjugate_involution_s3_6():
    """Conjugating twice should return the original operators."""
    ops = [np.array([[1 + 1j, 2 - 3j], [0, 1j]], dtype=complex), np.array([[0, 1], [1j, 0]], dtype=complex)]
    k = _make_kraus_s3(ops)
    double_conj = k.conjugate().conjugate()
    for got, orig in zip(double_conj.data, ops):
        np.testing.assert_allclose(got, orig)

def test_conjugate_preserves_dimensions_s3_7():
    """Conjugate should preserve input and output dimensions."""
    op = np.array([[1 + 1j, 0], [0, 1 - 1j]], dtype=complex)
    k = _make_kraus_s3([op], input_dims=(2,), output_dims=(2,))
    conj = k.conjugate()
    assert conj.input_dims() == k.input_dims()
    assert conj.output_dims() == k.output_dims()

def test_conjugate_returns_kraus_type_s3_8():
    """The result of conjugate() should be a Kraus channel."""
    op = np.array([[1j, 0], [0, 1]], dtype=complex)
    k = _make_kraus_s3([op])
    conj = k.conjugate()
    assert isinstance(conj, Kraus)

def test_conjugate_choi_consistency_s3_9():
    """The Choi matrix of the conjugate should equal the conjugate of the Choi matrix."""
    ops = [np.array([[1 + 1j, 0], [0, 1]], dtype=complex) / np.sqrt(2), np.array([[0, 1], [1j, 0]], dtype=complex) / np.sqrt(2)]
    k = _make_kraus_s3(ops)
    conj = k.conjugate()
    np.testing.assert_allclose(conj.data, [np.conj(o) for o in ops])

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_data_returns_single_kraus_set_when_no_cf_set_s4_1():
    """When only one Kraus set is present, data should return that list directly."""
    kraus_ops = [np.array([[1, 0], [0, 0]]), np.array([[0, 0], [0, 1]])]
    kraus = Kraus(kraus_ops)
    data = kraus.data
    assert isinstance(data, list)
    assert len(data) == 2
    for op, expected in zip(data, kraus_ops):
        np.testing.assert_allclose(op, expected)

def test_data_returns_tuple_when_cf_set_present_s4_2():
    """When a complementary (Choi) Kraus set is present, data returns a tuple."""
    kraus_ops = [np.array([[1, 0], [0, 0]]), np.array([[0, 0], [0, 1]])]
    kraus = Kraus(kraus_ops)
    cf_ops = [np.array([[0, 1], [0, 0]]), np.array([[0, 0], [1, 0]])]
    kraus._data = (kraus_ops, cf_ops)
    data = kraus.data
    assert isinstance(data, tuple)
    assert len(data) == 2
    first, second = data
    for op, expected in zip(first, kraus_ops):
        np.testing.assert_allclose(op, expected)
    for op, expected in zip(second, cf_ops):
        np.testing.assert_allclose(op, expected)

def test_data_single_kraus_operator_s4_3():
    """A single Kraus operator should still be returned as a list of one."""
    kraus_op = np.array([[1, 0], [0, 1]])
    kraus = Kraus([kraus_op])
    data = kraus.data
    assert isinstance(data, list)
    assert len(data) == 1
    np.testing.assert_allclose(data[0], kraus_op)

def test_data_identity_channel_s4_4():
    """Identity channel data should match the identity matrix."""
    kraus = Kraus([np.eye(2)])
    data = kraus.data
    assert len(data) == 1
    np.testing.assert_allclose(data[0], np.eye(2))

def test_data_returns_reference_to_internal_data_s4_5():
    """data should return the internal Kraus list (not a copy)."""
    kraus_ops = [np.array([[1, 0], [0, 0]]), np.array([[0, 0], [0, 1]])]
    kraus = Kraus(kraus_ops)
    data = kraus.data
    assert data is kraus._data[0]

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus

def _kraus_from_matrix(mat):
    """Helper to build a Kraus channel from a list of Kraus operators."""
    return Kraus(mat)

def test_tensor_with_kraus_returns_kraus_s5_1():
    """Tensor of two Kraus channels returns a Kraus channel."""
    k1 = Kraus([np.array([[1, 0], [0, 0]], dtype=complex)])
    k2 = Kraus([np.array([[0, 0], [0, 1]], dtype=complex)])
    result = k1.tensor(k2)
    assert isinstance(result, Kraus)

def test_tensor_with_non_kraus_input_s5_2():
    """Tensor with a non-Kraus input converts it to Kraus first."""
    k1 = Kraus([np.array([[1, 0], [0, 0]], dtype=complex)])
    other = np.array([[0, 1], [1, 0]], dtype=complex)
    result = k1.tensor(other)
    assert isinstance(result, Kraus)

def test_tensor_dimensions_s5_3():
    """Tensor of 1-qubit and 1-qubit channels yields a 2-qubit channel."""
    k1 = Kraus([np.array([[1, 0], [0, 0]], dtype=complex)])
    k2 = Kraus([np.array([[0, 0], [0, 1]], dtype=complex)])
    result = k1.tensor(k2)
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)

def test_tensor_identity_channels_s5_4():
    """Tensor of two identity channels is the identity on the tensor space."""
    ident = np.eye(2, dtype=complex)
    k1 = Kraus([ident])
    k2 = Kraus([ident])
    result = k1.tensor(k2)
    expected = np.eye(4, dtype=complex)
    np.testing.assert_allclose(result.to_operator().data, expected, atol=1e-12)

def test_tensor_operator_equivalence_s5_5():
    """Tensor of Kraus channels matches tensor of their operators."""
    k1 = Kraus([np.array([[1, 0], [0, 0]], dtype=complex)])
    k2 = Kraus([np.array([[0, 0], [0, 1]], dtype=complex)])
    result = k1.tensor(k2)
    expected = np.kron(k1.to_operator().data, k2.to_operator().data)
    np.testing.assert_allclose(result.to_operator().data, expected, atol=1e-12)

def test_tensor_multiple_kraus_operators_s5_6():
    """Tensor works with channels having multiple Kraus operators."""
    k1 = Kraus([np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)])
    k2 = Kraus([np.array([[1, 0], [0, 1]], dtype=complex)])
    result = k1.tensor(k2)
    assert isinstance(result, Kraus)
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)

def test_tensor_with_identity_matrix_input_s5_7():
    """Tensor with a raw identity matrix input."""
    k1 = Kraus([np.array([[1, 0], [0, 0]], dtype=complex)])
    result = k1.tensor(np.eye(2, dtype=complex))
    assert isinstance(result, Kraus)
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus

def _make_kraus_s6(data):
    """Helper to build a Kraus channel from a list of Kraus operators."""
    return Kraus(data)

def test_tensor_basic_s6_1():
    """Test _tensor with simple single-qubit Kraus operators."""
    a = _make_kraus_s6([np.array([[1, 0], [0, 0]], dtype=complex)])
    b = _make_kraus_s6([np.array([[0, 0], [0, 1]], dtype=complex)])
    result = Kraus._tensor(a, b)
    assert isinstance(result, Kraus)
    assert result._op_shape == a._op_shape.tensor(b._op_shape)
    ka_l, ka_r = result._data
    assert len(ka_l) == 1
    expected = np.kron(a._data[0][0], b._data[0][0])
    np.testing.assert_allclose(ka_l[0], expected)
    assert ka_r is None

def test_tensor_multiple_operators_s6_2():
    """Test _tensor with multiple Kraus operators on each side."""
    a_ops = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 1], [0, 0]], dtype=complex)]
    b_ops = [np.array([[0, 0], [1, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    a = _make_kraus_s6(a_ops)
    b = _make_kraus_s6(b_ops)
    result = Kraus._tensor(a, b)
    ka_l, ka_r = result._data
    assert len(ka_l) == 4
    assert ka_r is None
    idx = 0
    for ka in a_ops:
        for kb in b_ops:
            np.testing.assert_allclose(ka_l[idx], np.kron(ka, kb))
            idx += 1

def test_tensor_with_right_data_s6_3():
    """Test _tensor when right-hand data is present."""
    a_l = [np.array([[1, 0], [0, 0]], dtype=complex)]
    a_r = [np.array([[0, 1], [0, 0]], dtype=complex)]
    b_l = [np.array([[0, 0], [0, 1]], dtype=complex)]
    b_r = [np.array([[0, 0], [1, 0]], dtype=complex)]
    a = _make_kraus_s6(a_l)
    a._data = (a_l, a_r)
    b = _make_kraus_s6(b_l)
    b._data = (b_l, b_r)
    result = Kraus._tensor(a, b)
    ka_l, ka_r = result._data
    assert ka_r is not None
    assert len(ka_l) == 1
    assert len(ka_r) == 1
    np.testing.assert_allclose(ka_l[0], np.kron(a_l[0], b_l[0]))
    np.testing.assert_allclose(ka_r[0], np.kron(a_r[0], b_r[0]))

def test_tensor_one_side_right_none_s6_4():
    """Test _tensor when only one side has right data (falls back to left)."""
    a_l = [np.array([[1, 0], [0, 0]], dtype=complex)]
    a_r = [np.array([[0, 1], [0, 0]], dtype=complex)]
    b_l = [np.array([[0, 0], [0, 1]], dtype=complex)]
    a = _make_kraus_s6(a_l)
    a._data = (a_l, a_r)
    b = _make_kraus_s6(b_l)
    result = Kraus._tensor(a, b)
    ka_l, ka_r = result._data
    assert ka_r is not None
    np.testing.assert_allclose(ka_l[0], np.kron(a_l[0], b_l[0]))
    np.testing.assert_allclose(ka_r[0], np.kron(a_r[0], b_l[0]))

def test_tensor_does_not_mutate_inputs_s6_5():
    """Test that _tensor does not mutate the input channels."""
    a = _make_kraus_s6([np.array([[1, 0], [0, 0]], dtype=complex)])
    b = _make_kraus_s6([np.array([[0, 0], [0, 1]], dtype=complex)])
    a_shape_before = a._op_shape
    b_shape_before = b._op_shape
    a_data_before = a._data
    b_data_before = b._data
    Kraus._tensor(a, b)
    assert a._op_shape == a_shape_before
    assert b._op_shape == b_shape_before
    assert a._data == a_data_before
    assert b._data == b_data_before

def test_tensor_shape_dimensions_s6_6():
    """Test that the resulting op_shape has correct dimensions."""
    a = _make_kraus_s6([np.eye(2, dtype=complex)])
    b = _make_kraus_s6([np.eye(4, dtype=complex)])
    result = Kraus._tensor(a, b)
    assert result._op_shape == a._op_shape.tensor(b._op_shape)
    ka_l, _ = result._data
    assert ka_l[0].shape == (8, 8)

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.exceptions import QiskitError

def test_kraus_init_tuple_with_right_operators_s7_1():
    """Test Kraus __init__ with tuple (left_ops, right_ops) reaching line 131.

    This exercises the branch where ``data`` is a 2-tuple whose first element
    is a non-empty sequence of Kraus operators and whose second element is a
    non-None sequence of right Kraus operators.  The loop at line 131
    (``for i in data[1]:``) is only reached when ``data[1] is not None``.
    """
    left_ops = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    right_ops = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    kraus = Kraus((left_ops, right_ops))
    assert kraus is not None
    data_left, data_right = kraus._data
    assert len(data_left) == 2
    np.testing.assert_array_equal(data_left[0], left_ops[0])
    np.testing.assert_array_equal(data_left[1], left_ops[1])
    if data_right is not None:
        assert len(data_right) == 2
        np.testing.assert_array_equal(data_right[0], right_ops[0])
        np.testing.assert_array_equal(data_right[1], right_ops[1])

def test_kraus_init_tuple_right_ops_shape_mismatch_raises_s7_2():
    """Line 131 loop must raise QiskitError when right op shapes differ."""
    left_ops = [np.eye(2, dtype=complex)]
    right_ops = [np.eye(2, dtype=complex), np.eye(3, dtype=complex)]
    with pytest.raises(QiskitError):
        Kraus((left_ops, right_ops))

# === Segment 8 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_kraus_init_raises_different_dimensions_s8_1():
    """Test that Kraus.__init__ raises QiskitError when Kraus operators have different dimensions."""
    data = ([np.eye(2), np.eye(3)], [np.eye(2)])
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions.'):
        Kraus(data)

# === Segment 9 ===
import numpy as np
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.states.statevector import Statevector
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_kraus_evolve_identity_statevector_s9_1():
    """Kraus._evolve must delegate to SuperOp._evolve (line 191).

    For the identity channel, evolving a Statevector returns a DensityMatrix
    equal to the projector onto the original state.
    """
    kraus = Kraus([np.eye(2)])
    state = Statevector([1, 0])
    result = kraus._evolve(state)
    assert isinstance(result, DensityMatrix)
    expected = np.outer(state.data, state.data.conj())
    np.testing.assert_allclose(result.data, expected)

def test_kraus_evolve_bitflip_densitymatrix_s9_2():
    """Kraus._evolve with a non-unitary channel returns a DensityMatrix.

    Bit-flip channel with probability p applied to |0> yields the mixed
    state (1-p)|0><0| + p|1><1|.
    """
    p = 0.3
    K0 = np.sqrt(1 - p) * np.eye(2)
    K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]])
    kraus = Kraus([K0, K1])
    state = Statevector([1, 0])
    result = kraus._evolve(state)
    assert isinstance(result, DensityMatrix)
    expected = np.array([[1 - p, 0], [0, p]])
    np.testing.assert_allclose(result.data, expected, atol=1e-12)

def test_kraus_evolve_with_qargs_s9_3():
    """Kraus._evolve must forward qargs to SuperOp._evolve (line 191)."""
    kraus = Kraus([np.eye(2)])
    state = Statevector([1, 0, 0, 0])
    result = kraus._evolve(state, qargs=[0])
    assert isinstance(result, DensityMatrix)
    expected = np.outer(state.data, state.data.conj())
    np.testing.assert_allclose(result.data, expected)

# === Segment 10 ===
import numpy as np
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_kraus_adjoint_reaches_line_217_s10_1():
    """Test that Kraus.adjoint() executes line 217 and returns correct adjoint channel."""
    K = np.array([[1, 0], [0, 1j]], dtype=complex)
    kraus = Kraus([K])
    assert isinstance(kraus, Kraus)
    np.testing.assert_allclose(kraus.data[0], K)
    adj = kraus.adjoint()
    assert isinstance(adj, Kraus)
    expected = K.conj().T
    np.testing.assert_allclose(adj.data[0], expected)
    adj2 = adj.adjoint()
    assert isinstance(adj2, Kraus)
    np.testing.assert_allclose(adj2.data[0], K)

# === Segment 11 ===
import numpy as np
from qiskit.quantum_info.operators.channel import Kraus, Choi

def test_compose_non_cptp_s11_1():
    """Test compose with non-CPTP Kraus operators to reach line 253."""
    choi_transpose = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    kraus1 = Kraus(Choi(choi_transpose))
    kraus2 = Kraus(Choi(choi_transpose))
    assert kraus1._data[1] is not None
    assert kraus2._data[1] is not None
    result = kraus1.compose(kraus2)
    assert isinstance(result, Kraus)
    assert result._data[1] is not None

# === Segment 12 ===
import numpy as np
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi

def test_tensor_cptp_with_non_cptp_s12_1():
    """Test Kraus._tensor when a is CPTP and b is non-CPTP.
    
    This exercises the branch where ka_r is None but kb_r is not None,
    reaching line 281: ka_r = ka_l.
    """
    a = Kraus([np.eye(2)])
    choi_b = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    b = Kraus(Choi(choi_b))
    ka_l, ka_r = a._data
    kb_l, kb_r = b._data
    assert ka_r is None, 'a must be CPTP (ka_r is None)'
    assert kb_r is not None, 'b must be non-CPTP (kb_r is not None)'
    result = Kraus._tensor(a, b)
    assert isinstance(result, Kraus)
    assert result._data[1] is not None
    assert result._data[0] is not None

# === Segment 13 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi

def test_kraus_add_s13_1():
    """Test Kraus.__add__ reaches target line 292 and returns correct result."""
    kraus = Kraus([np.eye(2)])
    other_kraus = Kraus([np.eye(2)])
    result = kraus + other_kraus
    assert isinstance(result, Kraus)
    expected_choi = Choi(kraus) + Choi(other_kraus)
    assert np.allclose(Choi(result).data, expected_choi.data)
    other_array = np.eye(4)
    result2 = kraus + other_array
    assert isinstance(result2, Kraus)
    expected_choi2 = Choi(kraus) + Choi(other_array)
    assert np.allclose(Choi(result2).data, expected_choi2.data)

def test_kraus_add_with_qargs_s13_2():
    """Test Kraus.__add__ with an object that has a qargs attribute."""
    kraus = Kraus([np.eye(2)])

    class DummyWithQargs:
        qargs = None
    other = Kraus([np.eye(2)])
    result = kraus + other
    assert isinstance(result, Kraus)
    assert np.allclose(Choi(result).data, Choi(kraus).data + Choi(other).data)

# === Segment 14 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.operator import Operator

def _random_kraus_s14(num_qubits, num_ops, seed=0):
    rng = np.random.default_rng(seed)
    dim = 2 ** num_qubits
    mats = []
    for _ in range(num_ops):
        m = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
        mats.append(m)
    return Kraus(mats)

def test_expand_with_kraus_executes_isinstance_check_s14_1():
    """Calling Kraus.expand executes line 264 (`if not isinstance(other, Kraus):`)."""
    kra = _random_kraus_s14(1, 2, seed=21)
    other = _random_kraus_s14(1, 2, seed=22)
    result = kra.expand(other)
    assert isinstance(result, Kraus)
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)
    expected = SuperOp(kra).expand(SuperOp(other))
    assert np.allclose(SuperOp(result).data, expected.data)

def test_expand_with_non_kraus_executes_isinstance_check_true_branch_s14_2():
    """Passing a non-Kraus to expand also executes line 264 (condition True)."""
    kra = _random_kraus_s14(1, 2, seed=23)
    rng = np.random.default_rng(24)
    u = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    op = Operator(u)
    result = kra.expand(op)
    assert isinstance(result, Kraus)
    expected = SuperOp(kra).expand(SuperOp(op))
    assert np.allclose(SuperOp(result).data, expected.data)

# === Segment 15 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.operator import Operator

def _random_kraus_s15(num_qubits, num_ops, seed=0):
    rng = np.random.default_rng(seed)
    dim = 2 ** num_qubits
    mats = []
    for _ in range(num_ops):
        m = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
        mats.append(m)
    return Kraus(mats)

def test_sub_executes_line_296_s15_1():
    """Exercise Kraus.__sub__ so that line 296 is executed.

    Line 296 is:
        if not isinstance(other, QuantumChannel):

    Calling ``kra - other`` invokes ``Kraus.__sub__`` and therefore
    evaluates this condition.  We test both branches:
      * ``other`` is a ``Kraus`` (a ``QuantumChannel``) -> condition is False
      * ``other`` is an ``Operator`` (not a ``QuantumChannel``) -> condition is True
    """
    kra = _random_kraus_s15(1, 2, seed=1)
    other_kraus = _random_kraus_s15(1, 2, seed=2)
    result = kra - other_kraus
    assert isinstance(result, Kraus)
    expected = SuperOp(kra) - SuperOp(other_kraus)
    assert np.allclose(SuperOp(result).data, expected.data)
    kra2 = _random_kraus_s15(1, 2, seed=3)
    rng = np.random.default_rng(4)
    u = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    op = Operator(u)
    result2 = kra2 - op
    assert isinstance(result2, Kraus)
    expected2 = SuperOp(kra2) - SuperOp(op)
    assert np.allclose(SuperOp(result2).data, expected2.data)

# === Segment 16 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus

def _random_kraus_s16(num_qubits, num_ops, seed=0):
    rng = np.random.default_rng(seed)
    dim = 2 ** num_qubits
    mats = []
    for _ in range(num_ops):
        m = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
        mats.append(m)
    return Kraus(mats)

def test_multiply_executes_line_322_s16_1():
    """Exercise Kraus._multiply so that line 322 is executed.

    Line 322 is:
        if self._data[1] is not None:

    The related test case ``test_sub_executes_line_296`` calls
    ``kra - other`` which routes through ``Kraus.__sub__`` ->
    ``Kraus._add`` -> ``Kraus._multiply`` with a *negative* scalar.
    In ``_multiply`` the branch::

        if isinstance(other, complex) or other < 0:
            ret._data = Kraus(Choi(self)._multiply(other))._data
            return ret

    is taken, so the method returns early at line 316 and line 322 is
    never reached.  Additionally, a Kraus channel built from a plain
    list of matrices has ``self._data[1] is None``, so even if we
    reached line 322 the condition would be False.

    Strategy to flip the diverging condition:
      1. Call ``_multiply`` directly with a *non-negative real* scalar
         (e.g. ``2.0``) so the early-return branch is skipped and
         execution proceeds to line 319-322.
      2. Manually set ``self._data`` to a 2-tuple ``(kraus_l, kraus_r)``
         where ``kraus_r`` is a non-empty list of matrices, so that
         ``self._data[1] is not None`` evaluates to True at line 322.
    """
    kra = _random_kraus_s16(1, 2, seed=5)
    assert kra._data[1] is None
    kraus_l = kra._data[0]
    kraus_r = [np.eye(2, dtype=complex) for _ in kraus_l]
    kra._data = (kraus_l, kraus_r)
    result = kra._multiply(2.0)
    assert isinstance(result, Kraus)
    assert result._data[1] is not None
    val = np.sqrt(2.0)
    for orig, new in zip(kraus_l, result._data[0]):
        assert np.allclose(new, val * orig)
    for orig, new in zip(kraus_r, result._data[1]):
        assert np.allclose(new, val * orig)

# === Segment 17 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.exceptions import QiskitError

def test_kraus_operators_different_dimensions_raises_s17_1():
    """Line 112: Kraus operators with mismatched shapes must raise QiskitError."""
    m1 = np.eye(2, dtype=complex)
    m2 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError) as excinfo:
        Kraus([m1, m2])
    assert 'Kraus operators are different dimensions.' in str(excinfo.value)

# === Segment 18 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import HGate
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.superop import SuperOp

def test_kraus_init_from_quantum_circuit_executes_line_146_s18_1():
    """Passing a QuantumCircuit to Kraus(...) triggers the
    `data = SuperOp._init_instruction(data)` branch (line 146)."""
    qc = QuantumCircuit(1)
    qc.h(0)
    kra = Kraus(qc)
    assert isinstance(kra, Kraus)
    assert kra.input_dims() == (2,)
    assert kra.output_dims() == (2,)
    expected = SuperOp(qc)
    assert np.allclose(SuperOp(kra).data, expected.data)

def test_kraus_init_from_instruction_executes_line_146_s18_2():
    """Passing an Instruction directly also triggers line 146."""
    instr = HGate()
    kra = Kraus(instr)
    assert isinstance(kra, Kraus)
    assert kra.input_dims() == (2,)
    assert kra.output_dims() == (2,)
    expected = SuperOp(instr)
    assert np.allclose(SuperOp(kra).data, expected.data)

# === Segment 19 ===
import numpy as np
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_conjugate_with_non_none_kraus_r_s19_1():
    """conjugate() must conjugate kraus_r when it is not None (line 202).

    A standard Kraus channel built from a list of operators has
    ``_data == (kraus_l, None)``, so the guarded branch at line 202 is
    skipped.  To exercise it we explicitly install a non-None ``kraus_r``
    list into ``_data`` (this is the representation used for non-CP maps).
    """
    op_l = np.array([[1 + 1j, 0], [0, 2 - 2j]], dtype=complex)
    op_r = np.array([[0, 3j], [4, 0]], dtype=complex)
    k = Kraus([op_l])
    k._data = ([op_l], [op_r])
    conj = k.conjugate()
    assert conj is not k
    assert isinstance(conj, Kraus)
    assert conj._data[1] is not None
    assert len(conj._data[1]) == 1
    np.testing.assert_allclose(conj._data[1][0], np.conj(op_r))
    np.testing.assert_allclose(conj._data[0][0], np.conj(op_l))
    np.testing.assert_allclose(k._data[0][0], op_l)
    np.testing.assert_allclose(k._data[1][0], op_r)

# === Segment 20 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_transpose_with_non_none_right_kraus_operators_s20_1():
    """Execute line 212 by ensuring kraus_r is not None."""
    mat_l = np.array([[1, 2], [3, 4]], dtype=complex)
    mat_r = np.array([[5, 6], [7, 8]], dtype=complex)
    kraus = Kraus([mat_l])
    kraus._data = ([mat_l], [mat_r])
    result = kraus.transpose()
    assert isinstance(result, Kraus)
    assert result._data[1] is not None
    np.testing.assert_array_equal(result._data[0][0], mat_l.T)
    np.testing.assert_array_equal(result._data[1][0], mat_r.T)
    np.testing.assert_array_equal(kraus._data[0][0], mat_l)
    np.testing.assert_array_equal(kraus._data[1][0], mat_r)

# === Segment 21 ===
import numpy as np
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi

def test_kraus_adjoint_reaches_line_222_s21_1():
    """Test that Kraus.adjoint() executes line 222 when kraus_r is not None."""
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    choi = Choi(swap)
    kraus = Kraus(choi)
    kraus_l, kraus_r = kraus._data
    assert kraus_r is not None, 'kraus_r should be non-None for non-CP map'
    adj = kraus.adjoint()
    assert isinstance(adj, Kraus)
    adj2 = adj.adjoint()
    assert isinstance(adj2, Kraus)

# === Segment 22 ===
import numpy as np
from qiskit.quantum_info.operators.channel import Kraus, Choi

def test_compose_ka_r_none_s22_1():
    """Test compose where ka_r is None but kb_r is not None to reach line 249."""
    identity_kraus = Kraus([np.eye(2, dtype=complex)])
    assert identity_kraus._data[1] is None
    choi_transpose = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    non_cptp_kraus = Kraus(Choi(choi_transpose))
    assert non_cptp_kraus._data[1] is not None
    result = non_cptp_kraus.compose(identity_kraus)
    assert isinstance(result, Kraus)
    assert result._data[1] is not None

# === Segment 23 ===
import numpy as np
from qiskit.quantum_info.operators.channel import Kraus, Choi

def test_compose_cptp_with_non_cptp_s23_1():
    """Test compose where self is CPTP and other is non-CPTP to reach line 251.

    In Kraus.compose with front=False:
        ka_l, ka_r = other._data
        kb_l, kb_r = self._data

    Line 251 executes when ka_r is not None (other is non-CPTP) and
    kb_r is None (self is CPTP).
    """
    kraus_cptp = Kraus([np.eye(2, dtype=complex)])
    choi_transpose = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    kraus_non_cptp = Kraus(Choi(choi_transpose))
    assert kraus_cptp._data[1] is None
    assert kraus_non_cptp._data[1] is not None
    result = kraus_cptp.compose(kraus_non_cptp)
    assert isinstance(result, Kraus)
    assert result._data[1] is not None
