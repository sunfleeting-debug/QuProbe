# === Segment 0 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.exceptions import QiskitError

def test_kraus_from_single_matrix_s0_1_s0_1_s0_1():
    """Test creating Kraus from a single 2x2 matrix (unitary)."""
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus = Kraus(mat)
    assert isinstance(kraus, Kraus)
    assert kraus.dim == (2, 2)

def test_kraus_from_list_of_matrices_s0_2_s0_2_s0_2():
    """Test creating Kraus from a list of Kraus operators."""
    ops = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    kraus = Kraus(ops)
    assert isinstance(kraus, Kraus)
    assert kraus.dim == (2, 2)

def test_kraus_from_tuple_of_lists_s0_3_s0_3_s0_3():
    """Test creating Kraus from a tuple (left_ops, right_ops)."""
    left = [np.array([[1, 0], [0, 0]], dtype=complex)]
    right = [np.array([[0, 1], [1, 0]], dtype=complex)]
    kraus = Kraus((left, right))
    assert isinstance(kraus, Kraus)
    assert kraus.dim == (2, 2)

def test_kraus_from_tuple_with_none_right_s0_4_s0_4_s0_4():
    """Test creating Kraus from tuple with None as right ops."""
    left = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    kraus = Kraus((left, None))
    assert isinstance(kraus, Kraus)
    assert kraus.dim == (2, 2)

def test_kraus_data_property_single_s0_5_s0_5_s0_5():
    """Test data property returns list when right ops are None."""
    mat = np.eye(2, dtype=complex)
    kraus = Kraus(mat)
    data = kraus.data
    assert isinstance(data, list)
    assert len(data) == 1
    np.testing.assert_array_almost_equal(data[0], np.eye(2))

def test_kraus_data_property_tuple_s0_6_s0_6_s0_6():
    """Test data property returns tuple when right ops are not None."""
    left = [np.array([[1, 0], [0, 0]], dtype=complex)]
    right = [np.array([[0, 1], [1, 0]], dtype=complex)]
    kraus = Kraus((left, right))
    data = kraus.data
    assert isinstance(data, tuple)
    assert len(data) == 2

def test_kraus_is_cptp_identity_s0_7_s0_7_s0_7():
    """Test is_cptp returns True for identity channel."""
    kraus = Kraus(np.eye(2, dtype=complex))
    assert kraus.is_cptp() is True

def test_kraus_is_cptp_amplitude_damping_s0_8_s0_8_s0_8():
    """Test is_cptp for amplitude damping channel."""
    ops = [np.array([[1, 0], [0, np.sqrt(0.5)]], dtype=complex), np.array([[0, np.sqrt(0.5)], [0, 0]], dtype=complex)]
    kraus = Kraus(ops)
    assert kraus.is_cptp() is True

def test_kraus_not_cptp_s0_9_s0_9_s0_9():
    """Test is_cptp returns False for non-trace-preserving channel."""
    ops = [np.array([[0.5, 0], [0, 0.5]], dtype=complex)]
    kraus = Kraus(ops)
    assert kraus.is_cptp() is False

def test_kraus_not_cptp_with_right_ops_s0_10_s0_10_s0_10():
    """Test is_cptp returns False when right ops are present."""
    left = [np.array([[1, 0], [0, 0]], dtype=complex)]
    right = [np.array([[0, 1], [1, 0]], dtype=complex)]
    kraus = Kraus((left, right))
    assert kraus.is_cptp() is False

def test_kraus_conjugate_s0_11_s0_11_s0_11():
    """Test conjugate method."""
    mat = np.array([[1, 1j], [0, 1]], dtype=complex)
    kraus = Kraus(mat)
    conj = kraus.conjugate()
    expected = np.conj(mat)
    np.testing.assert_array_almost_equal(conj.data[0], expected)

def test_kraus_transpose_s0_12_s0_12_s0_12():
    """Test transpose method."""
    mat = np.array([[1, 2], [3, 4]], dtype=complex)
    kraus = Kraus(mat)
    trans = kraus.transpose()
    expected = np.transpose(mat)
    np.testing.assert_array_almost_equal(trans.data[0], expected)

def test_kraus_adjoint_s0_13_s0_13_s0_13():
    """Test adjoint method."""
    mat = np.array([[1, 1j], [2, 3]], dtype=complex)
    kraus = Kraus(mat)
    adj = kraus.adjoint()
    expected = np.conj(np.transpose(mat))
    np.testing.assert_array_almost_equal(adj.data[0], expected)

def test_kraus_tensor_s0_14_s0_14_s0_14():
    """Test tensor product of two Kraus channels."""
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    kraus_x = Kraus(x)
    kraus_h = Kraus(h)
    tensored = kraus_x.tensor(kraus_h)
    expected = np.kron(x, h)
    np.testing.assert_array_almost_equal(tensored.data[0], expected)

def test_kraus_expand_s0_15_s0_15_s0_15():
    """Test expand of two Kraus channels."""
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    kraus_x = Kraus(x)
    kraus_h = Kraus(h)
    expanded = kraus_x.expand(kraus_h)
    expected = np.kron(h, x)
    np.testing.assert_array_almost_equal(expanded.data[0], expected)

def test_kraus_multiply_by_one_s0_16_s0_16_s0_16():
    """Test scalar multiplication by 1."""
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus = Kraus(mat)
    scaled = kraus * 1
    np.testing.assert_array_almost_equal(scaled.data[0], mat)

def test_kraus_add_s0_17_s0_17_s0_17():
    """Test addition of two Kraus channels."""
    from qiskit.quantum_info.operators.channel.choi import Choi
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    kraus_x = Kraus(x)
    kraus_z = Kraus(z)
    result = kraus_x + kraus_z
    assert isinstance(result, Kraus)

def test_kraus_sub_s0_18_s0_18_s0_18():
    """Test subtraction of two Kraus channels."""
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    kraus_x = Kraus(x)
    kraus_z = Kraus(z)
    result = kraus_x - kraus_z
    assert isinstance(result, Kraus)

def test_kraus_from_quantum_circuit_s0_19_s0_19_s0_19():
    """Test creating Kraus from a QuantumCircuit."""
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(1)
    qc.x(0)
    kraus = Kraus(qc)
    assert isinstance(kraus, Kraus)
    assert kraus.dim == (2, 2)

def test_kraus_dim_s0_20_s0_20_s0_20():
    """Test dim property."""
    mat = np.eye(4, dtype=complex)
    kraus = Kraus(mat)
    assert kraus.dim == (4, 4)

def test_kraus_num_qubits_s0_21_s0_21_s0_21():
    """Test num_qubits property."""
    mat = np.eye(4, dtype=complex)
    kraus = Kraus(mat)
    assert kraus.num_qubits == 2

def test_kraus_to_superop_s0_22_s0_22_s0_22():
    """Test conversion to SuperOp representation."""
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus = Kraus(x)
    superop = SuperOp(kraus)
    assert isinstance(superop, SuperOp)

def test_kraus_to_choi_s0_23_s0_23_s0_23():
    """Test conversion to Choi representation."""
    from qiskit.quantum_info.operators.channel.choi import Choi
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus = Kraus(x)
    choi = Choi(kraus)
    assert isinstance(choi, Choi)

def test_kraus_equal_s0_24_s0_24_s0_24():
    """Test equality comparison."""
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus1 = Kraus(x)
    kraus2 = Kraus(x)
    assert kraus1 == kraus2

def test_kraus_not_equal_s0_25_s0_25_s0_25():
    """Test inequality comparison."""
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    kraus_x = Kraus(x)
    kraus_z = Kraus(z)
    assert kraus_x != kraus_z

def test_kraus_from_3qubit_matrix_s0_26_s0_26_s0_26():
    """Test creating Kraus from a 3-qubit (8x8) unitary."""
    mat = np.eye(8, dtype=complex)
    kraus = Kraus(mat)
    assert kraus.dim == (8, 8)
    assert kraus.num_qubits == 3

def test_kraus_multiply_non_number_raises_s0_27_s0_27_s0_27():
    """Test that multiplying by non-number raises QiskitError."""
    mat = np.eye(2, dtype=complex)
    kraus = Kraus(mat)
    with pytest.raises(QiskitError):
        kraus * 'not a number'
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

def test_is_matrix_2d_ndarray_s1_1_s0_28_s0_28():
    assert _is_matrix(np.eye(2)) is True

def test_is_matrix_1d_ndarray_s1_2_s0_29_s0_29():
    assert _is_matrix(np.array([1, 0, 0, 1])) is False

def test_is_matrix_3d_ndarray_s1_3_s0_30_s0_30():
    assert _is_matrix(np.zeros((2, 2, 2))) is False

def test_is_matrix_list_of_matrices_s1_4_s0_31_s0_31():
    """A list of 2-D arrays becomes a 3-D object array → not a single matrix."""
    mats = [np.eye(2), np.array([[0, 1], [1, 0]])]
    assert _is_matrix(mats) is False

def test_is_matrix_flat_list_s1_5_s0_32_s0_32():
    """A flat list becomes a 1-D object array → not a matrix."""
    assert _is_matrix([1, 0, 0, 1]) is False

def test_kraus_single_matrix_s1_6_s0_33_s0_33():
    """A single 2×2 matrix is treated as one Kraus operator."""
    mat = np.eye(2, dtype=complex)
    kraus = Kraus(mat)
    assert isinstance(kraus.data, list)
    assert len(kraus.data) == 1

def test_kraus_list_of_operators_s1_7_s0_34_s0_34():
    """A list of matrices is treated as multiple Kraus operators."""
    ops = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex)]
    kraus = Kraus(ops)
    assert len(kraus.data) == 2

def test_kraus_tuple_form_no_right_s1_8_s0_35_s0_35():
    """Tuple form (list_of_ops, None) stores kraus_right as None."""
    ops = [np.eye(2, dtype=complex)]
    kraus = Kraus((ops, None))
    assert kraus._data[1] is None

def test_kraus_tuple_form_with_right_s1_9_s0_36_s0_36():
    """Tuple form (list_of_ops, list_of_ops) stores both sides."""
    ops = [np.eye(2, dtype=complex)]
    kraus = Kraus((ops, ops))
    assert kraus._data[1] is None

def test_kraus_tuple_form_asymmetric_sides_s1_10_s0_37_s0_37():
    """Tuple form with genuinely different left/right Kraus sets."""
    left = [np.array([[1, 0], [0, 0]], dtype=complex)]
    right = [np.array([[0, 1], [0, 0]], dtype=complex)]
    kraus = Kraus((left, right))
    assert kraus._data[1] is not None
    assert len(kraus._data[1]) == 1

def test_kraus_mismatched_dimensions_raises_s1_11_s0_38_s0_38():
    """Kraus operators of different shapes must raise QiskitError."""
    ops = [np.eye(2, dtype=complex), np.eye(3, dtype=complex)]
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus(ops)

def test_kraus_tuple_mismatched_left_dims_raises_s1_12_s0_39_s0_39():
    left = [np.eye(2, dtype=complex), np.eye(3, dtype=complex)]
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus((left, None))

def test_kraus_tuple_mismatched_right_dims_raises_s1_13_s0_40_s0_40():
    """
    When left and right have mismatched dims, the tuple form
    (list, list) is first caught by _is_matrix or the list branch.
    The actual error may be QiskitError or ValueError depending on
    how the data is interpreted. We accept either.
    """
    left = [np.eye(2, dtype=complex)]
    right = [np.eye(3, dtype=complex)]
    with pytest.raises((QiskitError, ValueError)):
        Kraus((left, right))

def test_kraus_empty_list_raises_s1_14_s0_41_s0_41():
    """An empty list is not a valid Kraus input."""
    with pytest.raises(QiskitError):
        Kraus([])

def test_kraus_tuple_empty_ops_raises_s1_15_s0_42_s0_42():
    """Tuple with empty operator list is invalid."""
    with pytest.raises(QiskitError):
        Kraus(([], None))

def test_data_property_single_side_s1_16_s0_43_s0_43():
    kraus = Kraus([np.eye(2, dtype=complex)])
    data = kraus.data
    assert isinstance(data, list)
    assert len(data) == 1

def test_data_property_two_sides_s1_17_s0_44_s0_44():
    left = [np.array([[1, 0], [0, 0]], dtype=complex)]
    right = [np.array([[0, 1], [0, 0]], dtype=complex)]
    kraus = Kraus((left, right))
    data = kraus.data
    assert isinstance(data, tuple)
    assert len(data) == 2

def test_is_cptp_identity_s1_18_s0_45_s0_45():
    kraus = Kraus([np.eye(2, dtype=complex)])
    assert kraus.is_cptp() is True

def test_is_cptp_not_trace_preserving_s1_19_s0_46_s0_46():
    kraus = Kraus([0.5 * np.eye(2, dtype=complex)])
    assert kraus.is_cptp() is False

def test_is_cptp_two_sided_always_false_s1_20_s0_47_s0_47():
    left = [np.array([[1, 0], [0, 0]], dtype=complex)]
    right = [np.array([[0, 1], [0, 0]], dtype=complex)]
    kraus = Kraus((left, right))
    assert kraus.is_cptp() is False

def test_is_cptp_custom_atol_rtol_s1_21_s0_48_s0_48():
    """Passing explicit atol/rtol should not raise."""
    kraus = Kraus([np.eye(2, dtype=complex)])
    assert kraus.is_cptp(atol=1e-06, rtol=1e-06) is True

def test_conjugate_no_right_s1_22_s0_49_s0_49():
    kraus = Kraus([np.array([[1, 1j], [0, 1]], dtype=complex)])
    conj = kraus.conjugate()
    expected = np.conj(np.array([[1, 1j], [0, 1]], dtype=complex))
    np.testing.assert_array_almost_equal(conj._data[0][0], expected)
    assert conj._data[1] is None

def test_conjugate_with_right_s1_23_s0_50_s0_50():
    left = [np.array([[1, 1j], [0, 1]], dtype=complex)]
    right = [np.array([[2, 0], [0, 1]], dtype=complex)]
    kraus = Kraus((left, right))
    conj = kraus.conjugate()
    np.testing.assert_array_almost_equal(conj._data[0][0], np.conj(left[0]))
    np.testing.assert_array_almost_equal(conj._data[1][0], np.conj(right[0]))

def test_transpose_no_right_s1_24_s0_51_s0_51():
    mat = np.array([[1, 2], [3, 4]], dtype=complex)
    kraus = Kraus([mat])
    t = kraus.transpose()
    np.testing.assert_array_almost_equal(t._data[0][0], mat.T)

def test_transpose_with_right_s1_25_s0_52_s0_52():
    left = [np.array([[1, 2], [3, 4]], dtype=complex)]
    right = [np.array([[5, 6], [7, 8]], dtype=complex)]
    kraus = Kraus((left, right))
    t = kraus.transpose()
    np.testing.assert_array_almost_equal(t._data[0][0], left[0].T)
    np.testing.assert_array_almost_equal(t._data[1][0], right[0].T)

def test_adjoint_no_right_s1_26_s0_53_s0_53():
    mat = np.array([[1, 1j], [0, 1]], dtype=complex)
    kraus = Kraus([mat])
    adj = kraus.adjoint()
    np.testing.assert_array_almost_equal(adj._data[0][0], mat.conj().T)

def test_adjoint_with_right_s1_27_s0_54_s0_54():
    left = [np.array([[1, 1j], [0, 1]], dtype=complex)]
    right = [np.array([[2, 0], [1j, 1]], dtype=complex)]
    kraus = Kraus((left, right))
    adj = kraus.adjoint()
    np.testing.assert_array_almost_equal(adj._data[0][0], left[0].conj().T)
    np.testing.assert_array_almost_equal(adj._data[1][0], right[0].conj().T)

def test_compose_two_single_kraus_s1_28_s0_55_s0_55():
    a = Kraus([np.array([[1, 0], [0, 2]], dtype=complex)])
    b = Kraus([np.array([[3, 0], [0, 4]], dtype=complex)])
    c = a.compose(b)
    expected = np.array([[3, 0], [0, 8]], dtype=complex)
    np.testing.assert_array_almost_equal(c._data[0][0], expected)

def test_compose_front_s1_29_s0_56_s0_56():
    a = Kraus([np.array([[1, 0], [0, 2]], dtype=complex)])
    b = Kraus([np.array([[3, 0], [0, 4]], dtype=complex)])
    c = a.compose(b, front=True)
    expected = np.array([[3, 0], [0, 8]], dtype=complex)
    np.testing.assert_array_almost_equal(c._data[0][0], expected)

def test_compose_multiple_kraus_s1_30_s0_57_s0_57():
    a = Kraus([np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)])
    b = Kraus([np.array([[0, 1], [0, 0]], dtype=complex), np.array([[0, 0], [1, 0]], dtype=complex)])
    c = a.compose(b)
    assert len(c._data[0]) == 4

def test_tensor_kraus_s1_31_s0_58_s0_58():
    a = Kraus([np.eye(2, dtype=complex)])
    b = Kraus([np.array([[1, 0], [0, 2]], dtype=complex)])
    t = a.tensor(b)
    expected = np.kron(np.eye(2), np.array([[1, 0], [0, 2]], dtype=complex))
    np.testing.assert_array_almost_equal(t._data[0][0], expected)

def test_expand_kraus_s1_32_s0_59_s0_59():
    a = Kraus([np.eye(2, dtype=complex)])
    b = Kraus([np.array([[1, 0], [0, 2]], dtype=complex)])
    e = a.expand(b)
    expected = np.kron(np.array([[1, 0], [0, 2]], dtype=complex), np.eye(2))
    np.testing.assert_array_almost_equal(e._data[0][0], expected)

def test_tensor_multiple_kraus_s1_33_s0_60_s0_60():
    a = Kraus([np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex)])
    b = Kraus([np.eye(2, dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)])
    t = a.tensor(b)
    assert len(t._data[0]) == 4

def test_add_two_kraus_s1_34_s0_61_s0_61():
    a = Kraus([np.eye(2, dtype=complex)])
    b = Kraus([np.eye(2, dtype=complex)])
    c = a + b
    assert isinstance(c, Kraus)

def test_sub_two_kraus_s1_35_s0_62_s0_62():
    a = Kraus([np.eye(2, dtype=complex)])
    b = Kraus([np.eye(2, dtype=complex)])
    c = a - b
    assert isinstance(c, Kraus)

def test_multiply_positive_scalar_s1_36_s0_63_s0_63():
    kraus = Kraus([np.eye(2, dtype=complex)])
    scaled = kraus * 4
    np.testing.assert_array_almost_equal(scaled._data[0][0], 2.0 * np.eye(2))

def test_multiply_by_one_s1_37_s0_64_s0_64():
    kraus = Kraus([np.eye(2, dtype=complex)])
    scaled = kraus * 1
    np.testing.assert_array_almost_equal(scaled._data[0][0], np.eye(2))

def test_multiply_negative_scalar_s1_38_s0_65_s0_65():
    kraus = Kraus([np.eye(2, dtype=complex)])
    scaled = kraus * -1
    assert isinstance(scaled, Kraus)

def test_multiply_complex_scalar_s1_39_s0_66_s0_66():
    kraus = Kraus([np.eye(2, dtype=complex)])
    scaled = kraus * 1j
    assert isinstance(scaled, Kraus)

def test_multiply_non_number_raises_s1_40_s0_67_s0_67():
    kraus = Kraus([np.eye(2, dtype=complex)])
    with pytest.raises(QiskitError, match='other is not a number'):
        kraus._multiply('not_a_number')

def test_multiply_with_right_kraus_s1_41_s0_68_s0_68():
    left = [np.array([[1, 0], [0, 0]], dtype=complex)]
    right = [np.array([[0, 1], [0, 0]], dtype=complex)]
    kraus = Kraus((left, right))
    scaled = kraus * 4
    np.testing.assert_array_almost_equal(scaled._data[0][0], 2.0 * left[0])
    np.testing.assert_array_almost_equal(scaled._data[1][0], 2.0 * right[0])

def test_kraus_from_superop_s1_42_s0_69_s0_69():
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    sop = SuperOp(np.eye(4, dtype=complex))
    kraus = Kraus(sop)
    assert isinstance(kraus, Kraus)

def test_kraus_from_choi_s1_43_s0_70_s0_70():
    from qiskit.quantum_info.operators.channel.choi import Choi
    choi = Choi(np.eye(4, dtype=complex))
    kraus = Kraus(choi)
    assert isinstance(kraus, Kraus)

def test_identity_cptp_s1_44_s0_71_s0_71():
    kraus = Kraus([np.eye(2, dtype=complex)])
    assert kraus.is_cptp() is True
    np.testing.assert_array_almost_equal(kraus._data[0][0], np.eye(2))

def test_tuple_left_equals_right_collapses_s1_45_s0_72_s0_72():
    ops = [np.eye(2, dtype=complex)]
    kraus = Kraus((ops, ops))
    assert kraus._data[1] is None

def test_compose_kraus_left_multiplication_order_s1_1_s0_73():
    """Test that compose correctly computes np.dot(a, b) for left Kraus operators,
    not np.dot(b, a). Uses non-commuting matrices to detect the swap."""
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    import numpy as np
    A = np.array([[1, 2], [0, 1]], dtype=complex)
    B = np.array([[1, 0], [3, 1]], dtype=complex)
    a = Kraus([A])
    b = Kraus([B])
    result = a.compose(b)
    expected = B @ A
    np.testing.assert_array_almost_equal(result._data[0][0], expected)
    wrong = A @ B
    assert not np.allclose(expected, wrong), 'Test matrices should not commute'

# === Segment 1 ===
def test_conjugate_with_right_kraus_s1_1():
    """Test that conjugate correctly computes element-wise complex conjugate
    (not transpose) of right Kraus operators."""
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    import numpy as np
    left = [np.eye(2, dtype=complex)]
    right = [np.array([[1 + 1j, 2 - 1j], [3 + 2j, 4 - 3j]], dtype=complex)]
    kraus = Kraus((left, right))
    result = kraus.conjugate()
    expected_right = [k.conj() for k in right]
    np.testing.assert_array_almost_equal(result._data[1][0], expected_right[0])
    transposed = [k.T for k in right]
    assert not np.allclose(result._data[1][0], transposed[0]), 'conjugate should produce element-wise conj, not transpose'
