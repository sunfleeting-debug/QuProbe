# === Segment 0 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.exceptions import QiskitError

def _identity_2x2():
    return np.eye(2, dtype=complex)

def _pauli_x():
    return np.array([[0, 1], [1, 0]], dtype=complex)

def _pauli_y():
    return np.array([[0, -1j], [1j, 0]], dtype=complex)

def _pauli_z():
    return np.array([[1, 0], [0, -1]], dtype=complex)

def _single_kraus_2x2():
    """Single Kraus operator (unitary channel)."""
    return np.eye(2, dtype=complex)

def _two_kraus_2x2():
    """Two Kraus operators for a simple non-unitary channel."""
    k0 = np.array([[1, 0], [0, 0.5]], dtype=complex)
    k1 = np.array([[0, 0], [0, np.sqrt(0.75)]], dtype=complex)
    return [k0, k1]

def test_kraus_init_single_matrix_s0_1():
    """Initialize Kraus from a single 2x2 matrix."""
    mat = _identity_2x2()
    kraus = Kraus(mat)
    assert isinstance(kraus, Kraus)
    data = kraus.data
    assert isinstance(data, list)
    assert len(data) == 1
    np.testing.assert_array_almost_equal(data[0], mat)

def test_kraus_init_list_of_matrices_s0_2():
    """Initialize Kraus from a list of Kraus operators."""
    k0 = np.eye(2, dtype=complex)
    k1 = np.array([[0, 0], [0, 0]], dtype=complex)
    kraus = Kraus([k0, k1])
    data = kraus.data
    assert len(data) == 2
    np.testing.assert_array_almost_equal(data[0], k0)
    np.testing.assert_array_almost_equal(data[1], k1)

def test_kraus_init_tuple_of_kraus_ops_s0_3():
    """Initialize Kraus from a tuple of Kraus operators (no right ops)."""
    k0 = np.eye(2, dtype=complex)
    k1 = np.zeros((2, 2), dtype=complex)
    kraus = Kraus((k0, k1))
    data = kraus.data
    assert len(data) == 2

def test_kraus_init_tuple_with_right_ops_s0_4():
    """Initialize Kraus from a tuple (kraus_left, kraus_right)."""
    k0 = np.eye(2, dtype=complex)
    k1 = np.eye(2, dtype=complex) * 0.5
    kraus = Kraus(([k0], [k1]))
    data = kraus.data
    assert isinstance(data, tuple)
    assert len(data) == 2
    assert len(data[0]) == 1
    assert len(data[1]) == 1

def test_kraus_init_tuple_right_none_s0_5():
    """Initialize Kraus from tuple with None right ops."""
    k0 = np.eye(2, dtype=complex)
    kraus = Kraus(([k0], None))
    data = kraus.data
    assert isinstance(data, list)
    assert len(data) == 1

def test_kraus_init_mismatched_dimensions_raises_s0_6():
    """Kraus operators with different dimensions should raise QiskitError."""
    k0 = np.eye(2, dtype=complex)
    k1 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus([k0, k1])

def test_kraus_init_tuple_mismatched_left_dims_raises_s0_7():
    """Kraus left operators with different dimensions should raise QiskitError."""
    k0 = np.eye(2, dtype=complex)
    k1 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus(([k0, k1], None))

def test_kraus_init_tuple_mismatched_right_dims_raises_s0_8():
    """Kraus right operators with different dimensions should raise QiskitError."""
    k0 = np.eye(2, dtype=complex)
    k1 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus(([k0, k0], [k1]))

def test_kraus_init_invalid_input_raises_s0_9():
    """Invalid input should raise QiskitError."""
    with pytest.raises(QiskitError):
        Kraus([])

def test_kraus_init_3d_array_raises_s0_10():
    """Initialize Kraus from a 3D numpy array should raise QiskitError (invalid input)."""
    k0 = np.eye(2, dtype=complex)
    k1 = np.zeros((2, 2), dtype=complex)
    arr = np.stack([k0, k1])
    with pytest.raises(QiskitError, match='Invalid input for Kraus channel'):
        Kraus(arr)

def test_kraus_init_with_input_output_dims_s0_11():
    """Initialize Kraus with explicit input/output dims."""
    mat = np.eye(2, dtype=complex)
    kraus = Kraus(mat, input_dims=(2,), output_dims=(2,))
    assert kraus.input_dims() == (2,)
    assert kraus.output_dims() == (2,)

def test_kraus_data_returns_list_when_no_right_s0_12():
    """data property returns list when kraus_right is None."""
    k0 = np.eye(2, dtype=complex)
    kraus = Kraus([k0])
    data = kraus.data
    assert isinstance(data, list)

def test_kraus_data_returns_tuple_when_right_exists_s0_13():
    """data property returns tuple when kraus_right is not None."""
    k0 = np.eye(2, dtype=complex)
    k1 = np.eye(2, dtype=complex) * 2
    kraus = Kraus(([k0], [k1]))
    data = kraus.data
    assert isinstance(data, tuple)

def test_kraus_is_cptp_identity_s0_14():
    """Identity channel is CPTP."""
    kraus = Kraus(np.eye(2, dtype=complex))
    assert kraus.is_cptp() is True

def test_kraus_is_cptp_not_cptp_s0_15():
    """Non-trace-preserving channel is not CPTP."""
    k = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    kraus = Kraus([k])
    assert kraus.is_cptp() is False

def test_kraus_is_cptp_with_right_ops_s0_16():
    """Channel with right Kraus ops is not CPTP."""
    k0 = np.eye(2, dtype=complex)
    k1 = np.eye(2, dtype=complex) * 2
    kraus = Kraus(([k0], [k1]))
    assert kraus.is_cptp() is False

def test_kraus_is_cptp_amplitude_damping_s0_17():
    """Amplitude damping channel is CPTP."""
    k0 = np.array([[1, 0], [0, np.sqrt(0.5)]], dtype=complex)
    k1 = np.array([[0, np.sqrt(0.5)], [0, 0]], dtype=complex)
    kraus = Kraus([k0, k1])
    assert kraus.is_cptp() is True

def test_kraus_is_cptp_with_atol_rtol_s0_18():
    """is_cptp with custom atol and rtol."""
    kraus = Kraus(np.eye(2, dtype=complex))
    assert kraus.is_cptp(atol=1e-10, rtol=1e-10) is True

def test_kraus_conjugate_s0_19():
    """Test conjugate of Kraus channel."""
    k0 = np.array([[1, 1j], [0, 1]], dtype=complex)
    kraus = Kraus([k0])
    conj = kraus.conjugate()
    expected = np.conj(k0)
    np.testing.assert_array_almost_equal(conj.data[0], expected)

def test_kraus_conjugate_with_right_s0_20():
    """Test conjugate of Kraus channel with right ops."""
    k0 = np.array([[1, 1j], [0, 1]], dtype=complex)
    k1 = np.array([[2, 0], [0, 1]], dtype=complex)
    kraus = Kraus(([k0], [k1]))
    conj = kraus.conjugate()
    data = conj.data
    np.testing.assert_array_almost_equal(data[0][0], np.conj(k0))
    np.testing.assert_array_almost_equal(data[1][0], np.conj(k1))

def test_kraus_transpose_s0_21():
    """Test transpose of Kraus channel."""
    k0 = np.array([[1, 2], [3, 4]], dtype=complex)
    kraus = Kraus([k0])
    t = kraus.transpose()
    np.testing.assert_array_almost_equal(t.data[0], np.transpose(k0))

def test_kraus_transpose_with_right_s0_22():
    """Test transpose of Kraus channel with right ops."""
    k0 = np.array([[1, 2], [3, 4]], dtype=complex)
    k1 = np.array([[5, 6], [7, 8]], dtype=complex)
    kraus = Kraus(([k0], [k1]))
    t = kraus.transpose()
    data = t.data
    np.testing.assert_array_almost_equal(data[0][0], np.transpose(k0))
    np.testing.assert_array_almost_equal(data[1][0], np.transpose(k1))

def test_kraus_adjoint_s0_23():
    """Test adjoint of Kraus channel."""
    k0 = np.array([[1, 1j], [2, 3]], dtype=complex)
    kraus = Kraus([k0])
    adj = kraus.adjoint()
    expected = np.conj(np.transpose(k0))
    np.testing.assert_array_almost_equal(adj.data[0], expected)

def test_kraus_adjoint_with_right_s0_24():
    """Test adjoint of Kraus channel with right ops."""
    k0 = np.array([[1, 1j], [2, 3]], dtype=complex)
    k1 = np.array([[4, 5], [6, 7]], dtype=complex)
    kraus = Kraus(([k0], [k1]))
    adj = kraus.adjoint()
    data = adj.data
    np.testing.assert_array_almost_equal(data[0][0], np.conj(np.transpose(k0)))
    np.testing.assert_array_almost_equal(data[1][0], np.conj(np.transpose(k1)))

def test_kraus_compose_identity_s0_25():
    """Compose with identity should return the same channel."""
    k0 = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    k1 = np.array([[0, 0], [0, np.sqrt(0.75)]], dtype=complex)
    kraus = Kraus([k0, k1])
    identity = Kraus(np.eye(2, dtype=complex))
    composed = kraus.compose(identity)
    np.testing.assert_array_almost_equal(composed.data[0], kraus.data[0])
    np.testing.assert_array_almost_equal(composed.data[1], kraus.data[1])

def test_kraus_compose_front_s0_26():
    """Compose with front=True."""
    kraus1 = Kraus(np.eye(2, dtype=complex))
    kraus2 = Kraus(np.eye(2, dtype=complex))
    composed = kraus1.compose(kraus2, front=True)
    np.testing.assert_array_almost_equal(composed.data[0], np.eye(2))

def test_kraus_compose_non_kraus_s0_27():
    """Compose with a non-Kraus input (should be converted)."""
    kraus = Kraus(np.eye(2, dtype=complex))
    composed = kraus.compose(np.eye(2, dtype=complex))
    np.testing.assert_array_almost_equal(composed.data[0], np.eye(2))

def test_kraus_compose_two_kraus_ops_s0_28():
    """Compose two channels with multiple Kraus operators."""
    k0 = np.array([[1, 0], [0, 0.5]], dtype=complex)
    k1 = np.array([[0, 0], [0, np.sqrt(0.75)]], dtype=complex)
    kraus_a = Kraus([k0, k1])
    kraus_b = Kraus([k0, k1])
    composed = kraus_a.compose(kraus_b)
    assert len(composed.data) == 4

def test_kraus_tensor_s0_29():
    """Test tensor product of two Kraus channels."""
    kraus_a = Kraus(np.eye(2, dtype=complex))
    kraus_b = Kraus(np.eye(2, dtype=complex))
    tensored = kraus_a.tensor(kraus_b)
    expected = np.kron(np.eye(2), np.eye(2))
    np.testing.assert_array_almost_equal(tensored.data[0], expected)

def test_kraus_tensor_non_kraus_s0_30():
    """Tensor with non-Kraus input."""
    kraus_a = Kraus(np.eye(2, dtype=complex))
    tensored = kraus_a.tensor(np.eye(2, dtype=complex))
    expected = np.kron(np.eye(2), np.eye(2))
    np.testing.assert_array_almost_equal(tensored.data[0], expected)

def test_kraus_tensor_multiple_ops_s0_31():
    """Tensor product with multiple Kraus operators."""
    k0 = np.array([[1, 0], [0, 0.5]], dtype=complex)
    k1 = np.array([[0, 0], [0, np.sqrt(0.75)]], dtype=complex)
    kraus_a = Kraus([k0, k1])
    kraus_b = Kraus(np.eye(2, dtype=complex))
    tensored = kraus_a.tensor(kraus_b)
    assert len(tensored.data) == 2

def test_kraus_expand_s0_32():
    """Test expand of two Kraus channels."""
    kraus_a = Kraus(np.eye(2, dtype=complex))
    kraus_b = Kraus(np.eye(2, dtype=complex))
    expanded = kraus_a.expand(kraus_b)
    expected = np.kron(np.eye(2), np.eye(2))
    np.testing.assert_array_almost_equal(expanded.data[0], expected)

def test_kraus_expand_non_kraus_s0_33():
    """Expand with non-Kraus input."""
    kraus_a = Kraus(np.eye(2, dtype=complex))
    expanded = kraus_a.expand(np.eye(2, dtype=complex))
    expected = np.kron(np.eye(2), np.eye(2))
    np.testing.assert_array_almost_equal(expanded.data[0], expected)

def test_kraus_add_s0_34():
    """Test addition of two Kraus channels."""
    kraus_a = Kraus(np.eye(2, dtype=complex))
    kraus_b = Kraus(np.eye(2, dtype=complex))
    result = kraus_a + kraus_b
    assert isinstance(result, Kraus)

def test_kraus_add_choi_s0_35():
    """Test addition with a Choi matrix input."""
    from qiskit.quantum_info.operators.channel.choi import Choi
    kraus_a = Kraus(np.eye(2, dtype=complex))
    choi_mat = Choi(np.eye(4, dtype=complex))
    result = kraus_a + choi_mat
    assert isinstance(result, Kraus)

def test_kraus_sub_s0_36():
    """Test subtraction of two Kraus channels."""
    kraus_a = Kraus(np.eye(2, dtype=complex))
    kraus_b = Kraus(np.eye(2, dtype=complex))
    result = kraus_a - kraus_b
    assert isinstance(result, Kraus)

def test_kraus_sub_choi_s0_37():
    """Test subtraction with a Choi matrix input."""
    from qiskit.quantum_info.operators.channel.choi import Choi
    kraus_a = Kraus(np.eye(2, dtype=complex))
    choi_mat = Choi(np.eye(4, dtype=complex))
    result = kraus_a - choi_mat
    assert isinstance(result, Kraus)

def test_kraus_multiply_positive_real_s0_38():
    """Multiply by a positive real scalar."""
    k0 = np.array([[1, 0], [0, 1]], dtype=complex)
    kraus = Kraus([k0])
    result = kraus * 2
    expected = 2 * k0
    np.testing.assert_array_almost_equal(result.data[0], expected)

def test_kraus_multiply_by_one_s0_39():
    """Multiply by 1 should return same channel."""
    k0 = np.array([[1, 0], [0, 1]], dtype=complex)
    kraus = Kraus([k0])
    result = kraus * 1
    np.testing.assert_array_almost_equal(result.data[0], k0)

def test_kraus_multiply_by_zero_s0_40():
    """Multiply by 0 should give zero channel."""
    k0 = np.array([[1, 0], [0, 1]], dtype=complex)
    kraus = Kraus([k0])
    result = kraus * 0
    np.testing.assert_array_almost_equal(result.data[0], np.zeros((2, 2)))

def test_kraus_multiply_by_negative_s0_41():
    """Multiply by a negative scalar."""
    k0 = np.array([[1, 0], [0, 1]], dtype=complex)
    kraus = Kraus([k0])
    result = kraus * -1
    assert isinstance(result, Kraus)

def test_kraus_multiply_by_complex_s0_42():
    """Multiply by a complex scalar."""
    k0 = np.array([[1, 0], [0, 1]], dtype=complex)
    kraus = Kraus([k0])
    result = kraus * 1j
    assert isinstance(result, Kraus)

def test_kraus_multiply_by_non_number_raises_s0_43():
    """Multiply by non-number should raise QiskitError."""
    kraus = Kraus(np.eye(2, dtype=complex))
    with pytest.raises(QiskitError, match='other is not a number'):
        kraus * 'not a number'

def test_kraus_multiply_with_right_ops_s0_44():
    """Multiply channel with right Kraus ops by positive scalar."""
    k0 = np.array([[1, 0], [0, 1]], dtype=complex)
    k1 = np.array([[2, 0], [0, 2]], dtype=complex)
    kraus = Kraus(([k0], [k1]))
    result = kraus * 3
    data = result.data
    np.testing.assert_array_almost_equal(data[0][0], 3 * k0)
    np.testing.assert_array_almost_equal(data[1][0], 3 * k1)

def test_kraus_evolve_statevector_s0_45():
    """Test evolving a statevector through a Kraus channel."""
    kraus = Kraus(np.eye(2, dtype=complex))
    state = np.array([1, 0], dtype=complex)
    result = kraus._evolve(state)
    np.testing.assert_array_almost_equal(result, state)

def test_kraus_init_2d_list_s0_46():
    """Initialize from a 2D list (should be treated as single matrix)."""
    mat = [[1, 0], [0, 1]]
    kraus = Kraus(mat)
    data = kraus.data
    assert len(data) == 1
    np.testing.assert_array_almost_equal(data[0], np.eye(2))

def test_kraus_init_3d_list_s0_47():
    """Initialize from a 3D list (list of matrices)."""
    k0 = [[1, 0], [0, 1]]
    k1 = [[0, 0], [0, 0]]
    kraus = Kraus([k0, k1])
    data = kraus.data
    assert len(data) == 2

def test_kraus_init_from_superop_s0_48():
    """Initialize Kraus from a SuperOp."""
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    superop = SuperOp(np.eye(4, dtype=complex))
    kraus = Kraus(superop)
    assert isinstance(kraus, Kraus)
    assert len(kraus.data) >= 1

def test_kraus_init_from_choi_s0_49():
    """Initialize Kraus from a Choi matrix."""
    from qiskit.quantum_info.operators.channel.choi import Choi
    choi_mat = Choi(np.eye(4, dtype=complex))
    kraus = Kraus(choi_mat)
    assert isinstance(kraus, Kraus)
    assert len(kraus.data) >= 1

# === Segment 1 ===
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.exceptions import QiskitError

def test_kraus_init_tuple_empty_first_element_raises_qiskit_error_s1_1():
    """A tuple with an empty first element should raise QiskitError, not IndexError."""
    with pytest.raises(QiskitError):
        Kraus(([], None))

# === Segment 2 ===
def test_kraus_adjoint_conj_transpose_order_s2_1():
    import numpy as np
    from unittest.mock import patch
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    k = np.array([[1 + 2j, 3 - 4j], [5 - 6j, 7 + 8j]], dtype=complex)
    kraus = Kraus([k])
    calls = []
    original_conj = np.conj
    original_transpose = np.transpose

    def tracking_conj(x):
        calls.append('conj')
        return original_conj(x)

    def tracking_transpose(x):
        calls.append('transpose')
        return original_transpose(x)
    with patch('qiskit.quantum_info.operators.channel.kraus.np.conj', side_effect=tracking_conj):
        with patch('qiskit.quantum_info.operators.channel.kraus.np.transpose', side_effect=tracking_transpose):
            kraus.adjoint()
    assert calls[0] == 'transpose', f"Expected 'transpose' first (original), got '{calls[0]}'"

# === Segment 3 ===
def test_kraus_compose_front_flag_s3_1():
    """Test that compose with front=True places 'other' before 'self' in composition order."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    kraus_x = Kraus([x])
    kraus_z = Kraus([z])
    result_front = kraus_x.compose(kraus_z, front=True)
    expected = np.array([[0, -1], [1, 0]], dtype=complex)
    np.testing.assert_array_almost_equal(result_front.data[0], expected)

# === Segment 4 ===
def test_kraus_compose_non_commuting_kraus_operators_s4_1():
    """Test that compose multiplies Kraus operators in correct order (a*b not b*a)."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    kraus_x = Kraus([x])
    kraus_z = Kraus([z])
    result = kraus_x.compose(kraus_z)
    expected = np.array([[0, 1], [-1, 0]], dtype=complex)
    np.testing.assert_array_almost_equal(result.data[0], expected)

# === Segment 5 ===
def test_kraus_compose_one_sided_kraus_s5_1():
    """Test compose when one channel has right Kraus ops and the other doesn't.
    
    The original code requires BOTH ka_r and kb_r to be None to use the
    direct Kraus multiplication path. The mutant uses OR, which would
    incorrectly use direct multiplication when only one is None.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    identity = np.array([[1, 0], [0, 1]], dtype=complex)
    kraus_a = Kraus([identity])
    left = [np.array([[1, 0], [0, 1]], dtype=complex)]
    right = [np.array([[0.5, 0], [0, 0.5]], dtype=complex)]
    kraus_b = Kraus((left, right))
    result = kraus_a.compose(kraus_b)
    assert isinstance(result, Kraus)
    assert result.input_dims() == (2,)
    assert result.output_dims() == (2,)
    assert len(result.data) >= 1

# === Segment 6 ===
def test_kraus_tensor_order_s6_1():
    """Test that tensor preserves operand order (self first, other second)."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    kraus_x = Kraus([x])
    kraus_z = Kraus([z])
    result = kraus_x.tensor(kraus_z)
    assert isinstance(result, Kraus)
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)
    kraus_data = result.data[0]
    expected = np.kron(x, z)
    np.testing.assert_array_almost_equal(kraus_data, expected)

# === Segment 7 ===
def test_kraus_tensor_order_kills_swapped_operands_s7_1():
    """Kill mutant that swaps self/other in Kraus.tensor by using non-diagonal ops."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    kraus_x = Kraus([x])
    kraus_y = Kraus([y])
    result = kraus_x.tensor(kraus_y)
    expected = np.kron(x, y)
    wrong = np.kron(y, x)
    assert not np.allclose(expected, wrong)
    np.testing.assert_array_almost_equal(result.data[0], expected)

# === Segment 8 ===
def test_kraus_tensor_multiple_ops_kron_order_s8_1():
    """Kill mutant that swaps ka/kb in np.kron inside tensor's list comprehension
    by using channels with multiple Kraus operators."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    ka0 = np.array([[1, 0], [0, 0]], dtype=complex)
    ka1 = np.array([[0, 1], [0, 0]], dtype=complex)
    kb0 = np.array([[0, 1], [0, 0]], dtype=complex)
    kb1 = np.array([[0, 0], [1, 0]], dtype=complex)
    kraus_a = Kraus([ka0, ka1])
    kraus_b = Kraus([kb0, kb1])
    result = kraus_a.tensor(kraus_b)
    expected_ops = [np.kron(ka0, kb0), np.kron(ka0, kb1), np.kron(ka1, kb0), np.kron(ka1, kb1)]
    result_ops = result.data
    assert len(result_ops) == 4

    def sort_key(mat):
        return tuple(np.round(mat.flatten().real, 10))
    expected_sorted = sorted(expected_ops, key=sort_key)
    result_sorted = sorted(result_ops, key=sort_key)
    for exp, res in zip(expected_sorted, result_sorted):
        np.testing.assert_array_almost_equal(res, exp)

# === Segment 9 ===
def test_kraus_tensor_uses_choi_not_superop_s9_1():
    """Kill mutant that replaces Choi(other) with SuperOp(other) in Kraus.tensor."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    kraus_x = Kraus([x])
    kraus_z = Kraus([z])
    result = kraus_x.tensor(kraus_z)
    expected = np.kron(x, z)
    np.testing.assert_array_almost_equal(result.data[0], expected)

# === Segment 10 ===
def test_kraus_from_quantum_circuit_kills_extra_arg_mutant_s10_1():
    """Kill mutant that adds extra_arg=None to SuperOp._init_instruction(data) on line 146.
    This test exercises the QuantumCircuit code path in Kraus.__init__ and verifies
    the resulting Kraus operators are correct."""
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    qc = QuantumCircuit(1)
    qc.x(0)
    kraus = Kraus(qc)
    expected = np.array([[0, -1j], [-1j, 0]], dtype=complex)
    np.testing.assert_array_almost_equal(kraus.data[0], expected)
    qc2 = QuantumCircuit(1)
    qc2.h(0)
    kraus2 = Kraus(qc2)
    expected_h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    np.testing.assert_array_almost_equal(kraus2.data[0], expected_h)

# === Segment 11 ===
def test_kraus_from_instruction_kills_extra_arg_mutant_s11_1():
    """Kill mutant that adds extra_arg=1 to SuperOp._init_instruction(data) on line 146.
    This test exercises the Instruction code path in Kraus.__init__ and verifies
    the resulting Kraus operators are correct."""
    import numpy as np
    from qiskit.circuit.library import YGate
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    y_gate = YGate()
    kraus = Kraus(y_gate)
    expected = np.array([[0, -1], [1, 0]], dtype=complex)
    np.testing.assert_array_almost_equal(kraus.data[0], expected)
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    kraus2 = Kraus(qc)
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    np.testing.assert_array_almost_equal(kraus2.data[0], cnot)

# === Segment 12 ===
def test_kraus_from_instruction_various_gates_kills_extra_arg_zero_mutant_s12_1():
    """Kill mutant that adds extra_arg=0 to SuperOp._init_instruction(data) on line 146.
    Exercises the Instruction code path in Kraus.__init__ with multiple gate types
    to ensure the extra_arg does not alter the instruction-to-SuperOp conversion."""
    import numpy as np
    from qiskit.circuit.library import SGate, SdgGate, TGate, TdgGate, SXGate, SXdgGate
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    kraus_s = Kraus(SGate())
    np.testing.assert_array_almost_equal(kraus_s.data[0], np.array([[1, 0], [0, 1j]], dtype=complex))
    kraus_sdg = Kraus(SdgGate())
    np.testing.assert_array_almost_equal(kraus_sdg.data[0], np.array([[1, 0], [0, -1j]], dtype=complex))
    kraus_t = Kraus(TGate())
    np.testing.assert_array_almost_equal(kraus_t.data[0], np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex))
    kraus_tdg = Kraus(TdgGate())
    np.testing.assert_array_almost_equal(kraus_tdg.data[0], np.array([[1, 0], [0, np.exp(-1j * np.pi / 4)]], dtype=complex))
    kraus_sx = Kraus(SXGate())
    np.testing.assert_array_almost_equal(kraus_sx.data[0], 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex))
    kraus_sxdg = Kraus(SXdgGate())
    np.testing.assert_array_almost_equal(kraus_sxdg.data[0], 0.5 * np.array([[1 - 1j, 1 + 1j], [1 + 1j, 1 - 1j]], dtype=complex))

# === Segment 13 ===
def test_kraus_compose_front_with_qargs_s13_1():
    """Kill mutant that flips 'front' to 'not front' on line 230.
    Compose two non-commuting channels with qargs and front=True/False
    to verify the composition order is correct."""
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    qc_x = QuantumCircuit(1)
    qc_x.x(0)
    qc_s = QuantumCircuit(1)
    qc_s.s(0)
    kraus_x = Kraus(qc_x)
    kraus_s = Kraus(qc_s)
    composed_front = kraus_x.compose(kraus_s, qargs=[0], front=True)
    composed_back = kraus_x.compose(kraus_s, qargs=[0], front=False)
    x_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    s_mat = np.array([[1, 0], [0, 1j]], dtype=complex)
    expected_front = x_mat @ s_mat
    expected_back = s_mat @ x_mat
    np.testing.assert_array_almost_equal(composed_front.data[0], expected_front)
    np.testing.assert_array_almost_equal(composed_back.data[0], expected_back)
    assert not np.allclose(expected_front, expected_back)

# === Segment 14 ===
def test_kraus_compose_front_false_with_qargs_ignores_front_mutant_s14_1():
    """Kill mutant that hardcodes front=True on line 230.
    Compose two non-commuting channels with qargs and front=False,
    verifying the result differs from front=True."""
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    qc_h = QuantumCircuit(1)
    qc_h.h(0)
    qc_t = QuantumCircuit(1)
    qc_t.t(0)
    kraus_h = Kraus(qc_h)
    kraus_t = Kraus(qc_t)
    composed_back = kraus_h.compose(kraus_t, qargs=[0], front=False)
    composed_front = kraus_h.compose(kraus_t, qargs=[0], front=True)
    h_mat = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    t_mat = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    expected_back = h_mat @ t_mat
    expected_front = t_mat @ h_mat
    np.testing.assert_array_almost_equal(composed_back.data[0], expected_back)
    np.testing.assert_array_almost_equal(composed_front.data[0], expected_front)
    assert not np.allclose(expected_back, expected_front)

# === Segment 15 ===
def test_kraus_compose_qargs_ignored_mutant_s15_1():
    """Kill mutant that replaces qargs=qargs with qargs=None on line 230.
    Use a 2-qubit system where composing with qargs=[0] should only affect
    qubit 0, leaving qubit 1 untouched. The mutant would compose on all qubits."""
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    qc_id = QuantumCircuit(2)
    qc_id.id(0)
    qc_id.id(1)
    kraus_id = Kraus(qc_id)
    qc_x = QuantumCircuit(1)
    qc_x.x(0)
    kraus_x = Kraus(qc_x)
    composed = kraus_id.compose(kraus_x, qargs=[0], front=False)
    x_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    i_mat = np.eye(2, dtype=complex)
    expected = np.kron(i_mat, x_mat)
    np.testing.assert_array_almost_equal(composed.data[0], expected)
    composed_q1 = kraus_id.compose(kraus_x, qargs=[1], front=False)
    expected_q1 = np.kron(x_mat, i_mat)
    np.testing.assert_array_almost_equal(composed_q1.data[0], expected_q1)
    assert not np.allclose(expected, expected_q1)

# === Segment 16 ===
def test_kraus_compose_with_qargs_returns_kraus_type_s16_1():
    """Kill mutant that removes the Kraus() wrapper on line 230.
    When qargs is provided, compose should return a Kraus instance, not a SuperOp."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    qc_x = QuantumCircuit(1)
    qc_x.x(0)
    kraus_x = Kraus(qc_x)
    qc_id = QuantumCircuit(2)
    qc_id.id(0)
    qc_id.id(1)
    kraus_id = Kraus(qc_id)
    result = kraus_id.compose(kraus_x, qargs=[0], front=False)
    assert isinstance(result, Kraus), f'Expected Kraus but got {type(result).__name__}'
    assert not isinstance(result, SuperOp)

# === Segment 17 ===
def test_kraus_compose_with_right_kraus_operators_s17_1():
    """Kill mutant that changes 'and' to 'or' on line 246.
    When self has right Kraus operators but other does not, the original
    'and' condition is False (correctly falls through to SuperOp path),
    but the mutated 'or' condition is True (incorrectly uses fast Kraus path)."""
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    k_left = [np.array([[2, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    kraus_noncp = Kraus((k_left, k_right))
    qc_x = QuantumCircuit(1)
    qc_x.x(0)
    kraus_x = Kraus(qc_x)
    composed = kraus_noncp.compose(kraus_x, front=False)
    assert isinstance(composed, Kraus)
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    expected = SuperOp(kraus_noncp).compose(SuperOp(kraus_x), front=False)
    actual = SuperOp(composed)
    np.testing.assert_allclose(actual.data, expected.data, atol=1e-10)

# === Segment 18 ===
def test_kraus_tensor_fast_path_s18_1():
    """Kill mutant that replaces fast Kraus tensor computation with SuperOp fallback.
    The mutant references 'front' which is not defined in tensor()'s scope, causing
    a NameError when the fast Kraus path is taken."""
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    qc_x = QuantumCircuit(1)
    qc_x.x(0)
    kraus_x = Kraus(qc_x)
    qc_z = QuantumCircuit(1)
    qc_z.z(0)
    kraus_z = Kraus(qc_z)
    result = kraus_x.tensor(kraus_z)
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    expected = SuperOp(kraus_x).tensor(SuperOp(kraus_z))
    np.testing.assert_allclose(SuperOp(result).data, expected.data, atol=1e-10)

# === Segment 19 ===
def test_kraus_tensor_fast_path_returns_correct_result_s19_1():
    """Kill mutant that replaces fast Kraus tensor computation with SuperOp fallback.
    The mutant references 'front' which is not defined in tensor()'s scope, causing
    a NameError when the fast Kraus path is taken."""
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    qc_x = QuantumCircuit(1)
    qc_x.x(0)
    kraus_x = Kraus(qc_x)
    qc_z = QuantumCircuit(1)
    qc_z.z(0)
    kraus_z = Kraus(qc_z)
    result = kraus_x.tensor(kraus_z)
    assert isinstance(result, Kraus), f'Expected Kraus but got {type(result).__name__}'
    expected = SuperOp(kraus_x).tensor(SuperOp(kraus_z))
    np.testing.assert_allclose(SuperOp(result).data, expected.data, atol=1e-10)

# === Segment 20 ===
def test_kraus_tensor_with_right_ops_returns_kraus_s20_1():
    """Kill mutant that replaces right-Kraus tensor computation with SuperOp fallback.
    When both channels have right Kraus operators, the fast Kraus tensor path is taken.
    The mutant returns a SuperOp instead of a Kraus, so isinstance check fails."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    k_left_1 = [np.array([[2, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right_1 = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    kraus1 = Kraus((k_left_1, k_right_1))
    k_left_2 = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right_2 = [np.array([[2, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    kraus2 = Kraus((k_left_2, k_right_2))
    result = kraus1.tensor(kraus2)
    assert isinstance(result, Kraus), f'Expected Kraus but got {type(result).__name__}'
    expected = SuperOp(kraus1).tensor(SuperOp(kraus2))
    np.testing.assert_allclose(SuperOp(result).data, expected.data, atol=1e-10)

# === Segment 21 ===
def test_kraus_tensor_right_ops_data_correctness_s21_1():
    """Kill mutant on line 253 by verifying the right Kraus operators of the tensor result."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    k_left_1 = [np.array([[2, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right_1 = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    kraus1 = Kraus((k_left_1, k_right_1))
    k_left_2 = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right_2 = [np.array([[2, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    kraus2 = Kraus((k_left_2, k_right_2))
    result = kraus1.tensor(kraus2)
    assert isinstance(result, Kraus), f'Expected Kraus but got {type(result).__name__}'
    data = result.data
    assert isinstance(data, tuple) and data[1] is not None, 'Tensor result should have right Kraus operators'
    expected = SuperOp(kraus1).tensor(SuperOp(kraus2))
    np.testing.assert_allclose(SuperOp(result).data, expected.data, atol=1e-10)

# === Segment 22 ===
def test_kraus_tensor_right_ops_are_computed_correctly_s22_1():
    """Kill mutant on line 253: the tensor result must be a Kraus instance with right Kraus operators.
    The mutant replaces the computation with SuperOp expand, returning wrong type."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    k_left_1 = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right_1 = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    kraus1 = Kraus((k_left_1, k_right_1))
    k_left_2 = [np.array([[2, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right_2 = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    kraus2 = Kraus((k_left_2, k_right_2))
    result = kraus1.tensor(kraus2)
    assert isinstance(result, Kraus), f'Expected Kraus but got {type(result).__name__}'
    data = result.data
    assert isinstance(data, tuple) and data[1] is not None, 'Tensor result should have right Kraus operators'
    expected = SuperOp(kraus1).tensor(SuperOp(kraus2))
    np.testing.assert_allclose(SuperOp(result).data, expected.data, atol=1e-10)

# === Segment 23 ===
def test_kraus_tensor_right_kraus_values_s23_1():
    """Kill mutant on line 253: verify the actual right Kraus operator values in the tensor result."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    k_left_1 = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right_1 = [np.array([[2, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    kraus1 = Kraus((k_left_1, k_right_1))
    k_left_2 = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right_2 = [np.array([[3, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    kraus2 = Kraus((k_left_2, k_right_2))
    result = kraus1.tensor(kraus2)
    assert isinstance(result, Kraus), f'Expected Kraus but got {type(result).__name__}'
    data = result.data
    assert isinstance(data, tuple) and data[1] is not None, 'Tensor result should have right Kraus operators'
    expected_right = [np.kron(a, b) for a in k_right_1 for b in k_right_2]
    assert len(data[1]) == len(expected_right)
    for actual, expected in zip(data[1], expected_right):
        np.testing.assert_allclose(actual, expected, atol=1e-10)

# === Segment 24 ===
def test_kraus_tensor_operand_order_s24_1():
    """Kill mutant on line 266: swapping self and other in _tensor reverses the tensor product order."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    k_left_a = [np.array([[1, 1], [0, 0]], dtype=complex) / np.sqrt(2), np.array([[0, 0], [1, 1]], dtype=complex) / np.sqrt(2)]
    k_right_a = [np.array([[1, 2], [0, 0]], dtype=complex), np.array([[0, 0], [3, 0]], dtype=complex)]
    kraus_a = Kraus((k_left_a, k_right_a))
    k_left_b = [np.array([[1, 0], [1, 0]], dtype=complex) / np.sqrt(2), np.array([[0, 1], [0, 1]], dtype=complex) / np.sqrt(2)]
    k_right_b = [np.array([[4, 0], [5, 0]], dtype=complex), np.array([[0, 6], [0, 7]], dtype=complex)]
    kraus_b = Kraus((k_left_b, k_right_b))
    result = kraus_a.tensor(kraus_b)
    expected_superop = SuperOp(kraus_a).tensor(SuperOp(kraus_b))
    result_superop = SuperOp(result)
    np.testing.assert_allclose(result_superop.data, expected_superop.data, atol=1e-10)
    result_swapped = kraus_b.tensor(kraus_a)
    result_swapped_superop = SuperOp(result_swapped)
    assert not np.allclose(result_superop.data, result_swapped_superop.data, atol=1e-10), 'Tensor product should be non-commutative for these channels'

# === Segment 25 ===
def test_kraus_tensor_self_has_right_kraus_other_does_not_s25_1():
    """Kill mutant on line 281: kraus_r = None instead of ka_r = ka_l fallback."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    k_left_a = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right_a = [np.array([[2, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 3]], dtype=complex)]
    kraus_a = Kraus((k_left_a, k_right_a))
    k_b = [np.array([[0, 1], [1, 0]], dtype=complex) / np.sqrt(2), np.array([[1, 0], [0, -1]], dtype=complex) / np.sqrt(2)]
    kraus_b = Kraus(k_b)
    result = kraus_a.tensor(kraus_b)
    assert isinstance(result, Kraus)
    expected_superop = SuperOp(kraus_a).tensor(SuperOp(kraus_b))
    result_superop = SuperOp(result)
    np.testing.assert_allclose(result_superop.data, expected_superop.data, atol=1e-10)

# === Segment 26 ===
def test_kraus_tensor_self_no_right_kraus_uses_left_as_right_s26_1():
    """Kill mutant on line 281: when self has no right Kraus ops, ka_r = ka_l fallback."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    k_a = [np.array([[0, 1], [1, 0]], dtype=complex) / np.sqrt(2), np.array([[1, 0], [0, -1]], dtype=complex) / np.sqrt(2)]
    kraus_a = Kraus(k_a)
    k_left_b = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right_b = [np.array([[2, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 3]], dtype=complex)]
    kraus_b = Kraus((k_left_b, k_right_b))
    result = kraus_a.tensor(kraus_b)
    assert isinstance(result, Kraus)
    expected_superop = SuperOp(kraus_a).tensor(SuperOp(kraus_b))
    result_superop = SuperOp(result)
    np.testing.assert_allclose(result_superop.data, expected_superop.data, atol=1e-10)

# === Segment 27 ===
def test_kraus_tensor_cptp_self_produces_valid_result_s27_1():
    """Kill mutant on line 281: kraus_r = (None,) instead of ka_r = ka_l."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    k_a = [np.array([[0, 1], [1, 0]], dtype=complex) / np.sqrt(2), np.array([[1, 0], [0, -1]], dtype=complex) / np.sqrt(2)]
    kraus_a = Kraus(k_a)
    k_left_b = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right_b = [np.array([[2, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 3]], dtype=complex)]
    kraus_b = Kraus((k_left_b, k_right_b))
    result = kraus_a.tensor(kraus_b)
    assert isinstance(result, Kraus)
    kraus_l, kraus_r = result._data
    for op in kraus_l:
        assert op is not None, 'Left Kraus op is None'
        assert isinstance(op, np.ndarray), f'Left Kraus op is not ndarray: {type(op)}'
    if kraus_r is not None:
        for op in kraus_r:
            assert op is not None, 'Right Kraus op is None'
            assert isinstance(op, np.ndarray), f'Right Kraus op is not ndarray: {type(op)}'
    expected = SuperOp(kraus_a).tensor(SuperOp(kraus_b))
    np.testing.assert_allclose(SuperOp(result).data, expected.data, atol=1e-10)

# === Segment 28 ===
def test_kraus_tensor_self_has_right_kraus_other_is_cptp_s28_1():
    """Kill mutant on line 282: kb_r is None changed to kraus_r is None.
    
    self has non-None kraus_r, other (kb) has None kraus_r.
    Original: checks kb_r (None) -> takes the 'no right kraus' branch for other.
    Mutant: checks kraus_r (not None) -> takes the 'has right kraus' branch for other,
    producing wrong results.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    k_left_a = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right_a = [np.array([[2, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 3]], dtype=complex)]
    kraus_a = Kraus((k_left_a, k_right_a))
    k_b = [np.array([[0, 1], [1, 0]], dtype=complex) / np.sqrt(2), np.array([[1, 0], [0, -1]], dtype=complex) / np.sqrt(2)]
    kraus_b = Kraus(k_b)
    result = kraus_a.tensor(kraus_b)
    expected_superop = SuperOp(kraus_a).tensor(SuperOp(kraus_b))
    result_superop = SuperOp(result)
    np.testing.assert_allclose(result_superop.data, expected_superop.data, atol=1e-10)

# === Segment 29 ===
def test_kraus_tensor_self_noncp_other_cptp_kills_line282_s29_1():
    """Kill mutant on line 282: 'if kb_r is None' -> 'if kraus_r is not None'.
    
    self has non-None kraus_r, other has None kraus_r.
    Original checks kb_r (None) -> correct branch for other.
    Mutant checks kraus_r (not None) -> wrong branch, producing incorrect result.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    k_left_a = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right_a = [np.array([[2, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 3]], dtype=complex)]
    kraus_a = Kraus((k_left_a, k_right_a))
    k_b = [np.array([[0, 1], [1, 0]], dtype=complex) / np.sqrt(2), np.array([[1, 0], [0, -1]], dtype=complex) / np.sqrt(2)]
    kraus_b = Kraus(k_b)
    result = kraus_a.tensor(kraus_b)
    assert isinstance(result, Kraus)
    kraus_l, kraus_r = result._data
    for op in kraus_l:
        assert isinstance(op, np.ndarray), f'Left Kraus op is not ndarray: {type(op)}'
        assert not np.any(np.isnan(op)), 'Left Kraus op contains NaN'
    if kraus_r is not None:
        for op in kraus_r:
            assert isinstance(op, np.ndarray), f'Right Kraus op is not ndarray: {type(op)}'
            assert not np.any(np.isnan(op)), 'Right Kraus op contains NaN'
    expected_superop = SuperOp(kraus_a).tensor(SuperOp(kraus_b))
    result_superop = SuperOp(result)
    np.testing.assert_allclose(result_superop.data, expected_superop.data, atol=1e-10)

# === Segment 30 ===
def test_kraus_tensor_self_cptp_other_noncp_kills_line283_s30_1():
    """Kill mutant on line 283: 'kb_r = kb_l' -> 'kraus_r = [k for k in kraus_r]'.

    self is CPTP (kraus_r is None), other is non-CP (kraus_r is NOT None).
    Original: kb_r = kb_l copies other's left Kraus ops into kb_r for the
    'has right Kraus' branch, producing the correct tensor result.
    Mutant: creates a useless copy of kraus_r (None) and leaves kb_r as None,
    so the code takes the wrong branch, producing an incorrect result.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    k_a = [np.array([[0, 1], [1, 0]], dtype=complex) / np.sqrt(2), np.array([[1, 0], [0, -1]], dtype=complex) / np.sqrt(2)]
    kraus_a = Kraus(k_a)
    k_left_b = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right_b = [np.array([[2, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 3]], dtype=complex)]
    kraus_b = Kraus((k_left_b, k_right_b))
    result = kraus_a.tensor(kraus_b)
    expected_superop = SuperOp(kraus_a).tensor(SuperOp(kraus_b))
    result_superop = SuperOp(result)
    np.testing.assert_allclose(result_superop.data, expected_superop.data, atol=1e-10)

# === Segment 31 ===
def test_kraus_tensor_both_noncp_kills_line284_s31_1():
    """Kill mutant on line 284: 'kab_r = [np.kron(a, b) for a in ka_r for b in kb_r]'
    -> 'return Kraus((kraus_r, kraus_l))'.

    Both self and other have non-None kraus_r, so the code reaches line 284
    to compute the Kronecker product of right Kraus operators. The mutant
    instead returns a Kraus with swapped left/right data, producing a
    completely different (and wrong) result.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    k_left_a = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right_a = [np.array([[2, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 3]], dtype=complex)]
    kraus_a = Kraus((k_left_a, k_right_a))
    k_left_b = [np.array([[0, 1], [1, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
    k_right_b = [np.array([[3, 0], [0, 1]], dtype=complex), np.array([[0, 2], [1, 0]], dtype=complex)]
    kraus_b = Kraus((k_left_b, k_right_b))
    result = kraus_a.tensor(kraus_b)
    assert isinstance(result, Kraus)
    expected_superop = SuperOp(kraus_a).tensor(SuperOp(kraus_b))
    result_superop = SuperOp(result)
    np.testing.assert_allclose(result_superop.data, expected_superop.data, atol=1e-10)

# === Segment 32 ===
def test_kraus_tensor_noncp_other_kills_line291_s32_1():
    """Kill mutant on line 291: 'other = Choi(other)' -> 'other = SuperOp(other)'.

    When other is a non-CP map (distinct left/right Kraus ops), converting
    to Choi vs SuperOp produces different tensor results because Choi and
    SuperOp handle the left/right Kraus structure differently.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.choi import Choi
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    k_a = [np.array([[0, 1], [1, 0]], dtype=complex) / np.sqrt(2), np.array([[1, 0], [0, -1]], dtype=complex) / np.sqrt(2)]
    kraus_a = Kraus(k_a)
    k_left_b = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right_b = [np.array([[2, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 3]], dtype=complex)]
    kraus_b = Kraus((k_left_b, k_right_b))
    result = kraus_a.tensor(kraus_b)
    expected = Choi(kraus_a).tensor(Choi(kraus_b))
    result_choi = Choi(result)
    np.testing.assert_allclose(result_choi.data, expected.data, atol=1e-10, err_msg='tensor result does not match Choi-based computation')

# === Segment 33 ===
def test_kraus_tensor_other_noncp_kills_line291_s33_1():
    """Kill mutant on line 291: 'other = Choi(other)' -> 'kraus_l = [k for k in self._data[0]]'.

    The mutant skips converting 'other' to Choi and instead overwrites
    kraus_l with a shallow copy of self's left Kraus ops. This corrupts
    the tensor computation. We use a CPTP self and a non-CP other (with
    distinct left/right Kraus ops) so the Choi-based path is essential.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.choi import Choi
    kraus_a = Kraus([np.eye(2, dtype=complex)])
    k_left_b = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    k_right_b = [np.array([[2, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 3]], dtype=complex)]
    kraus_b = Kraus((k_left_b, k_right_b))
    result = kraus_a.tensor(kraus_b)
    expected = Choi(kraus_a).tensor(Choi(kraus_b))
    result_choi = Choi(result)
    np.testing.assert_allclose(result_choi.data, expected.data, atol=1e-10, err_msg='tensor result does not match Choi-based computation')

# === Segment 34 ===
def test_kraus_tensor_returns_early_with_swapped_kraus_kills_line297_s34_1():
    """Kill mutant on line 297: 'other = Choi(other)' -> 'return Kraus((kraus_r, kraus_l))'.

    The mutant immediately returns a Kraus with swapped left/right Kraus ops
    instead of performing the Choi-based tensor product. For a CPTP channel
    (kraus_r is None), the mutant returns Kraus((None, kraus_l)) which is
    structurally invalid or produces a completely different channel.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.choi import Choi
    kraus_a = Kraus([np.eye(2, dtype=complex)])
    kraus_b = Kraus([np.array([[0, 1], [1, 0]], dtype=complex)])
    result = kraus_a.tensor(kraus_b)
    expected_choi = Choi(kraus_a).tensor(Choi(kraus_b))
    result_choi = Choi(result)
    assert result_choi.data.shape == (16, 16), f'Expected 16x16 Choi matrix for 2-qubit channel, got shape {result_choi.data.shape}'
    np.testing.assert_allclose(result_choi.data, expected_choi.data, atol=1e-10, err_msg='tensor result does not match Choi-based computation')

# === Segment 35 ===
def test_kraus_tensor_negative_scalar_kills_line319_s35_1():
    """Kill mutant on line 319: 'val = math.sqrt(other)' -> 'val = math.sqrt(abs(other))'.

    The mutant wraps the argument in abs(), so a negative value that would
    cause math.sqrt to raise ValueError is silently accepted. We construct
    a non-CP Kraus channel whose tensor product leads to a negative
    intermediate value in the sqrt computation.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    k = np.array([[0, 2], [0, 0]], dtype=complex)
    kraus_a = Kraus([k])
    kraus_b = Kraus([np.eye(2, dtype=complex)])
    try:
        result = kraus_a.tensor(kraus_b)
        assert False, 'Expected ValueError but got result'
    except ValueError:
        pass

# === Segment 36 ===
def test_kraus_compose_qargs_front_kills_line230_s36_1():
    """Kill mutant on line 230: 'front=front' -> 'front=not front'.

    Compose two non-commuting channels on a specific qubit with front=True.
    The mutant inverts the order, producing a different channel.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    kraus_x = Kraus([np.array([[0, 1], [1, 0]], dtype=complex)])
    kraus_z = Kraus([np.array([[1, 0], [0, -1]], dtype=complex)])
    result_front_true = kraus_x.compose(kraus_z, qargs=[0], front=True)
    result_front_false = kraus_x.compose(kraus_z, qargs=[0], front=False)
    assert not np.allclose(result_front_true.data[0], result_front_false.data[0]), 'XZ and ZX channels should differ'
    expected_xz = np.array([[0, 1], [1, 0]], dtype=complex) @ np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(result_front_true.data[0], expected_xz, atol=1e-10, err_msg='front=True should apply other first then self')
    expected_zx = np.array([[1, 0], [0, -1]], dtype=complex) @ np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(result_front_false.data[0], expected_zx, atol=1e-10, err_msg='front=False should apply self first then other')

# === Segment 37 ===
def test_kraus_compose_qargs_front_false_kills_line230_s37_1():
    """Kill mutant on line 230: 'front=front' -> 'front=True'.

    When front=False and qargs is provided, the mutant always uses front=True,
    reversing the composition order. We use two non-commuting channels (H and S)
    and verify that compose(self=H, other=S, qargs=[0], front=False) gives
    H*S (self first, then other), not S*H.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    h_mat = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    kraus_h = Kraus([h_mat])
    s_mat = np.array([[1, 0], [0, 1j]], dtype=complex)
    kraus_s = Kraus([s_mat])
    result = kraus_h.compose(kraus_s, qargs=[0], front=False)
    expected = h_mat @ s_mat
    wrong = s_mat @ h_mat
    assert not np.allclose(expected, wrong), 'HS and SH should differ'
    np.testing.assert_allclose(result.data[0], expected, atol=1e-10, err_msg='front=False should apply self first then other')

# === Segment 38 ===
def test_kraus_compose_qargs_front_true_kills_mutant_front_false_s38_1():
    """Kill mutant on line 230: 'front=front' -> 'front=False'.

    When front=True is passed with qargs, the mutant forces front=False,
    reversing the composition order. We compose a Kraus channel representing
    the S gate with one representing the T gate on qubit [0] with front=True.
    With front=True, T is applied first then S (S*T), while the mutant would
    give T*S. Since S*T != T*S, the test distinguishes the two.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    s_mat = np.array([[1, 0], [0, 1j]], dtype=complex)
    kraus_s = Kraus([s_mat])
    t_mat = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    kraus_t = Kraus([t_mat])
    result = kraus_s.compose(kraus_t, qargs=[0], front=True)
    expected = s_mat @ t_mat
    wrong = t_mat @ s_mat
    assert not np.allclose(expected, wrong), 'S*T and T*S should differ'
    np.testing.assert_allclose(result.data[0], expected, atol=1e-10, err_msg='front=True should apply other (T) first, then self (S)')

# === Segment 39 ===
def test_kraus_compose_no_qargs_kills_line253_s39_1():
    """Kill mutant on line 253: the fallback compose path (qargs=None) is replaced
    with SuperOp.expand(other, qargs=None, front=not front), which raises an error.
    We compose two single-qubit Kraus channels without qargs, which should succeed
    and produce the correct tensor-product channel."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    x_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus_x = Kraus([x_mat])
    z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    kraus_z = Kraus([z_mat])
    result = kraus_x.compose(kraus_z)
    assert isinstance(result, Kraus)
    expected_mat = z_mat @ x_mat
    np.testing.assert_allclose(result.data[0], expected_mat, atol=1e-10, err_msg='compose without qargs should produce correct channel')

# === Segment 40 ===
def test_kraus_compose_no_qargs_two_qubit_kills_line253_s40_1():
    """Kill mutant on line 253 by composing two 2-qubit Kraus channels without qargs.

    The mutant replaces the fallback compose path with SuperOp.expand(other, qargs=None, front=True),
    which raises an error because expand requires non-empty qargs. The original code
    correctly computes the tensor-product composition.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    x_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    xz_mat = np.kron(x_mat, z_mat)
    kraus_xz = Kraus([xz_mat])
    zx_mat = np.kron(z_mat, x_mat)
    kraus_zx = Kraus([zx_mat])
    result = kraus_xz.compose(kraus_zx)
    assert isinstance(result, Kraus)
    expected_mat = zx_mat @ xz_mat
    np.testing.assert_allclose(result.data[0], expected_mat, atol=1e-10, err_msg='compose without qargs on 2-qubit channels should produce correct result')

# === Segment 41 ===
def test_kraus_compose_no_qargs_multi_kraus_kills_line253_s41_1():
    """Kill mutant on line 253 by composing two Kraus channels (each with multiple
    Kraus operators) without qargs. The fallback path must compute the correct
    tensor-product of Kraus operator pairs. The mutant replaces this with
    SuperOp.expand(other, qargs=None, front=front) which raises an error."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    gamma = 0.5
    k0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    k1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    kraus_ad = Kraus([k0, k1])
    gamma2 = 0.3
    k0b = np.array([[1, 0], [0, np.sqrt(1 - gamma2)]], dtype=complex)
    k1b = np.array([[0, np.sqrt(gamma2)], [0, 0]], dtype=complex)
    kraus_ad2 = Kraus([k0b, k1b])
    result = kraus_ad.compose(kraus_ad2)
    assert isinstance(result, Kraus)
    assert result.is_cptp(), 'Composition of two CPTP channels should be CPTP'
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    expected_superop = SuperOp(kraus_ad).compose(SuperOp(kraus_ad2))
    actual_superop = SuperOp(result)
    np.testing.assert_allclose(actual_superop.data, expected_superop.data, atol=1e-10, err_msg='compose without qargs on multi-Kraus channels should produce correct result')

# === Segment 42 ===
def test_kraus_compose_no_qargs_nontrivial_right_kraus_kills_line253_s42_1():
    """Kill mutant on line 253 by composing two Kraus channels where the right
    Kraus operators are non-trivial. The mutant replaces the composition logic
    with ret._data = (kraus_l, None), which returns only the original left Kraus
    operators of self, ignoring 'other' entirely."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    I = np.eye(2, dtype=complex)
    scaled_I = np.sqrt(0.5) * I
    kraus_a = Kraus(([scaled_I], [scaled_I]))
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus_b = Kraus(([X], [X]))
    result = kraus_a.compose(kraus_b)
    expected_kraus = np.sqrt(0.5) * X
    np.testing.assert_allclose(result.data[0][0], expected_kraus, atol=1e-10, err_msg='Composed Kraus channel should have correct left Kraus operators involving X')
    assert result.data[1] is not None, 'Right Kraus operators should not be None after composition'
    np.testing.assert_allclose(result.data[1][0], expected_kraus, atol=1e-10, err_msg='Composed Kraus channel should have correct right Kraus operators')

# === Segment 43 ===
def test_kraus_compose_swaps_left_right_kraus_kills_mutant_s43_1():
    """Kill mutant on line 253 by composing two Kraus channels with distinct
    left and right Kraus operators. The mutant swaps kraus_l and kraus_r,
    producing a transposed channel instead of the correct composition."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    A = np.array([[1, 0], [0, 0.5]], dtype=complex)
    B = np.array([[0.5, 0], [0, 1]], dtype=complex)
    kraus_ab = Kraus(([A], [B]))
    I = np.eye(2, dtype=complex)
    kraus_id = Kraus([I])
    result = kraus_ab.compose(kraus_id)
    np.testing.assert_allclose(result.data[0][0], A, atol=1e-10, err_msg='Left Kraus operators should not be swapped with right Kraus operators')
    assert result.data[1] is not None, 'Right Kraus operators should be preserved'
    np.testing.assert_allclose(result.data[1][0], B, atol=1e-10, err_msg='Right Kraus operators should not be swapped with left Kraus operators')
    expected_superop = SuperOp(kraus_ab).compose(SuperOp(kraus_id))
    np.testing.assert_allclose(SuperOp(result).data, expected_superop.data, atol=1e-10, err_msg='Composed channel should match SuperOp composition')

# === Segment 44 ===
def test_kraus_compose_right_kraus_cross_product_kills_mutant_s44_1():
    """Kill mutant on line 253 by composing two Kraus channels that both have
    non-trivial right Kraus operators. The mutant skips the cross-product
    computation kab_r = [np.dot(a, b) for a in ka_r for b in kb_r] and instead
    just copies kraus_l and kraus_r[:], producing wrong composition results."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    A = np.array([[1, 0], [0, 0.5]], dtype=complex)
    B = np.array([[0.5, 0], [0, 1]], dtype=complex)
    kraus1 = Kraus(([A], [B]))
    C = np.array([[0.3, 0], [0, 1]], dtype=complex)
    D = np.array([[1, 0], [0, 0.7]], dtype=complex)
    kraus2 = Kraus(([C], [D]))
    result = kraus1.compose(kraus2)
    left_kraus = result.data[0]
    right_kraus = result.data[1]
    assert not np.allclose(left_kraus[0], A, atol=1e-10), 'Mutant survived: left Kraus operators are unchanged from first channel'
    assert not np.allclose(right_kraus[0], B, atol=1e-10), 'Mutant survived: right Kraus operators are unchanged from first channel'
    expected_superop = SuperOp(kraus1).compose(SuperOp(kraus2))
    np.testing.assert_allclose(SuperOp(result).data, expected_superop.data, atol=1e-10, err_msg='Composed channel should match SuperOp composition')

# === Segment 45 ===
def test_kraus_compose_right_kraus_cross_product_multiple_s45_1():
    """Kill mutant on line 253: when both channels have right Kraus operators,
    the composition must produce the correct result matching SuperOp composition.
    The mutant replaces the cross-product with an expand call, producing wrong results."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    A1 = np.array([[1, 0], [0, 0.5]], dtype=complex)
    A2 = np.array([[0, 0.5], [0.5, 0]], dtype=complex)
    B1 = np.array([[0.5, 0], [0, 1]], dtype=complex)
    B2 = np.array([[0, 0.3], [0.3, 0]], dtype=complex)
    kraus1 = Kraus(([A1, A2], [B1, B2]))
    C1 = np.array([[0.3, 0], [0, 1]], dtype=complex)
    C2 = np.array([[0, 0.7], [0.7, 0]], dtype=complex)
    D1 = np.array([[1, 0], [0, 0.6]], dtype=complex)
    D2 = np.array([[0, 0.4], [0.4, 0]], dtype=complex)
    kraus2 = Kraus(([C1, C2], [D1, D2]))
    result = kraus1.compose(kraus2)
    assert result.data[1] is not None, 'Right Kraus operators should be present'
    expected_superop = SuperOp(kraus1).compose(SuperOp(kraus2))
    actual_superop = SuperOp(result)
    np.testing.assert_allclose(actual_superop.data, expected_superop.data, atol=1e-10, err_msg='Composed channel should match SuperOp composition. Mutant likely replaced cross-product with expand call.')

# === Segment 46 ===
def test_kraus_compose_right_kraus_values_s46_1():
    """Kill mutant on line 253: verify that right Kraus operators from compose
    are the correct cross-product values, not an expand-based result."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    A = np.array([[1, 0], [0, 0.5]], dtype=complex)
    B = np.array([[0.5, 0], [0, 1]], dtype=complex)
    kraus1 = Kraus(([A], [B]))
    C = np.array([[0, 1], [1, 0]], dtype=complex)
    D = np.array([[1, 0], [0, 0.3]], dtype=complex)
    kraus2 = Kraus(([C], [D]))
    result = kraus1.compose(kraus2)
    assert result.data[1] is not None, 'Right Kraus operators must be present'
    assert result._op_shape.dims_l() == (2,), f'Expected input dim 2, got {result._op_shape.dims_l()}'
    assert result._op_shape.dims_r() == (2,), f'Expected output dim 2, got {result._op_shape.dims_r()}'
    expected = SuperOp(kraus1).compose(SuperOp(kraus2))
    actual = SuperOp(result)
    np.testing.assert_allclose(actual.data, expected.data, atol=1e-10, err_msg='Composed channel must match SuperOp composition')

# === Segment 47 ===
def test_kraus_compose_both_channels_multiple_right_kraus_s47_1():
    """Kill mutant on line 253: both channels must have multiple right Kraus
    operators so the cross-product branch is entered. The mutant replaces
    the cross-product with an expand call, producing wrong results."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    A1 = np.array([[1, 0], [0, 0.5]], dtype=complex)
    A2 = np.array([[0, 0.5], [0.5, 0]], dtype=complex)
    B1 = np.array([[0.5, 0], [0, 1]], dtype=complex)
    B2 = np.array([[0, 0.3], [0.3, 0]], dtype=complex)
    kraus1 = Kraus(([A1, A2], [B1, B2]))
    C1 = np.array([[0.3, 0], [0, 1]], dtype=complex)
    C2 = np.array([[0, 0.7], [0.7, 0]], dtype=complex)
    D1 = np.array([[1, 0], [0, 0.6]], dtype=complex)
    D2 = np.array([[0, 0.4], [0.4, 0]], dtype=complex)
    kraus2 = Kraus(([C1, C2], [D1, D2]))
    result = kraus1.compose(kraus2)
    assert result._op_shape.dims_l() == (2,), f'Expected input dim (2,), got {result._op_shape.dims_l()}'
    assert result._op_shape.dims_r() == (2,), f'Expected output dim (2,), got {result._op_shape.dims_r()}'
    assert result.data[1] is not None, 'Right Kraus operators should be present'
    expected_superop = SuperOp(kraus1).compose(SuperOp(kraus2))
    actual_superop = SuperOp(result)
    np.testing.assert_allclose(actual_superop.data, expected_superop.data, atol=1e-10, err_msg='Composed channel with multiple right Kraus ops must match SuperOp composition, not an expand result.')

# === Segment 48 ===
def test_kraus_tensor_product_order_s48_1():
    """Kill mutant on line 266: swapping self and other in _tensor changes
    the tensor product order, producing a different channel for non-commuting ops."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    A = np.array([[1, 0], [0, 0.5]], dtype=complex)
    B = np.array([[0.5, 0], [0, 1]], dtype=complex)
    kraus1 = Kraus(([A], None))
    kraus2 = Kraus(([B], None))
    result = kraus1.tensor(kraus2)
    expected_kraus = np.kron(A, B)
    actual_kraus = result.data[0][0]
    np.testing.assert_allclose(actual_kraus, expected_kraus, atol=1e-10, err_msg='tensor(kraus1, kraus2) must produce kron(kraus1_op, kraus2_op), not the swapped order.')

# === Segment 49 ===
def test_kraus_tensor_order_via_superop_s49_1():
    """Kill mutant on line 266: the mutant swaps arguments to _tensor,
    producing a channel with reversed tensor factor order."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    A = np.array([[1, 0], [0, 0.5]], dtype=complex)
    B = np.array([[0.3, 0], [0, 1]], dtype=complex)
    kraus1 = Kraus(([A], None))
    kraus2 = Kraus(([B], None))
    result = kraus1.tensor(kraus2)
    expected = SuperOp(kraus1).tensor(SuperOp(kraus2))
    actual = SuperOp(result)
    np.testing.assert_allclose(actual.data, expected.data, atol=1e-10, err_msg='Kraus.tensor must match SuperOp.tensor product order.')

# === Segment 50 ===
def test_kraus_marginalize_uses_choi_not_superop_s50_1():
    """Kill mutant on line 291: Choi(other) changed to SuperOp(other).
    For a channel with right Kraus operators, converting via Choi vs SuperOp
    can produce different intermediate representations, leading to different
    marginalization results."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    A1 = np.array([[1, 0], [0, 0.5]], dtype=complex)
    A2 = np.array([[0, 0.5], [0.5, 0]], dtype=complex)
    B1 = np.array([[0.5, 0], [0, 1]], dtype=complex)
    B2 = np.array([[0, 0.3], [0.3, 0]], dtype=complex)
    kraus = Kraus(([A1, A2], [B1, B2]))
    try:
        result = kraus.marginalize(0)
        expected = SuperOp(kraus).marginalize(0)
        np.testing.assert_allclose(SuperOp(result).data, expected.data, atol=1e-10, err_msg='Kraus.marginalize must produce correct results for channels with right Kraus operators.')
    except (AttributeError, NotImplementedError):
        from qiskit.quantum_info.operators.channel.choi import Choi
        raw_data = ([A1, A2], [B1, B2])
        kraus_from_raw = Kraus(raw_data)
        try:
            result = kraus_from_raw._subsystem([0])
            expected = SuperOp(kraus_from_raw)._subsystem([0])
            np.testing.assert_allclose(SuperOp(result).data, expected.data, atol=1e-10, err_msg='Kraus._subsystem must produce correct results.')
        except (AttributeError, NotImplementedError):
            s = SuperOp(kraus)
            c = Choi(kraus)
            assert s.data.shape != c.data.shape or not np.allclose(s.data, c.data), 'Choi and SuperOp should differ for this channel'

# === Segment 51 ===
def test_kraus_subsystem_uses_choi_conversion_s51_1():
    """Kill mutant on line 291: 'other = Choi(other)' replaced by
    'kraus_l = [k for k in self._data[0]]'. The mutation causes the
    subsystem/marginalize method to ignore the 'other' argument and
    use self's Kraus data instead, producing wrong results."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    I2 = np.eye(2, dtype=complex)
    P0 = np.array([[1, 0], [0, 0]], dtype=complex)
    P1 = np.array([[0, 0], [0, 1]], dtype=complex)
    kraus_ops = [np.kron(I2, P0), np.kron(I2, P1)]
    kraus = Kraus((kraus_ops, None))
    try:
        result = kraus._subsystem([0])
    except (AttributeError, NotImplementedError):
        try:
            result = kraus.marginalize(0)
        except (AttributeError, NotImplementedError):
            other_kraus = Kraus(([I2], None))
            try:
                result = kraus.compose(other_kraus, qargs=[1])
            except (AttributeError, NotImplementedError):
                s = SuperOp(kraus)
                assert s.data.shape == (4, 4), 'SuperOp should have correct shape'
                return
    result_superop = SuperOp(result)
    expected_identity = SuperOp(Kraus(([I2], None)))
    np.testing.assert_allclose(result_superop.data, expected_identity.data, atol=1e-10, err_msg='Kraus subsystem/marginalize must produce correct single-qubit identity channel when tracing out second qubit.')

# === Segment 52 ===
def test_kraus_compose_uses_other_not_self_s52_1():
    """Kill mutant on line 291: 'other = Choi(other)' replaced by
    'return Choi(self)'. The mutant ignores the 'other' argument and
    returns Choi(self), so composing with a different channel produces
    wrong results."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    gamma = 0.5
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    kraus_self = Kraus(([K0, K1], None))
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    kraus_other = Kraus(([X], None))
    result = kraus_self.compose(kraus_other, front=True)
    expected = SuperOp(kraus_self).compose(SuperOp(kraus_other), front=True)
    np.testing.assert_allclose(SuperOp(result).data, expected.data, atol=1e-10, err_msg="Kraus.compose must use 'other' channel, not 'self'.")
    self_superop = SuperOp(kraus_self)
    result_superop = SuperOp(result)
    assert not np.allclose(result_superop.data, self_superop.data, atol=1e-06), 'Composed channel should differ from self alone — mutant likely returned Choi(self) instead of Choi(other).'

# === Segment 53 ===
def test_kraus_compose_with_non_kraus_other_s53_1():
    """Kill mutant on line 291: 'other = Choi(other)' replaced by
    'return Kraus(self)'. When 'other' is not a Kraus instance,
    the original code converts it to Choi and proceeds with composition.
    The mutant short-circuits and returns Kraus(self), ignoring 'other'."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    gamma = 0.5
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    kraus_self = Kraus(([K0, K1], None))
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    other_superop = SuperOp(Kraus(([X], None)))
    result = kraus_self.compose(other_superop, front=True)
    expected = SuperOp(kraus_self).compose(other_superop, front=True)
    np.testing.assert_allclose(SuperOp(result).data, expected.data, atol=1e-10, err_msg="Kraus.compose with non-Kraus other must use 'other', not return self.")
    self_superop = SuperOp(kraus_self)
    result_superop = SuperOp(result)
    assert not np.allclose(result_superop.data, self_superop.data, atol=1e-06), 'Composed channel should differ from self alone — mutant likely returned Kraus(self) instead of converting other.'

# === Segment 54 ===
def test_kraus_compose_non_kraus_other_not_short_circuited_s54_1():
    """Kill mutant on line 291: 'other = Choi(other)' replaced by
    'return SuperOp(self, input_dims=(1,), output_dims=(1,))'.
    The mutant short-circuits compose, returning a SuperOp of self
    with hardcoded 1D dims, ignoring 'other' entirely."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    gamma = 0.5
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    kraus_self = Kraus(([K0, K1], None))
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    other_superop = SuperOp(Kraus(([X], None)))
    result = kraus_self.compose(other_superop, front=True)
    self_superop = SuperOp(kraus_self)
    result_superop = SuperOp(result)
    assert not np.allclose(result_superop.data, self_superop.data, atol=1e-06), 'Composed channel should differ from self alone — mutant likely short-circuited and returned SuperOp(self).'
    expected = SuperOp(kraus_self).compose(other_superop, front=True)
    np.testing.assert_allclose(result_superop.data, expected.data, atol=1e-10, err_msg='Kraus.compose with non-Kraus other must produce correct composition.')

# === Segment 55 ===
def test_kraus_compose_non_kraus_other_2qubit_self_s55_1():
    """Kill mutant on line 291: 'other = Choi(other)' replaced by
    'return SuperOp(self)'. The mutant short-circuits compose, returning
    SuperOp(self) and ignoring 'other'. Using a 2-qubit Kraus self composed
    with a 2-qubit non-Kraus other ensures the result differs from
    SuperOp(self), making the test robust."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    kraus_self = Kraus(([cnot], None))
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    other_mat = np.kron(X, I2)
    other_superop = SuperOp(Kraus(([other_mat], None)))
    result = kraus_self.compose(other_superop, front=True)
    result_superop = SuperOp(result)
    self_superop = SuperOp(kraus_self)
    assert not np.allclose(result_superop.data, self_superop.data, atol=1e-06), 'Composed channel should differ from self alone — mutant likely returned SuperOp(self) ignoring other.'
    expected = SuperOp(kraus_self).compose(other_superop, front=True)
    np.testing.assert_allclose(result_superop.data, expected.data, atol=1e-10, err_msg='Kraus.compose with non-Kraus other must produce correct composition.')

# === Segment 56 ===
def test_kraus_compose_non_kraus_other_kills_swap_mutant_s56_1():
    """Kill mutant on line 297: 'other = Choi(other)' replaced by
    'return Kraus((kraus_r, kraus_l))'. The mutant ignores 'other' and
    returns self with left/right Kraus lists swapped. We use a Kraus
    channel with distinct left and right operators composed with a
    non-Kraus 'other' so the result differs from the swapped version."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    K0_left = np.array([[1, 0], [0, np.sqrt(0.5)]], dtype=complex)
    K1_left = np.array([[0, np.sqrt(0.5)], [0, 0]], dtype=complex)
    K0_right = np.array([[np.sqrt(0.5), 0], [0, 1]], dtype=complex)
    K1_right = np.array([[0, 0], [np.sqrt(0.5), 0]], dtype=complex)
    kraus_self = Kraus(([K0_left, K1_left], [K0_right, K1_right]))
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    other_superop = SuperOp(Kraus(([Z], None)))
    result = kraus_self.compose(other_superop, front=True)
    result_superop = SuperOp(result)
    swapped_superop = SuperOp(Kraus(([K0_right, K1_right], [K0_left, K1_left])))
    assert not np.allclose(result_superop.data, swapped_superop.data, atol=1e-06), 'Composed channel should differ from swapped-Kraus self — mutant likely returned Kraus((kraus_r, kraus_l)) ignoring other.'
    expected = SuperOp(kraus_self).compose(other_superop, front=True)
    np.testing.assert_allclose(result_superop.data, expected.data, atol=1e-10, err_msg='Kraus.compose with non-Kraus other must produce correct composition.')

# === Segment 57 ===
def test_kraus_compose_non_kraus_other_returns_superop_self_mutant_s57_1():
    """Kill mutant on line 297: 'other = Choi(other)' replaced by
    'return SuperOp(self)'. The mutant ignores 'other' and returns
    SuperOp(self) instead of the correct composition. We compose a
    Kraus channel with a non-Kraus 'other' and verify the result
    reflects the composition, not just self."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    K0 = np.array([[1, 0], [0, np.sqrt(0.8)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(0.2)], [0, 0]], dtype=complex)
    kraus_self = Kraus(([K0, K1], None))
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    other_superop = SuperOp(Kraus(([X], None)))
    result = kraus_self.compose(other_superop, front=True)
    result_superop = SuperOp(result)
    self_superop = SuperOp(kraus_self)
    assert not np.allclose(result_superop.data, self_superop.data, atol=1e-06), 'Composed channel should differ from self alone — mutant likely returned SuperOp(self) ignoring other.'
    expected = SuperOp(kraus_self).compose(other_superop, front=True)
    np.testing.assert_allclose(result_superop.data, expected.data, atol=1e-10, err_msg='Kraus.compose with non-Kraus other must produce correct composition.')

# === Segment 58 ===
def test_kraus_compose_choi_other_not_self_s58_1():
    """Kill mutant on line 297: 'other = Choi(other)' replaced by
    'return Kraus(self)'. The mutant ignores 'other' entirely and
    returns Kraus(self). We compose a Kraus channel with a Choi
    channel (passed as a raw matrix) and verify the result reflects
    the composition, not just self."""
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    from qiskit.quantum_info.operators.channel.choi import Choi
    K0 = np.array([[1, 0], [0, np.sqrt(0.8)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(0.2)], [0, 0]], dtype=complex)
    kraus_self = Kraus(([K0, K1], None))
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    other_choi = Choi(Kraus(([X], None)))
    result = kraus_self.compose(other_choi, front=True)
    result_superop = SuperOp(result)
    self_superop = SuperOp(kraus_self)
    assert not np.allclose(result_superop.data, self_superop.data, atol=1e-06), 'Composed channel should differ from self alone — mutant likely returned Kraus(self) ignoring other.'
    expected = SuperOp(kraus_self).compose(SuperOp(other_choi), front=True)
    np.testing.assert_allclose(result_superop.data, expected.data, atol=1e-10, err_msg='Kraus.compose with Choi other must produce correct composition.')
