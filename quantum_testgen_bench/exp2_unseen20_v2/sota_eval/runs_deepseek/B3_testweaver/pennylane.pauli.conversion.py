# === Segment 0 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.pauli.conversion import pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord

def test_pauli_sentence_from_pauli_word_s0_1():
    """A PauliWord should be converted to a PauliSentence with coefficient 1.0."""
    pw = PauliWord({0: 'X', 1: 'Y'})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert ps == PauliSentence({pw: 1.0})

def test_pauli_sentence_from_pauli_sentence_identity_s0_2():
    """A PauliSentence should be returned unchanged (same object)."""
    ps_in = PauliSentence({PauliWord({0: 'X'}): 0.5, PauliWord({1: 'Z'}): -1.0})
    ps_out = pauli_sentence(ps_in)
    assert ps_out is ps_in

def test_pauli_sentence_from_operator_with_pauli_rep_s0_3():
    """An operator with a pauli_rep should return that representation."""
    op = qml.PauliX(0) @ qml.PauliY(1)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert ps == PauliSentence({PauliWord({0: 'X', 1: 'Y'}): 1.0})

def test_pauli_sentence_from_hamiltonian_s0_4():
    """A Hamiltonian should be converted to a PauliSentence."""
    H = qml.Hamiltonian([0.5, -1.0], [qml.PauliX(0), qml.PauliZ(0) @ qml.PauliZ(1)])
    ps = pauli_sentence(H)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: 'X'}): 0.5, PauliWord({0: 'Z', 1: 'Z'}): -1.0})
    assert ps == expected

def test_pauli_sentence_from_linear_combination_s0_5():
    """A LinearCombination should be converted to a PauliSentence."""
    lc = qml.ops.LinearCombination([0.3, 0.7], [qml.PauliX(0), qml.PauliY(1)])
    ps = pauli_sentence(lc)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: 'X'}): 0.3, PauliWord({1: 'Y'}): 0.7})
    assert ps == expected

def test_pauli_sentence_from_sum_s0_6():
    """A Sum of Pauli operators should be converted to a PauliSentence."""
    op = qml.PauliX(0) + 2.0 * qml.PauliZ(1)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Z'}): 2.0})
    assert ps == expected

def test_pauli_sentence_from_sprod_s0_7():
    """A SProd should be converted to a PauliSentence."""
    op = 3.0 * qml.PauliX(0)
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert ps == PauliSentence({PauliWord({0: 'X'}): 3.0})

def test_pauli_sentence_from_prod_s0_8():
    """A Prod of Pauli operators should be converted to a PauliSentence."""
    op = qml.prod(qml.PauliX(0), qml.PauliZ(1))
    ps = pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert ps == PauliSentence({PauliWord({0: 'X', 1: 'Z'}): 1.0})

def test_pauli_sentence_raises_for_non_pauli_operator_s0_9():
    """An operator that is not a linear combination of Paulis should raise ValueError."""
    op = qml.RX(0.5, wires=0)
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        pauli_sentence(op)

def test_pauli_sentence_raises_for_unsupported_type_s0_10():
    """A non-operator input should raise an error."""
    with pytest.raises((ValueError, AttributeError)):
        pauli_sentence(42)

def test_pauli_sentence_identity_word_s0_11():
    """The identity PauliWord should be handled correctly."""
    pw = PauliWord({})
    ps = pauli_sentence(pw)
    assert isinstance(ps, PauliSentence)
    assert ps == PauliSentence({pw: 1.0})

def test_pauli_sentence_empty_hamiltonian_s0_12():
    """An empty Hamiltonian should convert to an empty PauliSentence."""
    H = qml.Hamiltonian([], [])
    ps = pauli_sentence(H)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 0

# === Segment 1 ===
import pytest
import pennylane as qml
from pennylane.pauli.conversion import is_pauli_sentence
from pennylane.pauli import PauliSentence, PauliWord

def test_is_pauli_sentence_with_pauli_sentence_s1_1():
    """A PauliSentence should be recognized as a Pauli sentence."""
    ps = PauliSentence({PauliWord({0: 'X', 1: 'Y'}): 1.0})
    assert is_pauli_sentence(ps) is True

def test_is_pauli_sentence_with_pauli_word_s1_2():
    """A PauliWord has a pauli_rep, so it should be recognized."""
    pw = PauliWord({0: 'X', 1: 'Z'})
    assert is_pauli_sentence(pw) is True

def test_is_pauli_sentence_with_pauli_operators_s1_3():
    """Pauli operators have a pauli_rep and should be recognized."""
    assert is_pauli_sentence(qml.PauliX(0)) is True
    assert is_pauli_sentence(qml.PauliY(1)) is True
    assert is_pauli_sentence(qml.PauliZ(2)) is True

def test_is_pauli_sentence_with_identity_s1_4():
    """Identity has a pauli_rep and should be recognized."""
    assert is_pauli_sentence(qml.Identity(0)) is True

def test_is_pauli_sentence_with_hamiltonian_s1_5():
    """A Hamiltonian of Pauli operators has a pauli_rep."""
    H = qml.Hamiltonian([1.0, 2.0], [qml.PauliX(0), qml.PauliZ(1)])
    assert is_pauli_sentence(H) is True

def test_is_pauli_sentence_with_non_pauli_operator_s1_6():
    """An operator without a pauli_rep should return False."""
    assert is_pauli_sentence(qml.RX(0.5, wires=0)) is False

def test_is_pauli_sentence_with_non_pauli_hamiltonian_s1_7():
    """A Hamiltonian containing non-Pauli operators should return False."""
    H = qml.Hamiltonian([1.0], [qml.RX(0.5, wires=0)])
    assert is_pauli_sentence(H) is False

def test_is_pauli_sentence_with_tensor_of_paulis_s1_8():
    """A tensor product of Pauli operators has a pauli_rep."""
    op = qml.PauliX(0) @ qml.PauliZ(1)
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_with_sum_of_paulis_s1_9():
    """A sum of Pauli operators has a pauli_rep."""
    op = qml.PauliX(0) + qml.PauliZ(1)
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_with_prod_of_paulis_s1_10():
    """A product of Pauli operators has a pauli_rep."""
    op = qml.prod(qml.PauliX(0), qml.PauliY(1))
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_with_sprod_of_paulis_s1_11():
    """A scalar product of a Pauli operator has a pauli_rep."""
    op = qml.s_prod(2.0, qml.PauliX(0))
    assert is_pauli_sentence(op) is True

def test_is_pauli_sentence_with_empty_pauli_sentence_s1_12():
    """An empty PauliSentence should still be recognized."""
    ps = PauliSentence({})
    assert is_pauli_sentence(ps) is True

def test_is_pauli_sentence_with_identity_pauli_word_s1_13():
    """The identity PauliWord should be recognized."""
    pw = PauliWord({})
    assert is_pauli_sentence(pw) is True

def test_is_pauli_sentence_with_arbitrary_operator_s1_14():
    """An arbitrary non-Pauli operator should return False."""
    assert is_pauli_sentence(qml.Hadamard(0)) is False
    assert is_pauli_sentence(qml.CNOT(wires=[0, 1])) is False

# === Segment 2 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse

def _dense_from_terms(coeffs, terms, num_qubits):
    """Reconstruct a dense matrix from (coeffs, terms) where terms are operator tensors."""
    dim = 2 ** num_qubits
    total = np.zeros((dim, dim), dtype=complex)
    for c, t in zip(coeffs, terms):
        total = total + c * qp.matrix(t, wire_order=range(num_qubits))
    return total

def test_generalized_pauli_decompose_sparse_basic_s2_1():
    """Test decomposition of a simple sparse matrix with known Pauli terms."""
    mat = sps.csr_matrix([[1, 0, 0.5, 0], [0, -1, 0, 0.5], [0.5, 0, -1, 0], [0, 0.5, 0, 1]])
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, wire_order=[0, 1])
    reconstructed = _dense_from_terms(coeffs, terms, 2)
    assert np.allclose(reconstructed, mat.toarray())
    term_strings = [str(t) for t in terms]
    assert any(('Z' in s and 'Z' in s for s in term_strings))

def test_generalized_pauli_decompose_sparse_pauli_flag_s2_2():
    """Test that pauli=True returns (char, wire) pairs."""
    mat = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, pauli=True)
    assert len(coeffs) == len(terms)
    for term in terms:
        assert isinstance(term, list)
        for entry in term:
            assert isinstance(entry, tuple)
            assert len(entry) == 2
            assert entry[0] in ('I', 'X', 'Y', 'Z')

def test_generalized_pauli_decompose_sparse_identity_s2_3():
    """Test decomposition of the identity matrix."""
    mat = sps.identity(4, format='csr', dtype=complex)
    coeffs, terms = _generalized_pauli_decompose_sparse(mat)
    reconstructed = _dense_from_terms(coeffs, terms, 2)
    assert np.allclose(reconstructed, np.eye(4))
    assert len(coeffs) == 1
    assert np.isclose(coeffs[0], 1.0)

def test_generalized_pauli_decompose_sparse_hide_identity_s2_4():
    """Test hide_identity removes identity factors from tensor products."""
    mat = sps.identity(4, format='csr', dtype=complex)
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, hide_identity=True)
    reconstructed = _dense_from_terms(coeffs, terms, 2)
    assert np.allclose(reconstructed, np.eye(4))

def test_generalized_pauli_decompose_sparse_padding_s2_5():
    """Test padding for non-power-of-two dimensions."""
    mat = sps.csr_matrix(np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, padding=True)
    reconstructed = _dense_from_terms(coeffs, terms, 2)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:3, :3] = mat.toarray()
    assert np.allclose(reconstructed, expected)

def test_generalized_pauli_decompose_sparse_no_padding_raises_s2_6():
    """Test that non-power-of-two dimensions raise without padding."""
    mat = sps.csr_matrix(np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=complex))
    with pytest.raises(ValueError):
        _generalized_pauli_decompose_sparse(mat, padding=False)

def test_generalized_pauli_decompose_sparse_empty_raises_s2_7():
    """Test that an empty matrix raises ValueError."""
    mat = sps.csr_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError):
        _generalized_pauli_decompose_sparse(mat)

def test_generalized_pauli_decompose_sparse_duplicate_entries_s2_8():
    """Test that duplicate COO entries are summed correctly."""
    row = np.array([0, 0, 1, 1])
    col = np.array([0, 0, 1, 1])
    data = np.array([0.5, 0.5, -0.5, -0.5], dtype=complex)
    mat = sps.coo_matrix((data, (row, col)), shape=(2, 2))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat)
    reconstructed = _dense_from_terms(coeffs, terms, 1)
    expected = np.array([[1, 0], [0, -1]], dtype=complex)
    assert np.allclose(reconstructed, expected)

def test_generalized_pauli_decompose_sparse_single_qubit_s2_9():
    """Test decomposition of single-qubit Pauli matrices."""
    for pauli_mat, expected_coeff in [(np.array([[1, 0], [0, 1]]), 1.0), (np.array([[1, 0], [0, -1]]), 1.0), (np.array([[0, 1], [1, 0]]), 1.0), (np.array([[0, -1j], [1j, 0]]), 1.0)]:
        mat = sps.csr_matrix(pauli_mat.astype(complex))
        coeffs, terms = _generalized_pauli_decompose_sparse(mat)
        reconstructed = _dense_from_terms(coeffs, terms, 1)
        assert np.allclose(reconstructed, pauli_mat)

def test_generalized_pauli_decompose_sparse_wire_order_s2_10():
    """Test that wire_order is respected in the output terms."""
    mat = sps.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, wire_order=['a'])
    assert len(terms) == 1
    assert 'a' in str(terms[0])

def test_generalized_pauli_decompose_sparse_rectangular_padding_s2_11():
    """Test padding for rectangular matrices."""
    mat = sps.csr_matrix(np.array([[1, 0], [0, -1], [0, 0]], dtype=complex))
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, padding=True)
    reconstructed = _dense_from_terms(coeffs, terms, 2)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:3, :2] = mat.toarray()
    assert np.allclose(reconstructed, expected)

# === Segment 3 ===
import pytest
from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs

def test_validate_and_normalize_decomposition_inputs_normal_s3_1():
    """Test normal inputs return correct num_qubits and wire_order."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((8, 8), wire_order=[2, 3, 4])
    assert num_qubits == 3
    assert list(wire_order) == [2, 3, 4]

def test_validate_and_normalize_decomposition_inputs_single_qubit_s3_2():
    """Test 1x1 matrix (0 qubits) and 2x2 matrix (1 qubit)."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((1, 1))
    assert num_qubits == 0
    assert list(wire_order) == []
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((2, 2))
    assert num_qubits == 1
    assert list(wire_order) == [0]

def test_validate_and_normalize_decomposition_inputs_non_square_s3_3():
    """Test that non-square matrices raise ValueError."""
    with pytest.raises(ValueError, match='The matrix should be square'):
        _validate_and_normalize_decomposition_inputs((2, 4))
    with pytest.raises(ValueError, match='The matrix should be square'):
        _validate_and_normalize_decomposition_inputs((3, 5))

def test_validate_and_normalize_decomposition_inputs_empty_sparse_s3_4():
    """Test that empty sparse matrices raise ValueError."""
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_validate_and_normalize_decomposition_inputs_empty_dense_s3_5():
    """Test that empty dense matrices raise OverflowError due to log2(0)."""
    with pytest.raises(OverflowError):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=False)

def test_validate_and_normalize_decomposition_inputs_non_power_of_two_s3_6():
    """Test that non-power-of-two dimensions raise ValueError."""
    for dim in (3, 5, 6, 7, 9, 10, 12, 15):
        with pytest.raises(ValueError, match='Dimension of the matrix should be a power of 2'):
            _validate_and_normalize_decomposition_inputs((dim, dim))

def test_validate_and_normalize_decomposition_inputs_wire_order_mismatch_s3_7():
    """Test that incompatible wire_order length raises ValueError."""
    with pytest.raises(ValueError, match='number of wires 2 is not compatible with the number of qubits 3'):
        _validate_and_normalize_decomposition_inputs((8, 8), wire_order=[0, 1])
    with pytest.raises(ValueError, match='number of wires 1 is not compatible with the number of qubits 2'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0])

def test_validate_and_normalize_decomposition_inputs_wire_order_none_s3_8():
    """Test that wire_order None is normalized to range(num_qubits)."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((16, 16))
    assert num_qubits == 4
    assert list(wire_order) == [0, 1, 2, 3]

# === Segment 4 ===
import pytest
from pennylane.pauli.conversion import _validate_sparse_matrix_shape

def test_validate_sparse_matrix_shape_valid_powers_of_two_s4_1():
    """Valid square matrices with power-of-two dimensions should not raise."""
    for n in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        _validate_sparse_matrix_shape((n, n))

def test_validate_sparse_matrix_shape_empty_matrix_s4_2():
    """A zero-row matrix should raise ValueError with the empty-matrix message."""
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix.'):
        _validate_sparse_matrix_shape((0, 0))

def test_validate_sparse_matrix_shape_empty_matrix_non_square_s4_3():
    """Empty check takes precedence over square check."""
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix.'):
        _validate_sparse_matrix_shape((0, 5))

def test_validate_sparse_matrix_shape_non_square_s4_4():
    """Rectangular matrices should raise ValueError mentioning square."""
    with pytest.raises(ValueError, match='The matrix should be square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='The matrix should be square'):
        _validate_sparse_matrix_shape((4, 2))
    with pytest.raises(ValueError, match='The matrix should be square'):
        _validate_sparse_matrix_shape((3, 5))

def test_validate_sparse_matrix_shape_non_power_of_two_s4_5():
    """Square matrices whose dimension is not a power of two should raise."""
    for n in (3, 5, 6, 7, 9, 10, 12, 15, 17, 100):
        with pytest.raises(ValueError, match='Dimension of the matrix should be a power of 2'):
            _validate_sparse_matrix_shape((n, n))

def test_validate_sparse_matrix_shape_error_messages_include_shape_s4_6():
    """Error messages should include the offending shape."""
    with pytest.raises(ValueError, match='\\(2, 4\\)'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='\\(3, 3\\)'):
        _validate_sparse_matrix_shape((3, 3))

def test_validate_sparse_matrix_shape_returns_none_on_valid_s4_7():
    """The function returns None for valid shapes."""
    assert _validate_sparse_matrix_shape((4, 4)) is None
    assert _validate_sparse_matrix_shape((1, 1)) is None

# === Segment 5 ===
import pytest
import pennylane as qml
from pennylane.ops import Sum
from pennylane.pauli.conversion import _pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord

def test_pauli_sentence_sum_single_term_s5_1():
    """A Sum with a single Pauli term should convert to the corresponding PauliSentence."""
    op = Sum(qml.PauliX(0))
    ps = _pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert ps == PauliSentence({PauliWord({0: 'X'}): 1.0})

def test_pauli_sentence_sum_multiple_terms_s5_2():
    """A Sum of multiple Pauli terms should combine into a single PauliSentence."""
    op = Sum(qml.PauliX(0), qml.PauliY(1), qml.PauliZ(0) @ qml.PauliZ(1))
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Y'}): 1.0, PauliWord({0: 'Z', 1: 'Z'}): 1.0})
    assert ps == expected

def test_pauli_sentence_sum_with_coefficients_s5_3():
    """Coefficients on the Sum terms should be preserved."""
    op = Sum(2.0 * qml.PauliX(0), -3.5 * qml.PauliZ(1))
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: 'X'}): 2.0, PauliWord({1: 'Z'}): -3.5})
    assert ps == expected

def test_pauli_sentence_sum_combines_like_terms_s5_4():
    """Repeated Pauli words in a Sum should be combined into a single coefficient."""
    op = Sum(qml.PauliX(0), 2.0 * qml.PauliX(0))
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: 'X'}): 3.0})
    assert ps == expected

def test_pauli_sentence_sum_empty_s5_5():
    """An empty Sum should convert to an empty PauliSentence."""
    op = Sum()
    ps = _pauli_sentence(op)
    assert isinstance(ps, PauliSentence)
    assert ps == PauliSentence({})

def test_pauli_sentence_sum_identity_s5_6():
    """Identity terms in a Sum should be handled correctly."""
    op = Sum(qml.Identity(0), qml.PauliX(0))
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({}): 1.0, PauliWord({0: 'X'}): 1.0})
    assert ps == expected

def test_pauli_sentence_sum_nested_s5_7():
    """A Sum containing a nested Sum should flatten into a single PauliSentence."""
    inner = Sum(qml.PauliX(0), qml.PauliY(1))
    op = Sum(inner, qml.PauliZ(2))
    ps = _pauli_sentence(op)
    expected = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Y'}): 1.0, PauliWord({2: 'Z'}): 1.0})
    assert ps == expected

# === Segment 6 ===
import pytest
from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs

def test_validate_and_normalize_decomposition_inputs_reaches_power_of_two_check_s6_1():
    """Exercise the power-of-2 check at line 58 of
    ``_validate_and_normalize_decomposition_inputs``.

    To reach line 58 the shape must be square (otherwise the earlier
    ``shape[0] != shape[1]`` guard raises) and must not be an empty sparse
    matrix (otherwise the ``is_sparse and shape[0] == 0`` guard raises).
    """
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((8, 8), is_sparse=True)
    assert num_qubits == 3
    assert list(wire_order) == [0, 1, 2]
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((2, 2), wire_order=('a',))
    assert num_qubits == 1
    assert list(wire_order) == ['a']
    with pytest.raises(ValueError):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=['a'])

# === Segment 7 ===
import numpy as np
import pytest
from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs

@pytest.mark.parametrize('shape', [(1, 1), (2, 2), (4, 4), (8, 8), (16, 16), [4, 4], np.array([4, 4]), np.array([8, 8])])
def test_validate_and_normalize_power_of_two_shapes_s7_1(shape):
    """Square, power-of-2 shapes must pass the line-58 check and return
    ``(num_qubits, wire_order)``."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs(shape)
    assert num_qubits == int(np.log2(shape[0]))
    assert list(wire_order) == list(range(num_qubits))

@pytest.mark.parametrize('shape', [(3, 3), (5, 5), (6, 6), (7, 7), (9, 9), (10, 10), [3, 3], np.array([3, 3]), np.array([5, 5])])
def test_validate_and_normalize_non_power_of_two_shapes_s7_2(shape):
    """Square, non-power-of-2 shapes must trigger the line-58 branch and
    raise ``ValueError``."""
    with pytest.raises(ValueError):
        _validate_and_normalize_decomposition_inputs(shape)

@pytest.mark.parametrize('shape', [(4, 4), (8, 8), (3, 3), (5, 5)])
def test_validate_and_normalize_sparse_path_s7_3(shape):
    """Exercise the ``is_sparse=True`` path so the line-58 condition is
    evaluated for both power-of-2 and non-power-of-2 square shapes."""
    if shape[0] & shape[0] - 1 == 0:
        num_qubits, wire_order = _validate_and_normalize_decomposition_inputs(shape, is_sparse=True)
        assert num_qubits == int(np.log2(shape[0]))
        assert list(wire_order) == list(range(num_qubits))
    else:
        with pytest.raises(ValueError):
            _validate_and_normalize_decomposition_inputs(shape, is_sparse=True)

def test_validate_and_normalize_explicit_wire_order_s7_4():
    """Explicit ``wire_order`` is normalized and returned alongside the
    number of qubits after the line-58 check passes."""
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4), wire_order=('a', 'b'))
    assert num_qubits == 2
    assert list(wire_order) == ['a', 'b']

# === Segment 8 ===
import numpy as np
import scipy.sparse as sps
import pytest
from pennylane.pauli.conversion import _check_hermitian_sparse

def test_check_hermitian_sparse_reaches_nnz_check_s8_1():
    """Test that _check_hermitian_sparse executes the nnz check at line 418.

    The target line ``if nnz is None:`` is only reached when
    ``_check_hermitian_sparse`` is invoked with a scipy sparse matrix.
    Existing tests never call this private helper directly (and
    ``pauli_decompose`` only routes to it when ``check_hermitian=True``
    and the input is sparse), so the line was never executed.

    Calling the helper directly with a scipy sparse matrix guarantees
    that ``H.getH()``, ``H - adjoint``, ``diff.eliminate_zeros()`` and
    ``getattr(diff, "nnz", None)`` all run, thereby reaching line 418.
    """
    H_herm = sps.csr_matrix(np.array([[1, 0], [0, 1]], dtype=complex))
    _check_hermitian_sparse(H_herm)
    H_herm_csc = sps.csc_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
    _check_hermitian_sparse(H_herm_csc)
    H_nonherm = sps.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))
    with pytest.raises(ValueError):
        _check_hermitian_sparse(H_nonherm)

# === Segment 9 ===
import pytest
import numpy as np
import scipy.sparse as sps
from pennylane.pauli.conversion import pauli_decompose

def test_pauli_decompose_reaches_hermitian_check_line_535_s9_1():
    """Test that pauli_decompose reaches the hermitian check at line 535.

    This test exercises the code path where check_hermitian=True (the default)
    and a valid square matrix with power-of-2 dimensions is provided, so that
    the condition `if shape != (N, N):` at line 535 is evaluated.
    """
    H2 = np.array([[1.0, 0.0], [0.0, -1.0]])
    result2 = pauli_decompose(H2, check_hermitian=True)
    assert result2 is not None
    H4 = np.eye(4)
    result4 = pauli_decompose(H4, check_hermitian=True)
    assert result4 is not None
    H8 = np.eye(8)
    result8 = pauli_decompose(H8, check_hermitian=True)
    assert result8 is not None

def test_pauli_decompose_non_square_raises_at_line_535_s9_2():
    """Test that a non-square matrix triggers the shape mismatch check at line 535.

    For a 2x3 matrix: shape=(2,3), n=log2(2)=1, N=2, so shape != (N, N)
    and a ValueError should be raised.
    """
    H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(ValueError):
        pauli_decompose(H, check_hermitian=True)

def test_pauli_decompose_sparse_reaches_hermitian_check_line_535_s9_3():
    """Test that the sparse code path also reaches line 535.

    A valid sparse square matrix with power-of-2 dimensions should pass
    the sparse shape validation and reach the hermitian check at line 535.
    """
    H_sparse = sps.eye(4, format='csr')
    result = pauli_decompose(H_sparse, check_hermitian=True)
    assert result is not None

# === Segment 10 ===
import numpy as np
import pytest
from pennylane.pauli.conversion import _generalized_pauli_decompose

def test_generalized_pauli_decompose_padding_non_power_of_2_s10_1():
    """Test that _generalized_pauli_decompose reaches the padding branch (line 183)
    when given a non-power-of-2 matrix with padding=True.
    
    The condition at line 182 is:
        if shape[0] != shape[1] or shape[0] != 2**num_qubits:
    
    For a 3x3 matrix:
        shape = (3, 3)
        num_qubits = ceil_log2(3) = 2
        2**num_qubits = 4
        3 != 4, so the condition is True and line 183 is reached.
    """
    matrix = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=complex)
    result = _generalized_pauli_decompose(matrix, padding=True)
    assert isinstance(result, tuple)
    assert len(result) == 2
    coeffs, paulis = result
    assert len(coeffs) == len(paulis)
    assert len(coeffs) > 0

# === Segment 11 ===
import numpy as np
import pytest
import scipy.sparse as sps
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse

def test_generalized_pauli_decompose_sparse_non_power_of_2_s11_1():
    """Test that a non-power-of-2 matrix raises an error, executing line 58."""
    mat = sps.csr_matrix(np.eye(3, dtype=complex))
    with pytest.raises(ValueError):
        _generalized_pauli_decompose_sparse(mat)

# === Segment 12 ===
import pytest
import pennylane as qml
from pennylane.pauli.conversion import pauli_sentence
from pennylane.pauli.pauli_arithmetic import PauliSentence, PauliWord

def test_pauli_sentence_from_linear_combination_executes_line_641_s12_1():
    """Calling pauli_sentence on a LinearCombination of Pauli words dispatches
    to the LinearCombination handler and executes line 641:
        if not all(is_pauli_word(o) for o in op.ops):
    Since all terms are Pauli words, the condition is False and the function
    proceeds to build the corresponding PauliSentence.
    """
    lc = qml.ops.LinearCombination([0.3, 0.7], [qml.PauliX(0), qml.PauliY(1)])
    ps = pauli_sentence(lc)
    assert isinstance(ps, PauliSentence)
    expected = PauliSentence({PauliWord({0: 'X'}): 0.3, PauliWord({1: 'Y'}): 0.7})
    assert ps == expected

# === Segment 13 ===
import pytest
import pennylane as qml
from pennylane.pauli.conversion import pauli_sentence

def test_pauli_sentence_from_linear_combination_with_non_pauli_word_s13_1():
    """A LinearCombination containing a non-Pauli word should dispatch to the
    LinearCombination handler and execute line 641:
        if not all(is_pauli_word(o) for o in op.ops):
    Since at least one term is not a Pauli word, the condition is True and the
    function raises a ValueError.
    """
    lc = qml.ops.LinearCombination([1.0], [qml.RX(0.5, wires=0)])
    with pytest.raises(ValueError):
        pauli_sentence(lc)

# === Segment 14 ===
import numpy as np
import scipy.sparse as sps
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse

def test_generalized_pauli_decompose_sparse_empty_padding_s14_1():
    """Test decomposition of an empty (0, 0) sparse matrix with padding=True.

    This exercises the branch where max_dim == 0, setting target_dim = 1
    (line 310 of _generalized_pauli_decompose_sparse).
    """
    mat = sps.csr_matrix((0, 0), dtype=complex)
    assert mat.shape == (0, 0)
    coeffs, terms = _generalized_pauli_decompose_sparse(mat, padding=True)
    assert len(coeffs) == len(terms)

# === Segment 15 ===
import numpy as np
import pytest
from pennylane.pauli.conversion import _check_hermitian_sparse

class _FakeSparseMatrix:
    """Minimal sparse-matrix-like object that deliberately lacks an ``nnz``
    attribute on the result of subtraction.

    ``_check_hermitian_sparse`` calls ``getattr(diff, "nnz", None)``.  For a
    real scipy sparse matrix this always returns an integer, so the fallback
    ``diff.count_nonzero()`` (line 419) is never reached.  By returning a
    ``_FakeDiff`` object (which has ``eliminate_zeros``, ``count_nonzero``,
    and ``data`` but no ``nnz``) from ``__sub__``, ``getattr`` returns
    ``None`` and the target line is executed.
    """

    def __init__(self, array):
        self.array = np.asarray(array, dtype=complex)

    def getH(self):
        return _FakeSparseMatrix(self.array.conj().T)

    def transpose(self):
        return _FakeSparseMatrix(self.array.T)

    def conjugate(self):
        return _FakeSparseMatrix(self.array.conj())

    def __sub__(self, other):
        return _FakeDiff(self.array - other.array)

class _FakeDiff:
    """Result of ``_FakeSparseMatrix.__sub__``.

    Has ``eliminate_zeros``, ``count_nonzero``, and ``data`` but intentionally
    no ``nnz`` attribute, so ``getattr(diff, "nnz", None)`` returns ``None``.
    """

    def __init__(self, array):
        self.array = array
        self.data = array.ravel()

    def eliminate_zeros(self):
        pass

    def count_nonzero(self):
        return int(np.count_nonzero(self.array))

def test_check_hermitian_sparse_executes_count_nonzero_s15_1():
    """Execute line 419: ``nnz = diff.count_nonzero()``.

    The branch ``if nnz is None:`` is only taken when ``diff`` has no
    ``nnz`` attribute.  Real scipy sparse matrices always expose ``nnz``,
    so the provided test case never reaches line 419.  Using a fake object
    whose subtraction result lacks ``nnz`` flips the condition and forces
    the fallback ``count_nonzero()`` call.
    """
    H_herm = _FakeSparseMatrix([[1, 0], [0, 1]])
    _check_hermitian_sparse(H_herm)
    H_nonherm = _FakeSparseMatrix([[0, 1], [0, 0]])
    with pytest.raises(ValueError):
        _check_hermitian_sparse(H_nonherm)

# === Segment 16 ===
import pytest
import numpy as np
import scipy.sparse as sps
from pennylane.pauli.conversion import pauli_decompose

def test_pauli_decompose_non_hermitian_raises_at_line_543_s16_1():
    """Test that a non-Hermitian matrix triggers the Hermitian check at line 543.

    This test exercises the code path where:
    - check_hermitian=True (the default)
    - The matrix is square with power-of-2 dimensions (passes line 535)
    - The matrix is not abstract (passes line 538)
    - The matrix is not Hermitian (fails line 542, executes line 543)

    A 2x2 matrix H = [[1, 2], [3, 4]] has H† = [[1, 3], [2, 4]] != H,
    so it is not Hermitian and should raise ValueError at line 543.
    """
    H_dense = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match='The matrix is not Hermitian'):
        pauli_decompose(H_dense, check_hermitian=True)
    H_dense_4 = np.array([[1.0, 2.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 5.0, 6.0], [0.0, 0.0, 7.0, 8.0]])
    with pytest.raises(ValueError, match='The matrix is not Hermitian'):
        pauli_decompose(H_dense_4, check_hermitian=True)
    H_sparse = sps.csr_matrix([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match='The matrix is not Hermitian'):
        pauli_decompose(H_sparse, check_hermitian=True)

# === Segment 17 ===
import pytest
import numpy as np
from pennylane.pauli.conversion import pauli_decompose
from pennylane.pauli import PauliSentence, PauliWord

def test_pauli_decompose_returns_pauli_sentence_line_556_s17_1():
    """Test that pauli_decompose executes line 556 by setting pauli=True.

    When pauli=True, the condition at line 555 (`if pauli:`) evaluates to True,
    causing the function to enter the block and execute line 556:
    `return PauliSentence(...)`.

    A valid 2x2 Hermitian matrix (Pauli Z) is used so that the function
    passes the shape and Hermitian checks and reaches the pauli branch.
    """
    H = np.array([[1.0, 0.0], [0.0, -1.0]])
    result = pauli_decompose(H, pauli=True, check_hermitian=True)
    assert isinstance(result, PauliSentence)
    expected = PauliSentence({PauliWord({0: 'Z'}): 1.0})
    assert result == expected

# === Segment 18 ===
import pytest
import pennylane as qml
from pennylane.pauli.conversion import pauli_sentence
from pennylane.pauli import PauliSentence, PauliWord

def test_pauli_sentence_from_linear_combination_with_pauli_words_s18_1():
    """A LinearCombination whose ops are all Pauli words should pass the
    `is_pauli_word` check and execute line 644:
        return op._build_pauli_rep()
    """
    lc = qml.ops.LinearCombination([1.0, 2.0], [qml.PauliX(0), qml.PauliZ(1)])
    result = pauli_sentence(lc)
    assert isinstance(result, PauliSentence)
    expected = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Z'}): 2.0})
    assert result == expected
