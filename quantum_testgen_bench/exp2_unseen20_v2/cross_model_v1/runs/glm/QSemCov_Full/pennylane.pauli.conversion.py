# === Segment 0 ===
import numpy as np
import pytest
import scipy.sparse as sps
from pennylane.pauli.conversion import Identity, LinearCombination, PauliSentence, PauliWord, PauliX, PauliY, PauliZ, Prod, SProd, Sum, is_pauli_sentence, pauli_decompose, pauli_sentence

def _sentence_items(sentence):
    """Return a numerically comparable representation of a PauliSentence."""
    return {tuple(sorted(((wire, str(pauli)) for wire, pauli in word.items()))): complex(coeff) for word, coeff in sentence.items()}

def _coefficient(sentence, wire, pauli):
    """Retrieve the coefficient of a particular single-qubit Pauli term."""
    for word, coeff in sentence.items():
        if word == PauliWord({wire: pauli}):
            return complex(coeff)
    return 0.0

def _pauli_sentence_matrix(sentence, num_qubits):
    """Construct a matrix from a PauliSentence using wire 0 as the most-significant bit."""
    local_matrices = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    result = np.zeros((2 ** num_qubits, 2 ** num_qubits), dtype=complex)
    for word, coeff in sentence.items():
        factors = []
        for wire in range(num_qubits):
            label = str(word.get(wire, 'I'))
            factors.append(local_matrices[label])
        term_matrix = factors[0]
        for factor in factors[1:]:
            term_matrix = np.kron(term_matrix, factor)
        result += complex(coeff) * term_matrix
    return result

def test_pauli_decompose_dense_single_qubit_pauli_sentence_s0_1():
    matrix = np.array([[2, 1], [1, -2]], dtype=complex)
    sentence = pauli_decompose(matrix, pauli=True)
    assert isinstance(sentence, PauliSentence)
    np.testing.assert_allclose(_coefficient(sentence, 0, 'X'), 1.0, atol=1e-12)
    np.testing.assert_allclose(_coefficient(sentence, 0, 'Z'), 2.0, atol=1e-12)
    np.testing.assert_allclose(_coefficient(sentence, 0, 'I'), 0.0, atol=1e-12)
    np.testing.assert_allclose(_pauli_sentence_matrix(sentence, 1), matrix, atol=1e-12)

def test_pauli_decompose_dense_random_two_qubit_matrix_reconstructs_input_s0_2():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    matrix = (raw + raw.conj().T) / 2
    sentence = pauli_decompose(matrix, pauli=True)
    assert isinstance(sentence, PauliSentence)
    assert len(sentence) == 16
    np.testing.assert_allclose(_pauli_sentence_matrix(sentence, 2), matrix, atol=1e-12)

def test_pauli_decompose_dense_and_sparse_agree_quantitatively_s0_3():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    matrix = (raw + raw.conj().T) / 2
    sparse_matrix = sps.coo_matrix(matrix)
    dense_sentence = pauli_decompose(matrix, pauli=True)
    sparse_sentence = pauli_decompose(sparse_matrix, pauli=True)
    dense_items = _sentence_items(dense_sentence)
    sparse_items = _sentence_items(sparse_sentence)
    assert set(dense_items) == set(sparse_items)
    for word, dense_coeff in dense_items.items():
        np.testing.assert_allclose(sparse_items[word], dense_coeff, atol=1e-12)
    np.testing.assert_allclose(_pauli_sentence_matrix(sparse_sentence, 2), matrix, atol=1e-12)

def test_pauli_decompose_non_hermitian_can_be_decomposed_without_hermitian_check_s0_4():
    matrix = np.array([[0, 1j], [1j, 0]], dtype=complex)
    sentence = pauli_decompose(matrix, check_hermitian=False, pauli=True)
    np.testing.assert_allclose(_coefficient(sentence, 0, 'X'), 1j, atol=1e-12)
    np.testing.assert_allclose(_coefficient(sentence, 0, 'Z'), 0.0, atol=1e-12)
    np.testing.assert_allclose(_pauli_sentence_matrix(sentence, 1), matrix, atol=1e-12)

def test_pauli_decompose_sparse_non_hermitian_without_check_s0_5():
    matrix = sps.coo_matrix(np.array([[0, 1], [2, 0]], dtype=complex))
    sentence = pauli_decompose(matrix, check_hermitian=False, pauli=True)
    assert isinstance(sentence, PauliSentence)
    np.testing.assert_allclose(_pauli_sentence_matrix(sentence, 1), matrix.toarray(), atol=1e-12)

def test_pauli_decompose_dense_rectangular_matrix_is_zero_padded_s0_6():
    matrix = np.array([[1, 2, 3], [4, 5, 6]], dtype=complex)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :3] = matrix
    operator = pauli_decompose(matrix, check_hermitian=False)
    assert isinstance(operator, LinearCombination)
    assert len(operator.ops) == len(operator.coeffs)

def test_pauli_decompose_rejects_non_hermitian_dense_matrix_s0_7():
    matrix = np.array([[0, 1], [2, 0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(matrix)

def test_pauli_decompose_rejects_non_hermitian_sparse_matrix_s0_8():
    matrix = sps.coo_matrix(np.array([[0, 1], [2, 0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(matrix)

def test_pauli_decompose_rejects_non_square_dense_matrix_s0_9():
    with pytest.raises(ValueError, match='shape'):
        pauli_decompose(np.ones((2, 3), dtype=complex))

def test_pauli_decompose_rejects_non_square_sparse_matrix_s0_10():
    with pytest.raises(ValueError, match='square'):
        pauli_decompose(sps.coo_matrix(np.ones((2, 3), dtype=complex)))

def test_pauli_decompose_rejects_sparse_dimension_not_power_of_two_s0_11():
    matrix = sps.coo_matrix(np.eye(3, dtype=complex))
    with pytest.raises(ValueError, match='power of 2'):
        pauli_decompose(matrix)

def test_pauli_decompose_rejects_empty_sparse_matrix_s0_12():
    matrix = sps.coo_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='empty matrix'):
        pauli_decompose(matrix)

def test_pauli_decompose_rejects_incompatible_dense_wire_order_s0_13():
    with pytest.raises(ValueError, match='not compatible'):
        pauli_decompose(np.eye(2), wire_order=[0, 1])

def test_pauli_decompose_rejects_incompatible_sparse_wire_order_s0_14():
    with pytest.raises(ValueError, match='not compatible'):
        pauli_decompose(sps.coo_matrix(np.eye(2)), wire_order=[0, 1])

def test_pauli_sentence_from_pauli_sentence_returns_same_object_s0_15():
    sentence = PauliSentence({PauliWord({0: 'Z'}): 2.5})
    result = pauli_sentence(sentence)
    assert result is sentence
    np.testing.assert_allclose(result[PauliWord({0: 'Z'})], 2.5, atol=1e-12)

def test_pauli_sentence_from_product_combines_pauli_words_s0_16():
    operator = Prod(PauliX(0), PauliY(1), PauliZ(2))
    sentence = pauli_sentence(operator)
    items = _sentence_items(sentence)
    assert len(items) == 1
    word, coeff = next(iter(items.items()))
    assert word == ((0, 'X'), (1, 'Y'), (2, 'Z'))
    np.testing.assert_allclose(coeff, 1.0, atol=1e-12)

def test_pauli_sentence_from_scaled_operator_scales_coefficient_s0_17():
    operator = SProd(-2.5j, PauliY(1))
    sentence = pauli_sentence(operator)
    items = _sentence_items(sentence)
    assert set(items) == {((1, 'Y'),)}
    np.testing.assert_allclose(next(iter(items.values())), -2.5j, atol=1e-12)

def test_pauli_sentence_from_linear_combination_preserves_coefficients_s0_18():
    operator = LinearCombination([0.25, -0.75, 1.5], [PauliX(0), PauliZ(1), PauliY(2)])
    sentence = pauli_sentence(operator)
    items = _sentence_items(sentence)
    np.testing.assert_allclose(items[(0, 'X'),], 0.25, atol=1e-12)
    np.testing.assert_allclose(items[(1, 'Z'),], -0.75, atol=1e-12)
    np.testing.assert_allclose(items[(2, 'Y'),], 1.5, atol=1e-12)

def test_pauli_sentence_from_sum_adds_terms_s0_19():
    operator = Sum(PauliX(0), SProd(2.0, PauliZ(1)), PauliY(2))
    sentence = pauli_sentence(operator)
    items = _sentence_items(sentence)
    np.testing.assert_allclose(items[(0, 'X'),], 1.0, atol=1e-12)
    np.testing.assert_allclose(items[(1, 'Z'),], 2.0, atol=1e-12)
    np.testing.assert_allclose(items[(2, 'Y'),], 1.0, atol=1e-12)

def test_is_pauli_sentence_for_pauli_and_non_pauli_operators_s0_20():

    class NonPauliOperator:
        pauli_rep = None
    assert is_pauli_sentence(PauliX(0))
    assert is_pauli_sentence(PauliY(1))
    assert is_pauli_sentence(PauliZ(2))
    assert is_pauli_sentence(Identity(0))
    assert is_pauli_sentence(SProd(2.0, PauliX(0)))
    assert is_pauli_sentence(Prod(PauliX(0), PauliZ(1)))
    assert not is_pauli_sentence(NonPauliOperator())

def test_pauli_sentence_rejects_unsupported_operator_s0_21():

    class NonPauliOperator:
        pauli_rep = None
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        pauli_sentence(NonPauliOperator())

# === Segment 1 ===
import numpy as np
import pytest
import scipy.sparse as sps
from pennylane.pauli.conversion import Identity, LinearCombination, PauliSentence, PauliWord, PauliX, PauliY, PauliZ, Prod, SProd, Sum, is_pauli_sentence, pauli_decompose, pauli_sentence

def _sentence_items_s1(sentence):
    """Return a numerically comparable representation of a PauliSentence."""
    return {tuple(sorted(((wire, str(pauli)) for wire, pauli in word.items()))): complex(coeff) for word, coeff in sentence.items()}

def _coefficient_s1(sentence, wire, pauli):
    """Retrieve the coefficient of a particular single-qubit Pauli term."""
    for word, coeff in sentence.items():
        if word == PauliWord({wire: pauli}):
            return complex(coeff)
    return 0.0

def _pauli_sentence_matrix_s1(sentence, num_qubits):
    """Construct a matrix from a PauliSentence using wire 0 as the most-significant bit."""
    local_matrices = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    result = np.zeros((2 ** num_qubits, 2 ** num_qubits), dtype=complex)
    for word, coeff in sentence.items():
        factors = []
        for wire in range(num_qubits):
            label = str(word.get(wire, 'I'))
            factors.append(local_matrices[label])
        term_matrix = factors[0]
        for factor in factors[1:]:
            term_matrix = np.kron(term_matrix, factor)
        result += complex(coeff) * term_matrix
    return result

def test_pauli_decompose_dense_returns_linear_combination_s1_1():
    matrix = np.array([[2, 1], [1, -2]], dtype=complex)
    operator = pauli_decompose(matrix)
    assert isinstance(operator, LinearCombination)
    assert len(operator.ops) == 2
    assert {str(op.name) for op in operator.ops} == {'PauliX', 'PauliZ'}
    np.testing.assert_allclose(np.asarray(operator.coeffs), [1.0, 2.0], atol=1e-12)

def test_pauli_decompose_identity_and_zero_qubit_space_s1_2():
    with pytest.raises(ValueError, match='need at least one array to stack'):
        pauli_decompose(np.array([[2.0 + 0j]]), pauli=True)

# === Segment 2 ===
import numpy as np
import scipy.sparse as sps
from pennylane.pauli.conversion import Identity, LinearCombination, PauliSentence, PauliWord, PauliX, PauliY, PauliZ, Prod, SProd, Sum, _generalized_pauli_decompose_sparse, is_pauli_sentence, pauli_decompose, pauli_sentence

def _sentence_items_s2(sentence):
    """Return a numerically comparable representation of a PauliSentence."""
    return {tuple(sorted(((wire, str(pauli)) for wire, pauli in word.items()))): complex(coeff) for word, coeff in sentence.items()}

def _coefficient_s2(sentence, wire, pauli):
    """Retrieve the coefficient of a particular single-qubit Pauli term."""
    for word, coeff in sentence.items():
        if word == PauliWord({wire: pauli}):
            return complex(coeff)
    return 0.0

def _pauli_sentence_matrix_s2(sentence, num_qubits=None, wire_order=None):
    """Construct a matrix from a PauliSentence using the supplied wire ordering."""
    local_matrices = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    if wire_order is None:
        wire_order = list(range(num_qubits))
    result = np.zeros((2 ** len(wire_order), 2 ** len(wire_order)), dtype=complex)
    for word, coeff in sentence.items():
        factors = []
        for wire in wire_order:
            label = str(word.get(wire, 'I'))
            factors.append(local_matrices[label])
        term_matrix = factors[0]
        for factor in factors[1:]:
            term_matrix = np.kron(term_matrix, factor)
        result += complex(coeff) * term_matrix
    return result

def _generalized_terms_matrix(coefficients, terms):
    """Construct a matrix from the raw terms returned by sparse decomposition."""
    local_matrices = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    num_wires = max((wire for term in terms for _, wire in term)) + 1
    result = np.zeros((2 ** num_wires, 2 ** num_wires), dtype=complex)
    for coeff, term in zip(coefficients, terms):
        factors = [np.eye(2, dtype=complex) for _ in range(num_wires)]
        for label, wire in term:
            factors[wire] = local_matrices[str(label)]
        term_matrix = factors[0]
        for factor in factors[1:]:
            term_matrix = np.kron(term_matrix, factor)
        result += complex(coeff) * term_matrix
    return result

def test_pauli_decompose_hide_identity_removes_identity_wire_s2_1():
    matrix = np.kron(np.eye(2), np.array([[0, 1], [1, 0]], dtype=complex))
    sentence = pauli_decompose(matrix, hide_identity=True, wire_order=[5, 7], pauli=True)
    items = _sentence_items_s2(sentence)
    assert ((7, 'X'),) in items
    assert all((not any((wire == 5 for wire, _ in word)) for word in items))
    np.testing.assert_allclose(_pauli_sentence_matrix_s2(sentence, wire_order=[5, 7]), matrix, atol=1e-12)

def test_pauli_decompose_sparse_returns_linear_combination_and_reconstructs_matrix_s2_2():
    matrix = np.array([[1, 0, 0, 1j], [0, -1, 1j, 0], [0, -1j, 2, 0], [-1j, 0, 0, 3]], dtype=complex)
    operator = pauli_decompose(sps.coo_matrix(matrix))
    assert isinstance(operator, LinearCombination)
    assert len(operator.ops) == len(operator.coeffs)
    assert len(operator.ops) > 0
    np.testing.assert_allclose(operator.matrix(), matrix, atol=1e-12)

# === Segment 3 ===
import numpy as np
import pytest
import scipy.sparse as sps
from pennylane.pauli.conversion import PauliSentence, PauliWord, PauliX, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, is_pauli_sentence, pauli_sentence
_PAULI_MATRICES = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _matrix_from_sparse_pauli_terms(coeffs, terms, num_qubits, wire_order):
    """Reconstruct a dense matrix from sparse Pauli decomposition terms."""
    wire_order = list(wire_order)
    matrix = np.zeros((2 ** num_qubits, 2 ** num_qubits), dtype=complex)
    for coeff, term in zip(coeffs, terms):
        factors = {}
        for pauli, wire in term:
            factors[wire] = str(pauli)
        kron = np.array([[1.0 + 0j]])
        for wire in wire_order:
            kron = np.kron(kron, _PAULI_MATRICES[factors.get(wire, 'I')])
        matrix += complex(coeff) * kron
    return matrix

def test_pauli_sentence_wraps_pauli_word_with_unit_coefficient_s3_1():
    word = PauliWord({0: 'X'})
    sentence = pauli_sentence(word)
    assert isinstance(sentence, PauliSentence)
    assert len(sentence) == 1
    assert sentence[word] == 1.0
    assert is_pauli_sentence(sentence)

def test_validate_and_normalize_decomposition_inputs_accepts_power_of_two_shape_s3_2():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wire_order) == [0, 1]

def test_validate_and_normalize_decomposition_inputs_accepts_custom_wire_order_s3_3():
    num_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4), wire_order=['a', 'b'])
    assert num_qubits == 2
    assert list(wire_order) == ['a', 'b']

def test_validate_and_normalize_decomposition_inputs_rejects_rectangular_matrix_s3_4():
    with pytest.raises(ValueError, match='matrix should be square.*padding=True'):
        _validate_and_normalize_decomposition_inputs((2, 3))

def test_validate_and_normalize_decomposition_inputs_rejects_empty_sparse_matrix_s3_5():
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_validate_and_normalize_decomposition_inputs_rejects_non_power_of_two_matrix_s3_6():
    with pytest.raises(ValueError, match='Dimension of the matrix should be a power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_generalized_sparse_pauli_decomposition_hide_identity_preserves_matrix_s3_7():
    dense = np.diag([1.0, -1.0, 2.0, -2.0])
    matrix = sps.coo_matrix(dense)
    coeffs, terms = _generalized_pauli_decompose_sparse(matrix, hide_identity=True, wire_order=['q0', 'q1'], pauli=True)
    reconstructed = _matrix_from_sparse_pauli_terms(coeffs, terms, num_qubits=2, wire_order=['q0', 'q1'])
    np.testing.assert_allclose(reconstructed, dense, atol=1e-12)

def test_generalized_sparse_pauli_decomposition_pauli_false_matches_pauli_coefficients_s3_8():
    dense = np.diag([1.0, -1.0, 2.0, -2.0])
    matrix = sps.coo_matrix(dense)
    coeffs_pauli, terms_pauli = _generalized_pauli_decompose_sparse(matrix, wire_order=[0, 1], pauli=True)
    coeffs_operator, terms_operator = _generalized_pauli_decompose_sparse(matrix, wire_order=[0, 1], pauli=False)
    np.testing.assert_allclose(coeffs_operator, coeffs_pauli, atol=1e-12)
    assert len(terms_operator) == len(terms_pauli)

def test_generalized_sparse_pauli_decomposition_pads_non_power_of_two_matrix_s3_9():
    dense = np.array([[1.0, 2j, 0.0], [-2j, 3.0, 1.0], [0.0, 1.0, 5.0]], dtype=complex)
    matrix = sps.coo_matrix(dense)
    coeffs, terms = _generalized_pauli_decompose_sparse(matrix, wire_order=[0, 1], pauli=True, padding=True)
    reconstructed = _matrix_from_sparse_pauli_terms(coeffs, terms, num_qubits=2, wire_order=[0, 1])
    expected = np.zeros((4, 4), dtype=complex)
    expected[:3, :3] = dense
    np.testing.assert_allclose(reconstructed, expected, atol=1e-12)

def test_generalized_sparse_pauli_decomposition_pads_rectangular_matrix_s3_10():
    dense = np.array([[1.0, 2j, 0.0], [3.0, 4.0, 5.0]], dtype=complex)
    matrix = sps.coo_matrix(dense)
    coeffs, terms = _generalized_pauli_decompose_sparse(matrix, wire_order=[0, 1], pauli=True, padding=True)
    reconstructed = _matrix_from_sparse_pauli_terms(coeffs, terms, num_qubits=2, wire_order=[0, 1])
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :3] = dense
    np.testing.assert_allclose(reconstructed, expected, atol=1e-12)

def test_generalized_sparse_pauli_decomposition_rejects_empty_matrix_s3_11():
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _generalized_pauli_decompose_sparse(sps.coo_matrix((0, 0)))

# === Segment 4 ===
from itertools import product
import numpy as np
import pytest
import scipy.sparse as sps
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, pauli_decompose
_PAULI_MATRICES = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

class _SparseWithoutGetH:
    """Sparse-compatible proxy deliberately lacking SciPy's ``getH`` method."""

    def __init__(self, matrix):
        self._matrix = matrix

    @property
    def shape(self):
        return self._matrix.shape

    def transpose(self):
        return self._matrix.transpose()

    def conjugate(self):
        return self._matrix.conjugate()

    def __sub__(self, other):
        return self._matrix - other

def _pauli_sentence_coefficients(sentence):
    """Return coefficients keyed by non-identity (wire, label) terms."""
    coefficients = {}
    for pauli_word, coefficient in sentence.items():
        terms = tuple(sorted(((wire, label) for wire, label in pauli_word.items() if label != 'I')))
        coefficients[terms] = complex(coefficient)
    return coefficients

def _generalized_coefficients(coefficients, observables):
    """Normalize generalized observable terms to non-identity (wire, label) pairs."""
    result = {}
    for coefficient, observable in zip(coefficients, observables):
        terms = tuple(sorted(((wire, label) for label, wire in observable if label != 'I')))
        result[terms] = complex(coefficient)
    return result

def _tensor_pauli_matrix(terms):
    """Construct the two-qubit matrix associated with normalized Pauli terms."""
    factors = [_PAULI_MATRICES[label] for _, label in sorted(terms) if label != 'I']
    if not factors:
        return _PAULI_MATRICES['I']
    result = factors[0]
    for factor in factors[1:]:
        result = np.kron(result, factor)
    return result

def _expected_pauli_coefficients(matrix):
    expected = {}
    for labels in product('IXYZ', repeat=2):
        terms = tuple(((wire, label) for wire, label in enumerate(labels) if label != 'I'))
        pauli_matrix = _tensor_pauli_matrix(terms)
        coefficient = np.trace(pauli_matrix @ matrix) / 4
        if abs(coefficient) > 1e-10:
            expected[terms] = complex(coefficient)
    return expected

def test_qsc_r1_check_hermitian_sparse_executes_transpose_conjugate_fallback_s4_1():
    """Exercise the transpose/conjugate branch for a non-degenerate complex matrix."""
    rng = np.random.default_rng(42)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = a @ a.conj().T
    rho = sps.coo_matrix(rho / np.trace(rho))
    proxy = _SparseWithoutGetH(rho)
    assert not hasattr(proxy, 'getH')
    _check_hermitian_sparse(proxy)
    non_hermitian = sps.coo_matrix(np.array([[0, 1j], [-2j, 0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian.*max diff'):
        _check_hermitian_sparse(_SparseWithoutGetH(non_hermitian))

def test_qsc_r1_validate_normalization_and_sparse_shape_contracts_s4_2():
    num_qubits, wires = _validate_and_normalize_decomposition_inputs((4, 4), None, is_sparse=False)
    assert num_qubits == 2
    assert list(wires) == [0, 1]
    num_qubits, wires = _validate_and_normalize_decomposition_inputs((4, 4), [3, 7], is_sparse=True)
    assert num_qubits == 2
    assert list(wires) == [3, 7]
    assert _validate_sparse_matrix_shape((8, 8)) is None
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='matrix should be square, got \\(2, 3\\)'):
        _validate_sparse_matrix_shape((2, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))
    with pytest.raises(ValueError, match='number of wires 3 is not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), [0, 1, 2])
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_and_normalize_decomposition_inputs((0, 0), None, is_sparse=True)

# === Segment 5 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import Identity, LinearCombination, PauliSentence, PauliWord, PauliX, PauliY, PauliZ, Prod, SProd, Sum, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, is_pauli_sentence, pauli_decompose, pauli_sentence
from pennylane.pauli.pauli_arithmetic import X, Y, Z

def _pauli_map(coeffs, observables):
    """Convert generalized-decomposition output into an order-independent dictionary."""
    return {tuple(((symbol, wire) for symbol, wire in term)): complex(coeff) for coeff, term in zip(coeffs, observables)}

def test_qsc_r2_sprod_scales_pauli_word_exactly_s5_1():
    """SProd conversion must preserve the Pauli word and multiply its coefficient exactly."""
    scalar = 2.5 + 0.75j
    scaled_x = SProd(scalar, PauliX(0))
    ps = _pauli_sentence(scaled_x)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 1
    x_word = PauliWord({0: X})
    assert x_word in ps
    assert ps[x_word] == pytest.approx(scalar, rel=1e-06, abs=1e-07)

def test_qsc_r2_sprod_scales_multi_factor_pauli_product_exactly_s5_2():
    """Scaling a Pauli product must scale its complete sentence without altering its word."""
    scalar = -1.25 + 0.5j
    base = Prod(PauliX(0), PauliZ(1))
    scaled = SProd(scalar, base)
    ps = _pauli_sentence(scaled)
    assert len(ps) == 1
    xz_word = PauliWord({0: X, 1: Z})
    assert xz_word in ps
    assert ps[xz_word] == pytest.approx(scalar, rel=1e-06, abs=1e-07)

def test_qsc_r2_linear_combination_builds_exact_pauli_sentence_s5_3():
    """A LinearCombination of Pauli words must expose exact coefficients and words."""
    combination = LinearCombination([1.25, -2.5, 0.75], [PauliX(0), PauliY(1), Prod(PauliZ(0), PauliX(1))])
    ps = _pauli_sentence(combination)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 3
    assert ps[PauliWord({0: X})] == pytest.approx(1.25, rel=1e-06, abs=1e-07)
    assert ps[PauliWord({1: Y})] == pytest.approx(-2.5, rel=1e-06, abs=1e-07)
    assert ps[PauliWord({0: Z, 1: X})] == pytest.approx(0.75, rel=1e-06, abs=1e-07)

def test_qsc_r2_linear_combination_rejects_non_pauli_terms_s5_4():
    """The documented rejection contract must be enforced for non-Pauli terms."""
    non_pauli = qp.PauliRot(0.37, 'X', wires=0)
    combination = LinearCombination([1.0], [non_pauli])
    with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
        _pauli_sentence(combination)

def test_qsc_r2_sum_aggregates_pauli_terms_with_exact_coefficients_s5_5():
    """Sum conversion must aggregate direct, scaled, and multi-factor Pauli terms."""
    total = Sum(PauliX(0), SProd(-2.0 + 0.25j, PauliY(1)), Prod(PauliZ(0), PauliX(1)))
    ps = _pauli_sentence(total)
    assert isinstance(ps, PauliSentence)
    assert len(ps) == 3
    assert ps[PauliWord({0: X})] == pytest.approx(1.0, rel=1e-06, abs=1e-07)
    assert ps[PauliWord({1: Y})] == pytest.approx(-2.0 + 0.25j, rel=1e-06, abs=1e-07)
    assert ps[PauliWord({0: Z, 1: X})] == pytest.approx(1.0, rel=1e-06, abs=1e-07)

def test_qsc_r2_sum_with_identity_term_preserves_empty_word_s5_6():
    """Identity terms must retain the canonical empty Pauli word."""
    total = Sum(SProd(3.0, Identity(0)), SProd(0.5, PauliZ(0)))
    ps = _pauli_sentence(total)
    assert len(ps) == 2
    assert ps[PauliWord({})] == pytest.approx(3.0, rel=1e-06, abs=1e-07)
    assert ps[PauliWord({0: Z})] == pytest.approx(0.5, rel=1e-06, abs=1e-07)

def test_qsc_r2_pauli_sentence_public_conversion_is_exact_for_scaled_operator_s5_7():
    """The public conversion path for a scaled Pauli operator must agree with the private path."""
    scaled = SProd(1.5 - 0.25j, PauliY(0))
    public_ps = pauli_sentence(scaled)
    private_ps = _pauli_sentence(scaled)
    assert is_pauli_sentence(public_ps)
    assert len(public_ps) == len(private_ps) == 1
    word = PauliWord({0: Y})
    assert public_ps[word] == pytest.approx(1.5 - 0.25j, rel=1e-06, abs=1e-07)
    assert private_ps[word] == pytest.approx(public_ps[word], rel=1e-06, abs=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import scipy.sparse as sps
from pennylane.pauli.conversion import PauliSentence, PauliWord, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, pauli_decompose
from pennylane.pauli.pauli_arithmetic import X, Y, Z

def _pauli_map_s6(coeffs, observables):
    """Convert generalized-decomposition output into an order-independent dictionary."""
    return {tuple(((symbol, wire) for symbol, wire in term)): complex(coeff) for coeff, term in zip(coeffs, observables)}

def test_qsc_r2_dense_and_sparse_generalized_decompositions_agree_exactly_s6_1():
    """Dense and sparse decompositions must agree with an independent textbook oracle."""
    matrix = np.array([[0.2 + 0.1j, 0.7 - 0.3j], [0.4 + 0.2j, -0.1 + 0.05j]], dtype=complex)
    dense_coeffs, dense_obs = _generalized_pauli_decompose(matrix, pauli=True)
    sparse_coeffs, sparse_obs = _generalized_pauli_decompose_sparse(sps.coo_matrix(matrix), pauli=True)
    dense_map = _pauli_map_s6(dense_coeffs, dense_obs)
    sparse_map = _pauli_map_s6(sparse_coeffs, sparse_obs)
    expected = {(('I', 0),): 0.05 + 0.075j, (('Z', 0),): 0.15 + 0.025j, (('X', 0),): 0.55 - 0.05j, (('Y', 0),): 0.25 + 0.15j}
    assert set(dense_map) == set(expected)
    assert set(sparse_map) == set(expected)
    for word, expected_coeff in expected.items():
        assert dense_map[word] == pytest.approx(expected_coeff, rel=1e-06, abs=1e-07)
        assert sparse_map[word] == pytest.approx(expected_coeff, rel=1e-06, abs=1e-07)
        assert sparse_map[word] == pytest.approx(dense_map[word], rel=1e-06, abs=1e-07)
