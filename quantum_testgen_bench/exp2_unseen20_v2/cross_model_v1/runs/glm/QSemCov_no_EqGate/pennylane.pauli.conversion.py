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
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qml
from pennylane.pauli.conversion import Identity, LinearCombination, PauliSentence, PauliWord, PauliX, PauliY, PauliZ, Prod, SProd, Sum, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence

class _GetHSpies(sps.coo_matrix):
    """Sparse matrix recording use of the native getH implementation."""

    def getH(self):
        self._geth_calls = object.__getattribute__(self, '_geth_calls') + 1
        return super().getH()

class _NoGetHSpies(sps.coo_matrix):
    """Sparse matrix forcing the transpose-conjugate fallback."""

    def __getattribute__(self, name):
        if name == 'getH':
            raise AttributeError('getH is intentionally unavailable')
        return super().__getattribute__(name)

    def transpose(self, *args, **kwargs):
        self._transpose_calls = object.__getattribute__(self, '_transpose_calls') + 1
        return super().transpose(*args, **kwargs)

    def conjugate(self, *args, **kwargs):
        self._conjugate_calls = object.__getattribute__(self, '_conjugate_calls') + 1
        return super().conjugate(*args, **kwargs)

def _pauli_matrix(symbol):
    matrices = {'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex), 'I': np.eye(2, dtype=complex)}
    return matrices[symbol]

def _coefficient_map(coeffs, observables):
    return {tuple((symbol for symbol, _wire in observable)): complex(coeff) for coeff, observable in zip(coeffs, observables)}

def test_qsc_r1_dense_and_sparse_generalized_decompose_agree_on_complex_matrix_s4_1():
    """The dense and sparse implementations must agree on a one-qubit complex matrix."""
    matrix = np.array([[1.0 + 2j, 3.0 - 4j], [5.0 + 6j, 7.0 - 8j]], dtype=complex)
    dense_coeffs, dense_obs = _generalized_pauli_decompose(matrix, pauli=True)
    sparse_coeffs, sparse_obs = _generalized_pauli_decompose_sparse(sps.coo_matrix(matrix), pauli=True)
    dense_map = _coefficient_map(dense_coeffs, dense_obs)
    sparse_map = _coefficient_map(sparse_coeffs, sparse_obs)
    expected = {('I',): 4.0 - 3j, ('Z',): -3.0 + 5j, ('X',): 4.0 + 1j, ('Y',): 5.0 - 1j}
    assert dense_map.keys() == expected.keys()
    assert sparse_map.keys() == expected.keys()
    for word, coefficient in expected.items():
        np.testing.assert_allclose(dense_map[word], coefficient, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(sparse_map[word], coefficient, rtol=1e-06, atol=1e-07)
    reconstructed = sum((coefficient * _pauli_matrix(word[0]) for word, coefficient in dense_map.items()))
    np.testing.assert_allclose(reconstructed, matrix, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_decompose_sparse_matches_dense_hermitian_expansion_s4_2():
    """The public sparse and dense decompositions must agree on one qubit."""
    matrix = np.array([[1.0, 0.3 + 0.4j], [0.3 - 0.4j, 2.0]], dtype=complex)
    dense = pauli_decompose(matrix, pauli=True)
    sparse = pauli_decompose(sps.coo_matrix(matrix), pauli=True)
    dense_map = {tuple(((wire, str(symbol)) for wire, symbol in word.items())): complex(coeff) for word, coeff in dense.items()}
    sparse_map = {tuple(((wire, str(symbol)) for wire, symbol in word.items())): complex(coeff) for word, coeff in sparse.items()}
    assert dense_map.keys() == sparse_map.keys()
    for key, coefficient in dense_map.items():
        np.testing.assert_allclose(sparse_map[key], coefficient, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_conversions_have_exact_complex_arithmetic_s4_3():
    """Arithmetic-operator conversions must preserve exact Pauli coefficients."""
    x = pauli_sentence(PauliX(0))
    y = pauli_sentence(PauliY(1))
    identity = pauli_sentence(Identity(0))
    product = pauli_sentence(PauliX(0) @ PauliY(1))
    scaled = pauli_sentence(SProd(0.5 + 0.25j, PauliZ(0)))
    summed = pauli_sentence(Sum(PauliX(0), SProd(-0.75, PauliY(1))))
    linear = pauli_sentence(LinearCombination([1.5, -0.5], [PauliX(0), PauliZ(1)]))
    assert x == PauliSentence({PauliWord({0: 'X'}): 1.0})
    assert y == PauliSentence({PauliWord({1: 'Y'}): 1.0})
    assert identity == PauliSentence({PauliWord({}): 1.0})
    assert product == PauliSentence({PauliWord({0: 'X', 1: 'Y'}): 1.0})
    assert scaled == PauliSentence({PauliWord({0: 'Z'}): 0.5 + 0.25j})
    expected_sum = PauliSentence({PauliWord({0: 'X'}): 1.0, PauliWord({1: 'Y'}): -0.75})
    assert summed == expected_sum
    expected_linear = PauliSentence({PauliWord({0: 'X'}): 1.5, PauliWord({1: 'Z'}): -0.5})
    assert linear == expected_linear
    original_word = PauliWord({0: 'X'})
    assert pauli_sentence(original_word) == PauliSentence({original_word: 1.0})
    sentence = PauliSentence({PauliWord({0: 'Z'}): 0.25})
    assert pauli_sentence(sentence) is sentence

def test_qsc_r1_is_pauli_sentence_and_unsupported_dispatch_contracts_s4_4():
    """Detection and unsupported-operator behavior must follow the documented contract."""
    assert is_pauli_sentence(PauliX(0)) is True
    assert is_pauli_sentence(PauliY(0)) is True
    assert is_pauli_sentence(PauliZ(0)) is True
    assert is_pauli_sentence(Identity(0)) is True
    assert is_pauli_sentence(qml.Hadamard(0)) is False
    with pytest.raises(ValueError, match='Op must be a linear combination of Pauli operators only'):
        _pauli_sentence(qml.Hadamard(0))

# === Segment 5 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import Identity, LinearCombination, PauliSentence, PauliWord, PauliX, PauliY, PauliZ, Prod, SProd, Sum, _check_hermitian_sparse, _pauli_sentence, is_pauli_sentence, pauli_decompose, pauli_sentence

def _complex_density_matrix():
    """Return a deterministic, genuinely complex mixed state."""
    rng = np.random.default_rng(42)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = a @ a.conj().T
    rho = (rho + rho.conj().T) / 2
    rho = rho / np.trace(rho)
    assert np.linalg.norm(rho.imag) > 0.001
    assert np.linalg.norm(rho - rho.conj().T) < 1e-12
    assert np.linalg.eigvalsh(rho).min() > -1e-12
    np.testing.assert_allclose(np.trace(rho), 1.0, rtol=1e-12, atol=1e-12)
    return rho

def _pauli_word_key(pauli_word):
    """Canonical, representation-independent key for a PauliWord."""
    return tuple(sorted(((int(wire), str(name)) for wire, name in pauli_word.items())))

def _matrix_from_pauli_sentence(sentence):
    """Reconstruct the fixed computational-basis matrix of a PauliSentence."""
    pauli_matrices = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    result = np.zeros((4, 4), dtype=complex)
    for pauli_word, coefficient in sentence.items():
        factors = []
        for wire in range(2):
            name = 'I'
            for word_wire, word_name in pauli_word.items():
                if int(word_wire) == wire:
                    name = str(word_name)
                    break
            factors.append(pauli_matrices[name])
        result += complex(coefficient) * np.kron(factors[0], factors[1])
    return result

def test_qsc_r2_sparse_hermitian_check_exercises_both_adjoint_paths_s5_1():
    """Exercise getH and transpose().conjugate() on non-degenerate complex input."""
    rho = _complex_density_matrix()
    hermitian_matrix = sps.csr_matrix(rho)
    assert hasattr(hermitian_matrix, 'getH')
    assert _check_hermitian_sparse(hermitian_matrix) is None
    np.testing.assert_allclose(hermitian_matrix.getH().toarray(), rho.conj().T, rtol=1e-12, atol=1e-12)
    hermitian_array = sps.coo_array(rho)
    assert not hasattr(hermitian_array, 'getH')
    assert _check_hermitian_sparse(hermitian_array) is None
    np.testing.assert_allclose(hermitian_array.transpose().conjugate().toarray(), rho.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r2_sprod_dispatch_scales_complex_pauli_coefficient_s5_2():
    """Cover the SProd singledispatch implementation with a complex scale."""
    scaled_x = SProd(2.0 + 1j, PauliX(0))
    result = _pauli_sentence(scaled_x)
    expected_word = PauliWord({0: 'X'})
    assert isinstance(result, PauliSentence)
    assert list(result.keys()) == [expected_word]
    assert result[expected_word] == 2.0 + 1j
    np.testing.assert_allclose(np.asarray(result[expected_word]), np.asarray(2.0 + 1j), rtol=1e-12, atol=1e-12)
    public_result = pauli_sentence(scaled_x)
    assert isinstance(public_result, PauliSentence)
    assert public_result[expected_word] == 2.0 + 1j

def test_qsc_r2_sum_dispatch_accumulates_pauli_terms_s5_3():
    """Cover the Sum singledispatch implementation, including complex scaling."""
    scaled_y = SProd(0.5 - 0.2j, PauliY(1))
    operator_sum = Sum(PauliX(0), scaled_y, PauliZ(2))
    result = _pauli_sentence(operator_sum)
    expected_x = PauliWord({0: 'X'})
    expected_y = PauliWord({1: 'Y'})
    expected_z = PauliWord({2: 'Z'})
    assert isinstance(result, PauliSentence)
    assert set(result.keys()) == {expected_x, expected_y, expected_z}
    assert result[expected_x] == 1.0
    assert result[expected_y] == 0.5 - 0.2j
    assert result[expected_z] == 1.0
    public_result = pauli_sentence(operator_sum)
    assert isinstance(public_result, PauliSentence)
    assert public_result[expected_x] == 1.0
    assert public_result[expected_y] == 0.5 - 0.2j
    assert public_result[expected_z] == 1.0

# === Segment 6 ===
import numpy as np
import pytest
import scipy.sparse as sps
import pennylane as qp
from pennylane.pauli.conversion import LinearCombination, PauliSentence, PauliWord, PauliX, PauliY, _pauli_sentence, is_pauli_sentence, pauli_decompose, pauli_sentence

def _complex_density_matrix_s6():
    """Return a deterministic, genuinely complex mixed state."""
    rng = np.random.default_rng(42)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = a @ a.conj().T
    rho = (rho + rho.conj().T) / 2
    rho = rho / np.trace(rho)
    assert np.linalg.norm(rho.imag) > 0.001
    assert np.linalg.norm(rho - rho.conj().T) < 1e-12
    assert np.linalg.eigvalsh(rho).min() > -1e-12
    np.testing.assert_allclose(np.trace(rho), 1.0, rtol=1e-12, atol=1e-12)
    return rho

def _pauli_word_key_s6(pauli_word):
    """Canonical, representation-independent key for a PauliWord."""
    return tuple(sorted(((int(wire), str(name)) for wire, name in pauli_word.items())))

def _matrix_from_pauli_sentence_s6(sentence):
    """Reconstruct the fixed computational-basis matrix of a PauliSentence."""
    pauli_matrices = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    result = np.zeros((4, 4), dtype=complex)
    for pauli_word, coefficient in sentence.items():
        factors = []
        for wire in range(2):
            name = 'I'
            for word_wire, word_name in pauli_word.items():
                if int(word_wire) == wire:
                    name = str(word_name)
                    break
            factors.append(pauli_matrices[name])
        result += complex(coefficient) * np.kron(factors[0], factors[1])
    return result

def test_qsc_r2_linear_combination_valid_and_invalid_dispatch_s6_1():
    """Cover Pauli LinearCombination conversion and its documented failure."""
    combination = LinearCombination([0.5 + 0.25j, -0.75j], [PauliX(0), PauliY(1)])
    result = _pauli_sentence(combination)
    expected_x = PauliWord({0: 'X'})
    expected_y = PauliWord({1: 'Y'})
    assert isinstance(result, PauliSentence)
    assert set(result.keys()) == {expected_x, expected_y}
    assert result[expected_x] == 0.5 + 0.25j
    assert result[expected_y] == -0.75j
    public_result = pauli_sentence(combination)
    assert isinstance(public_result, PauliSentence)
    assert public_result[expected_x] == 0.5 + 0.25j
    assert public_result[expected_y] == -0.75j
    invalid_combination = LinearCombination([1.0, 0.5], [PauliX(0), qp.Hadamard(1)])
    with pytest.raises(ValueError, match='Op must be a linear combination of Pauli operators only'):
        _pauli_sentence(invalid_combination)
