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
import pennylane as qp
import pennylane.pauli.conversion as conversion
from pennylane.pauli.conversion import Identity, LinearCombination, PauliSentence, PauliWord, PauliX, PauliY, PauliZ, Prod, SProd, Sum, is_pauli_sentence, pauli_decompose, pauli_sentence
from pennylane.pauli.pauli_arithmetic import I, X, Y, Z
_PAULI_MATRICES = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _reconstruct_pauli_sum(coeffs, obs_terms, wire_order):
    """Reconstruct a matrix from coefficients and (Pauli character, wire) terms."""
    result = np.zeros((2 ** len(wire_order), 2 ** len(wire_order)), dtype=complex)
    for coeff, term in zip(coeffs, obs_terms):
        factors = {wire: 'I' for wire in wire_order}
        for char, wire in term:
            factors[wire] = char
        matrix = np.array([[1]], dtype=complex)
        for wire in wire_order:
            matrix = np.kron(matrix, _PAULI_MATRICES[factors[wire]])
        result += complex(coeff) * matrix
    return result

def _complex_unitary(rng, dim):
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

def _complex_hermitian(rng, dim):
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    h = a + a.conj().T
    h += np.diag(np.arange(dim, dtype=float) + 0.25)
    return h

def test_qsc_noobs_r1_validate_and_normalize_decomposition_inputs_s4_1():
    assert conversion._validate_and_normalize_decomposition_inputs((4, 4)) == (2, range(2))
    num_qubits, wire_order = conversion._validate_and_normalize_decomposition_inputs((8, 8), wire_order=[5, 1, 3])
    assert num_qubits == 3
    assert list(wire_order) == [5, 1, 3]
    with pytest.raises(ValueError, match='square'):
        conversion._validate_and_normalize_decomposition_inputs((2, 3))
    with pytest.raises(ValueError, match='power of 2'):
        conversion._validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='not compatible'):
        conversion._validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0])
    with pytest.raises(ValueError, match='empty matrix'):
        conversion._validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_noobs_r1_generalized_dense_decompose_complex_unitary_s4_2():
    rng = np.random.default_rng(42)
    unitary = _complex_unitary(rng, 4)
    coeffs, obs = conversion._generalized_pauli_decompose(unitary, wire_order=[2, 0], pauli=True)
    reconstructed = _reconstruct_pauli_sum(coeffs, obs, [2, 0])
    np.testing.assert_allclose(reconstructed, unitary, rtol=1e-06, atol=1e-07)
    assert np.any(np.abs(np.imag(coeffs)) > 1e-08)
    assert np.max(np.abs(coeffs)) > 1e-08

def test_qsc_noobs_r1_generalized_dense_and_sparse_agree_for_general_matrix_s4_3():
    rng = np.random.default_rng(2025)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    dense_coeffs, dense_obs = conversion._generalized_pauli_decompose(matrix, pauli=True)
    sparse_coeffs, sparse_obs = conversion._generalized_pauli_decompose_sparse(sps.coo_matrix(matrix), pauli=True)
    dense_reconstructed = _reconstruct_pauli_sum(dense_coeffs, dense_obs, [0, 1])
    sparse_reconstructed = _reconstruct_pauli_sum(sparse_coeffs, sparse_obs, [0, 1])
    np.testing.assert_allclose(dense_reconstructed, matrix, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sparse_reconstructed, matrix, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(dense_reconstructed, sparse_reconstructed, rtol=1e-06, atol=1e-07)
    assert np.any(np.abs(np.imag(dense_coeffs)) > 1e-08)
    assert np.any(np.abs(np.imag(sparse_coeffs)) > 1e-08)

def test_qsc_noobs_r1_generalized_decomposition_respects_wire_order_s4_4():
    rng = np.random.default_rng(7)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    coeffs, obs = conversion._generalized_pauli_decompose(matrix, wire_order=[3, 1], pauli=True)
    reconstructed = _reconstruct_pauli_sum(coeffs, obs, [3, 1])
    np.testing.assert_allclose(reconstructed, matrix, rtol=1e-06, atol=1e-07)
    used_wires = {wire for term in obs for _, wire in term}
    assert used_wires.issubset({1, 3})

def test_qsc_noobs_r1_generalized_padding_reconstructs_zero_padded_matrix_s4_5():
    rng = np.random.default_rng(99)
    rectangular = rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3))
    expected = np.pad(rectangular, ((0, 2), (0, 1)), mode='constant')
    dense_coeffs, dense_obs = conversion._generalized_pauli_decompose(rectangular, padding=True, pauli=True)
    sparse_coeffs, sparse_obs = conversion._generalized_pauli_decompose_sparse(sps.coo_matrix(rectangular), padding=True, pauli=True)
    np.testing.assert_allclose(_reconstruct_pauli_sum(dense_coeffs, dense_obs, [0, 1]), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_reconstruct_pauli_sum(sparse_coeffs, sparse_obs, [0, 1]), expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_sparse_shape_and_hermitian_contracts_s4_6():
    with pytest.raises(ValueError, match='empty matrix'):
        conversion._validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='square'):
        conversion._validate_sparse_matrix_shape((2, 3))
    with pytest.raises(ValueError, match='power of 2'):
        conversion._validate_sparse_matrix_shape((3, 3))
    hermitian = sps.coo_matrix(np.array([[1, 1j], [-1j, 2]], dtype=complex))
    assert conversion._check_hermitian_sparse(hermitian) is None
    nonhermitian = sps.coo_matrix(np.array([[1, 2], [0, 2]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        conversion._check_hermitian_sparse(nonhermitian)

def test_qsc_noobs_r1_pauli_decompose_rejects_nonhermitian_inputs_s4_7():
    matrix = np.array([[1, 2], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(matrix)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(sps.coo_matrix(matrix))

def test_qsc_noobs_r1_pauli_sentence_word_and_sentence_identity_contracts_s4_8():
    word = PauliWord({0: X})
    sentence = PauliSentence({word: 0.75 - 0.125j})
    returned_word = pauli_sentence(word)
    assert isinstance(returned_word, PauliSentence)
    np.testing.assert_allclose(complex(returned_word[word]), 1.0, rtol=1e-06, atol=1e-07)
    returned_sentence = pauli_sentence(sentence)
    assert returned_sentence is sentence
    np.testing.assert_allclose(complex(returned_sentence[word]), 0.75 - 0.125j, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_is_pauli_sentence_true_and_false_cases_s4_9():
    assert is_pauli_sentence(PauliX(0)) is True
    assert is_pauli_sentence(PauliY(1)) is True
    assert is_pauli_sentence(PauliZ(2)) is True
    assert is_pauli_sentence(Identity(0)) is True
    assert is_pauli_sentence(Prod(PauliX(0), PauliY(1))) is True
    assert is_pauli_sentence(SProd(0.5, PauliZ(0))) is True
    assert is_pauli_sentence(qp.RX(0.37, wires=0)) is False

def test_qsc_noobs_r1_pauli_sentence_rejects_non_pauli_linear_combination_s4_10():
    operator = LinearCombination([1.0], [qp.RX(0.37, wires=0)])
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        conversion._pauli_sentence(operator)
    with pytest.raises(ValueError, match='Op must be a linear combination'):
        conversion._pauli_sentence(object())

# === Segment 5 ===
import numpy as np
import pytest
import scipy.sparse as sps
from pennylane.pauli.conversion import Identity, LinearCombination, PauliSentence, PauliWord, PauliX, PauliY, PauliZ, Prod, SProd, Sum, _generalized_pauli_decompose_sparse, _pauli_sentence, is_pauli_sentence, pauli_decompose, pauli_sentence

def _pauli_sentence_coefficient_map(ps):
    """Return a backend-independent map from Pauli-word structure to coefficient."""
    result = {}
    for pw, coeff in ps.items():
        key = tuple(sorted(((wire, op.name) for wire, op in pw.items())))
        result[key] = coeff
    return result

def _raw_decomposition_map(coeffs, obs):
    """Convert a raw generalized-decomposition result into a comparable map."""
    result = {}
    for coeff, term in zip(coeffs, obs):
        key = tuple(((wire, char) for char, wire in term))
        result[key] = coeff
    return result

def test_qsc_noobs_r2_sparse_zero_and_empty_padding_paths_s5_1():
    """Exercise the empty-sparse padding target and the no-coefficient result path."""
    zero = sps.coo_matrix((2, 2), dtype=np.complex128)
    coeffs, obs = _generalized_pauli_decompose_sparse(zero, hide_identity=False, wire_order=[0], pauli=True)
    assert coeffs.shape == (0,)
    assert obs == []
    assert np.iscomplexobj(coeffs)
    empty = sps.coo_matrix((0, 0), dtype=np.complex128)
    coeffs, obs = _generalized_pauli_decompose_sparse(empty, hide_identity=False, wire_order=None, pauli=True, padding=True)
    assert coeffs.shape == (0,)
    assert obs == []
    assert np.iscomplexobj(coeffs)

def test_qsc_noobs_r2_sparse_contract_failures_are_explicit_s5_2():
    """Sparse decomposition must reject empty and non-Hermitian matrices."""
    empty = sps.coo_matrix((0, 0), dtype=np.complex128)
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        pauli_decompose(empty)
    non_hermitian = sps.coo_matrix(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128))
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(non_hermitian)
    rectangular = sps.coo_matrix((2, 3), dtype=np.complex128)
    with pytest.raises(ValueError, match='should be square, got \\(2, 3\\)'):
        pauli_decompose(rectangular)

# === Segment 6 ===
import numpy as np
import pytest
import scipy.sparse as sps
from pennylane.pauli.conversion import Identity, LinearCombination, PauliSentence, PauliWord, PauliX, PauliY, PauliZ, Prod, SProd, Sum, _generalized_pauli_decompose_sparse, _pauli_sentence, is_pauli_sentence, pauli_decompose, pauli_sentence

def _pauli_factor_name(factor):
    """Return a Pauli factor name for both operator and string representations."""
    return factor.name if hasattr(factor, 'name') else factor

def _pauli_sentence_coefficient_map_s6(ps):
    """Return a backend-independent map from Pauli-word structure to coefficient."""
    result = {}
    for pw, coeff in ps.items():
        key = tuple(sorted(((wire, _pauli_factor_name(op)) for wire, op in pw.items())))
        result[key] = coeff
    return result

def _raw_decomposition_map_s6(coeffs, obs):
    """Convert a raw generalized-decomposition result into a comparable map."""
    result = {}
    for coeff, term in zip(coeffs, obs):
        key = tuple(((wire, char) for char, wire in term))
        result[key] = coeff
    return result

def test_qsc_noobs_r2_dense_sparse_complex_hermitian_differential_s6_1():
    """Dense and sparse decompositions must agree on a phase-rich Hermitian matrix."""
    identity = np.eye(2, dtype=np.complex128)
    x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    h = 0.7 * np.kron(identity, identity) + 0.2 * np.kron(x, identity) + 0.3 * np.kron(y, z) + 0.4 * np.kron(x, y) + 0.5 * np.kron(z, x)
    np.testing.assert_allclose(h, h.conj().T, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(h - np.real(h))) > 1e-07
    sparse_h = sps.coo_matrix(h)
    dense_coeffs, dense_obs = _generalized_pauli_decompose_sparse(sparse_h, hide_identity=True, wire_order=[0, 1], pauli=True)
    dense_map = _raw_decomposition_map_s6(dense_coeffs, dense_obs)
    from pennylane.pauli.conversion import _generalized_pauli_decompose
    dense_coeffs_ref, dense_obs_ref = _generalized_pauli_decompose(h, hide_identity=True, wire_order=[0, 1], pauli=True)
    dense_ref_map = _raw_decomposition_map_s6(dense_coeffs_ref, dense_obs_ref)
    assert set(dense_map) == set(dense_ref_map)
    for key, coeff in dense_ref_map.items():
        np.testing.assert_allclose(dense_map[key], coeff, rtol=1e-06, atol=1e-07)
    dense_ps = pauli_decompose(h, hide_identity=True, wire_order=[0, 1], pauli=True)
    sparse_ps = pauli_decompose(sparse_h, hide_identity=True, wire_order=[0, 1], pauli=True)
    dense_ps_map = _pauli_sentence_coefficient_map_s6(dense_ps)
    sparse_ps_map = _pauli_sentence_coefficient_map_s6(sparse_ps)
    assert set(dense_ps_map) == set(sparse_ps_map)
    for key, coeff in dense_ps_map.items():
        np.testing.assert_allclose(sparse_ps_map[key], coeff, rtol=1e-06, atol=1e-07)
