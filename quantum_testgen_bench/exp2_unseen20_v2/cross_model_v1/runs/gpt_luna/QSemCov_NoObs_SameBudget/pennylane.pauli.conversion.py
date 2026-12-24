# === Segment 0 ===
import itertools
import numpy as np
import pytest
import scipy.sparse as sp
import pennylane as qml
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence
_PAULIS = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.diag([1, -1]).astype(complex)}

def _pauli_basis_coefficients(matrix):
    """Compute coefficients independently using Hilbert–Schmidt inner products."""
    num_qubits = int(np.log2(matrix.shape[0]))
    coefficients = {}
    for letters in itertools.product('IXYZ', repeat=num_qubits):
        basis = _PAULIS[letters[0]]
        for letter in letters[1:]:
            basis = np.kron(basis, _PAULIS[letter])
        coefficients[''.join(letters)] = np.trace(basis @ matrix) / matrix.shape[0]
    return coefficients

def _term_coefficients(coefficients, terms, wire_order):
    """Normalize the list-of-(Pauli, wire) representation to Pauli strings."""
    result = {}
    for coefficient, term in zip(coefficients, terms):
        by_wire = {wire: letter for letter, wire in term}
        word = ''.join((by_wire.get(wire, 'I') for wire in wire_order))
        result[word] = complex(coefficient)
    return result

def _sentence_coefficients(sentence, wire_order):
    return {''.join((word.get(wire, 'I') for wire in wire_order)): complex(coefficient) for word, coefficient in sentence.items()}

@pytest.mark.parametrize('decompose', [_generalized_pauli_decompose, _generalized_pauli_decompose_sparse])
@pytest.mark.parametrize('hide_identity', [False, True])
def test_generalized_decomposition_matches_complex_trace_oracle_s0_1(decompose, hide_identity):
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    wire_order = ('right', 'left')
    argument = sp.csr_matrix(matrix) if decompose is _generalized_pauli_decompose_sparse else matrix
    coefficients, terms = decompose(argument, wire_order=wire_order, hide_identity=hide_identity, pauli=True)
    actual = _term_coefficients(coefficients, terms, wire_order)
    expected = _pauli_basis_coefficients(matrix)
    assert set(actual) == set(expected)
    for word, value in expected.items():
        np.testing.assert_allclose(actual[word], value, rtol=0, atol=1e-12)
    for term in terms:
        letters = [letter for letter, _ in term]
        if hide_identity and any((letter != 'I' for letter in letters)):
            assert 'I' not in letters
        elif not hide_identity:
            assert len(term) == 2
    reconstructed = sum((coefficient * np.kron(_PAULIS[word[0]], _PAULIS[word[1]]) for word, coefficient in actual.items()))
    np.testing.assert_allclose(reconstructed, matrix, rtol=0, atol=1e-12)

@pytest.mark.parametrize('decompose', [_generalized_pauli_decompose, _generalized_pauli_decompose_sparse])
def test_generalized_decomposition_operator_output_and_rectangular_padding_s0_2(decompose):
    matrix = np.array([[1 + 2j, 0, -3j], [2, 4 - 1j, 5]], dtype=complex)
    argument = sp.coo_matrix(matrix) if decompose is _generalized_pauli_decompose_sparse else matrix
    wire_order = ('a', 'b')
    with pytest.raises(ValueError, match='square'):
        decompose(argument, wire_order=wire_order)
    coefficients, operators = decompose(argument, padding=True, wire_order=wire_order, hide_identity=True)
    padded = np.pad(matrix, ((0, 2), (0, 1)))
    reconstructed = sum((complex(coefficient) * qml.matrix(operator, wire_order=wire_order) for coefficient, operator in zip(coefficients, operators)))
    np.testing.assert_allclose(reconstructed, padded, rtol=0, atol=1e-12)
    expected = _pauli_basis_coefficients(padded)
    for coefficient, operator in zip(coefficients, operators):
        operator_matrix = qml.matrix(operator, wire_order=wire_order)
        matching_words = [word for word in expected if np.allclose(operator_matrix, np.kron(_PAULIS[word[0]], _PAULIS[word[1]]), rtol=0, atol=1e-12)]
        assert len(matching_words) == 1
        np.testing.assert_allclose(coefficient, expected[matching_words[0]], rtol=0, atol=1e-12)

def test_sparse_generalized_decomposition_combines_duplicates_and_drops_zeros_s0_3():
    matrix = sp.coo_matrix((np.array([2j, -2j, 3, 0], dtype=complex), (np.array([0, 0, 1, 0]), np.array([1, 1, 0, 0]))), shape=(2, 2))
    coefficients, terms = _generalized_pauli_decompose_sparse(matrix, pauli=True)
    actual = _term_coefficients(coefficients, terms, (0,))
    assert set(actual) == {'X', 'Y'}
    np.testing.assert_allclose(actual['X'], 1.5, atol=1e-12)
    np.testing.assert_allclose(actual['Y'], -1.5j, atol=1e-12)
    coefficients, terms = _generalized_pauli_decompose_sparse(sp.csr_matrix((2, 2)), pauli=True)
    assert len(coefficients) == 0
    assert terms == []

@pytest.mark.parametrize('sparse_format', [sp.coo_matrix, sp.csr_matrix, sp.csc_matrix])
def test_pauli_decompose_hermitian_dense_and_sparse_s0_4(sparse_format):
    matrix = np.array([[2, 1 + 2j, 0, -0.5j], [1 - 2j, -1, 3, 0], [0, 3, 0.25, 2 - 1j], [0.5j, 0, 2 + 1j, 4]], dtype=complex)
    expected = _pauli_basis_coefficients(matrix)
    wire_order = ('u', 'v')
    for argument in (matrix, sparse_format(matrix)):
        sentence = pauli_decompose(argument, pauli=True, wire_order=wire_order, hide_identity=True)
        actual = _sentence_coefficients(sentence, wire_order)
        assert set(actual) == {word for word, coefficient in expected.items() if abs(coefficient) > 1e-12}
        for word, coefficient in actual.items():
            np.testing.assert_allclose(coefficient, expected[word], rtol=0, atol=1e-12)
            assert abs(coefficient.imag) < 1e-12
        np.testing.assert_allclose(qml.matrix(sentence, wire_order=wire_order), matrix, rtol=0, atol=1e-12)
        hamiltonian = pauli_decompose(argument, wire_order=wire_order)
        np.testing.assert_allclose(qml.matrix(hamiltonian, wire_order=wire_order), matrix, rtol=0, atol=1e-12)

@pytest.mark.parametrize('as_sparse', [False, True])
def test_pauli_decompose_nonhermitian_requires_opt_out_s0_5(as_sparse):
    matrix = np.array([[1 + 2j, 3 - 1j], [-2j, -4]], dtype=complex)
    argument = sp.csr_matrix(matrix) if as_sparse else matrix
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(argument, pauli=True)
    sentence = pauli_decompose(argument, pauli=True, check_hermitian=False)
    expected = _pauli_basis_coefficients(matrix)
    actual = _sentence_coefficients(sentence, (0,))
    assert set(actual) == set(expected)
    for word in expected:
        np.testing.assert_allclose(actual[word], expected[word], rtol=0, atol=1e-12)
    np.testing.assert_allclose(qml.matrix(sentence, wire_order=(0,)), matrix, atol=1e-12)

def test_decomposition_shape_and_wire_validation_s0_6():
    assert _validate_and_normalize_decomposition_inputs((4, 4)) == (2, range(2))
    assert _validate_and_normalize_decomposition_inputs((2, 2), wire_order=('named',)) == (1, ('named',))
    with pytest.raises(ValueError, match='square'):
        _validate_and_normalize_decomposition_inputs((2, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='number of wires'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=('only_one',))
    with pytest.raises(ValueError, match='empty'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)
    for shape, message in [((0, 0), 'empty'), ((2, 3), 'square'), ((3, 3), 'power of 2')]:
        with pytest.raises(ValueError, match=message):
            _validate_sparse_matrix_shape(shape)
        with pytest.raises(ValueError):
            pauli_decompose(sp.csr_matrix(shape), pauli=True)
    _validate_sparse_matrix_shape((8, 8))

def test_sparse_hermiticity_check_distinguishes_tolerance_and_real_violations_s0_7():
    hermitian = sp.csr_matrix(np.array([[1, 2 + 3j], [2 - 3j, -1]], dtype=complex))
    _check_hermitian_sparse(hermitian)
    nearly_hermitian = hermitian.copy().tolil()
    nearly_hermitian[0, 1] += 1e-09
    _check_hermitian_sparse(nearly_hermitian.tocsr())
    nonhermitian = hermitian.copy().tolil()
    nonhermitian[0, 1] += 0.0001
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(nonhermitian.tocsr())

def test_pauli_sentence_dispatch_primitives_products_sums_and_scalars_s0_8():
    from pennylane.pauli import PauliSentence, PauliWord
    primitives = [(qml.X('a'), PauliWord({'a': 'X'})), (qml.Y('a'), PauliWord({'a': 'Y'})), (qml.Z('a'), PauliWord({'a': 'Z'})), (qml.Identity('a'), PauliWord({}))]
    for operator, word in primitives:
        assert dict(_pauli_sentence(operator)) == {word: 1.0}
        assert dict(pauli_sentence(operator)) == {word: 1.0}
        assert is_pauli_sentence(operator)
    product = qml.prod(qml.X('a'), qml.Y('a'), qml.Z('b'))
    product_sentence = _pauli_sentence(product)
    np.testing.assert_allclose(product_sentence[PauliWord({'a': 'Z', 'b': 'Z'})], 1j, atol=1e-12)
    assert len(product_sentence) == 1
    expression = qml.s_prod(-2.5, qml.sum(qml.X('a'), qml.s_prod(2j, qml.Y('b'))))
    sentence = _pauli_sentence(expression)
    assert set(sentence) == {PauliWord({'a': 'X'}), PauliWord({'b': 'Y'})}
    np.testing.assert_allclose(sentence[PauliWord({'a': 'X'})], -2.5)
    np.testing.assert_allclose(sentence[PauliWord({'b': 'Y'})], -5j)
    combination = qml.Hamiltonian([2.0, -3.0], [qml.prod(qml.X('a'), qml.Z('b')), qml.Y('a')])
    combined = _pauli_sentence(combination)
    assert dict(combined) == {PauliWord({'a': 'X', 'b': 'Z'}): 2.0, PauliWord({'a': 'Y'}): -3.0}
    np.testing.assert_allclose(qml.matrix(combined, wire_order=('a', 'b')), qml.matrix(combination, wire_order=('a', 'b')), atol=1e-12)
    existing = PauliSentence({PauliWord({'a': 'Z'}): 0.75})
    assert pauli_sentence(existing) is existing
    assert dict(pauli_sentence(PauliWord({'a': 'X'}))) == {PauliWord({'a': 'X'}): 1.0}

def test_pauli_sentence_rejects_non_pauli_operators_s0_9():
    hadamard = qml.Hadamard(0)
    assert not is_pauli_sentence(hadamard)
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(hadamard)
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        _pauli_sentence(qml.Hamiltonian([1.0, 2.0], [qml.X(0), hadamard]))

# === Segment 1 ===
import itertools
import numpy as np
import pytest
import scipy.sparse as sp
import pennylane as qml
from pennylane.pauli.conversion import _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, pauli_decompose
_PAULIS = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.diag([1, -1]).astype(complex)}

def _basis_coefficients(matrix):
    """Independent Hilbert–Schmidt coefficients for a two-qubit matrix."""
    coefficients = {}
    for first, second in itertools.product('IXYZ', repeat=2):
        basis = np.kron(_PAULIS[first], _PAULIS[second])
        coefficients[first + second] = np.trace(basis @ matrix) / 4
    return coefficients

def test_sparse_decomposition_matches_complex_hilbert_schmidt_coefficients_s1_1():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    original = sp.coo_matrix(matrix)
    wires = ('right', 'left')
    coefficients, terms = _generalized_pauli_decompose_sparse(original, wire_order=wires, pauli=True, hide_identity=False)
    actual = {''.join((letter for letter, _ in term)): complex(coefficient) for coefficient, term in zip(coefficients, terms)}
    expected = _basis_coefficients(matrix)
    assert set(actual) == set(expected)
    for term, coefficient in zip(terms, coefficients):
        assert [wire for _, wire in term] == list(wires)
        np.testing.assert_allclose(coefficient, expected[''.join((p for p, _ in term))])
    np.testing.assert_allclose(sum((actual[word] * np.kron(_PAULIS[word[0]], _PAULIS[word[1]]) for word in actual)), matrix, atol=1e-12)
    np.testing.assert_allclose(original.toarray(), matrix)

def test_sparse_padding_and_hidden_identity_preserve_matrix_and_term_wires_s1_2():
    matrix = np.array([[1 + 2j, 3 - 1j, 0], [0, -2j, 4], [5j, 0, 2]], dtype=complex)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:3, :3] = matrix
    wires = ('upper', 'lower')
    coefficients, terms = _generalized_pauli_decompose_sparse(sp.csr_matrix(matrix), padding=True, pauli=True, hide_identity=True, wire_order=wires)
    expected = _basis_coefficients(padded)
    actual = {}
    for coefficient, term in zip(coefficients, terms):
        word = ''.join((dict(((wire, letter) for letter, wire in term)).get(w, 'I') for w in wires))
        assert word not in actual
        if word == 'II':
            assert term == [('I', 'upper'), ('I', 'lower')]
        else:
            assert all((letter != 'I' for letter, _ in term))
        actual[word] = complex(coefficient)
    assert set(actual) == {word for word, value in expected.items() if not np.isclose(value, 0)}
    for word, value in actual.items():
        np.testing.assert_allclose(value, expected[word], atol=1e-12)
    np.testing.assert_allclose(sum((actual[word] * np.kron(_PAULIS[word[0]], _PAULIS[word[1]]) for word in actual)), padded, atol=1e-12)

def test_sparse_zero_dimensional_padding_returns_empty_decomposition_s1_3():
    coefficients, terms = _generalized_pauli_decompose_sparse(sp.coo_matrix((0, 0), dtype=complex), padding=True, pauli=True)
    assert np.asarray(coefficients).shape == (0,)
    assert terms == []

@pytest.mark.parametrize('is_sparse', [False, True])
def test_normalization_rejects_non_power_of_two_square_matrix_s1_4(is_sparse):
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3), wire_order=('a', 'b'), is_sparse=is_sparse)

def test_sparse_decomposition_rejects_non_power_of_two_without_padding_s1_5():
    with pytest.raises(ValueError, match='power of 2'):
        _generalized_pauli_decompose_sparse(sp.eye(3, dtype=complex, format='csr'), pauli=True)

@pytest.mark.parametrize('sparse', [False, True])
def test_pauli_decompose_without_hermiticity_check_retains_complex_coefficients_s1_6(sparse):
    matrix = np.array([[1 + 2j, 0, 0, 3 - 1j], [0, -2j, 0, 0], [0, 0, 2, 0], [4j, 0, 0, -1]], dtype=complex)
    source = sp.csr_matrix(matrix) if sparse else matrix
    wires = ('a', 'b')
    result = pauli_decompose(source, wire_order=wires, check_hermitian=False, pauli=False)
    coefficients, operators = result.terms()
    expected = _basis_coefficients(matrix)
    actual = {}
    for coefficient, operator in zip(coefficients, operators):
        operator_matrix = qml.matrix(operator, wire_order=wires)
        matches = [word for word in expected if np.allclose(operator_matrix, np.kron(_PAULIS[word[0]], _PAULIS[word[1]]))]
        assert len(matches) == 1
        word = matches[0]
        assert word not in actual
        actual[word] = complex(coefficient)
    assert set(actual) == {word for word, value in expected.items() if not np.isclose(value, 0)}
    for word, coefficient in actual.items():
        np.testing.assert_allclose(coefficient, expected[word], atol=1e-12)
    assert any((abs(value.imag) > 1e-06 for value in actual.values()))
    np.testing.assert_allclose(qml.matrix(result, wire_order=wires), matrix, atol=1e-12)

# === Segment 2 ===
import numpy as np
import pytest
import scipy.sparse as sp
import pennylane as qml
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence

def _generic_complex_matrix(dim=4, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))

def _term_matrix(term, wire_order):
    if isinstance(term, (list, tuple)):
        factors = []
        for op_name, wire in term:
            op_cls = {'I': qml.Identity, 'X': qml.PauliX, 'Y': qml.PauliY, 'Z': qml.PauliZ}[op_name]
            factors.append(op_cls(wire))
        if not factors:
            return np.eye(2 ** len(wire_order), dtype=complex)
        return np.asarray(qml.matrix(qml.prod(*factors), wire_order=wire_order))
    return np.asarray(qml.matrix(term, wire_order=wire_order))

def _reconstruct_generalized(coeffs, terms, wire_order):
    dim = 2 ** len(wire_order)
    result = np.zeros((dim, dim), dtype=complex)
    for coefficient, term in zip(np.asarray(coeffs), terms):
        result += coefficient * _term_matrix(term, wire_order)
    return result

def test_qsc_noobs_r1_validate_decomposition_inputs_contracts_and_defaults_s2_1():
    assert _validate_and_normalize_decomposition_inputs((4, 4), ('right', 'left')) == (2, ('right', 'left'))
    assert _validate_and_normalize_decomposition_inputs((2, 2)) == (1, range(1))
    with pytest.raises(ValueError, match='should be square'):
        _validate_and_normalize_decomposition_inputs((2, 3), ('a', 'b'))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3), ('a', 'b'))
    with pytest.raises(ValueError, match='compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), ('a',))

def test_qsc_noobs_r1_validate_sparse_matrix_shape_contracts_s2_2():
    assert _validate_sparse_matrix_shape((4, 4)) is None
    with pytest.raises(ValueError, match='empty'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='should be square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_noobs_r1_generalized_dense_complex_decomposition_reconstructs_exactly_s2_3():
    matrix = _generic_complex_matrix(4, seed=42)
    wire_order = ('left', 'right')
    coeffs, terms = _generalized_pauli_decompose(matrix, wire_order=wire_order, pauli=True)
    reconstructed = _reconstruct_generalized(coeffs, terms, wire_order)
    np.testing.assert_allclose(reconstructed, matrix, rtol=1e-06, atol=1e-07)
    assert len(coeffs) == len(terms)
    assert any((abs(np.imag(c)) > 1e-08 for c in np.asarray(coeffs)))
    assert any((any((label == 'Y' for label, _ in term)) for term in terms))

def test_qsc_noobs_r1_generalized_dense_and_sparse_paths_agree_s2_4():
    matrix = _generic_complex_matrix(4, seed=43)
    wire_order = ('q0', 'q1')
    dense_coeffs, dense_terms = _generalized_pauli_decompose(matrix, wire_order=wire_order, pauli=True)
    sparse_coeffs, sparse_terms = _generalized_pauli_decompose_sparse(sp.csr_matrix(matrix), wire_order=wire_order, pauli=True)
    dense_reconstruction = _reconstruct_generalized(dense_coeffs, dense_terms, wire_order)
    sparse_reconstruction = _reconstruct_generalized(sparse_coeffs, sparse_terms, wire_order)
    np.testing.assert_allclose(dense_reconstruction, matrix, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sparse_reconstruction, matrix, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(dense_reconstruction, sparse_reconstruction, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_decomposition_operator_output_and_hide_identity_s2_5():
    matrix = _generic_complex_matrix(4, seed=44)
    wire_order = ('a', 'b')
    coeffs, operators = _generalized_pauli_decompose(matrix, wire_order=wire_order, pauli=False)
    reconstructed = sum((coefficient * np.asarray(qml.matrix(operator, wire_order=wire_order)) for coefficient, operator in zip(coeffs, operators)))
    np.testing.assert_allclose(reconstructed, matrix, rtol=1e-06, atol=1e-07)
    hidden_coeffs, hidden_terms = _generalized_pauli_decompose(matrix, wire_order=wire_order, hide_identity=True, pauli=True)
    assert len(hidden_coeffs) == len(hidden_terms)
    for term in hidden_terms:
        if not all((label == 'I' for label, _ in term)):
            assert all((label != 'I' for label, _ in term))
    hidden_reconstruction = _reconstruct_generalized(hidden_coeffs, hidden_terms, wire_order)
    np.testing.assert_allclose(hidden_reconstruction, matrix, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_padding_rectangular_matrix_s2_6():
    matrix = np.array([[1 + 2j, 2 - 1j, 3 + 0.5j], [4 - 0.25j, -1 + 3j, 0.5 + 2j]], dtype=complex)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:2, :3] = matrix
    coeffs, terms = _generalized_pauli_decompose(matrix, wire_order=('q0', 'q1'), pauli=True, padding=True)
    reconstructed = _reconstruct_generalized(coeffs, terms, ('q0', 'q1'))
    np.testing.assert_allclose(reconstructed, padded, rtol=1e-06, atol=1e-07)
    sparse_coeffs, sparse_terms = _generalized_pauli_decompose_sparse(sp.coo_matrix(matrix), wire_order=('q0', 'q1'), pauli=True, padding=True)
    sparse_reconstructed = _reconstruct_generalized(sparse_coeffs, sparse_terms, ('q0', 'q1'))
    np.testing.assert_allclose(sparse_reconstructed, padded, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_generalized_decomposition_invalid_rectangular_without_padding_s2_7():
    matrix = np.ones((2, 3), dtype=complex)
    with pytest.raises(ValueError, match='should be square'):
        _generalized_pauli_decompose(matrix)
    with pytest.raises(ValueError, match='should be square'):
        _generalized_pauli_decompose_sparse(sp.coo_matrix(matrix))

def test_qsc_noobs_r1_pauli_decompose_hermitian_dense_and_sparse_exact_semantics_s2_8():
    rng = np.random.default_rng(45)
    raw = _generic_complex_matrix(4, seed=45)
    hermitian = raw + raw.conj().T
    wire_order = ('u', 'v')
    sentence = pauli_decompose(hermitian, wire_order=wire_order, pauli=True, check_hermitian=True)
    dense_from_sentence = np.asarray(qml.matrix(sentence, wire_order=wire_order))
    np.testing.assert_allclose(dense_from_sentence, hermitian, rtol=1e-06, atol=1e-07)
    assert all((abs(np.imag(value)) < 1e-08 for value in sentence.values()))
    sparse_sentence = pauli_decompose(sp.csr_matrix(hermitian), wire_order=wire_order, pauli=True, check_hermitian=True)
    sparse_from_sentence = np.asarray(qml.matrix(sparse_sentence, wire_order=wire_order))
    np.testing.assert_allclose(sparse_from_sentence, hermitian, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(dense_from_sentence, sparse_from_sentence, rtol=1e-06, atol=1e-07)
    expected_identity_coefficient = np.trace(hermitian) / 4
    identity_word = next((word for word in sentence if len(word) == 0), None)
    assert identity_word is not None
    np.testing.assert_allclose(sentence[identity_word], np.real(expected_identity_coefficient), rtol=1e-06, atol=1e-07)
    assert rng is not None

def test_qsc_noobs_r1_pauli_decompose_rejects_nonhermitian_when_requested_s2_9():
    matrix = _generic_complex_matrix(4, seed=46)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(matrix, check_hermitian=True)
    result = pauli_decompose(matrix, wire_order=('x', 'y'), pauli=True, check_hermitian=False)
    reconstructed = np.asarray(qml.matrix(result, wire_order=('x', 'y')))
    np.testing.assert_allclose(reconstructed, matrix, rtol=1e-06, atol=1e-07)
    assert any((abs(np.imag(value)) > 1e-08 for value in result.values()))

def test_qsc_noobs_r1_pauli_decompose_linear_combination_matches_matrix_s2_10():
    wire_order = ('a', 'b')
    matrix = 0.37 * np.asarray(qml.matrix(qml.PauliX('a'), wire_order=wire_order)) + -0.73j * np.asarray(qml.matrix(qml.PauliY('a') @ qml.PauliZ('b'), wire_order=wire_order)) + 1.19 * np.asarray(qml.matrix(qml.Identity('a'), wire_order=wire_order))
    result = pauli_decompose(matrix, wire_order=wire_order, pauli=False, check_hermitian=False)
    reconstructed = np.asarray(qml.matrix(result, wire_order=wire_order))
    np.testing.assert_allclose(reconstructed, matrix, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_sparse_hermitian_checker_accepts_and_rejects_complex_inputs_s2_11():
    hermitian = _generic_complex_matrix(4, seed=47)
    hermitian = hermitian + hermitian.conj().T
    assert _check_hermitian_sparse(sp.coo_matrix(hermitian)) is None
    nonhermitian = hermitian.copy()
    nonhermitian[0, 1] += 0.125 + 0.375j
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(sp.coo_matrix(nonhermitian))

def test_qsc_noobs_r1_pauli_sentence_dispatches_all_pauli_primitives_s2_12():
    cases = [(qml.PauliX('w'), {'w': 'X'}, 1.0), (qml.PauliY('w'), {'w': 'Y'}, 1.0), (qml.PauliZ('w'), {'w': 'Z'}, 1.0), (qml.Identity('w'), {}, 1.0)]
    for operator, expected_mapping, expected_coefficient in cases:
        sentence = _pauli_sentence(operator)
        assert is_pauli_sentence(operator)
        assert len(sentence) == 1
        word, coefficient = next(iter(sentence.items()))
        assert dict(word) == expected_mapping
        np.testing.assert_allclose(coefficient, expected_coefficient)

def test_qsc_noobs_r1_pauli_sentence_dispatches_prod_sprod_sum_and_linear_combination_s2_13():
    x = qml.PauliX('a')
    y = qml.PauliY('b')
    z = qml.PauliZ('a')
    product_sentence = _pauli_sentence(qml.prod(x, y))
    product_matrix = np.asarray(qml.matrix(product_sentence, wire_order=('a', 'b')))
    expected_product = np.asarray(qml.matrix(qml.prod(x, y), wire_order=('a', 'b')))
    np.testing.assert_allclose(product_matrix, expected_product, rtol=1e-06, atol=1e-07)
    scaled_sentence = _pauli_sentence(qml.s_prod(0.37 + 0.73j, x))
    scaled_matrix = np.asarray(qml.matrix(scaled_sentence, wire_order=('a', 'b')))
    expected_scaled = (0.37 + 0.73j) * np.asarray(qml.matrix(x, wire_order=('a', 'b')))
    np.testing.assert_allclose(scaled_matrix, expected_scaled, rtol=1e-06, atol=1e-07)
    summed = qml.sum(qml.s_prod(0.37 + 0.73j, x), z, y)
    summed_sentence = _pauli_sentence(summed)
    summed_matrix = np.asarray(qml.matrix(summed_sentence, wire_order=('a', 'b')))
    expected_sum = np.asarray(qml.matrix(summed, wire_order=('a', 'b')))
    np.testing.assert_allclose(summed_matrix, expected_sum, rtol=1e-06, atol=1e-07)
    combination = qml.Hamiltonian([0.37 + 0.73j, -0.41], [x, y])
    combination_sentence = _pauli_sentence(combination)
    combination_matrix = np.asarray(qml.matrix(combination_sentence, wire_order=('a', 'b')))
    expected_combination = np.asarray(qml.matrix(combination, wire_order=('a', 'b')))
    np.testing.assert_allclose(combination_matrix, expected_combination, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_sentence_rejects_nonpauli_linear_combination_s2_14():
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        _pauli_sentence(qml.Hamiltonian([1.0], [qml.RX(0.37, wires=0)]))
    with pytest.raises(ValueError, match='linear combination of Pauli'):
        pauli_sentence(qml.RX(0.37, wires=0))

# === Segment 3 ===
import numpy as np
import pennylane as qml
from pennylane.pauli.conversion import _pauli_sentence, is_pauli_sentence, pauli_sentence

def test_qsc_noobs_r1_pauli_sentence_identity_and_existing_representations_roundtrip_s3_1():
    word = qml.pauli.PauliWord({'wire': 'X'})
    sentence = qml.pauli.PauliSentence({word: 0.37 + 0.73j})
    assert pauli_sentence(word) == qml.pauli.PauliSentence({word: 1.0})
    assert pauli_sentence(sentence) is sentence
    assert pauli_sentence(qml.PauliX('wire')) == _pauli_sentence(qml.PauliX('wire'))
    assert is_pauli_sentence(sentence)
    assert is_pauli_sentence(qml.PauliX('wire'))
    assert not is_pauli_sentence(qml.RX(0.37, wires='wire'))
    matrix = np.asarray(qml.matrix(sentence, wire_order=('wire',)))
    expected = (0.37 + 0.73j) * np.asarray(qml.matrix(qml.PauliX('wire'), wire_order=('wire',)))
    np.testing.assert_allclose(matrix, expected, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import itertools
import numpy as np
import pennylane as qml
import pytest
import scipy.sparse as sp
from pennylane.pauli import PauliWord
from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, pauli_decompose, pauli_sentence

@pytest.mark.parametrize('is_sparse', [False, True])
def test_qsc_noobs_r2_decomposition_input_shape_and_wire_boundaries_s4_1(is_sparse):
    with pytest.raises(ValueError, match='Dimension of the matrix should be a power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3), wire_order=('right', 'left'), is_sparse=is_sparse)
    for dimension, expected_qubits, labels in ((2, 1, ('right',)), (4, 2, ('right', 'left'))):
        num_qubits, wires = _validate_and_normalize_decomposition_inputs((dimension, dimension), wire_order=labels, is_sparse=is_sparse)
        assert num_qubits == expected_qubits
        assert tuple(wires) == labels
        num_qubits, wires = _validate_and_normalize_decomposition_inputs((dimension, dimension), is_sparse=is_sparse)
        assert num_qubits == expected_qubits
        assert tuple(wires) == tuple(range(expected_qubits))
    with pytest.raises(ValueError, match='number of wires 1 is not compatible with the number of qubits 2'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=('right',), is_sparse=is_sparse)

@pytest.mark.parametrize('shape, message', [((0, 0), 'Cannot decompose an empty matrix'), ((2, 3), 'The matrix should be square'), ((3, 3), 'Dimension of the matrix should be a power of 2')])
@pytest.mark.parametrize('check_hermitian', [False, True])
def test_qsc_noobs_r2_sparse_shape_errors_precede_decomposition_s4_2(shape, message, check_hermitian):
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    if shape[0] == shape[1]:
        matrix = matrix + matrix.conj().T
    with pytest.raises(ValueError, match=message):
        _validate_sparse_matrix_shape(shape)
    with pytest.raises(ValueError, match=message):
        pauli_decompose(sp.csr_matrix(matrix), pauli=True, check_hermitian=check_hermitian)

@pytest.mark.parametrize('shape', [(3, 3), (2, 3), (3, 2)])
@pytest.mark.parametrize('as_sentence', [False, True])
def test_qsc_noobs_r2_dense_invalid_dimensions_raise_shape_error_s4_3(shape, as_sentence):
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    if shape[0] == shape[1]:
        matrix = matrix + matrix.conj().T
    with pytest.raises(ValueError, match='The matrix should have shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(matrix, pauli=as_sentence)

@pytest.mark.parametrize('hide_identity', [False, True])
@pytest.mark.parametrize('as_sentence', [False, True])
def test_qsc_noobs_r2_all_two_qubit_pauli_coefficients_dense_sparse_oracle_s4_4(hide_identity, as_sentence):
    basis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    wires = ('right', 'left')
    reference_coefficients = np.array([0.71, -0.23, 0.37, 0.19, -0.41, 0.29, -0.53, 0.17, 0.61, -0.31, 0.43, -0.47, 0.11, 0.59, -0.67, 0.13])
    matrix = np.zeros((4, 4), dtype=complex)
    expected_words = []
    for letters, coefficient in zip(itertools.product('IXYZ', repeat=2), reference_coefficients):
        matrix += coefficient * np.kron(basis[letters[0]], basis[letters[1]])
        expected_words.append(PauliWord({wire: letter for wire, letter in zip(wires, letters) if letter != 'I'}))
    coo = sp.coo_matrix(matrix)
    duplicate_coo = sp.coo_matrix((np.concatenate((0.25 * coo.data, 0.75 * coo.data, [0j])), (np.concatenate((coo.row, coo.row, [0])), np.concatenate((coo.col, coo.col, [0])))), shape=matrix.shape)
    coefficient_vectors = []
    for source in (matrix, sp.csr_matrix(matrix), duplicate_coo):
        decomposition = pauli_decompose(source, wire_order=wires, hide_identity=hide_identity, pauli=as_sentence)
        sentence = pauli_sentence(decomposition)
        assert set(sentence) == set(expected_words)
        coefficients = np.asarray([sentence[word] for word in expected_words], dtype=complex)
        np.testing.assert_allclose(coefficients, reference_coefficients, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(coefficients.imag, 0.0, rtol=0, atol=1e-12)
        reconstructed = decomposition.to_mat(wire_order=wires) if as_sentence else qml.matrix(decomposition, wire_order=wires)
        np.testing.assert_allclose(reconstructed, matrix, rtol=1e-06, atol=1e-07)
        coefficient_vectors.append(coefficients)
    for sparse_coefficients in coefficient_vectors[1:]:
        np.testing.assert_allclose(sparse_coefficients, coefficient_vectors[0], rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('as_sentence', [False, True])
def test_qsc_noobs_r2_nonhermitian_complex_coefficients_and_adjoint_oracle_s4_5(as_sentence):
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    wires = ('right', 'left')
    basis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    expected = {}
    for letters in itertools.product('IXYZ', repeat=2):
        pauli_matrix = np.kron(basis[letters[0]], basis[letters[1]])
        word = PauliWord({wire: letter for wire, letter in zip(wires, letters) if letter != 'I'})
        expected[word] = np.trace(pauli_matrix.conj().T @ matrix) / 4
    reference_coefficients = np.asarray(list(expected.values()))
    coefficient_vectors = []
    for source in (matrix, sp.csr_matrix(matrix), sp.coo_matrix(matrix)):
        with pytest.raises(ValueError, match='The matrix is not Hermitian'):
            pauli_decompose(source)
        decomposition = pauli_decompose(source, wire_order=wires, hide_identity=True, pauli=as_sentence, check_hermitian=False)
        sentence = pauli_sentence(decomposition)
        assert set(sentence) == set(expected)
        coefficients = np.asarray([sentence[word] for word in expected], dtype=complex)
        np.testing.assert_allclose(coefficients, reference_coefficients, rtol=1e-06, atol=1e-07)
        reconstructed = decomposition.to_mat(wire_order=wires) if as_sentence else qml.matrix(decomposition, wire_order=wires)
        np.testing.assert_allclose(reconstructed, matrix, rtol=1e-06, atol=1e-07)
        coefficient_vectors.append(coefficients)
    for sparse_coefficients in coefficient_vectors[1:]:
        np.testing.assert_allclose(sparse_coefficients, coefficient_vectors[0], rtol=1e-06, atol=1e-07)
    adjoint_sentence = pauli_sentence(pauli_decompose(matrix.conj().T, wire_order=wires, hide_identity=True, pauli=as_sentence, check_hermitian=False))
    assert set(adjoint_sentence) == set(expected)
    np.testing.assert_allclose([adjoint_sentence[word] for word in expected], reference_coefficients.conj(), rtol=1e-06, atol=1e-07)
