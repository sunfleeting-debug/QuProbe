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
import itertools
import numpy as np
import pytest
import scipy.sparse as sp
import pennylane as qml
from pennylane.pauli.conversion import _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, pauli_decompose, pauli_sentence
PAULIS = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.diag([1, -1]).astype(complex)}

def _reference_coefficients(matrix):
    n = int(np.log2(matrix.shape[0]))
    result = {}
    for word in itertools.product('IXYZ', repeat=n):
        operator = PAULIS[word[0]]
        for letter in word[1:]:
            operator = np.kron(operator, PAULIS[letter])
        result[''.join(word)] = np.trace(operator.conj().T @ matrix) / matrix.shape[0]
    return result

def _decomposition_coefficients(coefficients, terms, wire_order):
    result = {}
    for coefficient, term in zip(coefficients, terms):
        letters = dict(((wire, letter) for letter, wire in term))
        word = ''.join((letters.get(wire, 'I') for wire in wire_order))
        result[word] = complex(coefficient)
    return result

def test_qsc_r1_sparse_hermitian_geth_checks_complex_adjoint_s2_1():
    matrix = np.array([[1.2, 0.37 + 0.81j, -0.25j, 0], [0.37 - 0.81j, -0.6, 0.42 + 0.13j, 0], [0.25j, 0.42 - 0.13j, 2.1, -0.31 + 0.27j], [0, 0, -0.31 - 0.27j, 0.4]], dtype=complex)
    sparse = sp.coo_matrix(matrix)
    assert not np.allclose(matrix, matrix.T)
    assert not np.allclose(matrix, matrix.conj())
    np.testing.assert_allclose(sparse.getH().toarray(), matrix.conj().T)
    _check_hermitian_sparse(sparse)
    nonhermitian = matrix.copy()
    nonhermitian[0, 1] += 0.19 + 0.23j
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(sp.coo_matrix(nonhermitian))

def test_qsc_r1_sparse_hermitian_transpose_conjugate_fallback_s2_2():

    class TransposeResult:

        def __init__(self, matrix, calls):
            self.matrix = matrix
            self.calls = calls

        def conjugate(self):
            self.calls.append('conjugate')
            return self.matrix.conjugate()

    class SparseWithoutGetH:

        def __init__(self, matrix):
            self.matrix = sp.coo_matrix(matrix)
            self.calls = []

        def transpose(self):
            self.calls.append('transpose')
            return TransposeResult(self.matrix.transpose(), self.calls)

        def __sub__(self, other):
            return self.matrix - other
    matrix = np.array([[0.7, 0.28 + 0.63j], [0.28 - 0.63j, -1.4]], dtype=complex)
    assert not np.allclose(matrix.T, matrix.conj().T)
    wrapped = SparseWithoutGetH(matrix)
    _check_hermitian_sparse(wrapped)
    assert wrapped.calls == ['transpose', 'conjugate']
    bad = matrix.copy()
    bad[1, 0] += 0.12 - 0.34j
    wrapped_bad = SparseWithoutGetH(bad)
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(wrapped_bad)
    assert wrapped_bad.calls == ['transpose', 'conjugate']
    expected_max_diff = np.max(np.abs(bad - bad.conj().T))
    assert expected_max_diff > 0.3

def test_qsc_r1_dense_sparse_complex_pauli_coefficients_match_trace_oracle_s2_3():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    wires = ('right', 'left')
    expected = _reference_coefficients(matrix)
    assert abs(expected['IY'].imag) > 0.001
    assert abs(expected['XY'].imag) > 0.001
    for decompose, argument in ((_generalized_pauli_decompose, matrix), (_generalized_pauli_decompose_sparse, sp.csr_matrix(matrix))):
        coefficients, terms = decompose(argument, wire_order=wires, pauli=True, hide_identity=True)
        actual = _decomposition_coefficients(coefficients, terms, wires)
        assert set(actual) == set(expected)
        for word, value in expected.items():
            np.testing.assert_allclose(actual[word], value, rtol=1e-06, atol=1e-07)
    dense_coefficients, dense_terms = _generalized_pauli_decompose(matrix, wire_order=wires, pauli=True)
    sparse_coefficients, sparse_terms = _generalized_pauli_decompose_sparse(sp.coo_matrix(matrix), wire_order=wires, pauli=True)
    assert _decomposition_coefficients(dense_coefficients, dense_terms, wires) == pytest.approx(_decomposition_coefficients(sparse_coefficients, sparse_terms, wires), abs=1e-07)

def test_qsc_r1_pauli_decompose_complex_hermitian_matrix_and_rejection_s2_4():
    rng = np.random.default_rng(73)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    matrix = a + a.conj().T
    wires = ('v', 'u')
    expected = _reference_coefficients(matrix)
    assert abs(expected['IY'].real) > 0.001
    for argument in (matrix, sp.coo_matrix(matrix)):
        sentence = pauli_decompose(argument, wire_order=wires, pauli=True)
        np.testing.assert_allclose(sentence.to_mat(wire_order=wires), matrix, rtol=1e-06, atol=1e-07)
        for word, coefficient in expected.items():
            key = qml.pauli.PauliWord({wire: letter for wire, letter in zip(wires, word) if letter != 'I'})
            np.testing.assert_allclose(sentence.get(key, 0), coefficient.real, rtol=1e-06, atol=1e-07)
    bad = matrix.copy()
    bad[0, 2] += 0.31j
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(bad, pauli=True)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(sp.csr_matrix(bad), pauli=True)

def test_qsc_r1_rectangular_padding_preserves_complex_entries_s2_5():
    matrix = np.array([[0.4 + 0.7j, -0.2j, 0.6 - 0.3j], [0.8 + 0.1j, -0.5, 0.25 + 0.9j]], dtype=complex)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:2, :3] = matrix
    expected = _reference_coefficients(padded)
    wires = ('a', 'b')
    for decompose, argument in ((_generalized_pauli_decompose, matrix), (_generalized_pauli_decompose_sparse, sp.coo_matrix(matrix))):
        coefficients, terms = decompose(argument, padding=True, pauli=True, wire_order=wires)
        actual = _decomposition_coefficients(coefficients, terms, wires)
        assert set(actual) == set(expected)
        for word, value in expected.items():
            np.testing.assert_allclose(actual[word], value, rtol=1e-06, atol=1e-07)
        with pytest.raises(ValueError, match='square'):
            decompose(argument, pauli=True, wire_order=wires)

def test_qsc_r1_pauli_sentence_arithmetic_preserves_y_phases_s2_6():
    x = qml.PauliX('a')
    y = qml.PauliY('a')
    z = qml.PauliZ('b')
    operator = qml.sum(qml.prod(x, y), qml.s_prod(0.37 - 0.73j, qml.prod(y, z)), qml.s_prod(-0.2, qml.Identity('a')))
    expected = PAULIS['X'] @ PAULIS['Y']
    expected = np.kron(expected, PAULIS['I'])
    expected += (0.37 - 0.73j) * np.kron(PAULIS['Y'], PAULIS['Z'])
    expected -= 0.2 * np.eye(4)
    for conversion in (pauli_sentence, _pauli_sentence):
        sentence = conversion(operator)
        np.testing.assert_allclose(sentence.to_mat(wire_order=('a', 'b')), expected, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
from pennylane.pauli.conversion import _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, pauli_decompose

def test_qsc_r2_dense_validation_rejects_non_power_of_two_dimension_s3_1():
    with pytest.raises(ValueError, match="^Dimension of the matrix should be a power of 2, got \\(3, 3\\)\\. Use 'padding=True' for these matrices\\.$"):
        _validate_and_normalize_decomposition_inputs((3, 3))

def test_qsc_r2_sparse_validation_rejects_non_power_of_two_dimension_s3_2():
    with pytest.raises(ValueError, match="^Dimension of the matrix should be a power of 2, got \\(3, 3\\)\\. Use 'padding=True' for these matrices\\.$"):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_r2_pauli_decompose_rejects_non_qubit_shape_when_checking_hermiticity_s3_3():
    matrix = np.diag([1.0, 2.0, 3.0]).astype(complex)
    with pytest.raises(ValueError, match='^The matrix should have shape \\(2\\*\\*n, 2\\*\\*n\\), for any qubit number n>=1$'):
        pauli_decompose(matrix, check_hermitian=True)
