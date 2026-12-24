# === Segment 0 ===
from itertools import product
from unittest.mock import MagicMock, Mock
import numpy as np
import pennylane as qml
import pytest
import scipy.sparse as sps
import pennylane.pauli.conversion as conversion
from pennylane.pauli.conversion import Identity, LinearCombination, PauliSentence, PauliWord, PauliX, PauliY, PauliZ, Prod, SProd, Sum, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence
ATOL = 1e-10
RTOL = 1e-10
PAULI_MATRICES = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
PAULI_OPERATORS = {'X': PauliX, 'Y': PauliY, 'Z': PauliZ}
GENERALIZED_DECOMPOSERS = (_generalized_pauli_decompose, _generalized_pauli_decompose_sparse)
SENTENCE_CONVERTERS = (pauli_sentence, _pauli_sentence)

def _basis_matrix(symbols):
    matrix = np.ones((1, 1), dtype=complex)
    for symbol in symbols:
        matrix = np.kron(matrix, PAULI_MATRICES[symbol])
    return matrix

def _reference_coefficients(matrix):
    """Independent Hilbert--Schmidt projection onto the Pauli basis."""
    dimension = matrix.shape[0]
    num_qubits = int(np.log2(dimension))
    coefficients = {}
    for symbols in product('IXYZ', repeat=num_qubits):
        basis = _basis_matrix(symbols)
        coefficient = np.trace(basis.conj().T @ matrix) / dimension
        if not np.isclose(coefficient, 0, atol=1e-08, rtol=0):
            coefficients[symbols] = coefficient
    return coefficients

def _assert_sentence_terms(actual, expected):
    assert isinstance(actual, PauliSentence)
    assert set(actual) == set(expected)
    np.testing.assert_allclose(np.asarray([actual[word] for word in expected], dtype=complex), np.asarray(list(expected.values()), dtype=complex), atol=ATOL, rtol=RTOL)

def _assert_sentence_matrix(sentence, matrix, wire_order):
    expected = {PauliWord({wire: symbol for wire, symbol in zip(wire_order, symbols) if symbol != 'I'}): coefficient for symbols, coefficient in _reference_coefficients(matrix).items()}
    _assert_sentence_terms(sentence, expected)
    reconstructed = np.asarray(sentence.to_mat(wire_order=wire_order))
    np.testing.assert_allclose(reconstructed, matrix, atol=ATOL, rtol=RTOL)
    coefficients = np.asarray(list(sentence.values()), dtype=complex)
    np.testing.assert_allclose(np.sum(np.abs(coefficients) ** 2), np.vdot(matrix, matrix).real / matrix.shape[0], atol=ATOL, rtol=RTOL)

def _assert_generalized_result(result, matrix, wire_order, *, pauli, hide_identity):
    coefficients, terms = result
    coefficients = np.asarray(coefficients)
    wire_order = tuple(wire_order)
    assert matrix.shape == (2 ** len(wire_order),) * 2
    assert coefficients.shape == (len(terms),)
    assert np.all(np.isfinite(coefficients))
    expected = _reference_coefficients(matrix)
    actual = {}
    reconstructed = np.zeros_like(matrix, dtype=complex)
    for coefficient, term in zip(coefficients, terms):
        if pauli:
            mapping = {wire: symbol for symbol, wire in term}
            assert len(mapping) == len(term)
            assert set(mapping).issubset(set(wire_order))
            assert set(mapping.values()).issubset(set('IXYZ'))
            symbols = tuple((mapping.get(wire, 'I') for wire in wire_order))
            term_matrix = _basis_matrix(symbols)
        else:
            representation = term.pauli_rep
            assert len(representation) == 1
            (word, unit_coefficient), = representation.items()
            assert set(word).issubset(set(wire_order))
            np.testing.assert_allclose(unit_coefficient, 1, atol=ATOL, rtol=RTOL)
            symbols = tuple((word.get(wire, 'I') for wire in wire_order))
            term_matrix = np.asarray(qml.matrix(term, wire_order=wire_order))
            np.testing.assert_allclose(term_matrix, _basis_matrix(symbols), atol=ATOL, rtol=RTOL)
        expected_pairs = [(symbol, wire) for wire, symbol in zip(wire_order, symbols) if not hide_identity or all((s == 'I' for s in symbols)) or symbol != 'I']
        if pauli:
            assert term == expected_pairs
        else:
            assert tuple(term.wires) == tuple((wire for _, wire in expected_pairs))
        assert symbols not in actual
        assert symbols in expected
        np.testing.assert_allclose(coefficient, expected[symbols], atol=ATOL, rtol=RTOL)
        actual[symbols] = coefficient
        reconstructed += coefficient * term_matrix
    assert set(actual) == set(expected)
    np.testing.assert_allclose(reconstructed, matrix, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(np.sum(np.abs(coefficients) ** 2), np.vdot(matrix, matrix).real / matrix.shape[0], atol=ATOL, rtol=RTOL)
    return actual

def _assert_public_result(result, matrix, wire_order, *, pauli, hide_identity):
    if pauli:
        _assert_sentence_matrix(result, matrix, wire_order)
        return np.asarray(list(result.values()))
    assert isinstance(result, LinearCombination)
    _assert_generalized_result(result.terms(), matrix, wire_order, pauli=False, hide_identity=hide_identity)
    return np.asarray(result.coeffs)

def _generalized_input(decomposer, matrix):
    if decomposer is _generalized_pauli_decompose_sparse:
        return sps.csr_matrix(matrix)
    return matrix

@pytest.mark.parametrize('decomposer', GENERALIZED_DECOMPOSERS, ids=['dense', 'sparse'])
@pytest.mark.parametrize('num_qubits', [1, 2, 3])
@pytest.mark.parametrize('pauli', [False, True])
@pytest.mark.parametrize('hide_identity', [False, True])
def test_generalized_decomposition_general_complex_matrix_s0_1(decomposer, num_qubits, pauli, hide_identity):
    rng = np.random.default_rng(42)
    dimension = 2 ** num_qubits
    matrix = (rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))) / 3
    wire_order = ('left', 7, -2)[:num_qubits]
    result = decomposer(_generalized_input(decomposer, matrix), wire_order=wire_order, pauli=pauli, hide_identity=hide_identity)
    actual = _assert_generalized_result(result, matrix, wire_order, pauli=pauli, hide_identity=hide_identity)
    assert len(actual) == 4 ** num_qubits
    if decomposer is _generalized_pauli_decompose:
        assert list(actual) == list(_reference_coefficients(matrix))

@pytest.mark.parametrize('decomposer', GENERALIZED_DECOMPOSERS, ids=['dense', 'sparse'])
@pytest.mark.parametrize('pauli', [False, True])
@pytest.mark.parametrize('hide_identity', [False, True])
def test_generalized_decomposition_discards_zero_coefficients_and_hides_identities_s0_2(decomposer, pauli, hide_identity):
    matrix = 0.25 * _basis_matrix('II') - 0.5 * _basis_matrix('XI') + 0.75 * _basis_matrix('IY') + 1.25 * _basis_matrix('ZZ')
    result = decomposer(_generalized_input(decomposer, matrix), wire_order=('alpha', 'beta'), pauli=pauli, hide_identity=hide_identity)
    actual = _assert_generalized_result(result, matrix, ('alpha', 'beta'), pauli=pauli, hide_identity=hide_identity)
    assert set(actual) == {tuple(word) for word in ('II', 'XI', 'IY', 'ZZ')}
    np.testing.assert_allclose([actual[tuple(word)] for word in ('II', 'XI', 'IY', 'ZZ')], [0.25, -0.5, 0.75, 1.25], atol=ATOL, rtol=RTOL)

@pytest.mark.parametrize('decomposer', GENERALIZED_DECOMPOSERS, ids=['dense', 'sparse'])
@pytest.mark.parametrize('shape', [(3, 3), (2, 3), (3, 2)])
def test_generalized_decomposition_zero_pads_bottom_and_right_s0_3(decomposer, shape):
    entries = np.arange(1, np.prod(shape) + 1, dtype=float).reshape(shape)
    matrix = entries + 0.1j * entries[::-1, ::-1]
    expected = np.zeros((4, 4), dtype=complex)
    expected[:shape[0], :shape[1]] = matrix
    result = decomposer(_generalized_input(decomposer, matrix), wire_order=('first', 'last'), pauli=True, hide_identity=True, padding=True)
    _assert_generalized_result(result, expected, ('first', 'last'), pauli=True, hide_identity=True)

@pytest.mark.parametrize('decomposer', GENERALIZED_DECOMPOSERS, ids=['dense', 'sparse'])
@pytest.mark.parametrize(('shape', 'message'), [((2, 3), 'matrix should be square'), ((3, 3), 'power of 2'), ((6, 6), 'power of 2')])
def test_generalized_decomposition_rejects_invalid_unpadded_shapes_s0_4(decomposer, shape, message):
    matrix = np.zeros(shape)
    with pytest.raises(ValueError, match=message):
        decomposer(_generalized_input(decomposer, matrix), padding=False)

@pytest.mark.parametrize('decomposer', GENERALIZED_DECOMPOSERS, ids=['dense', 'sparse'])
@pytest.mark.parametrize('wire_order', [('only',), ('a', 'b', 'c')])
def test_generalized_decomposition_rejects_incompatible_wire_count_s0_5(decomposer, wire_order):
    with pytest.raises(ValueError, match='number of wires.*number of qubits 2'):
        decomposer(_generalized_input(decomposer, np.eye(4)), wire_order=wire_order)

@pytest.mark.parametrize('as_sparse', [False, True])
@pytest.mark.parametrize('pauli', [False, True])
@pytest.mark.parametrize('hide_identity', [False, True])
def test_pauli_decompose_hermitian_matrix_has_real_exact_coefficients_s0_6(as_sparse, pauli, hide_identity):
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    matrix = (raw + raw.conj().T) / 2
    supplied = sps.csc_matrix(matrix) if as_sparse else matrix
    result = pauli_decompose(supplied, wire_order=('ancilla', 3), pauli=pauli, hide_identity=hide_identity)
    coefficients = _assert_public_result(result, matrix, ('ancilla', 3), pauli=pauli, hide_identity=hide_identity)
    assert np.isrealobj(coefficients)

@pytest.mark.parametrize('wire_order', [None, ('logical',)])
def test_pauli_decompose_nested_lists_and_default_wire_order_s0_7(wire_order):
    matrix = np.array([[1, 2 - 3j], [2 + 3j, -4]], dtype=complex)
    wires = (0,) if wire_order is None else wire_order
    result = pauli_decompose(matrix.tolist(), wire_order=wire_order, pauli=True)
    _assert_sentence_terms(result, {PauliWord({}): -1.5, PauliWord({wires[0]: 'X'}): 2, PauliWord({wires[0]: 'Y'}): 3, PauliWord({wires[0]: 'Z'}): 2.5})
    _assert_sentence_matrix(result, matrix, wires)

@pytest.mark.parametrize('as_sparse', [False, True])
@pytest.mark.parametrize('pauli', [False, True])
def test_pauli_decompose_nonhermitian_matrix_when_check_disabled_s0_8(as_sparse, pauli):
    matrix = np.array([[1 + 2j, 3 - 4j], [0.5 + 0.25j, -2 + 0.75j]], dtype=complex)
    supplied = sps.csr_matrix(matrix) if as_sparse else matrix
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(supplied, pauli=pauli)
    result = pauli_decompose(supplied, wire_order=('q',), pauli=pauli, check_hermitian=False)
    coefficients = _assert_public_result(result, matrix, ('q',), pauli=pauli, hide_identity=False)
    assert np.max(np.abs(coefficients.imag)) > 0.1

@pytest.mark.parametrize('shape', [(3, 3), (2, 3), (3, 2)])
@pytest.mark.parametrize('pauli', [False, True])
def test_pauli_decompose_dense_padding_when_hermitian_check_disabled_s0_9(shape, pauli):
    real = np.arange(1, np.prod(shape) + 1, dtype=float).reshape(shape)
    matrix = real + 0.2j * real[::-1, ::-1]
    expected = np.zeros((4, 4), dtype=complex)
    expected[:shape[0], :shape[1]] = matrix
    result = pauli_decompose(matrix, wire_order=('a', 'b'), pauli=pauli, check_hermitian=False)
    _assert_public_result(result, expected, ('a', 'b'), pauli=pauli, hide_identity=False)

@pytest.mark.parametrize('as_sparse', [False, True])
def test_pauli_decompose_complex_three_qubit_pure_state_preserves_density_invariants_s0_10(as_sparse):
    rng = np.random.default_rng(42)
    state = rng.normal(size=8) + 1j * rng.normal(size=8)
    state /= np.linalg.norm(state)
    density = np.outer(state, state.conj())
    wires = ('data', 4, 'reference')
    supplied = sps.csr_matrix(density) if as_sparse else density
    sentence = pauli_decompose(supplied, wire_order=wires, pauli=True)
    _assert_sentence_matrix(sentence, density, wires)
    reconstructed = np.asarray(sentence.to_mat(wire_order=wires))
    np.testing.assert_allclose(sentence[PauliWord({})], 1 / 8, atol=ATOL)
    np.testing.assert_allclose(np.trace(reconstructed), 1, atol=ATOL)
    np.testing.assert_allclose(reconstructed @ reconstructed, reconstructed, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(np.linalg.eigvalsh(reconstructed), np.r_[np.zeros(7), 1.0], atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(np.vdot(state, reconstructed @ state), 1, atol=ATOL, rtol=RTOL)

@pytest.mark.parametrize('as_sparse', [False, True])
def test_pauli_decompose_bell_projector_has_negative_yy_coefficient_s0_11(as_sparse):
    state = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    density = np.outer(state, state.conj())
    supplied = sps.coo_matrix(density) if as_sparse else density
    wires = ('control', 'target')
    sentence = pauli_decompose(supplied, wire_order=wires, pauli=True, hide_identity=True)
    _assert_sentence_terms(sentence, {PauliWord({}): 0.25, PauliWord({'control': 'X', 'target': 'X'}): 0.25, PauliWord({'control': 'Y', 'target': 'Y'}): -0.25, PauliWord({'control': 'Z', 'target': 'Z'}): 0.25})
    _assert_sentence_matrix(sentence, density, wires)

@pytest.mark.parametrize('shape', [(3, 3), (2, 3), (4,), (2, 2, 2)])
def test_pauli_decompose_rejects_invalid_dense_shape_with_default_checks_s0_12(shape):
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(np.zeros(shape))

@pytest.mark.parametrize('as_sparse', [False, True])
@pytest.mark.parametrize('wire_order', [('only',), ('a', 'b', 'c')])
def test_pauli_decompose_rejects_incompatible_wire_count_s0_13(as_sparse, wire_order):
    matrix = sps.csr_matrix(np.eye(4)) if as_sparse else np.eye(4)
    with pytest.raises(ValueError, match='number of wires.*number of qubits 2'):
        pauli_decompose(matrix, wire_order=wire_order)

@pytest.mark.parametrize('is_sparse', [False, True])
@pytest.mark.parametrize(('shape', 'wire_order', 'expected_wires'), [((1, 1), None, ()), ((2, 2), None, (0,)), ((4, 4), None, (0, 1)), ((8, 8), None, (0, 1, 2)), ((4, 4), ('right', 7), ('right', 7)), ((8, 8), ['a', 'b', 'c'], ('a', 'b', 'c'))])
def test_validate_and_normalize_decomposition_inputs_s0_14(is_sparse, shape, wire_order, expected_wires):
    num_qubits, normalized = _validate_and_normalize_decomposition_inputs(shape, wire_order=wire_order, is_sparse=is_sparse)
    assert 2 ** num_qubits == shape[0]
    assert tuple(normalized) == expected_wires
    assert len(normalized) == num_qubits
    if wire_order is not None:
        assert normalized is wire_order

@pytest.mark.parametrize(('shape', 'wire_order', 'is_sparse', 'message'), [((2, 3), None, False, 'matrix should be square'), ((2, 3), None, True, 'matrix should be square'), ((0, 0), None, True, 'empty matrix'), ((3, 3), None, False, 'power of 2'), ((6, 6), None, True, 'power of 2'), ((4, 4), ('a',), False, 'number of wires.*number of qubits 2'), ((4, 4), ('a', 'b', 'c'), True, 'number of wires.*number of qubits 2')])
def test_validate_and_normalize_decomposition_inputs_rejects_invalid_inputs_s0_15(shape, wire_order, is_sparse, message):
    with pytest.raises(ValueError, match=message):
        _validate_and_normalize_decomposition_inputs(shape, wire_order=wire_order, is_sparse=is_sparse)

@pytest.mark.parametrize('dimension', [1, 2, 4, 8])
def test_validate_sparse_matrix_shape_accepts_square_power_of_two_s0_16(dimension):
    assert _validate_sparse_matrix_shape((dimension, dimension)) is None

@pytest.mark.parametrize('check_hermitian', [False, True])
@pytest.mark.parametrize(('shape', 'message'), [((0, 0), 'empty matrix'), ((0, 2), 'empty matrix'), ((2, 3), 'matrix should be square'), ((3, 3), 'power of 2'), ((6, 6), 'power of 2')])
def test_sparse_public_decomposition_always_validates_shape_s0_17(shape, message, check_hermitian):
    with pytest.raises(ValueError, match=message):
        _validate_sparse_matrix_shape(shape)
    with pytest.raises(ValueError, match=message):
        pauli_decompose(sps.csr_matrix(shape), check_hermitian=check_hermitian)

def test_sparse_decomposition_sums_duplicate_coordinates_and_eliminates_zeros_s0_18():
    matrix = sps.coo_matrix((np.array([2j, 3, -1, -0.5j, 1, 4, -1, 0], dtype=complex), (np.array([1, 0, 0, 1, 0, 1, 0, 1]), np.array([0, 1, 1, 0, 0, 1, 0, 1]))), shape=(2, 2))
    expected = np.array([[0, 2], [1.5j, 4]], dtype=complex)
    result = _generalized_pauli_decompose_sparse(matrix, wire_order=('q',), pauli=True)
    actual = _assert_generalized_result(result, expected, ('q',), pauli=True, hide_identity=False)
    np.testing.assert_allclose([actual[symbol,] for symbol in 'IXYZ'], [2, 1 + 0.75j, 0.75 + 1j, -2], atol=ATOL, rtol=RTOL)

@pytest.mark.parametrize('pauli', [False, True])
def test_sparse_zero_matrix_returns_empty_complex_decomposition_s0_19(pauli):
    matrix = sps.coo_matrix(([0.0, 1.0, -1.0], ([0, 2, 2], [0, 1, 1])), shape=(4, 4))
    coefficients, terms = _generalized_pauli_decompose_sparse(matrix, pauli=pauli)
    np.testing.assert_array_equal(coefficients, np.array([], dtype=complex))
    assert np.issubdtype(np.asarray(coefficients).dtype, np.complexfloating)
    assert terms == []
    sentence = pauli_decompose(matrix, pauli=True)
    _assert_sentence_terms(sentence, {})
    np.testing.assert_array_equal(sentence.to_mat(wire_order=('a', 'b')), np.zeros((4, 4)))

def test_sparse_decomposition_omits_numerically_zero_coefficients_s0_20():
    matrix = sps.diags([1e-10, -1e-10], format='csr')
    coefficients, terms = _generalized_pauli_decompose_sparse(matrix, pauli=True)
    np.testing.assert_array_equal(coefficients, np.array([], dtype=complex))
    assert terms == []

def test_sparse_generalized_padding_handles_empty_matrix_s0_21():
    coefficients, terms = _generalized_pauli_decompose_sparse(sps.coo_matrix((0, 0)), padding=True, pauli=True)
    np.testing.assert_array_equal(coefficients, np.array([], dtype=complex))
    assert terms == []

@pytest.mark.parametrize('factory_name', ['csr_matrix', 'csr_array'])
@pytest.mark.parametrize('perturbation', [0.0, 5e-09, 2e-08])
def test_sparse_hermitian_check_tolerance_and_adjoint_interfaces_s0_22(factory_name, perturbation):
    factory = getattr(sps, factory_name, None)
    if factory is None:
        pytest.skip(f'SciPy does not provide {factory_name}')
    matrix = np.array([[1, 0.25 - 0.5j], [0.25 + 0.5j, -0.75]], dtype=complex)
    matrix[0, 1] += perturbation
    sparse_matrix = factory(matrix)
    if perturbation > 1e-08:
        with pytest.raises(ValueError, match='not Hermitian.*max diff'):
            _check_hermitian_sparse(sparse_matrix)
    else:
        assert _check_hermitian_sparse(sparse_matrix) is None
    np.testing.assert_array_equal(sparse_matrix.toarray(), matrix)

@pytest.mark.parametrize(('values', 'nonzero_count', 'should_raise'), [([], 0, False), ([5e-09], 1, False), ([2e-08], 1, True)])
def test_sparse_hermitian_check_count_nonzero_fallback_s0_23(values, nonzero_count, should_raise):
    difference = Mock(spec=['nnz', 'data', 'eliminate_zeros', 'count_nonzero'])
    difference.nnz = None
    difference.data = np.asarray(values, dtype=complex)
    difference.count_nonzero.return_value = nonzero_count
    matrix = MagicMock()
    matrix.__sub__.return_value = difference
    if should_raise:
        with pytest.raises(ValueError, match='not Hermitian'):
            _check_hermitian_sparse(matrix)
    else:
        assert _check_hermitian_sparse(matrix) is None
    matrix.getH.assert_called_once_with()
    matrix.__sub__.assert_called_once_with(matrix.getH.return_value)
    difference.eliminate_zeros.assert_called_once_with()
    difference.count_nonzero.assert_called_once_with()

@pytest.mark.parametrize(('decomposer', 'as_sparse'), [(_generalized_pauli_decompose, False), (_generalized_pauli_decompose_sparse, True), (pauli_decompose, False), (pauli_decompose, True)])
def test_decomposition_does_not_queue_generated_operators_s0_24(decomposer, as_sparse):
    matrix = _basis_matrix('II') + 0.3 * _basis_matrix('XI') + 0.2 * _basis_matrix('IY') - 0.4 * _basis_matrix('ZZ')
    supplied = sps.csr_matrix(matrix) if as_sparse else matrix
    wires = ('left', 'right')
    with qml.queuing.AnnotatedQueue() as queue:
        before = PauliZ('before')
        result = decomposer(supplied, wire_order=wires, hide_identity=True)
        after = PauliY('after')
    assert len(queue.queue) == 2
    assert queue.queue[0] is before
    assert queue.queue[1] is after
    if decomposer is pauli_decompose:
        _assert_public_result(result, matrix, wires, pauli=False, hide_identity=True)
    else:
        _assert_generalized_result(result, matrix, wires, pauli=False, hide_identity=True)

def test_abstract_dense_decomposition_preserves_fixed_basis_size_s0_25(monkeypatch):
    monkeypatch.setattr(conversion, 'is_abstract', lambda _: True)
    matrix = PAULI_MATRICES['X'].copy()
    coefficients, terms = _generalized_pauli_decompose(matrix, pauli=True)
    np.testing.assert_allclose(coefficients, [0, 1, 0, 0], atol=ATOL, rtol=RTOL)
    assert terms == [[(symbol, 0)] for symbol in 'IXYZ']
    sentence = pauli_decompose(matrix, pauli=True)
    _assert_sentence_terms(sentence, {PauliWord({}): 0, PauliWord({0: 'X'}): 1, PauliWord({0: 'Y'}): 0, PauliWord({0: 'Z'}): 0})
    np.testing.assert_allclose(sentence.to_mat(wire_order=[0]), matrix, atol=ATOL, rtol=RTOL)

def test_pauli_sentence_accepts_word_and_preserves_existing_sentence_s0_26():
    word = PauliWord({'left': 'Y', 5: 'Z'})
    converted = pauli_sentence(word)
    _assert_sentence_terms(converted, {word: 1.0})
    np.testing.assert_allclose(converted.to_mat(wire_order=('left', 5)), _basis_matrix('YZ'), atol=ATOL, rtol=RTOL)
    sentence = PauliSentence({word: 1.25 - 0.5j, PauliWord({}): -0.75 + 0.25j})
    snapshot = dict(sentence)
    assert pauli_sentence(sentence) is sentence
    _assert_sentence_terms(sentence, snapshot)

@pytest.mark.parametrize('converter', SENTENCE_CONVERTERS, ids=['public', 'dispatch'])
@pytest.mark.parametrize(('factory', 'expected_word'), [(lambda: PauliX('q'), {'q': 'X'}), (lambda: PauliY(7), {7: 'Y'}), (lambda: PauliZ('logical'), {'logical': 'Z'}), (lambda: Identity('q'), {}), (lambda: Identity(wires=['left', 7]), {})], ids=['X', 'Y', 'Z', 'identity', 'multiwire-identity'])
def test_sentence_conversion_of_primitive_paulis_s0_27(converter, factory, expected_word):
    operator = factory()
    sentence = converter(operator)
    _assert_sentence_terms(sentence, {PauliWord(expected_word): 1})
    _assert_sentence_matrix(sentence, np.asarray(qml.matrix(operator, wire_order=operator.wires)), tuple(operator.wires))
    assert is_pauli_sentence(operator) is True

@pytest.mark.parametrize('converter', SENTENCE_CONVERTERS, ids=['public', 'dispatch'])
@pytest.mark.parametrize(('left', 'right', 'result_symbol', 'phase'), [('X', 'X', 'I', 1), ('Y', 'Y', 'I', 1), ('Z', 'Z', 'I', 1), ('X', 'Y', 'Z', 1j), ('Y', 'X', 'Z', -1j), ('Y', 'Z', 'X', 1j), ('Z', 'Y', 'X', -1j), ('Z', 'X', 'Y', 1j), ('X', 'Z', 'Y', -1j)])
def test_sentence_conversion_preserves_ordered_pauli_multiplication_s0_28(converter, left, right, result_symbol, phase):
    operator = Prod(PAULI_OPERATORS[left]('q'), PAULI_OPERATORS[right]('q'))
    word = PauliWord({} if result_symbol == 'I' else {'q': result_symbol})
    sentence = converter(operator)
    _assert_sentence_terms(sentence, {word: phase})
    np.testing.assert_allclose(sentence.to_mat(wire_order=['q']), PAULI_MATRICES[left] @ PAULI_MATRICES[right], atol=ATOL, rtol=RTOL)
    assert is_pauli_sentence(operator) is True

@pytest.mark.parametrize('converter', SENTENCE_CONVERTERS, ids=['public', 'dispatch'])
def test_sentence_conversion_of_overlapping_multiwire_product_s0_29(converter):
    operator = Prod(PauliX('a'), PauliY('b'), PauliY('a'), PauliZ('b'), Identity('spectator'))
    sentence = converter(operator)
    _assert_sentence_terms(sentence, {PauliWord({'a': 'Z', 'b': 'X'}): -1})
    _assert_sentence_matrix(sentence, np.asarray(qml.matrix(operator, wire_order=('a', 'b', 'spectator'))), ('a', 'b', 'spectator'))

@pytest.mark.parametrize('converter', SENTENCE_CONVERTERS, ids=['public', 'dispatch'])
def test_sentence_conversion_distributes_products_over_sums_s0_30(converter):
    left = Sum(PauliX('a'), SProd(2, PauliY('b')))
    right = Sum(PauliY('a'), SProd(-0.5, PauliZ('b')))
    operator = Prod(left, right)
    sentence = converter(operator)
    _assert_sentence_terms(sentence, {PauliWord({'a': 'Z'}): 1j, PauliWord({'a': 'X', 'b': 'Z'}): -0.5, PauliWord({'a': 'Y', 'b': 'Y'}): 2, PauliWord({'b': 'X'}): -1j})
    _assert_sentence_matrix(sentence, np.asarray(qml.matrix(operator, wire_order=('a', 'b'))), ('a', 'b'))

@pytest.mark.parametrize('converter', SENTENCE_CONVERTERS, ids=['public', 'dispatch'])
def test_sentence_conversion_scales_complex_coefficients_without_mutating_base_s0_31(converter):
    base = Sum(PauliX('left'), SProd(-0.5, PauliY('right')), SProd(0.25, Identity('left')))
    base_expected = {PauliWord({'left': 'X'}): 1, PauliWord({'right': 'Y'}): -0.5, PauliWord({}): 0.25}
    scalar = 2 - 3j
    operator = SProd(scalar, base)
    sentence = converter(operator)
    _assert_sentence_terms(sentence, {word: scalar * coefficient for word, coefficient in base_expected.items()})
    _assert_sentence_terms(pauli_sentence(base), base_expected)
    _assert_sentence_matrix(sentence, np.asarray(qml.matrix(operator, wire_order=('left', 'right'))), ('left', 'right'))

@pytest.mark.parametrize('converter', SENTENCE_CONVERTERS, ids=['public', 'dispatch'])
def test_sentence_conversion_sum_accumulates_duplicate_words_s0_32(converter):
    operator = Sum(SProd(2 + 1j, PauliX('left')), SProd(-0.5 + 0.25j, PauliX('left')), Prod(PauliY('left'), PauliZ('right')), SProd(-2, Identity('right')))
    sentence = converter(operator)
    _assert_sentence_terms(sentence, {PauliWord({'left': 'X'}): 1.5 + 1.25j, PauliWord({'left': 'Y', 'right': 'Z'}): 1, PauliWord({}): -2})
    _assert_sentence_matrix(sentence, np.asarray(qml.matrix(operator, wire_order=('left', 'right'))), ('left', 'right'))
    assert is_pauli_sentence(operator) is True

@pytest.mark.parametrize('converter', SENTENCE_CONVERTERS, ids=['public', 'dispatch'])
def test_sentence_conversion_cancellation_is_algebraically_exact_s0_33(converter):
    operator = Sum(PauliX('q'), SProd(-1, PauliX('q')), SProd(0.5, PauliZ('q')))
    sentence = converter(operator)
    np.testing.assert_allclose(sentence.get(PauliWord({'q': 'X'}), 0), 0, atol=ATOL)
    np.testing.assert_allclose(sentence.to_mat(wire_order=['q']), 0.5 * PAULI_MATRICES['Z'], atol=ATOL, rtol=RTOL)
    sentence.simplify()
    _assert_sentence_terms(sentence, {PauliWord({'q': 'Z'}): 0.5})

@pytest.mark.parametrize('converter', SENTENCE_CONVERTERS, ids=['public', 'dispatch'])
def test_sentence_conversion_linear_combination_merges_duplicate_terms_s0_34(converter):
    operator = LinearCombination([1.25, -0.5, 2, 0.75], [PauliX('left'), Prod(PauliY('left'), PauliZ('right')), Identity('right'), PauliX('left')])
    sentence = converter(operator)
    _assert_sentence_terms(sentence, {PauliWord({'left': 'X'}): 2, PauliWord({'left': 'Y', 'right': 'Z'}): -0.5, PauliWord({}): 2})
    _assert_sentence_matrix(sentence, np.asarray(qml.matrix(operator, wire_order=('left', 'right'))), ('left', 'right'))
    assert is_pauli_sentence(operator) is True

def test_public_sentence_conversion_uses_available_pauli_rep_s0_35(monkeypatch):
    operator = Sum(SProd(0.5, PauliX('q')), SProd(1j, PauliY('q')))

    def fail_if_dispatched(_):
        pytest.fail('An operator with pauli_rep must not use fallback dispatch')
    monkeypatch.setattr(conversion, '_pauli_sentence', fail_if_dispatched)
    sentence = pauli_sentence(operator)
    _assert_sentence_terms(sentence, {PauliWord({'q': 'X'}): 0.5, PauliWord({'q': 'Y'}): 1j})
    np.testing.assert_allclose(sentence.to_mat(wire_order=['q']), 0.5 * PAULI_MATRICES['X'] + 1j * PAULI_MATRICES['Y'], atol=ATOL, rtol=RTOL)

@pytest.mark.parametrize('converter', SENTENCE_CONVERTERS, ids=['public', 'dispatch'])
@pytest.mark.parametrize('factory', [lambda: qml.Hadamard('q'), lambda: qml.RX(0.37, wires='q'), lambda: qml.Hermitian(np.array([[1, 0.2 - 0.3j], [0.2 + 0.3j, -0.5]]), wires='q'), lambda: Prod(PauliX('left'), qml.Hadamard('right')), lambda: SProd(1.2, qml.Hadamard('q')), lambda: Sum(PauliX('q'), qml.Hadamard('q')), lambda: LinearCombination([1, -0.3], [PauliX('q'), qml.Hadamard('q')])], ids=['hadamard', 'rotation', 'generic-hermitian', 'invalid-product-factor', 'invalid-scaled-base', 'invalid-sum-term', 'invalid-linear-combination'])
def test_non_pauli_operators_are_rejected_s0_36(converter, factory):
    operator = factory()
    assert is_pauli_sentence(operator) is False
    with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
        converter(operator)

def test_private_sentence_dispatch_rejects_non_operator_objects_s0_37():
    with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
        _pauli_sentence(object())

def test_pauli_decompose_autograd_coefficients_and_jacobian_s0_38():
    pnp = qml.numpy
    words = [PauliWord({}), PauliWord({0: 'X'}), PauliWord({0: 'Y'}), PauliWord({0: 'Z'})]

    def coefficients(parameters):
        identity, x, y, z = parameters
        matrix = pnp.stack([pnp.stack([identity + z, x - 1j * y]), pnp.stack([x + 1j * y, identity - z])])
        sentence = pauli_decompose(matrix, pauli=True)
        return pnp.stack([sentence[word] for word in words])
    parameters = pnp.array([0.6, -0.2, 0.3, 1.4], requires_grad=True)
    np.testing.assert_allclose(coefficients(parameters), parameters, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(qml.jacobian(coefficients)(parameters), np.eye(4), atol=ATOL, rtol=RTOL)

# === Segment 1 ===
from itertools import product
import numpy as np
import pennylane as qml
import pennylane.pauli.conversion as conversion
import pytest
import scipy.sparse as sps

@pytest.mark.parametrize('dimension,num_qubits', [(2, 1), (4, 2)])
@pytest.mark.parametrize('is_sparse', [False, True])
def test_qsc_r2_power_of_two_validation_and_wire_normalization_s1_1(dimension, num_qubits, is_sparse):
    shape = (dimension, dimension)
    actual_qubits, default_wires = conversion._validate_and_normalize_decomposition_inputs(shape, is_sparse=is_sparse)
    assert actual_qubits == num_qubits
    assert tuple(default_wires) == tuple(range(num_qubits))
    custom_wires = ('ancilla', 7)[:num_qubits]
    actual_qubits, actual_wires = conversion._validate_and_normalize_decomposition_inputs(shape, wire_order=custom_wires, is_sparse=is_sparse)
    assert actual_qubits == num_qubits
    assert tuple(actual_wires) == custom_wires
    assert conversion._validate_sparse_matrix_shape(shape) is None

@pytest.mark.parametrize('shape', [(2, 3), (3, 2), (3, 3)])
@pytest.mark.parametrize('is_sparse', [False, True])
def test_qsc_r2_invalid_dimensions_rejected_without_padding_s1_2(shape, is_sparse):
    if shape[0] != shape[1]:
        message = f"The matrix should be square, got {shape}. Use 'padding=True' for rectangular matrices."
    else:
        message = f"Dimension of the matrix should be a power of 2, got {shape}. Use 'padding=True' for these matrices."
    with pytest.raises(ValueError) as exc_info:
        conversion._validate_and_normalize_decomposition_inputs(shape, wire_order=('left', 7), is_sparse=is_sparse)
    assert str(exc_info.value) == message
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    if is_sparse:
        matrix = sps.csr_matrix(matrix)
        decompose = conversion._generalized_pauli_decompose_sparse
    else:
        decompose = conversion._generalized_pauli_decompose
    with pytest.raises(ValueError) as exc_info:
        decompose(matrix, wire_order=('left', 7), padding=False)
    assert str(exc_info.value) == message

@pytest.mark.parametrize('shape,message', [((0, 0), 'Cannot decompose an empty matrix.'), ((0, 2), 'Cannot decompose an empty matrix.'), ((2, 3), "The matrix should be square, got (2, 3). Use 'padding=True' for rectangular matrices."), ((3, 2), "The matrix should be square, got (3, 2). Use 'padding=True' for rectangular matrices."), ((3, 3), "Dimension of the matrix should be a power of 2, got (3, 3). Use 'padding=True' for these matrices.")])
@pytest.mark.parametrize('check_hermitian', [False, True])
def test_qsc_r2_sparse_shape_guard_cannot_be_bypassed_s1_3(shape, message, check_hermitian):
    with pytest.raises(ValueError) as exc_info:
        conversion._validate_sparse_matrix_shape(shape)
    assert str(exc_info.value) == message
    for sparse_format in (sps.csr_matrix, sps.csc_matrix):
        matrix = sparse_format(shape, dtype=complex)
        with pytest.raises(ValueError) as exc_info:
            conversion.pauli_decompose(matrix, check_hermitian=check_hermitian)
        assert str(exc_info.value) == message

@pytest.mark.parametrize('shape,wire_order,num_qubits', [((2, 2), ('left', 7), 1), ((4, 4), ('left',), 2), ((3, 3), ('left',), 2), ((2, 3), (), 2), ((3, 2), ('left',), 2)])
@pytest.mark.parametrize('is_sparse', [False, True])
def test_qsc_r2_wire_count_is_checked_against_padded_dimension_s1_4(shape, wire_order, num_qubits, is_sparse):
    message = f'number of wires {len(wire_order)} is not compatible with the number of qubits {num_qubits}'
    padded_dimension = 2 ** num_qubits
    with pytest.raises(ValueError) as exc_info:
        conversion._validate_and_normalize_decomposition_inputs((padded_dimension, padded_dimension), wire_order=wire_order, is_sparse=is_sparse)
    assert str(exc_info.value) == message
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    if is_sparse:
        matrix = sps.csr_matrix(matrix)
        decompose = conversion._generalized_pauli_decompose_sparse
    else:
        decompose = conversion._generalized_pauli_decompose
    with pytest.raises(ValueError) as exc_info:
        decompose(matrix, wire_order=wire_order, padding=True)
    assert str(exc_info.value) == message

@pytest.mark.parametrize('shape', [(2, 2), (4, 4), (3, 3), (2, 3), (3, 2)])
@pytest.mark.parametrize('hide_identity', [False, True])
def test_qsc_r2_generalized_padding_dense_sparse_trace_oracle_s1_5(shape, hide_identity):
    rng = np.random.default_rng(42)
    dense = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    original = dense.copy()
    dimension = 1 << (max(shape) - 1).bit_length()
    num_qubits = dimension.bit_length() - 1
    wires = ('left', 7)[:num_qubits]
    padded = np.zeros((dimension, dimension), dtype=complex)
    padded[:shape[0], :shape[1]] = original
    local_paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    expected_coefficients = {}
    basis_matrices = {}
    for letters in product('IXYZ', repeat=num_qubits):
        basis_matrix = np.ones((1, 1), dtype=complex)
        for letter in letters:
            basis_matrix = np.kron(basis_matrix, local_paulis[letter])
        factors = list(zip(letters, wires))
        if hide_identity and any((letter != 'I' for letter in letters)):
            factors = [(letter, wire) for letter, wire in factors if letter != 'I']
        key = frozenset(factors)
        basis_matrices[key] = basis_matrix
        expected_coefficients[key] = np.trace(basis_matrix.conj().T @ padded) / dimension
    coefficient_vectors = []
    implementations = ((dense, conversion._generalized_pauli_decompose), (sps.csr_matrix(dense), conversion._generalized_pauli_decompose_sparse), (sps.csc_matrix(dense), conversion._generalized_pauli_decompose_sparse))
    for matrix, decompose in implementations:
        coefficients, terms = decompose(matrix, hide_identity=hide_identity, wire_order=wires, pauli=True, padding=True)
        assert len(coefficients) == len(terms) == dimension ** 2
        assert all((len({wire for _, wire in term}) == len(term) for term in terms))
        actual = {frozenset(term): coefficient for coefficient, term in zip(coefficients, terms)}
        assert actual.keys() == expected_coefficients.keys()
        coefficient_vector = np.asarray([actual[key] for key in expected_coefficients])
        np.testing.assert_allclose(coefficient_vector, list(expected_coefficients.values()), rtol=1e-10, atol=1e-12)
        coefficient_vectors.append(coefficient_vector)
        reconstructed = np.zeros_like(padded)
        for key, coefficient in actual.items():
            reconstructed += coefficient * basis_matrices[key]
        np.testing.assert_allclose(reconstructed, padded, rtol=1e-10, atol=1e-12)
        input_after = matrix.toarray() if sps.issparse(matrix) else matrix
        np.testing.assert_array_equal(input_after, original)
    for sparse_coefficients in coefficient_vectors[1:]:
        np.testing.assert_allclose(sparse_coefficients, coefficient_vectors[0], rtol=1e-10, atol=1e-12)

@pytest.mark.parametrize('check_hermitian', [False, True])
@pytest.mark.parametrize('hide_identity', [False, True])
@pytest.mark.parametrize('pauli', [False, True])
def test_qsc_r2_public_decomposition_full_complex_pauli_oracle_s1_6(check_hermitian, hide_identity, pauli):
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    if check_hermitian:
        dense = raw @ raw.conj().T
        dense = dense / np.trace(dense)
    else:
        dense = raw
    wires = ('ancilla', 3)
    local_paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    expected = {}
    for letters in product('IXYZ', repeat=2):
        basis_matrix = np.kron(local_paulis[letters[0]], local_paulis[letters[1]])
        word = conversion.PauliWord({wire: letter for wire, letter in zip(wires, letters) if letter != 'I'})
        expected[word] = np.trace(basis_matrix.conj().T @ dense) / 4
    coefficient_vectors = []
    for matrix in (dense, sps.csr_matrix(dense), sps.csc_matrix(dense)):
        result = conversion.pauli_decompose(matrix, hide_identity=hide_identity, wire_order=wires, pauli=pauli, check_hermitian=check_hermitian)
        if pauli:
            sentence = result
            reconstructed = sentence.to_mat(wire_order=wires)
        else:
            sentence = conversion.pauli_sentence(result)
            reconstructed = qml.matrix(result, wire_order=wires)
            np.testing.assert_allclose(sentence.to_mat(wire_order=wires), reconstructed, rtol=1e-10, atol=1e-12)
        assert set(sentence) == set(expected)
        coefficients = np.asarray([sentence[word] for word in expected])
        np.testing.assert_allclose(coefficients, list(expected.values()), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(reconstructed, dense, rtol=1e-10, atol=1e-12)
        if check_hermitian:
            np.testing.assert_allclose(coefficients.imag, np.zeros(16), rtol=0, atol=1e-12)
        coefficient_vectors.append(coefficients)
    for sparse_coefficients in coefficient_vectors[1:]:
        np.testing.assert_allclose(sparse_coefficients, coefficient_vectors[0], rtol=1e-10, atol=1e-12)
