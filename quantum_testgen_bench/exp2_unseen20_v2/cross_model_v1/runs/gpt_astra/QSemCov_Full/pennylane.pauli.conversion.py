# === Segment 0 ===
from itertools import product
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
import numpy as np
import pennylane as qp
import pennylane.pauli.conversion as conversion
import pytest
import scipy.sparse as sps
from pennylane.pauli.conversion import LinearCombination, PauliSentence, PauliWord, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence
ATOL = 1e-11
PAULI_MATRICES = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.diag([1, -1]).astype(complex)}

def _word_matrix(word, wire_order):
    """Independent, explicitly ordered Kronecker-product oracle."""
    matrix = np.ones((1, 1), dtype=complex)
    for wire in wire_order:
        matrix = np.kron(matrix, PAULI_MATRICES[word.get(wire, 'I')])
    return matrix

def _reference_coefficients(matrix, wire_order):
    """Compute coefficients independently using Hilbert-Schmidt projections."""
    result = {}
    for labels in product('IXYZ', repeat=len(wire_order)):
        word = PauliWord({wire: label for wire, label in zip(wire_order, labels) if label != 'I'})
        coefficient = np.trace(_word_matrix(word, wire_order) @ matrix) / len(matrix)
        if not np.allclose(coefficient, 0):
            result[word] = coefficient
    return result

def _assert_coefficients(actual, expected):
    assert set(actual) == set(expected)
    for word, coefficient in expected.items():
        np.testing.assert_allclose(actual[word], coefficient, atol=ATOL, rtol=ATOL)

def _as_input(matrix, storage):
    if storage == 'dense':
        return np.array(matrix, copy=True)
    return getattr(sps, storage)(matrix)

def _assert_public_decomposition(result, matrix, wire_order, pauli, real=False):
    expected = _reference_coefficients(matrix, wire_order)
    if pauli:
        assert isinstance(result, PauliSentence)
        actual = dict(result)
        reconstructed = result.to_mat(wire_order=wire_order)
    else:
        assert isinstance(result, LinearCombination)
        coefficients, operators = result.terms()
        assert len(coefficients) == len(operators) == len(expected)
        actual = {}
        for coefficient, operator in zip(coefficients, operators):
            representation = operator.pauli_rep
            assert len(representation) == 1
            word, prefactor = next(iter(representation.items()))
            np.testing.assert_allclose(prefactor, 1, atol=ATOL, rtol=ATOL)
            assert word not in actual
            actual[word] = coefficient
        reconstructed = qp.matrix(result, wire_order=wire_order)
    _assert_coefficients(actual, expected)
    np.testing.assert_allclose(reconstructed, matrix, atol=ATOL, rtol=ATOL)
    coefficient_norm = sum((abs(complex(value)) ** 2 for value in actual.values()))
    matrix_norm = np.vdot(matrix, matrix).real / len(matrix)
    np.testing.assert_allclose(coefficient_norm, matrix_norm, atol=ATOL, rtol=ATOL)
    if real:
        assert all((np.isrealobj(coefficient) for coefficient in actual.values()))
    return actual

def _assert_raw_decomposition(coefficients, observables, matrix, wire_order, pauli, hide_identity):
    expected = _reference_coefficients(matrix, wire_order)
    assert np.shape(coefficients) == (len(expected),)
    assert len(observables) == len(expected)
    actual = {}
    reconstructed = np.zeros_like(matrix, dtype=complex)
    for coefficient, observable in zip(coefficients, observables):
        if pauli:
            word = PauliWord({wire: label for label, wire in observable})
        else:
            assert len(observable.pauli_rep) == 1
            word, prefactor = next(iter(observable.pauli_rep.items()))
            np.testing.assert_allclose(prefactor, 1, atol=ATOL, rtol=ATOL)
        expected_labels = [(word.get(wire, 'I'), wire) for wire in wire_order if not hide_identity or not word or wire in word]
        if pauli:
            assert observable == expected_labels
        else:
            assert list(observable.wires) == [wire for _, wire in expected_labels]
            np.testing.assert_allclose(qp.matrix(observable, wire_order=wire_order), _word_matrix(word, wire_order), atol=ATOL, rtol=ATOL)
        assert word not in actual
        actual[word] = coefficient
        reconstructed += coefficient * _word_matrix(word, wire_order)
    _assert_coefficients(actual, expected)
    np.testing.assert_allclose(reconstructed, matrix, atol=ATOL, rtol=ATOL)
    return actual

@pytest.mark.parametrize('num_qubits,storage,wire_order', [(1, 'dense', None), (2, 'dense', ['right', -3]), (3, 'dense', [2, 'ancilla', 0]), (2, 'csr_matrix', ['right', -3]), (3, 'csr_array', None)])
@pytest.mark.parametrize('pauli', [False, True])
@pytest.mark.parametrize('hide_identity', [False, True])
def test_pauli_decompose_random_complex_hermitian_s0_1(num_qubits, storage, wire_order, pauli, hide_identity):
    rng = np.random.default_rng(42)
    dimension = 2 ** num_qubits
    raw = rng.normal(size=(dimension, dimension))
    raw = raw + 1j * rng.normal(size=(dimension, dimension))
    matrix = (raw + raw.conj().T) / 2
    supplied = _as_input(matrix, storage)
    wires = list(range(num_qubits)) if wire_order is None else wire_order
    result = pauli_decompose(supplied, wire_order=wire_order, hide_identity=hide_identity, pauli=pauli)
    actual = _assert_public_decomposition(result, matrix, wires, pauli, real=True)
    assert len(actual) == 4 ** num_qubits
    np.testing.assert_allclose(actual[PauliWord({})], np.trace(matrix).real / dimension, atol=ATOL, rtol=ATOL)
    unchanged = supplied if storage == 'dense' else supplied.toarray()
    np.testing.assert_array_equal(unchanged, matrix)

@pytest.mark.parametrize('storage', ['dense', 'csc_matrix', 'coo_array'])
@pytest.mark.parametrize('pauli', [False, True])
def test_pauli_decompose_general_complex_matrix_without_hermiticity_check_s0_2(storage, pauli):
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    assert np.linalg.norm(matrix - matrix.conj().T) > 1
    result = pauli_decompose(_as_input(matrix, storage), check_hermitian=False, wire_order=['second', 'first'], pauli=pauli)
    actual = _assert_public_decomposition(result, matrix, ['second', 'first'], pauli)
    assert any((abs(complex(value).imag) > 0.1 for value in actual.values()))

@pytest.mark.parametrize('container', [list, tuple])
def test_pauli_decompose_nested_python_sequences_s0_3(container):
    matrix = np.array([[2, 1 - 2j], [1 + 2j, -1]], dtype=complex)
    supplied = container((container(row) for row in matrix.tolist()))
    result = pauli_decompose(supplied, wire_order=['q'], pauli=True)
    _assert_coefficients(result, {PauliWord({}): 0.5, PauliWord({'q': 'X'}): 1, PauliWord({'q': 'Y'}): 2, PauliWord({'q': 'Z'}): 1.5})
    np.testing.assert_allclose(result.to_mat(wire_order=['q']), matrix, atol=ATOL, rtol=ATOL)

@pytest.mark.parametrize('storage', ['dense', 'csr_matrix'])
@pytest.mark.parametrize('pure_fraction', [1.0, 0.7])
def test_density_matrix_trace_positivity_and_purity_s0_4(storage, pure_fraction):
    rng = np.random.default_rng(42)
    state = rng.normal(size=8) + 1j * rng.normal(size=8)
    state /= np.linalg.norm(state)
    matrix = pure_fraction * np.outer(state, state.conj()) + (1 - pure_fraction) * np.eye(8) / 8
    result = pauli_decompose(_as_input(matrix, storage), wire_order=['a', 'b', 'c'], pauli=True)
    actual = _assert_public_decomposition(result, matrix, ['a', 'b', 'c'], True, real=True)
    np.testing.assert_allclose(actual[PauliWord({})], 1 / 8, atol=ATOL)
    reconstructed = result.to_mat(wire_order=['a', 'b', 'c'])
    np.testing.assert_allclose(np.trace(reconstructed), 1, atol=ATOL)
    expected_eigenvalues = np.full(8, (1 - pure_fraction) / 8)
    expected_eigenvalues[-1] += pure_fraction
    np.testing.assert_allclose(np.linalg.eigvalsh(reconstructed), expected_eigenvalues, atol=ATOL)
    expected_purity = pure_fraction ** 2 + (1 - pure_fraction ** 2) / 8
    np.testing.assert_allclose(np.trace(reconstructed @ reconstructed), expected_purity, atol=ATOL)
    np.testing.assert_allclose(8 * sum((float(value) ** 2 for value in actual.values())), expected_purity, atol=ATOL)

@pytest.mark.parametrize('sparse', [False, True])
@pytest.mark.parametrize('pauli', [False, True])
@pytest.mark.parametrize('hide_identity', [False, True])
def test_generalized_decomposition_identity_structure_and_complex_coefficients_s0_5(sparse, pauli, hide_identity):
    wires = ['left', 7]
    expected = {PauliWord({}): 2, PauliWord({7: 'Y'}): -0.75j, PauliWord({'left': 'X'}): 1.5 + 0.25j, PauliWord({'left': 'Z', 7: 'Z'}): -2.25}
    matrix = sum((coefficient * _word_matrix(word, wires) for word, coefficient in expected.items()))
    decompose = _generalized_pauli_decompose_sparse if sparse else _generalized_pauli_decompose
    coefficients, observables = decompose(sps.coo_matrix(matrix) if sparse else matrix, wire_order=wires, pauli=pauli, hide_identity=hide_identity)
    actual = _assert_raw_decomposition(coefficients, observables, matrix, wires, pauli, hide_identity)
    _assert_coefficients(actual, expected)
    if not sparse:
        assert list(actual) == list(expected)

@pytest.mark.parametrize('sparse', [False, True])
@pytest.mark.parametrize('row,column,expected_labels', [(0, 0, {'I': 0.5, 'Z': 0.5}), (1, 1, {'I': 0.5, 'Z': -0.5}), (0, 1, {'X': 0.5, 'Y': 0.5j}), (1, 0, {'X': 0.5, 'Y': -0.5j})])
def test_matrix_units_have_correct_pauli_phases_s0_6(sparse, row, column, expected_labels):
    matrix = np.zeros((2, 2), dtype=complex)
    matrix[row, column] = 1
    decompose = _generalized_pauli_decompose_sparse if sparse else _generalized_pauli_decompose
    coefficients, observables = decompose(sps.csr_matrix(matrix) if sparse else matrix, wire_order=['q'], pauli=True)
    actual = _assert_raw_decomposition(coefficients, observables, matrix, ['q'], True, False)
    expected = {PauliWord({} if label == 'I' else {'q': label}): value for label, value in expected_labels.items()}
    _assert_coefficients(actual, expected)

@pytest.mark.parametrize('sparse', [False, True])
@pytest.mark.parametrize('pauli', [False, True])
@pytest.mark.parametrize('shape', [(2, 3), (3, 2), (3, 3), (2, 2)])
def test_generalized_padding_preserves_top_left_block_and_zero_fills_s0_7(sparse, pauli, shape):
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    dimension = 1 << (max(shape) - 1).bit_length()
    expected = np.zeros((dimension, dimension), dtype=complex)
    expected[:shape[0], :shape[1]] = matrix
    wires = ['q0'] if dimension == 2 else ['q0', 'q1']
    decompose = _generalized_pauli_decompose_sparse if sparse else _generalized_pauli_decompose
    coefficients, observables = decompose(sps.csr_matrix(matrix) if sparse else matrix, padding=True, wire_order=wires, hide_identity=True, pauli=pauli)
    _assert_raw_decomposition(coefficients, observables, expected, wires, pauli, True)

@pytest.mark.parametrize('shape', [(2, 3), (3, 2), (3, 3), (1, 2)])
@pytest.mark.parametrize('pauli', [False, True])
def test_public_dense_unchecked_decomposition_pads_invalid_dimensions_s0_8(shape, pauli):
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    dimension = 1 << (max(shape) - 1).bit_length()
    expected = np.zeros((dimension, dimension), dtype=complex)
    expected[:shape[0], :shape[1]] = matrix
    wires = list(range(dimension.bit_length() - 1))
    result = pauli_decompose(matrix, check_hermitian=False, pauli=pauli)
    _assert_public_decomposition(result, expected, wires, pauli)

def test_sparse_duplicate_entries_explicit_zeros_and_cancellations_s0_9():
    rows = np.array([0, 0, 0, 0, 1, 1, 2, 2, 3, 3])
    columns = np.array([1, 1, 1, 0, 2, 2, 2, 2, 0, 3])
    data = np.array([1 + 2j, 3 - 1j, -4 - 1j, 0, 2 + 3j, -1 + 1j, 1.25, 0.75, -0.5j, -2])
    supplied = sps.coo_matrix((data, (rows, columns)), shape=(4, 4))
    expected = np.zeros((4, 4), dtype=complex)
    np.add.at(expected, (rows, columns), data)
    assert expected[0, 1] == 0
    assert expected[1, 2] == 1 + 4j
    coefficients, observables = _generalized_pauli_decompose_sparse(supplied, pauli=True, hide_identity=True, wire_order=['a', 'b'])
    _assert_raw_decomposition(coefficients, observables, expected, ['a', 'b'], True, True)

@pytest.mark.parametrize('shape', [(0, 0), (0, 2), (2, 0), (2, 2)])
@pytest.mark.parametrize('pauli', [False, True])
def test_sparse_empty_or_zero_matrix_padding_returns_empty_decomposition_s0_10(shape, pauli):
    supplied = sps.coo_matrix(shape, dtype=complex)
    coefficients, observables = _generalized_pauli_decompose_sparse(supplied, padding=True, pauli=pauli)
    np.testing.assert_array_equal(coefficients, np.empty(0, dtype=complex))
    assert np.iscomplexobj(coefficients)
    assert observables == []

@pytest.mark.parametrize('pauli', [False, True])
def test_public_sparse_zero_matrix_has_no_terms_s0_11(pauli):
    result = pauli_decompose(sps.csr_matrix((4, 4)), pauli=pauli)
    if pauli:
        assert isinstance(result, PauliSentence)
        assert dict(result) == {}
    else:
        assert isinstance(result, LinearCombination)
        coefficients, observables = result.terms()
        assert np.shape(coefficients) == (0,)
        assert list(observables) == []
        assert dict(result.pauli_rep) == {}

@pytest.mark.parametrize('sparse', [False, True])
@pytest.mark.parametrize('epsilon', [3e-10, 3e-07])
def test_numerically_zero_coefficients_are_filtered_s0_12(sparse, epsilon):
    matrix = PAULI_MATRICES['I'] + epsilon * PAULI_MATRICES['X']
    decompose = _generalized_pauli_decompose_sparse if sparse else _generalized_pauli_decompose
    coefficients, observables = decompose(sps.csr_matrix(matrix) if sparse else matrix, pauli=True, wire_order=['q'])
    actual = {PauliWord({wire: label for label, wire in observable}): coefficient for coefficient, observable in zip(coefficients, observables)}
    expected = {PauliWord({}): 1}
    if epsilon > 1e-08:
        expected[PauliWord({'q': 'X'})] = epsilon
    _assert_coefficients(actual, expected)

def test_abstract_input_keeps_fixed_full_pauli_support_s0_13(monkeypatch):
    monkeypatch.setattr(conversion, 'is_abstract', lambda _: True)
    matrix = 2 * PAULI_MATRICES['X']
    coefficients, observables = _generalized_pauli_decompose(matrix, wire_order=['q'], pauli=True)
    np.testing.assert_allclose(coefficients, [0, 2, 0, 0], atol=ATOL)
    assert observables == [[(label, 'q')] for label in 'IXYZ']
    result = pauli_decompose(matrix, wire_order=['q'], pauli=True)
    _assert_coefficients(result, {PauliWord({}): 0, PauliWord({'q': 'X'}): 2, PauliWord({'q': 'Y'}): 0, PauliWord({'q': 'Z'}): 0})

@pytest.mark.parametrize('dimension', [1, 2, 4, 8])
@pytest.mark.parametrize('is_sparse', [False, True])
def test_validate_and_normalize_valid_shapes_and_wire_orders_s0_14(dimension, is_sparse):
    expected_qubits = dimension.bit_length() - 1
    custom_wires = tuple((f'wire-{i}' for i in range(expected_qubits)))
    for supplied_wires in (None, custom_wires):
        num_qubits, normalized = _validate_and_normalize_decomposition_inputs((dimension, dimension), supplied_wires, is_sparse=is_sparse)
        assert num_qubits == expected_qubits
        if supplied_wires is None:
            assert list(normalized) == list(range(expected_qubits))
        else:
            assert normalized is supplied_wires
    _validate_sparse_matrix_shape((dimension, dimension))

@pytest.mark.parametrize('shape,wires,is_sparse,message', [((2, 3), None, False, 'square'), ((2, 3), None, True, 'square'), ((3, 3), None, False, 'power of 2'), ((6, 6), None, True, 'power of 2'), ((0, 0), None, True, 'empty'), ((4, 4), ['a'], False, 'number of wires'), ((4, 4), ['a', 'b', 'c'], True, 'number of wires')])
def test_validate_and_normalize_rejects_invalid_inputs_s0_15(shape, wires, is_sparse, message):
    with pytest.raises(ValueError, match=message):
        _validate_and_normalize_decomposition_inputs(shape, wires, is_sparse=is_sparse)

@pytest.mark.parametrize('sparse', [False, True])
@pytest.mark.parametrize('shape,wires,message', [((2, 3), None, 'square'), ((3, 3), None, 'power of 2'), ((4, 4), ['only-one'], 'number of wires')])
def test_generalized_decomposition_without_padding_validates_inputs_s0_16(sparse, shape, wires, message):
    matrix = np.ones(shape, dtype=complex)
    decompose = _generalized_pauli_decompose_sparse if sparse else _generalized_pauli_decompose
    with pytest.raises(ValueError, match=message):
        decompose(sps.csr_matrix(matrix) if sparse else matrix, wire_order=wires, pauli=True, padding=False)

@pytest.mark.parametrize('sparse', [False, True])
def test_generalized_padding_validates_wire_count_after_padding_s0_17(sparse):
    matrix = np.ones((2, 3), dtype=complex)
    decompose = _generalized_pauli_decompose_sparse if sparse else _generalized_pauli_decompose
    with pytest.raises(ValueError, match='number of wires'):
        decompose(sps.csr_matrix(matrix) if sparse else matrix, wire_order=['only-one'], padding=True, pauli=True)

@pytest.mark.parametrize('shape', [(2, 3), (3, 3), (4, 2)])
def test_public_checked_dense_decomposition_rejects_invalid_shapes_s0_18(shape):
    with pytest.raises(ValueError, match='shape'):
        pauli_decompose(np.ones(shape))

@pytest.mark.parametrize('shape,message', [((0, 0), 'empty'), ((2, 3), 'square'), ((3, 3), 'power of 2')])
@pytest.mark.parametrize('check_hermitian', [False, True])
def test_public_sparse_decomposition_always_validates_shape_s0_19(shape, message, check_hermitian):
    with pytest.raises(ValueError, match=message):
        _validate_sparse_matrix_shape(shape)
    with pytest.raises(ValueError, match=message):
        pauli_decompose(sps.csr_matrix(shape), check_hermitian=check_hermitian)

@pytest.mark.parametrize('storage', ['dense', 'csr_matrix'])
@pytest.mark.parametrize('pauli', [False, True])
def test_public_decomposition_rejects_incompatible_wire_order_s0_20(storage, pauli):
    with pytest.raises(ValueError, match='number of wires'):
        pauli_decompose(_as_input(np.eye(4), storage), wire_order=['q'], pauli=pauli)

@pytest.mark.parametrize('storage', ['dense', 'csr_matrix', 'csr_array'])
@pytest.mark.parametrize('pauli', [False, True])
def test_public_decomposition_rejects_nonhermitian_inputs_s0_21(storage, pauli):
    matrix = np.array([[1, 2 + 1j], [3, 4]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(_as_input(matrix, storage), pauli=pauli)

@pytest.mark.parametrize('storage', ['csr_matrix', 'coo_matrix', 'csr_array'])
def test_sparse_hermiticity_check_accepts_complex_hermitian_matrix_without_mutation_s0_22(storage):
    matrix = np.array([[1, 2 + 3j], [2 - 3j, -2]], dtype=complex)
    supplied = _as_input(matrix, storage)
    original_nnz = supplied.nnz
    _check_hermitian_sparse(supplied)
    np.testing.assert_array_equal(supplied.toarray(), matrix)
    assert supplied.nnz == original_nnz == 4

@pytest.mark.parametrize('storage', ['csr_matrix', 'csr_array'])
@pytest.mark.parametrize('difference', [0.0, 5e-09, 1e-08, 1.1e-08])
def test_sparse_hermiticity_absolute_tolerance_s0_23(storage, difference):
    matrix = np.array([[1, difference], [0, 2]], dtype=complex)
    supplied = _as_input(matrix, storage)
    if difference > 1e-08:
        with pytest.raises(ValueError, match='not Hermitian.*max diff'):
            _check_hermitian_sparse(supplied)
    else:
        _check_hermitian_sparse(supplied)
    np.testing.assert_array_equal(supplied.toarray(), matrix)

@pytest.mark.parametrize('difference', [5e-09, 2e-08])
def test_sparse_hermiticity_count_nonzero_fallback_s0_24(difference):
    difference_matrix = SimpleNamespace(data=np.array([difference, -difference]), eliminate_zeros=Mock(), count_nonzero=Mock(return_value=2))
    supplied = MagicMock()
    supplied.__sub__.return_value = difference_matrix
    if difference > 1e-08:
        with pytest.raises(ValueError, match='not Hermitian'):
            _check_hermitian_sparse(supplied)
    else:
        _check_hermitian_sparse(supplied)
    supplied.getH.assert_called_once_with()
    supplied.__sub__.assert_called_once_with(supplied.getH.return_value)
    difference_matrix.eliminate_zeros.assert_called_once_with()
    difference_matrix.count_nonzero.assert_called_once_with()

@pytest.mark.parametrize('storage', ['dense', 'csr_matrix'])
@pytest.mark.parametrize('pauli', [False, True])
def test_decomposition_does_not_queue_generated_operators_s0_25(storage, pauli):
    matrix = np.kron(PAULI_MATRICES['X'], PAULI_MATRICES['I'])
    matrix = matrix + 0.3 * np.kron(PAULI_MATRICES['Z'], PAULI_MATRICES['Y'])
    supplied = _as_input(matrix, storage)
    decompose = _generalized_pauli_decompose if storage == 'dense' else _generalized_pauli_decompose_sparse
    with qp.queuing.AnnotatedQueue() as queue:
        marker = qp.PauliZ('marker')
        result = pauli_decompose(supplied, pauli=pauli)
        coefficients, observables = decompose(supplied, pauli=pauli)
    assert list(queue.queue) == [marker]
    _assert_public_decomposition(result, matrix, [0, 1], pauli, real=True)
    _assert_raw_decomposition(coefficients, observables, matrix, [0, 1], pauli, False)

@pytest.mark.parametrize('mapping', [{}, {'a': 'X'}, {'a': 'Y', 'b': 'Z'}])
def test_pauli_sentence_from_pauli_word_s0_26(mapping):
    word = PauliWord(mapping)
    result = pauli_sentence(word)
    assert isinstance(result, PauliSentence)
    _assert_coefficients(result, {word: 1.0})
    np.testing.assert_allclose(result.to_mat(wire_order=['a', 'b']), _word_matrix(word, ['a', 'b']), atol=ATOL)

@pytest.mark.parametrize('empty', [False, True])
def test_pauli_sentence_input_is_returned_unchanged_s0_27(empty):
    expected = {} if empty else {PauliWord({}): -0.5, PauliWord({'a': 'X', 'b': 'Y'}): 1.25 - 2j, PauliWord({'b': 'Z'}): 0.75j}
    supplied = PauliSentence(expected.copy())
    result = pauli_sentence(supplied)
    assert result is supplied
    _assert_coefficients(result, expected)
    if expected:
        matrix = sum((coefficient * _word_matrix(word, ['a', 'b']) for word, coefficient in expected.items()))
        np.testing.assert_allclose(result.to_mat(wire_order=['a', 'b']), matrix, atol=ATOL)

@pytest.mark.parametrize('converter', [pauli_sentence, _pauli_sentence])
@pytest.mark.parametrize('label', ['I', 'X', 'Y', 'Z'])
def test_pauli_sentence_primitive_operator_dispatch_s0_28(converter, label):
    constructors = {'I': qp.Identity, 'X': qp.PauliX, 'Y': qp.PauliY, 'Z': qp.PauliZ}
    operator = constructors[label]('q')
    expected_word = PauliWord({} if label == 'I' else {'q': label})
    result = converter(operator)
    _assert_coefficients(result, {expected_word: 1})
    np.testing.assert_allclose(result.to_mat(wire_order=['q']), PAULI_MATRICES[label], atol=ATOL)
    if converter is pauli_sentence:
        assert result is operator.pauli_rep
    assert is_pauli_sentence(operator) is True

@pytest.mark.parametrize('converter', [pauli_sentence, _pauli_sentence])
@pytest.mark.parametrize('left,right,result_label,phase', [('X', 'Y', 'Z', 1j), ('Y', 'X', 'Z', -1j), ('Y', 'Z', 'X', 1j), ('Z', 'Y', 'X', -1j), ('Z', 'X', 'Y', 1j), ('X', 'Z', 'Y', -1j), ('X', 'X', 'I', 1), ('Y', 'Y', 'I', 1), ('Z', 'Z', 'I', 1), ('I', 'X', 'X', 1), ('X', 'I', 'X', 1)])
def test_pauli_sentence_overlapping_wire_product_phases_s0_29(converter, left, right, result_label, phase):
    constructors = {'I': qp.Identity, 'X': qp.PauliX, 'Y': qp.PauliY, 'Z': qp.PauliZ}
    operator = qp.prod(constructors[left]('q'), constructors[right]('q'))
    expected_word = PauliWord({} if result_label == 'I' else {'q': result_label})
    result = converter(operator)
    _assert_coefficients(result, {expected_word: phase})
    np.testing.assert_allclose(result.to_mat(wire_order=['q']), PAULI_MATRICES[left] @ PAULI_MATRICES[right], atol=ATOL)

@pytest.mark.parametrize('converter', [pauli_sentence, _pauli_sentence])
def test_pauli_sentence_nested_products_distribute_over_complex_sums_s0_30(converter):
    operator = qp.prod(qp.sum(qp.PauliX('a'), qp.s_prod(2 - 1j, qp.PauliY('a'))), qp.sum(qp.PauliZ('a'), qp.s_prod(0.5, qp.Identity('a'))), qp.PauliX('b'))
    expected = {PauliWord({'a': 'X', 'b': 'X'}): 1.5 + 2j, PauliWord({'a': 'Y', 'b': 'X'}): 1 - 1.5j}
    result = converter(operator)
    _assert_coefficients(result, expected)
    expected_matrix = np.kron((PAULI_MATRICES['X'] + (2 - 1j) * PAULI_MATRICES['Y']) @ (PAULI_MATRICES['Z'] + 0.5 * PAULI_MATRICES['I']), PAULI_MATRICES['X'])
    np.testing.assert_allclose(result.to_mat(wire_order=['a', 'b']), expected_matrix, atol=ATOL)
    np.testing.assert_allclose(qp.matrix(operator, wire_order=['a', 'b']), expected_matrix, atol=ATOL)
    assert is_pauli_sentence(operator) is True

@pytest.mark.parametrize('converter', [pauli_sentence, _pauli_sentence])
def test_pauli_sentence_sum_combines_duplicate_words_s0_31(converter):
    operator = qp.sum(qp.s_prod(2.0, qp.PauliX('a')), qp.s_prod(-0.5, qp.PauliX('a')), qp.s_prod(1 + 2j, qp.PauliZ('b')), qp.Identity('a'))
    result = converter(operator)
    _assert_coefficients(result, {PauliWord({'a': 'X'}): 1.5, PauliWord({'b': 'Z'}): 1 + 2j, PauliWord({}): 1})
    np.testing.assert_allclose(result.to_mat(wire_order=['a', 'b']), qp.matrix(operator, wire_order=['a', 'b']), atol=ATOL)

@pytest.mark.parametrize('converter', [pauli_sentence, _pauli_sentence])
def test_pauli_sentence_scalar_product_does_not_mutate_base_representation_s0_32(converter):
    base = qp.sum(qp.PauliX('a'), qp.s_prod(2.0, qp.PauliZ('a')))
    original = dict(base.pauli_rep)
    scalar = 2 - 3j
    result = converter(qp.s_prod(scalar, base))
    _assert_coefficients(result, {PauliWord({'a': 'X'}): scalar, PauliWord({'a': 'Z'}): 2 * scalar})
    _assert_coefficients(base.pauli_rep, original)
    np.testing.assert_allclose(result.to_mat(wire_order=['a']), scalar * (PAULI_MATRICES['X'] + 2 * PAULI_MATRICES['Z']), atol=ATOL)

@pytest.mark.parametrize('converter', [pauli_sentence, _pauli_sentence])
def test_pauli_sentence_linear_combination_dispatch_s0_33(converter):
    coefficients = np.array([1 + 0.5j, 2, -0.75, -1])
    operators = [qp.prod(qp.PauliX('a'), qp.PauliY('b')), qp.PauliZ('a'), qp.PauliZ('a'), qp.Identity('b')]
    operator = LinearCombination(coefficients, operators)
    expected = {PauliWord({'a': 'X', 'b': 'Y'}): 1 + 0.5j, PauliWord({'a': 'Z'}): 1.25, PauliWord({}): -1}
    result = converter(operator)
    _assert_coefficients(result, expected)
    expected_matrix = (1 + 0.5j) * np.kron(PAULI_MATRICES['X'], PAULI_MATRICES['Y']) + 1.25 * np.kron(PAULI_MATRICES['Z'], PAULI_MATRICES['I']) - np.eye(4)
    np.testing.assert_allclose(result.to_mat(wire_order=['a', 'b']), expected_matrix, atol=ATOL)
    assert is_pauli_sentence(operator) is True
    np.testing.assert_array_equal(operator.coeffs, coefficients)

@pytest.mark.parametrize('converter', [pauli_sentence, _pauli_sentence])
def test_pauli_sentence_exact_cancellation_s0_34(converter):
    operator = qp.sum(qp.PauliX('a'), qp.s_prod(-1, qp.PauliX('a')), qp.s_prod(2, qp.Identity('a')))
    result = converter(operator)
    np.testing.assert_allclose(result.to_mat(wire_order=['a']), 2 * np.eye(2), atol=ATOL)
    result.simplify(tol=ATOL)
    _assert_coefficients(result, {PauliWord({}): 2})

def test_pauli_sentence_cached_representation_bypasses_dispatch_s0_35(monkeypatch):
    operator = qp.prod(qp.PauliX('a'), qp.PauliY('b'))
    cached = operator.pauli_rep
    dispatcher = Mock(side_effect=AssertionError('Cached representation was ignored'))
    monkeypatch.setattr(conversion, '_pauli_sentence', dispatcher)
    result = pauli_sentence(operator)
    assert result is cached
    _assert_coefficients(result, {PauliWord({'a': 'X', 'b': 'Y'}): 1})
    dispatcher.assert_not_called()

def test_empty_cached_pauli_sentence_is_not_treated_as_missing_s0_36(monkeypatch):
    cached = PauliSentence()
    operator = SimpleNamespace(pauli_rep=cached)
    dispatcher = Mock(side_effect=AssertionError('Empty cache was ignored'))
    monkeypatch.setattr(conversion, '_pauli_sentence', dispatcher)
    assert is_pauli_sentence(operator) is True
    result = pauli_sentence(operator)
    assert result is cached
    assert dict(result) == {}
    dispatcher.assert_not_called()

@pytest.mark.parametrize('converter', [pauli_sentence, _pauli_sentence])
@pytest.mark.parametrize('kind', ['primitive', 'matrix_operator', 'product', 'scalar_product', 'sum', 'hamiltonian'])
def test_pauli_sentence_rejects_nonpauli_operators_s0_37(converter, kind):
    unsupported = qp.RX(0.37, wires='a')
    if kind == 'primitive':
        operator = unsupported
    elif kind == 'matrix_operator':
        operator = qp.Hermitian(PAULI_MATRICES['X'], wires='a')
    elif kind == 'product':
        operator = qp.prod(qp.PauliZ('b'), unsupported)
    elif kind == 'scalar_product':
        operator = qp.s_prod(2 - 1j, unsupported)
    elif kind == 'sum':
        operator = qp.sum(qp.PauliZ('b'), unsupported)
    else:
        operator = LinearCombination([1.0, 0.5], [qp.PauliZ('b'), unsupported])
    assert is_pauli_sentence(operator) is False
    with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
        converter(operator)

def test_private_dispatch_rejects_unregistered_object_s0_38():
    with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
        _pauli_sentence(object())

# === Segment 1 ===
from itertools import product
import numpy as np
import pennylane as qp
import pytest
import scipy.sparse as sps
from pennylane.pauli.conversion import LinearCombination, PauliSentence, PauliWord, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence

def test_qsc_r1_validate_and_normalize_decomposition_inputs_contracts_s1_1():
    n_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4))
    assert n_qubits == 2
    assert list(wire_order) == [0, 1]
    supplied_order = ('right', 'left')
    n_qubits, wire_order = _validate_and_normalize_decomposition_inputs((4, 4), supplied_order)
    assert n_qubits == 2
    assert tuple(wire_order) == supplied_order
    with pytest.raises(ValueError, match='The matrix should be square, got \\(2, 3\\)'):
        _validate_and_normalize_decomposition_inputs((2, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='not compatible with the number of qubits'):
        _validate_and_normalize_decomposition_inputs((4, 4), ('only-one',))
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)

def test_qsc_r1_validate_sparse_matrix_shape_contracts_s1_2():
    assert _validate_sparse_matrix_shape((2, 2)) is None
    assert _validate_sparse_matrix_shape((8, 8)) is None
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='The matrix should be square, got \\(2, 3\\)'):
        _validate_sparse_matrix_shape((2, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_r1_dense_generalized_decomposition_matches_complex_trace_oracle_s1_3():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    wires = ('control', 'target')
    coeffs, terms = _generalized_pauli_decompose(matrix, wire_order=wires, pauli=True)
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    actual = {}
    for coeff, term in zip(coeffs, terms):
        labels = ['I', 'I']
        for char, wire in term:
            labels[wires.index(wire)] = char
        key = tuple(labels)
        assert key not in actual
        actual[key] = coeff
    expected = {}
    for labels in product('IXYZ', repeat=2):
        basis = np.kron(paulis[labels[0]], paulis[labels[1]])
        coefficient = np.trace(basis.conj().T @ matrix) / 4
        if not np.allclose(coefficient, 0):
            expected[labels] = coefficient
    assert len(coeffs) == len(terms) == len(expected)
    assert actual.keys() == expected.keys()
    for labels, coefficient in expected.items():
        np.testing.assert_allclose(actual[labels], coefficient, rtol=1e-06, atol=1e-07)
    reconstructed = sum((coefficient * np.kron(paulis[labels[0]], paulis[labels[1]]) for labels, coefficient in actual.items()))
    np.testing.assert_allclose(reconstructed, matrix, rtol=1e-06, atol=1e-07)

def test_qsc_r1_dense_generalized_decomposition_hide_identity_and_operator_path_s1_4():
    rng = np.random.default_rng(43)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    wires = ('first', 'second')
    coeffs, terms = _generalized_pauli_decompose(matrix, wire_order=wires, hide_identity=True, pauli=True)
    assert len(coeffs) == 16
    assert len(terms) == 16
    labels_seen = set()
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((4, 4), dtype=complex)
    for coefficient, term in zip(coeffs, terms):
        labels = ['I', 'I']
        for char, wire in term:
            labels[wires.index(wire)] = char
        labels = tuple(labels)
        labels_seen.add(labels)
        basis = np.kron(paulis[labels[0]], paulis[labels[1]])
        np.testing.assert_allclose(coefficient, np.trace(basis @ matrix) / 4, rtol=1e-06, atol=1e-07)
        reconstructed += coefficient * basis
        if labels != ('I', 'I'):
            assert all((char != 'I' for char, _ in term))
        else:
            assert term == [('I', 'first'), ('I', 'second')]
    assert labels_seen == set(product('IXYZ', repeat=2))
    np.testing.assert_allclose(reconstructed, matrix, rtol=1e-06, atol=1e-07)
    one_qubit = np.array([[0.3 + 0.2j, -0.7 + 1.1j], [0.4 - 0.8j, 1.2 + 0.5j]], dtype=complex)
    one_coeffs, one_ops = _generalized_pauli_decompose(one_qubit, wire_order=('q',), pauli=False)
    op_reconstruction = sum((coefficient * qp.matrix(op, wire_order=('q',)) for coefficient, op in zip(one_coeffs, one_ops)))
    np.testing.assert_allclose(op_reconstruction, one_qubit, rtol=1e-06, atol=1e-07)

def test_qsc_r1_dense_generalized_decomposition_padding_and_invalid_inputs_s1_5():
    matrix = np.array([[0.2 + 0.3j, -0.4j, 1.1], [0.7, 0.5 - 0.2j, -0.9j]], dtype=complex)
    coeffs, terms = _generalized_pauli_decompose(matrix, wire_order=('a', 'b'), pauli=True, padding=True)
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((4, 4), dtype=complex)
    for coefficient, term in zip(coeffs, terms):
        labels = ['I', 'I']
        for char, wire in term:
            labels[('a', 'b').index(wire)] = char
        reconstructed += coefficient * np.kron(paulis[labels[0]], paulis[labels[1]])
    padded = np.zeros((4, 4), dtype=complex)
    padded[:2, :3] = matrix
    np.testing.assert_allclose(reconstructed, padded, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='The matrix should be square, got \\(2, 3\\)'):
        _generalized_pauli_decompose(matrix)
    with pytest.raises(ValueError, match='power of 2'):
        _generalized_pauli_decompose(np.eye(3, dtype=complex))

@pytest.mark.parametrize('hide_identity', [False, True])
def test_qsc_r1_sparse_generalized_decomposition_matches_dense_complex_oracle_s1_6(hide_identity):
    rng = np.random.default_rng(44)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    wires = ('left', 'right')
    dense_coeffs, dense_terms = _generalized_pauli_decompose(matrix, wire_order=wires, hide_identity=hide_identity, pauli=True)
    sparse_coeffs, sparse_terms = _generalized_pauli_decompose_sparse(sps.csr_matrix(matrix), wire_order=wires, hide_identity=hide_identity, pauli=True)
    maps = []
    for coefficients, terms in ((dense_coeffs, dense_terms), (sparse_coeffs, sparse_terms)):
        result = {}
        assert len(coefficients) == len(terms)
        for coefficient, term in zip(coefficients, terms):
            labels = ['I', 'I']
            for char, wire in term:
                labels[wires.index(wire)] = char
            key = tuple(labels)
            assert key not in result
            result[key] = coefficient
            if hide_identity and key != ('I', 'I'):
                assert all((char != 'I' for char, _ in term))
        maps.append(result)
    dense_map, sparse_map = maps
    assert dense_map.keys() == sparse_map.keys()
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((4, 4), dtype=complex)
    for labels, coefficient in sparse_map.items():
        basis = np.kron(paulis[labels[0]], paulis[labels[1]])
        expected = np.trace(basis @ matrix) / 4
        np.testing.assert_allclose(coefficient, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(coefficient, dense_map[labels], rtol=1e-06, atol=1e-07)
        reconstructed += coefficient * basis
    np.testing.assert_allclose(reconstructed, matrix, rtol=1e-06, atol=1e-07)

def test_qsc_r1_sparse_generalized_padding_empty_and_invalid_inputs_s1_7():
    matrix = np.array([[0.1 + 0.6j, -0.8], [1.3j, 0.4 - 0.2j], [0.9, -0.5j]], dtype=complex)
    coeffs, terms = _generalized_pauli_decompose_sparse(sps.coo_matrix(matrix), wire_order=('q0', 'q1'), pauli=True, padding=True)
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((4, 4), dtype=complex)
    for coefficient, term in zip(coeffs, terms):
        labels = ['I', 'I']
        for char, wire in term:
            labels[('q0', 'q1').index(wire)] = char
        reconstructed += coefficient * np.kron(paulis[labels[0]], paulis[labels[1]])
    padded = np.zeros((4, 4), dtype=complex)
    padded[:3, :2] = matrix
    np.testing.assert_allclose(reconstructed, padded, rtol=1e-06, atol=1e-07)
    empty_coeffs, empty_terms = _generalized_pauli_decompose_sparse(sps.csr_matrix((2, 2), dtype=complex), pauli=True)
    np.testing.assert_array_equal(empty_coeffs, np.array([], dtype=complex))
    assert empty_terms == []
    with pytest.raises(ValueError, match='The matrix should be square, got \\(2, 3\\)'):
        _generalized_pauli_decompose_sparse(sps.csr_matrix((2, 3), dtype=complex))
    with pytest.raises(ValueError, match='power of 2'):
        _generalized_pauli_decompose_sparse(sps.csr_matrix((3, 3), dtype=complex))
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _generalized_pauli_decompose_sparse(sps.csr_matrix((0, 0), dtype=complex))

def test_qsc_r1_sparse_duplicate_entries_and_operator_path_s1_8():
    rows = np.array([0, 0, 0, 1, 1, 1])
    cols = np.array([0, 1, 1, 0, 1, 1])
    data = np.array([0.2 + 0.3j, 0.7 + 0.9j, -0.1 + 0.2j, -0.4 + 0.8j, 1.0, -1.0], dtype=complex)
    sparse = sps.coo_matrix((data, (rows, cols)), shape=(2, 2))
    expected = np.array([[0.2 + 0.3j, 0.6 + 1.1j], [-0.4 + 0.8j, 0.0]], dtype=complex)
    coeffs, operators = _generalized_pauli_decompose_sparse(sparse, wire_order=('q',), pauli=False)
    reconstructed = sum((coefficient * qp.matrix(operator, wire_order=('q',)) for coefficient, operator in zip(coeffs, operators)))
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('sparse_type', [sps.csr_matrix, sps.csr_array])
def test_qsc_r1_check_hermitian_sparse_tolerance_and_complex_rejection_s1_9(sparse_type):
    hermitian = np.array([[1.0, 0.3 + 0.7j], [0.3 - 0.7j, -0.2]], dtype=complex)
    assert _check_hermitian_sparse(sparse_type(hermitian)) is None
    within_tolerance = hermitian.copy()
    within_tolerance[0, 1] += 2e-09
    assert _check_hermitian_sparse(sparse_type(within_tolerance)) is None
    rejected = hermitian.copy()
    rejected[0, 1] += 0.2j
    with pytest.raises(ValueError, match='The matrix is not Hermitian'):
        _check_hermitian_sparse(sparse_type(rejected))
    complex_symmetric = np.array([[0.2, 0.4 + 0.6j], [0.4 + 0.6j, -0.3]], dtype=complex)
    with pytest.raises(ValueError, match='The matrix is not Hermitian'):
        _check_hermitian_sparse(sparse_type(complex_symmetric))

def test_qsc_r1_pauli_decompose_dense_and_sparse_reconstruct_hermitian_matrix_s1_10():
    rng = np.random.default_rng(45)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    matrix = raw + raw.conj().T
    wires = ('upper', 'lower')
    dense_hamiltonian = pauli_decompose(matrix, wire_order=wires)
    np.testing.assert_allclose(qp.matrix(dense_hamiltonian, wire_order=wires), matrix, rtol=1e-06, atol=1e-07)
    sparse_hamiltonian = pauli_decompose(sps.csr_matrix(matrix), wire_order=wires)
    np.testing.assert_allclose(qp.matrix(sparse_hamiltonian, wire_order=wires), matrix, rtol=1e-06, atol=1e-07)
    dense_sentence = pauli_decompose(matrix, wire_order=wires, pauli=True)
    sparse_sentence = pauli_decompose(sps.csr_matrix(matrix), wire_order=wires, pauli=True)
    assert isinstance(dense_sentence, PauliSentence)
    assert dense_sentence.keys() == sparse_sentence.keys()
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    sentence_matrix = np.zeros((4, 4), dtype=complex)
    for word, coefficient in dense_sentence.items():
        assert abs(np.imag(coefficient)) < 1e-07
        np.testing.assert_allclose(coefficient, sparse_sentence[word], rtol=1e-06, atol=1e-07)
        labels = ['I', 'I']
        for wire, char in word.items():
            labels[wires.index(wire)] = char
        basis = np.kron(paulis[labels[0]], paulis[labels[1]])
        np.testing.assert_allclose(coefficient, np.trace(basis @ matrix) / 4, rtol=1e-06, atol=1e-07)
        sentence_matrix += coefficient * basis
    np.testing.assert_allclose(sentence_matrix, matrix, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('use_sparse', [False, True])
def test_qsc_r1_pauli_decompose_general_complex_and_contract_errors_s1_11(use_sparse):
    matrix = np.array([[0.2 + 0.8j, -0.4 + 1.1j], [0.7 - 0.3j, -0.6 + 0.5j]], dtype=complex)
    input_matrix = sps.csr_matrix(matrix) if use_sparse else matrix
    sentence = pauli_decompose(input_matrix, wire_order=('q',), pauli=True, check_hermitian=False)
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = np.zeros((2, 2), dtype=complex)
    expected_words = set()
    for label, basis in paulis.items():
        word = PauliWord({} if label == 'I' else {'q': label})
        expected = np.trace(basis @ matrix) / 2
        if not np.allclose(expected, 0):
            expected_words.add(word)
            assert word in sentence
            np.testing.assert_allclose(sentence[word], expected, rtol=1e-06, atol=1e-07)
            reconstructed += sentence[word] * basis
    assert set(sentence) == expected_words
    np.testing.assert_allclose(reconstructed, matrix, rtol=1e-06, atol=1e-07)
    assert any((abs(np.imag(value)) > 1e-07 for value in sentence.values()))
    with pytest.raises(ValueError, match='The matrix is not Hermitian'):
        pauli_decompose(input_matrix, wire_order=('q',))

def test_qsc_r1_pauli_decompose_rectangular_padding_and_shape_errors_s1_12():
    rectangular = np.array([[1.0 + 0.2j, -0.3j, 0.8], [0.4 - 0.7j, -0.5, 0.9j]], dtype=complex)
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(rectangular)
    padded_operator = pauli_decompose(rectangular, wire_order=('a', 'b'), check_hermitian=False)
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :3] = rectangular
    np.testing.assert_allclose(qp.matrix(padded_operator, wire_order=('a', 'b')), expected, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='The matrix should be square'):
        pauli_decompose(sps.csr_matrix(rectangular), check_hermitian=False)
    with pytest.raises(ValueError, match='not compatible with the number of qubits'):
        pauli_decompose(np.eye(4), wire_order=('only-one',))

def test_qsc_r1_pauli_sentence_dispatch_preserves_complex_coefficients_and_products_s1_13():
    word = PauliWord({'left': 'X', 'right': 'Y'})
    word_sentence = pauli_sentence(word)
    assert list(word_sentence.items()) == [(word, 1.0)]
    sentence = PauliSentence({PauliWord({'right': 'Z'}): 0.25 - 0.75j})
    assert pauli_sentence(sentence) is sentence
    assert sentence == {PauliWord({'right': 'Z'}): 0.25 - 0.75j}
    for constructor, label, wire in ((qp.PauliX, 'X', 'left'), (qp.PauliY, 'Y', 'right'), (qp.PauliZ, 'Z', 'left')):
        operator = constructor(wire)
        expected = PauliSentence({PauliWord({wire: label}): 1.0})
        assert _pauli_sentence(operator) == expected
        assert pauli_sentence(operator) == expected
    identity = qp.Identity('right')
    expected_identity = PauliSentence({PauliWord({}): 1.0})
    assert _pauli_sentence(identity) == expected_identity
    assert pauli_sentence(identity) == expected_identity
    product_operator = qp.PauliX('left') @ qp.PauliY('right')
    assert _pauli_sentence(product_operator) == PauliSentence({word: 1.0})
    assert pauli_sentence(product_operator) == PauliSentence({word: 1.0})
    scalar = 0.35 - 0.8j
    scaled_operator = scalar * qp.PauliZ('left')
    expected_scaled = PauliSentence({PauliWord({'left': 'Z'}): scalar})
    assert _pauli_sentence(scaled_operator) == expected_scaled
    assert pauli_sentence(scaled_operator) == expected_scaled
    sum_operator = qp.PauliX('left') + scalar * qp.PauliZ('left')
    expected_sum = PauliSentence({PauliWord({'left': 'X'}): 1.0, PauliWord({'left': 'Z'}): scalar})
    assert _pauli_sentence(sum_operator) == expected_sum
    assert pauli_sentence(sum_operator) == expected_sum

@pytest.mark.parametrize('first,second,phase', [(qp.PauliX, qp.PauliY, 1j), (qp.PauliY, qp.PauliX, -1j)])
def test_qsc_r1_pauli_sentence_same_wire_noncommuting_product_phase_s1_14(first, second, phase):
    scalar = 0.37 - 0.61j
    operator = scalar * qp.prod(first('q'), second('q'))
    expected_coefficient = scalar * phase
    expected_sentence = PauliSentence({PauliWord({'q': 'Z'}): expected_coefficient})
    assert _pauli_sentence(operator) == expected_sentence
    assert pauli_sentence(operator) == expected_sentence
    np.testing.assert_allclose(qp.matrix(operator, wire_order=('q',)), expected_coefficient * np.diag([1.0, -1.0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_sentence_linear_combination_validation_and_public_predicate_s1_15():
    coefficients = np.array([0.4 + 0.7j, -0.2 + 0.9j])
    combination = LinearCombination(coefficients, [qp.PauliX('a'), qp.PauliY('b')])
    expected = PauliSentence({PauliWord({'a': 'X'}): coefficients[0], PauliWord({'b': 'Y'}): coefficients[1]})
    assert _pauli_sentence(combination) == expected
    assert pauli_sentence(combination) == expected
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    identity = np.eye(2, dtype=complex)
    expected_matrix = coefficients[0] * np.kron(x, identity) + coefficients[1] * np.kron(identity, y)
    np.testing.assert_allclose(qp.matrix(combination, wire_order=('a', 'b')), expected_matrix, rtol=1e-06, atol=1e-07)
    assert is_pauli_sentence(qp.PauliX('a')) is True
    assert is_pauli_sentence(combination) is True
    unsupported = qp.RX(0.37, wires='a')
    assert is_pauli_sentence(unsupported) is False
    invalid_combination = LinearCombination([1.0], [unsupported])
    with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
        _pauli_sentence(invalid_combination)
    with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
        _pauli_sentence(unsupported)
    with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
        pauli_sentence(unsupported)

# === Segment 2 ===
from itertools import product
import numpy as np
import pennylane as qp
import pytest
import scipy.sparse as sps
from pennylane.pauli.conversion import PauliWord, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, pauli_decompose, pauli_sentence

@pytest.mark.parametrize('dim, expected_qubits', [(1, 0), (2, 1), (4, 2)])
def test_qsc_r2_shape_validators_accept_power_of_two_boundaries_s2_1(dim, expected_qubits):
    shape = (dim, dim)
    assert _validate_sparse_matrix_shape(shape) is None
    for is_sparse in (False, True):
        num_qubits, wires = _validate_and_normalize_decomposition_inputs(shape, is_sparse=is_sparse)
        assert num_qubits == expected_qubits
        assert tuple(wires) == tuple(range(expected_qubits))
        custom_wires = ('right', -3)[:expected_qubits]
        num_qubits, wires = _validate_and_normalize_decomposition_inputs(shape, wire_order=custom_wires, is_sparse=is_sparse)
        assert num_qubits == expected_qubits
        assert tuple(wires) == custom_wires

@pytest.mark.parametrize('shape, is_sparse, expected_error', [((2, 3), False, "The matrix should be square, got (2, 3). Use 'padding=True' for rectangular matrices."), ((3, 2), True, "The matrix should be square, got (3, 2). Use 'padding=True' for rectangular matrices."), ((0, 0), True, 'Cannot decompose an empty matrix.')])
def test_qsc_r2_shape_validation_failure_contracts_s2_2(shape, is_sparse, expected_error):
    with pytest.raises(ValueError) as exc:
        _validate_and_normalize_decomposition_inputs(shape, is_sparse=is_sparse)
    assert str(exc.value) == expected_error
    if is_sparse:
        with pytest.raises(ValueError) as exc:
            _validate_sparse_matrix_shape(shape)
        assert str(exc.value) == expected_error

@pytest.mark.parametrize('wire_order', [(), ('right',), ('right', -3, 'extra')])
def test_qsc_r2_wire_count_validation_contract_s2_3(wire_order):
    expected_error = f'number of wires {len(wire_order)} is not compatible with the number of qubits 2'
    for is_sparse in (False, True):
        with pytest.raises(ValueError) as exc:
            _validate_and_normalize_decomposition_inputs((4, 4), wire_order=wire_order, is_sparse=is_sparse)
        assert str(exc.value) == expected_error

def test_qsc_r2_non_power_of_two_dimension_rejection_contracts_s2_4():
    shape = (3, 3)
    expected_error = "Dimension of the matrix should be a power of 2, got (3, 3). Use 'padding=True' for these matrices."
    for is_sparse in (False, True):
        with pytest.raises(ValueError) as exc:
            _validate_and_normalize_decomposition_inputs(shape, is_sparse=is_sparse)
        assert str(exc.value) == expected_error
    with pytest.raises(ValueError) as exc:
        _validate_sparse_matrix_shape(shape)
    assert str(exc.value) == expected_error
    rng = np.random.default_rng(42)
    a = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    gram = a @ a.conj().T
    rho = gram / np.trace(gram)
    sparse_rho = sps.csr_matrix(rho)
    for decompose, matrix in ((_generalized_pauli_decompose, rho), (_generalized_pauli_decompose_sparse, sparse_rho)):
        with pytest.raises(ValueError) as exc:
            decompose(matrix, padding=False)
        assert str(exc.value) == expected_error
    with pytest.raises(ValueError) as exc:
        pauli_decompose(rho)
    assert str(exc.value) == 'The matrix should have shape (2**n, 2**n), for any qubit number n>=1'
    for check_hermitian in (False, True):
        with pytest.raises(ValueError) as exc:
            pauli_decompose(sparse_rho, check_hermitian=check_hermitian)
        assert str(exc.value) == expected_error

@pytest.mark.parametrize('shape', [(2, 2), (4, 4), (3, 3), (2, 3), (3, 2)])
@pytest.mark.parametrize('hide_identity', [False, True])
def test_qsc_r2_generalized_dense_sparse_complex_trace_oracle_s2_5(shape, hide_identity):
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    target_dim = 1 << (max(shape) - 1).bit_length()
    num_qubits = target_dim.bit_length() - 1
    wires = ('right', -3)[:num_qubits]
    expected_matrix = np.zeros((target_dim, target_dim), dtype=complex)
    expected_matrix[:shape[0], :shape[1]] = matrix
    single = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.diag([1, -1]).astype(complex)}
    basis = {}
    for word in product('IXYZ', repeat=num_qubits):
        pauli_matrix = np.ones((1, 1), dtype=complex)
        for label in word:
            pauli_matrix = np.kron(pauli_matrix, single[label])
        basis[word] = pauli_matrix
    expected_coefficients = {word: np.trace(pauli_matrix.conj().T @ expected_matrix) / target_dim for word, pauli_matrix in basis.items()}
    coefficient_vectors = []
    for decompose, data in ((_generalized_pauli_decompose, matrix), (_generalized_pauli_decompose_sparse, sps.csr_matrix(matrix))):
        coefficients, terms = decompose(data, wire_order=wires, hide_identity=hide_identity, pauli=True, padding=True)
        assert len(coefficients) == len(terms) == len(basis)
        actual = {}
        for coefficient, term in zip(coefficients, terms):
            by_wire = {wire: label for label, wire in term}
            assert len(by_wire) == len(term)
            assert set(by_wire).issubset(wires)
            word = tuple((by_wire.get(wire, 'I') for wire in wires))
            assert word not in actual
            actual[word] = coefficient
            if hide_identity and any((label != 'I' for label in word)):
                assert all((label != 'I' for label, _ in term))
            else:
                assert tuple((wire for _, wire in term)) == wires
        assert set(actual) == set(expected_coefficients)
        vector = np.asarray([actual[word] for word in basis])
        coefficient_vectors.append(vector)
        np.testing.assert_allclose(vector, [expected_coefficients[word] for word in basis], rtol=1e-06, atol=1e-07)
        reconstructed = sum((coefficient * basis[word] for word, coefficient in actual.items()), np.zeros_like(expected_matrix))
        np.testing.assert_allclose(reconstructed, expected_matrix, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(coefficient_vectors[0], coefficient_vectors[1], rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('pauli', [False, True])
@pytest.mark.parametrize('hide_identity', [False, True])
def test_qsc_r2_public_mixed_state_dense_sparse_trace_oracle_s2_6(pauli, hide_identity):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    gram = a @ a.conj().T
    rho = gram / np.trace(gram)
    wires = ('right', -3)
    single = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.diag([1, -1]).astype(complex)}
    expected = {}
    for labels in product('IXYZ', repeat=2):
        word = PauliWord({wire: label for wire, label in zip(wires, labels) if label != 'I'})
        pauli_matrix = np.kron(single[labels[0]], single[labels[1]])
        expected[word] = np.trace(pauli_matrix.conj().T @ rho) / 4
    coefficient_vectors = []
    for data in (rho, sps.csr_matrix(rho)):
        result = pauli_decompose(data, wire_order=wires, hide_identity=hide_identity, pauli=pauli)
        sentence = result if pauli else pauli_sentence(result)
        assert set(sentence) == set(expected)
        coefficients = np.asarray([sentence[word] for word in expected])
        coefficient_vectors.append(coefficients)
        np.testing.assert_allclose(coefficients, list(expected.values()), rtol=1e-06, atol=1e-07)
        reconstructed = result.to_mat(wire_order=wires) if pauli else qp.matrix(result, wire_order=wires)
        np.testing.assert_allclose(reconstructed, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(coefficient_vectors[0], coefficient_vectors[1], rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('pauli', [False, True])
def test_qsc_r2_public_nonhermitian_complex_coefficients_and_adjoint_s2_7(pauli):
    matrix = np.array([[0.2 + 0.7j, 1.1 - 0.4j], [-0.6 + 0.9j, -0.3 + 0.2j]], dtype=complex)
    wires = ('phase',)
    single = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.diag([1, -1]).astype(complex)}
    expected = {PauliWord({} if label == 'I' else {'phase': label}): np.trace(pauli_matrix.conj().T @ matrix) / 2 for label, pauli_matrix in single.items()}
    for data in (matrix, sps.csr_matrix(matrix)):
        with pytest.raises(ValueError, match='^The matrix is not Hermitian'):
            pauli_decompose(data, wire_order=wires)
        result = pauli_decompose(data, wire_order=wires, pauli=pauli, check_hermitian=False)
        sentence = result if pauli else pauli_sentence(result)
        assert set(sentence) == set(expected)
        np.testing.assert_allclose([sentence[word] for word in expected], list(expected.values()), rtol=1e-06, atol=1e-07)
        reconstructed = result.to_mat(wire_order=wires) if pauli else qp.matrix(result, wire_order=wires)
        np.testing.assert_allclose(reconstructed, matrix, rtol=1e-06, atol=1e-07)
        adjoint = pauli_decompose(data.conj().T, wire_order=wires, pauli=True, check_hermitian=False)
        assert set(adjoint) == set(expected)
        np.testing.assert_allclose([adjoint[word] for word in expected], np.conj([sentence[word] for word in expected]), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(adjoint.to_mat(wire_order=wires), matrix.conj().T, rtol=1e-06, atol=1e-07)
