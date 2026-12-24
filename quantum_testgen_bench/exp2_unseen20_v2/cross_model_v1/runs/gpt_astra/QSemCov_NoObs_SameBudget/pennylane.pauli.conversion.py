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
import pennylane.pauli.conversion as conversion
import pytest
import scipy.sparse as sps
from pennylane.pauli.conversion import LinearCombination, PauliSentence, PauliWord, SProd, Sum, X, Y, Z, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence

def test_qsc_noobs_r1_validation_contracts_cover_square_power_and_wire_rules_s1_1():
    num_qubits, wires = _validate_and_normalize_decomposition_inputs((4, 4), None)
    assert num_qubits == 2
    assert list(wires) == [0, 1]
    custom_wires = ['right', 'left']
    num_qubits, wires = _validate_and_normalize_decomposition_inputs((4, 4), custom_wires)
    assert num_qubits == 2
    assert list(wires) == custom_wires
    assert _validate_sparse_matrix_shape((4, 4)) is None
    with pytest.raises(ValueError, match='The matrix should be square, got \\(2, 3\\)'):
        _validate_and_normalize_decomposition_inputs((2, 3), None)
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_and_normalize_decomposition_inputs((0, 0), None, is_sparse=True)
    with pytest.raises(ValueError, match='Dimension of the matrix should be a power of 2, got \\(3, 3\\)'):
        _validate_and_normalize_decomposition_inputs((3, 3), None)
    with pytest.raises(ValueError, match='number of wires 1 is not compatible with the number of qubits 2'):
        _validate_and_normalize_decomposition_inputs((4, 4), ['only'])
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='The matrix should be square, got \\(2, 3\\)'):
        _validate_sparse_matrix_shape((2, 3))
    with pytest.raises(ValueError, match='Dimension of the matrix should be a power of 2, got \\(3, 3\\)'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_noobs_r1_dense_generalized_decomposition_matches_trace_oracle_s1_2():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    wires = ['right', 'left']
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    expected = {}
    for chars in product('IXYZ', repeat=2):
        pauli_matrix = np.kron(paulis[chars[0]], paulis[chars[1]])
        coefficient = np.trace(pauli_matrix.conj().T @ matrix) / 4
        expected[tuple(((char, wire) for char, wire in zip(chars, wires)))] = coefficient
    assert any((abs(np.imag(value)) > 0.0001 for value in expected.values()))
    assert any((abs(np.real(value)) > 0.0001 for value in expected.values()))
    coeffs, terms = _generalized_pauli_decompose(matrix, wire_order=wires, pauli=True)
    got = {tuple(term): coefficient for coefficient, term in zip(coeffs, terms)}
    assert set(got) == set(expected)
    np.testing.assert_allclose(np.asarray([got[key] for key in expected]), np.asarray([expected[key] for key in expected]), rtol=1e-06, atol=1e-07)
    reconstructed = np.zeros_like(matrix)
    for key, coefficient in got.items():
        term_matrix = np.array([[1]], dtype=complex)
        for char, _ in key:
            term_matrix = np.kron(term_matrix, paulis[char])
        reconstructed = reconstructed + coefficient * term_matrix
    np.testing.assert_allclose(reconstructed, matrix, rtol=1e-06, atol=1e-07)
    hidden_coeffs, hidden_terms = _generalized_pauli_decompose(matrix, wire_order=wires, hide_identity=True, pauli=True)
    hidden = {tuple(term): coefficient for coefficient, term in zip(hidden_coeffs, hidden_terms)}
    expected_hidden = {}
    for chars, coefficient in expected.items():
        if all((char == 'I' for char, _ in chars)):
            expected_key = chars
        else:
            expected_key = tuple(((char, wire) for char, wire in chars if char != 'I'))
        expected_hidden[expected_key] = coefficient
    assert set(hidden) == set(expected_hidden)
    np.testing.assert_allclose(np.asarray([hidden[key] for key in expected_hidden]), np.asarray([expected_hidden[key] for key in expected_hidden]), rtol=1e-06, atol=1e-07)
    operator_coeffs, operators = _generalized_pauli_decompose(matrix, wire_order=wires, pauli=False)
    operator_reconstruction = np.zeros_like(matrix)
    for coefficient, operator in zip(operator_coeffs, operators):
        operator_reconstruction = operator_reconstruction + coefficient * qp.matrix(operator, wire_order=wires)
    np.testing.assert_allclose(operator_reconstruction, matrix, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_sparse_generalized_decomposition_matches_dense_and_padding_s1_3():
    rng = np.random.default_rng(42)
    dense = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    wires = ['left', 'right']
    rows = np.repeat(np.arange(4), 4)
    cols = np.tile(np.arange(4), 4)
    data = dense.reshape(-1)
    rows = np.concatenate([rows, np.array([0, 0, 3])])
    cols = np.concatenate([cols, np.array([0, 0, 3])])
    data = np.concatenate([data, np.array([0.125, -0.125, 0j])])
    sparse = sps.coo_matrix((data, (rows, cols)), shape=(4, 4))
    np.testing.assert_allclose(sparse.toarray(), dense, rtol=1e-06, atol=1e-07)
    dense_coeffs, dense_terms = _generalized_pauli_decompose(dense, wire_order=wires, pauli=True)
    dense_map = {tuple(term): coefficient for coefficient, term in zip(dense_coeffs, dense_terms)}
    sparse_coeffs, sparse_terms = _generalized_pauli_decompose_sparse(sparse, wire_order=wires, pauli=True)
    sparse_map = {tuple(term): coefficient for coefficient, term in zip(sparse_coeffs, sparse_terms)}
    assert set(sparse_map) == set(dense_map)
    np.testing.assert_allclose(np.asarray([sparse_map[key] for key in dense_map]), np.asarray([dense_map[key] for key in dense_map]), rtol=1e-06, atol=1e-07)
    sparse_operator_coeffs, sparse_operators = _generalized_pauli_decompose_sparse(sparse, wire_order=wires, pauli=False)
    sparse_reconstruction = np.zeros_like(dense)
    for coefficient, operator in zip(sparse_operator_coeffs, sparse_operators):
        sparse_reconstruction = sparse_reconstruction + coefficient * qp.matrix(operator, wire_order=wires)
    np.testing.assert_allclose(sparse_reconstruction, dense, rtol=1e-06, atol=1e-07)
    rectangular = np.array([[0.2 + 0.3j, -0.7 + 0.11j, 0.4 - 0.5j], [0.9 - 0.2j, 0.13 + 0.8j, -0.31 + 0.27j]], dtype=complex)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:2, :3] = rectangular
    dense_padded_coeffs, dense_padded_terms = _generalized_pauli_decompose(padded, wire_order=wires, pauli=True)
    dense_padded_map = {tuple(term): coefficient for coefficient, term in zip(dense_padded_coeffs, dense_padded_terms)}
    sparse_padded_coeffs, sparse_padded_terms = _generalized_pauli_decompose_sparse(sps.coo_matrix(rectangular), wire_order=wires, pauli=True, padding=True)
    sparse_padded_map = {tuple(term): coefficient for coefficient, term in zip(sparse_padded_coeffs, sparse_padded_terms)}
    assert set(sparse_padded_map) == set(dense_padded_map)
    np.testing.assert_allclose(np.asarray([sparse_padded_map[key] for key in dense_padded_map]), np.asarray([dense_padded_map[key] for key in dense_padded_map]), rtol=1e-06, atol=1e-07)
    empty_coeffs, empty_terms = _generalized_pauli_decompose_sparse(sps.coo_matrix((0, 0), dtype=complex), padding=True, pauli=True)
    assert np.asarray(empty_coeffs).shape == (0,)
    assert empty_terms == []

def test_qsc_noobs_r1_pauli_decompose_hermitian_dense_sparse_and_hiding_s1_4():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    hermitian = raw + raw.conj().T
    wires = ['q0', 'q1']
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    expected = {}
    for chars in product('IXYZ', repeat=2):
        pauli_matrix = np.kron(paulis[chars[0]], paulis[chars[1]])
        coefficient = np.trace(pauli_matrix.conj().T @ hermitian) / 4
        if abs(coefficient) > 1e-10:
            expected[PauliWord({wire: char for wire, char in zip(wires, chars) if char != 'I'})] = np.real(coefficient)
    sentence = pauli_decompose(hermitian, wire_order=wires, pauli=True)
    assert isinstance(sentence, PauliSentence)
    assert set(sentence) == set(expected)
    for word, coefficient in expected.items():
        np.testing.assert_allclose(sentence[word], coefficient, rtol=1e-06, atol=1e-07)
    reconstructed_from_sentence = np.zeros_like(hermitian)
    for chars in product('IXYZ', repeat=2):
        word = PauliWord({wire: char for wire, char in zip(wires, chars) if char != 'I'})
        if word in sentence:
            reconstructed_from_sentence = reconstructed_from_sentence + sentence[word] * np.kron(paulis[chars[0]], paulis[chars[1]])
    np.testing.assert_allclose(reconstructed_from_sentence, hermitian, rtol=1e-06, atol=1e-07)
    linear_combination = pauli_decompose(hermitian, wire_order=wires, pauli=False)
    np.testing.assert_allclose(np.imag(np.asarray(linear_combination.coeffs, dtype=complex)), 0.0, rtol=1e-06, atol=1e-07)
    dense_reconstruction = np.zeros_like(hermitian)
    for coefficient, operator in zip(linear_combination.coeffs, linear_combination.ops):
        dense_reconstruction = dense_reconstruction + coefficient * qp.matrix(operator, wire_order=wires)
    np.testing.assert_allclose(dense_reconstruction, hermitian, rtol=1e-06, atol=1e-07)
    hidden_linear_combination = pauli_decompose(hermitian, wire_order=wires, hide_identity=True, pauli=False)
    hidden_reconstruction = np.zeros_like(hermitian)
    for coefficient, operator in zip(hidden_linear_combination.coeffs, hidden_linear_combination.ops):
        hidden_reconstruction = hidden_reconstruction + coefficient * qp.matrix(operator, wire_order=wires)
    np.testing.assert_allclose(hidden_reconstruction, hermitian, rtol=1e-06, atol=1e-07)
    sparse_sentence = pauli_decompose(sps.csr_matrix(hermitian), wire_order=wires, pauli=True)
    assert set(sparse_sentence) == set(expected)
    for word, coefficient in expected.items():
        np.testing.assert_allclose(sparse_sentence[word], coefficient, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_decompose_general_complex_operator_and_errors_s1_5():
    matrix = np.array([[0.41 + 0.23j, -0.72 + 0.31j], [0.18 - 0.67j, -0.29 + 0.54j]], dtype=complex)
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    wire = 'wire'
    expected = {}
    for char in 'IXYZ':
        coefficient = np.trace(paulis[char].conj().T @ matrix) / 2
        if abs(coefficient) > 1e-10:
            expected[PauliWord({} if char == 'I' else {wire: char})] = coefficient
    with pytest.raises(ValueError, match='The matrix is not Hermitian'):
        pauli_decompose(matrix, wire_order=[wire])
    sentence = pauli_decompose(matrix, wire_order=[wire], pauli=True, check_hermitian=False)
    assert set(sentence) == set(expected)
    for word, coefficient in expected.items():
        np.testing.assert_allclose(sentence[word], coefficient, rtol=1e-06, atol=1e-07)
    linear_combination = pauli_decompose(matrix, wire_order=[wire], check_hermitian=False)
    reconstruction = np.zeros_like(matrix)
    for coefficient, operator in zip(linear_combination.coeffs, linear_combination.ops):
        reconstruction = reconstruction + coefficient * qp.matrix(operator, wire_order=[wire])
    np.testing.assert_allclose(reconstruction, matrix, rtol=1e-06, atol=1e-07)
    sparse_sentence = pauli_decompose(sps.csr_matrix(matrix), wire_order=[wire], pauli=True, check_hermitian=False)
    assert set(sparse_sentence) == set(expected)
    for word, coefficient in expected.items():
        np.testing.assert_allclose(sparse_sentence[word], coefficient, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='The matrix should have shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(np.ones((2, 3), dtype=complex))
    with pytest.raises(ValueError, match='The matrix should have shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(np.eye(3, dtype=complex))
    with pytest.raises(ValueError, match='The matrix should be square, got \\(2, 3\\)'):
        pauli_decompose(sps.csr_matrix(np.ones((2, 3), dtype=complex)))

def test_qsc_noobs_r1_sparse_hermiticity_checks_use_quantitative_tolerance_s1_6():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    hermitian = raw + raw.conj().T
    hermitian_sparse = sps.csr_matrix(hermitian)
    _check_hermitian_sparse(hermitian_sparse)
    nearly_hermitian = hermitian_sparse.tolil()
    nearly_hermitian[0, 1] = nearly_hermitian[0, 1] + 5e-09
    _check_hermitian_sparse(nearly_hermitian.tocsr())
    non_hermitian = hermitian_sparse.tolil()
    non_hermitian[0, 1] = non_hermitian[0, 1] + 2e-06
    with pytest.raises(ValueError, match='The matrix is not Hermitian'):
        _check_hermitian_sparse(non_hermitian.tocsr())

def test_qsc_noobs_r1_pauli_sentence_dispatch_preserves_complex_pauli_algebra_s1_7():
    x = qp.PauliX('a')
    y = qp.PauliY('b')
    z = qp.PauliZ('c')
    identity = qp.Identity('d')
    np.testing.assert_allclose(qp.matrix(x), np.array([[0, 1], [1, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(y), np.array([[0, -1j], [1j, 0]], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(z), np.array([[1, 0], [0, -1]], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qp.matrix(identity), np.eye(2, dtype=complex), rtol=1e-06, atol=1e-07)

    def assert_sentence_matches(actual, expected):
        assert set(actual) == set(expected)
        for word, coefficient in expected.items():
            np.testing.assert_allclose(actual[word], coefficient, rtol=1e-06, atol=1e-07)
    x_sentence = _pauli_sentence(x)
    y_sentence = _pauli_sentence(y)
    z_sentence = _pauli_sentence(z)
    identity_sentence = _pauli_sentence(identity)
    assert_sentence_matches(x_sentence, PauliSentence({PauliWord({'a': X}): 1.0}))
    assert_sentence_matches(y_sentence, PauliSentence({PauliWord({'b': Y}): 1.0}))
    assert_sentence_matches(z_sentence, PauliSentence({PauliWord({'c': Z}): 1.0}))
    assert_sentence_matches(identity_sentence, PauliSentence({PauliWord({}): 1.0}))
    product_operator = conversion.Prod(x, y)
    product_sentence = _pauli_sentence(product_operator)
    assert_sentence_matches(product_sentence, PauliSentence({PauliWord({'a': X, 'b': Y}): 1.0}))
    same_wire_product = conversion.Prod(qp.PauliX('phase'), qp.PauliY('phase'))
    same_wire_sentence = _pauli_sentence(same_wire_product)
    assert set(same_wire_sentence) == {PauliWord({'phase': Z})}
    np.testing.assert_allclose(same_wire_sentence[PauliWord({'phase': Z})], 1j, rtol=1e-06, atol=1e-07)
    complex_scalar = 0.37 + 0.73j
    scaled_operator = SProd(complex_scalar, y)
    scaled_sentence = _pauli_sentence(scaled_operator)
    assert_sentence_matches(scaled_sentence, PauliSentence({PauliWord({'b': Y}): complex_scalar}))
    summed_operator = Sum(x, scaled_operator)
    summed_sentence = _pauli_sentence(summed_operator)
    assert_sentence_matches(summed_sentence, PauliSentence({PauliWord({'a': X}): 1.0, PauliWord({'b': Y}): complex_scalar}))
    linear_combination = LinearCombination([0.41 + 0.2j, -0.63 + 0.17j], [x, y])
    linear_sentence = _pauli_sentence(linear_combination)
    expected_linear_sentence = PauliSentence({PauliWord({'a': X}): 0.41 + 0.2j, PauliWord({'b': Y}): -0.63 + 0.17j})
    assert_sentence_matches(linear_sentence, expected_linear_sentence)
    word = PauliWord({'label': Y})
    word_sentence = pauli_sentence(word)
    assert_sentence_matches(word_sentence, PauliSentence({word: 1.0}))
    existing_sentence = PauliSentence({PauliWord({'label': X}): 0.25 - 0.5j})
    assert pauli_sentence(existing_sentence) is existing_sentence
    public_sentence = pauli_sentence(linear_combination)
    assert_sentence_matches(public_sentence, expected_linear_sentence)
    assert is_pauli_sentence(x) is True
    assert is_pauli_sentence(identity) is True
    assert is_pauli_sentence(qp.Hadamard('not_pauli')) is False
    with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
        _pauli_sentence(qp.Hadamard('not_pauli'))
    with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
        pauli_sentence(qp.Hadamard('not_pauli'))

# === Segment 2 ===
from itertools import product
import numpy as np
import pennylane as qp
import pennylane.pauli.conversion as conversion
import pytest
import scipy.sparse as sps

@pytest.mark.parametrize('dimension', [2, 4])
def test_qsc_noobs_r2_valid_dimensions_and_wire_normalization_s2_1(dimension):
    """Exercise accepted power-of-two dimensions and exact wire-count boundaries."""
    num_qubits = dimension.bit_length() - 1
    wires = ['right', -3][:num_qubits]
    for is_sparse in (False, True):
        actual_n, actual_wires = conversion._validate_and_normalize_decomposition_inputs((dimension, dimension), is_sparse=is_sparse)
        assert actual_n == num_qubits
        assert tuple(actual_wires) == tuple(range(num_qubits))
        actual_n, actual_wires = conversion._validate_and_normalize_decomposition_inputs((dimension, dimension), wires, is_sparse=is_sparse)
        assert actual_n == num_qubits
        assert tuple(actual_wires) == tuple(wires)
        invalid_wires = wires + ['extra']
        with pytest.raises(ValueError) as exc:
            conversion._validate_and_normalize_decomposition_inputs((dimension, dimension), invalid_wires, is_sparse=is_sparse)
        assert str(exc.value) == f'number of wires {len(invalid_wires)} is not compatible with the number of qubits {num_qubits}'
    assert conversion._validate_sparse_matrix_shape((dimension, dimension)) is None

@pytest.mark.parametrize('shape, message', [((0, 0), 'Cannot decompose an empty matrix.'), ((2, 3), "The matrix should be square, got (2, 3). Use 'padding=True' for rectangular matrices."), ((3, 3), "Dimension of the matrix should be a power of 2, got (3, 3). Use 'padding=True' for these matrices.")])
def test_qsc_noobs_r2_sparse_shape_errors_across_entry_points_s2_2(shape, message):
    """Sparse shape validation must remain active when Hermiticity checks are off."""
    matrix = sps.csr_matrix(shape, dtype=complex)
    calls = (lambda: conversion._validate_sparse_matrix_shape(shape), lambda: conversion._validate_and_normalize_decomposition_inputs(shape, is_sparse=True), lambda: conversion._generalized_pauli_decompose_sparse(matrix), lambda: conversion.pauli_decompose(matrix, check_hermitian=True), lambda: conversion.pauli_decompose(matrix, check_hermitian=False))
    for call in calls:
        with pytest.raises(ValueError) as exc:
            call()
        assert str(exc.value) == message

@pytest.mark.parametrize('shape, message', [((2, 3), "The matrix should be square, got (2, 3). Use 'padding=True' for rectangular matrices."), ((3, 3), "Dimension of the matrix should be a power of 2, got (3, 3). Use 'padding=True' for these matrices.")])
def test_qsc_noobs_r2_dense_shape_rejection_without_padding_s2_3(shape, message):
    """Distinguish generalized validation from the public Hermitian contract."""
    matrix = np.full(shape, 0.37 + 0.73j)
    calls = (lambda: conversion._validate_and_normalize_decomposition_inputs(shape), lambda: conversion._generalized_pauli_decompose(matrix))
    for call in calls:
        with pytest.raises(ValueError) as exc:
            call()
        assert str(exc.value) == message
    with pytest.raises(ValueError) as exc:
        conversion.pauli_decompose(matrix)
    assert str(exc.value) == 'The matrix should have shape (2**n, 2**n), for any qubit number n>=1'

@pytest.mark.parametrize('dimension', [2, 4])
@pytest.mark.parametrize('hide_identity', [False, True])
def test_qsc_noobs_r2_generalized_coefficients_match_trace_oracle_s2_4(dimension, hide_identity):
    """Check every coefficient independently, including odd/even-Y words."""
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    assert not np.allclose(matrix, matrix.conj().T)
    assert not np.allclose(matrix, matrix.T)
    num_qubits = dimension.bit_length() - 1
    wires = ['right', -3][:num_qubits]
    single = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    basis = {}
    expected = {}
    for word in product('IXYZ', repeat=num_qubits):
        pauli_matrix = np.ones((1, 1), dtype=complex)
        for letter in word:
            pauli_matrix = np.kron(pauli_matrix, single[letter])
        basis[word] = pauli_matrix
        expected[word] = np.trace(pauli_matrix.conj().T @ matrix) / dimension
    assert all((abs(coefficient) > 1e-07 for coefficient in expected.values()))
    rows, cols = np.indices(matrix.shape).reshape(2, -1)
    values = matrix.ravel()
    duplicate_coo = sps.coo_matrix((np.concatenate((values / 2, values / 2, [0j])), (np.concatenate((rows, rows, [0])), np.concatenate((cols, cols, [dimension - 1])))), shape=matrix.shape)
    paths = ((conversion._generalized_pauli_decompose, matrix), (conversion._generalized_pauli_decompose_sparse, sps.csr_matrix(matrix)), (conversion._generalized_pauli_decompose_sparse, duplicate_coo))
    for decompose, source in paths:
        coefficients, terms = decompose(source, wire_order=wires, hide_identity=hide_identity, pauli=True)
        assert len(coefficients) == len(terms) == dimension ** 2
        actual = {}
        reconstructed = np.zeros_like(matrix)
        for coefficient, term in zip(coefficients, terms):
            by_wire = {wire: letter for letter, wire in term}
            assert len(by_wire) == len(term)
            assert set(by_wire) <= set(wires)
            word = tuple((by_wire.get(wire, 'I') for wire in wires))
            assert word not in actual
            actual[word] = coefficient
            if hide_identity and any((letter != 'I' for letter in word)):
                assert 'I' not in by_wire.values()
            else:
                assert set(by_wire) == set(wires)
            np.testing.assert_allclose(coefficient, expected[word], rtol=1e-06, atol=1e-07)
            reconstructed += coefficient * basis[word]
        assert actual.keys() == expected.keys()
        np.testing.assert_allclose(reconstructed, matrix, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('shape', [(2, 3), (3, 2), (3, 3)])
def test_qsc_noobs_r2_padding_matches_explicit_zero_extension_s2_5(shape):
    """Dense and sparse padding must preserve the original complex entries."""
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:shape[0], :shape[1]] = matrix
    wires = ['right', -3]
    paths = ((conversion._generalized_pauli_decompose, matrix), (conversion._generalized_pauli_decompose_sparse, sps.csr_matrix(matrix)))
    for decompose, source in paths:
        coefficients, operators = decompose(source, padding=True, hide_identity=True, wire_order=wires, pauli=False)
        assert len(coefficients) == len(operators)
        reconstructed = np.zeros_like(padded)
        for coefficient, operator in zip(coefficients, operators):
            operator_matrix = qp.matrix(operator, wire_order=wires)
            expected_coefficient = np.trace(operator_matrix.conj().T @ padded) / 4
            np.testing.assert_allclose(coefficient, expected_coefficient, rtol=1e-06, atol=1e-07)
            reconstructed += coefficient * operator_matrix
        np.testing.assert_allclose(reconstructed, padded, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('check_hermitian', [False, True])
@pytest.mark.parametrize('pauli', [False, True])
@pytest.mark.parametrize('hide_identity', [False, True])
def test_qsc_noobs_r2_public_decomposition_matches_complex_matrix_oracle_s2_6(check_hermitian, pauli, hide_identity):
    """Validate public representations against independent fixed-basis matrices."""
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    if check_hermitian:
        positive = raw @ raw.conj().T
        matrix = positive / np.trace(positive)
    else:
        matrix = raw
        assert not np.allclose(matrix, matrix.conj().T)
    wires = ['right', -3]
    single = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    expected = {}
    for letters in product('IXYZ', repeat=2):
        word = conversion.PauliWord({wire: letter for wire, letter in zip(wires, letters) if letter != 'I'})
        pauli_matrix = np.kron(single[letters[0]], single[letters[1]])
        expected[word] = np.trace(pauli_matrix.conj().T @ matrix) / 4
    assert all((abs(coefficient) > 1e-07 for coefficient in expected.values()))
    for source in (matrix, sps.csr_matrix(matrix)):
        if not check_hermitian:
            with pytest.raises(ValueError, match='not Hermitian'):
                conversion.pauli_decompose(source)
        result = conversion.pauli_decompose(source, check_hermitian=check_hermitian, pauli=pauli, hide_identity=hide_identity, wire_order=wires)
        if pauli:
            actual_matrix = result.to_mat(wire_order=wires)
            sentences = (result,)
        else:
            actual_matrix = qp.matrix(result, wire_order=wires)
            sentences = (conversion.pauli_sentence(result), conversion._pauli_sentence(result))
        np.testing.assert_allclose(actual_matrix, matrix, rtol=1e-06, atol=1e-07)
        for sentence in sentences:
            assert set(sentence) == set(expected)
            for word, coefficient in expected.items():
                np.testing.assert_allclose(sentence[word], coefficient, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_ordered_pauli_products_preserve_complex_phases_s2_7():
    """Cover all ordered Pauli products, including ±i phases and identity."""
    matrices = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    constructors = {'I': qp.Identity, 'X': qp.PauliX, 'Y': qp.PauliY, 'Z': qp.PauliZ}
    for left, right in product('IXYZ', repeat=2):
        operator = qp.prod(constructors[left]('phase'), constructors[right]('phase'))
        expected = matrices[left] @ matrices[right]
        for sentence in (conversion._pauli_sentence(operator), conversion.pauli_sentence(operator)):
            np.testing.assert_allclose(sentence.to_mat(wire_order=['phase']), expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_nested_arithmetic_preserves_scalars_and_wire_order_s2_8():
    """Force recursive Sum/SProd/Prod conversion on asymmetric complex terms."""
    wires = ['right', -3]
    a, b, c = (0.37 + 0.73j, -0.41 + 0.29j, 0.13 - 0.19j)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    operator = qp.sum(qp.s_prod(a, qp.prod(qp.PauliX(wires[0]), qp.PauliY(wires[0]), qp.PauliY(wires[1]))), qp.s_prod(b, qp.prod(qp.PauliY(wires[0]), qp.PauliX(wires[1]), qp.PauliY(wires[1]))), qp.s_prod(c, qp.Identity(wires[0])))
    expected = a * np.kron(x @ y, y) + b * np.kron(y, x @ y) + c * np.eye(4, dtype=complex)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    assert not np.allclose(expected, swap @ expected @ swap)
    for sentence in (conversion._pauli_sentence(operator), conversion.pauli_sentence(operator)):
        np.testing.assert_allclose(sentence.to_mat(wire_order=wires), expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(sentence.to_mat(wire_order=wires[::-1]), swap @ expected @ swap, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
from itertools import product
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
import numpy as np
import pennylane as qp
import pytest
import scipy.sparse as sps
from pennylane.pauli.conversion import LinearCombination, PauliSentence, PauliWord, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, is_pauli_sentence, pauli_decompose, pauli_sentence

@pytest.mark.parametrize('sparse', [False, True], ids=['dense', 'sparse'])
@pytest.mark.parametrize('hide_identity', [False, True])
def test_qsc_noobs_r2_close_all_three_qubit_pauli_coefficients_s3_1(sparse, hide_identity):
    wires = ['right', -3, 'aux']
    matrices = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.diag([1, -1]).astype(complex)}
    expected = {}
    basis = {}
    matrix = np.zeros((8, 8), dtype=complex)
    for index, labels in enumerate(product('IXYZ', repeat=3)):
        word = ''.join(labels)
        basis[word] = np.kron(np.kron(matrices[labels[0]], matrices[labels[1]]), matrices[labels[2]])
        expected[word] = (index + 1) / 17 + 1j * (index % 7 - 3) / 13
        matrix += expected[word] * basis[word]
    decompose = _generalized_pauli_decompose_sparse if sparse else _generalized_pauli_decompose
    coefficients, terms = decompose(sps.csr_matrix(matrix) if sparse else matrix, wire_order=wires, hide_identity=hide_identity, pauli=True)
    assert len(coefficients) == len(terms) == 64
    actual = {}
    reconstructed = np.zeros_like(matrix)
    for coefficient, term in zip(coefficients, terms):
        by_wire = {wire: label for label, wire in term}
        assert len(by_wire) == len(term)
        assert set(by_wire).issubset(wires)
        word = ''.join((by_wire.get(wire, 'I') for wire in wires))
        assert word not in actual
        expected_term = [(label, wire) for label, wire in zip(word, wires) if not hide_identity or word == 'III' or label != 'I']
        assert list(term) == expected_term
        actual[word] = coefficient
        reconstructed += coefficient * basis[word]
    assert set(actual) == set(expected)
    for word, coefficient in expected.items():
        np.testing.assert_allclose(actual[word], coefficient, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(reconstructed, matrix, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('sparse', [False, True], ids=['dense', 'sparse'])
def test_qsc_noobs_r2_close_matrix_unit_lookup_phases_s3_2(sparse):
    wire = 'phase-wire'
    amplitude = np.exp(1j * np.pi / 7) / 3 - 2j / 5
    expected_by_position = {(0, 0): {'I': amplitude / 2, 'Z': amplitude / 2}, (1, 1): {'I': amplitude / 2, 'Z': -amplitude / 2}, (0, 1): {'X': amplitude / 2, 'Y': 1j * amplitude / 2}, (1, 0): {'X': amplitude / 2, 'Y': -1j * amplitude / 2}}
    decompose = _generalized_pauli_decompose_sparse if sparse else _generalized_pauli_decompose
    for position, expected in expected_by_position.items():
        matrix = np.zeros((2, 2), dtype=complex)
        matrix[position] = amplitude
        coefficients, terms = decompose(sps.csr_matrix(matrix) if sparse else matrix, wire_order=[wire], pauli=True)
        assert len(coefficients) == len(terms) == 2
        actual = {}
        for coefficient, term in zip(coefficients, terms):
            assert len(term) == 1
            label, term_wire = term[0]
            assert term_wire == wire
            assert label not in actual
            actual[label] = coefficient
        assert set(actual) == set(expected)
        for label, coefficient in expected.items():
            np.testing.assert_allclose(actual[label], coefficient, rtol=1e-12, atol=1e-12)
        sentence = PauliSentence({PauliWord({wire: label}): value for label, value in actual.items()})
        np.testing.assert_allclose(sentence.to_mat(wire_order=[wire]), matrix, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('sparse', [False, True], ids=['dense', 'sparse'])
@pytest.mark.parametrize('as_sentence', [False, True])
@pytest.mark.parametrize('transformation', ['original', 'conjugate', 'transpose', 'adjoint', 'inverse'])
def test_qsc_noobs_r2_close_nonhermitian_operator_transformations_s3_3(sparse, as_sentence, transformation):
    wires = ['right', -3]
    single = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.diag([1, -1]).astype(complex)}
    basis = {}
    original_coefficients = {}
    original = np.zeros((4, 4), dtype=complex)
    for index, labels in enumerate(product('IXYZ', repeat=2)):
        word = ''.join(labels)
        basis[word] = np.kron(single[labels[0]], single[labels[1]])
        coefficient = (index + 1) / 53 + 1j * (2 * index - 11) / 71
        if word == 'II':
            coefficient = 4.25 + 0.625j
        original_coefficients[word] = coefficient
        original += coefficient * basis[word]
    assert np.linalg.norm(original - original.conj().T) > 1
    assert np.linalg.norm(original @ original - np.eye(4)) > 1
    if transformation == 'original':
        reference = original
        expected = original_coefficients
    elif transformation == 'conjugate':
        reference = original.conj()
        expected = {word: np.conj(value) * (-1) ** word.count('Y') for word, value in original_coefficients.items()}
    elif transformation == 'transpose':
        reference = original.T
        expected = {word: value * (-1) ** word.count('Y') for word, value in original_coefficients.items()}
    elif transformation == 'adjoint':
        reference = original.conj().T
        expected = {word: np.conj(value) for word, value in original_coefficients.items()}
    else:
        reference = np.linalg.inv(original)
        expected = {word: np.trace(pauli_matrix @ reference) / 4 for word, pauli_matrix in basis.items()}
    result = pauli_decompose(sps.csr_matrix(reference) if sparse else reference, wire_order=wires, hide_identity=True, pauli=as_sentence, check_hermitian=False)
    assert isinstance(result, PauliSentence if as_sentence else LinearCombination)
    sentence = result if as_sentence else result.pauli_rep
    expected_sentence = {PauliWord(dict(zip(wires, word))): value for word, value in expected.items()}
    assert set(sentence).issubset(expected_sentence)
    for word, coefficient in expected_sentence.items():
        np.testing.assert_allclose(sentence.get(word, 0), coefficient, rtol=1e-12, atol=1e-12)
    actual_matrix = result.to_mat(wire_order=wires) if as_sentence else qp.matrix(result, wire_order=wires)
    np.testing.assert_allclose(actual_matrix, reference, rtol=1e-12, atol=1e-12)
    if transformation == 'inverse':
        np.testing.assert_allclose(actual_matrix @ original, np.eye(4), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(original @ actual_matrix, np.eye(4), rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('sparse', [False, True], ids=['dense', 'sparse'])
@pytest.mark.parametrize('shape', [(2, 3), (3, 2), (3, 3)])
def test_qsc_noobs_r2_close_padding_preserves_entries_and_complex_coefficients_s3_4(sparse, shape):
    wires = ['right', -3]
    source = np.array([[2 / 3 + 1j / 5, -3 / 7 + 2j / 9, 4 / 11 - 5j / 13], [1 / 2 - 3j / 8, -5 / 6 + 1j / 4, 7 / 10 + 2j / 3], [-2 / 9 + 4j / 7, 3 / 5 - 1j / 6, 8 / 13 + 3j / 11]], dtype=complex)[:shape[0], :shape[1]]
    reference = np.zeros((4, 4), dtype=complex)
    reference[:shape[0], :shape[1]] = source
    single = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.diag([1, -1]).astype(complex)}
    decompose = _generalized_pauli_decompose_sparse if sparse else _generalized_pauli_decompose
    coefficients, terms = decompose(sps.csr_matrix(source) if sparse else source, wire_order=wires, hide_identity=True, pauli=True, padding=True)
    actual = PauliSentence({PauliWord({wire: label for label, wire in term}): coefficient for coefficient, term in zip(coefficients, terms)})
    assert len(actual) == len(terms) == len(coefficients)
    for labels in product('IXYZ', repeat=2):
        pauli_matrix = np.kron(single[labels[0]], single[labels[1]])
        word = PauliWord(dict(zip(wires, labels)))
        expected = np.trace(pauli_matrix @ reference) / 4
        np.testing.assert_allclose(actual.get(word, 0), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual.to_mat(wire_order=wires), reference, rtol=1e-12, atol=1e-12)
    if not sparse:
        public_result = pauli_decompose(source, wire_order=wires, pauli=True, check_hermitian=False)
        np.testing.assert_allclose(public_result.to_mat(wire_order=wires), reference, rtol=1e-12, atol=1e-12)
        for labels in product('IXYZ', repeat=2):
            word = PauliWord(dict(zip(wires, labels)))
            np.testing.assert_allclose(public_result.get(word, 0), actual.get(word, 0), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_close_sparse_duplicate_accumulation_and_cancellation_s3_5():
    wires = ['right', -3]
    a = 2 / 7 + 3j / 5
    b = -1 / 9 + 2j / 11
    cancelled = 4 / 3 - 5j / 7
    diagonal = -3 / 8 + 7j / 13
    matrix = sps.coo_matrix(([diagonal, a, 2.25j, cancelled, b, -2.25j, -cancelled, 0], ([3, 0, 2, 1, 0, 2, 1, 0], [3, 1, 2, 0, 1, 2, 0, 3])), shape=(4, 4))
    reference = np.zeros((4, 4), dtype=complex)
    reference[0, 1] = a + b
    reference[3, 3] = diagonal
    expected_labels = {'IX': (a + b) / 4, 'IY': 1j * (a + b) / 4, 'ZX': (a + b) / 4, 'ZY': 1j * (a + b) / 4, 'II': diagonal / 4, 'IZ': -diagonal / 4, 'ZI': -diagonal / 4, 'ZZ': diagonal / 4}
    expected = {PauliWord(dict(zip(wires, labels))): value for labels, value in expected_labels.items()}
    coefficients, terms = _generalized_pauli_decompose_sparse(matrix, wire_order=wires, pauli=True, hide_identity=True)
    actual = PauliSentence({PauliWord({wire: label for label, wire in term}): coefficient for coefficient, term in zip(coefficients, terms)})
    assert len(coefficients) == len(terms) == len(actual) == 8
    assert set(actual) == set(expected)
    for word, value in expected.items():
        np.testing.assert_allclose(actual[word], value, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual.to_mat(wire_order=wires), reference, rtol=1e-12, atol=1e-12)
    operator = pauli_decompose(matrix, wire_order=wires, check_hermitian=False)
    np.testing.assert_allclose(qp.matrix(operator, wire_order=wires), reference, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('as_sentence', [False, True])
@pytest.mark.parametrize('hide_identity', [False, True])
def test_qsc_noobs_r2_close_sparse_exact_zero_after_duplicate_cancellation_s3_6(as_sentence, hide_identity):
    amplitude = 3 / 7 + 5j / 11
    matrix = sps.coo_matrix(([amplitude, -amplitude, 0j], ([0, 0, 1], [2, 2, 3])), shape=(4, 4))
    np.testing.assert_array_equal(matrix.toarray(), np.zeros((4, 4)))
    coefficients, terms = _generalized_pauli_decompose_sparse(matrix, wire_order=['right', -3], pauli=as_sentence, hide_identity=hide_identity)
    np.testing.assert_array_equal(coefficients, np.array([], dtype=complex))
    assert np.issubdtype(coefficients.dtype, np.complexfloating)
    assert terms == []
    result = pauli_decompose(matrix, wire_order=['right', -3], pauli=True)
    assert isinstance(result, PauliSentence)
    assert dict(result) == {}

@pytest.mark.parametrize('container', [np.asarray, sps.csr_matrix, sps.csr_array], ids=['dense', 'csr-matrix', 'csr-array'])
def test_qsc_noobs_r2_close_hermitian_requires_conjugate_transpose_s3_7(container):
    wire = 'right'
    reference = np.array([[1.25, 0.375 - 0.625j], [0.375 + 0.625j, -0.75]], dtype=complex)
    matrix = container(reference)
    if sps.issparse(matrix):
        assert _check_hermitian_sparse(matrix) is None
    result = pauli_decompose(matrix, wire_order=[wire], pauli=True)
    expected = {PauliWord({}): 0.25, PauliWord({wire: 'X'}): 0.375, PauliWord({wire: 'Y'}): 0.625, PauliWord({wire: 'Z'}): 1.0}
    assert set(result) == set(expected)
    for word, value in expected.items():
        np.testing.assert_allclose(result[word], value, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.imag(result[word]), 0, rtol=0, atol=0)
    np.testing.assert_allclose(result.to_mat(wire_order=[wire]), reference, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('container', [np.asarray, sps.csr_matrix, sps.csr_array], ids=['dense', 'csr-matrix', 'csr-array'])
@pytest.mark.parametrize('entries', [[[1, 0.375j], [0.375j, -0.25]], [[1 + 0.125j, 0.375], [0.375, -0.25]], [[1, 0.375], [-0.625, -0.25]]], ids=['complex-symmetric', 'imaginary-diagonal', 'real-nonsymmetric'])
def test_qsc_noobs_r2_close_nonhermitian_rejection_is_not_symmetry_check_s3_8(container, entries):
    reference = np.asarray(entries, dtype=complex)
    assert np.max(np.abs(reference - reference.conj().T)) >= 0.25
    matrix = container(reference)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(matrix, wire_order=['right'], pauli=True)
    if sps.issparse(matrix):
        with pytest.raises(ValueError, match='not Hermitian'):
            _check_hermitian_sparse(matrix)

@pytest.mark.parametrize('imaginary_diagonal', [2e-09, 2e-08])
def test_qsc_noobs_r2_close_sparse_hermitian_tolerance_and_real_projection_s3_9(imaginary_diagonal):
    matrix = sps.csr_matrix(np.diag([1 + 1j * imaginary_diagonal, -0.25]).astype(complex))
    if imaginary_diagonal > 5e-09:
        with pytest.raises(ValueError, match='not Hermitian'):
            _check_hermitian_sparse(matrix)
        with pytest.raises(ValueError, match='not Hermitian'):
            pauli_decompose(matrix, wire_order=['q'], pauli=True)
    else:
        assert _check_hermitian_sparse(matrix) is None
        result = pauli_decompose(matrix, wire_order=['q'], pauli=True)
        expected = {PauliWord({}): 0.375, PauliWord({'q': 'Z'}): 0.625}
        assert set(result) == set(expected)
        for word, value in expected.items():
            np.testing.assert_allclose(result[word], value, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(result.to_mat(wire_order=['q']), np.diag([1, -0.25]), rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('difference_data', [np.array([], dtype=complex), np.array([3e-09 + 4e-09j]), np.array([3e-08 + 4e-08j])], ids=['zero', 'below-tolerance', 'above-tolerance'])
def test_qsc_noobs_r2_close_sparse_hermitian_count_nonzero_fallback_s3_10(difference_data):
    difference = SimpleNamespace(data=difference_data, eliminate_zeros=Mock(), count_nonzero=Mock(return_value=int(np.count_nonzero(difference_data))))
    matrix = MagicMock(spec=['getH', '__sub__'])
    adjoint = object()
    matrix.getH.return_value = adjoint
    matrix.__sub__.return_value = difference
    if difference_data.size and np.max(np.abs(difference_data)) > 1e-08:
        with pytest.raises(ValueError, match='not Hermitian.*max diff'):
            _check_hermitian_sparse(matrix)
    else:
        assert _check_hermitian_sparse(matrix) is None
    matrix.getH.assert_called_once_with()
    matrix.__sub__.assert_called_once_with(adjoint)
    difference.eliminate_zeros.assert_called_once_with()
    difference.count_nonzero.assert_called_once_with()

@pytest.mark.parametrize('constructor,label,reference', [(qp.Identity, 'I', np.eye(2, dtype=complex)), (qp.PauliX, 'X', np.array([[0, 1], [1, 0]], dtype=complex)), (qp.PauliY, 'Y', np.array([[0, -1j], [1j, 0]], dtype=complex)), (qp.PauliZ, 'Z', np.diag([1, -1]).astype(complex))], ids=['identity', 'X', 'Y', 'Z'])
def test_qsc_noobs_r2_close_primitive_dispatch_keys_s3_11(constructor, label, reference):
    wire = -3
    operator = constructor(wire)
    expected = {PauliWord({} if label == 'I' else {wire: label}): 1.0}
    assert is_pauli_sentence(operator) is True
    for result in (_pauli_sentence(operator), pauli_sentence(operator)):
        assert isinstance(result, PauliSentence)
        assert dict(result) == expected
        np.testing.assert_allclose(result.to_mat(wire_order=[wire]), reference, rtol=0, atol=0)

def test_qsc_noobs_r2_close_word_sentence_and_empty_shortcuts_s3_12():
    wires = ['right', -3]
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.diag([1, -1]).astype(complex)
    word = PauliWord({'right': 'Y', -3: 'Z'})
    converted_word = pauli_sentence(word)
    assert dict(converted_word) == {word: 1.0}
    np.testing.assert_allclose(converted_word.to_mat(wire_order=wires), np.kron(y, z), rtol=0, atol=0)
    identity_word = PauliWord({})
    converted_identity = pauli_sentence(identity_word)
    assert dict(converted_identity) == {identity_word: 1.0}
    np.testing.assert_allclose(converted_identity.to_mat(wire_order=wires), np.eye(4), rtol=0, atol=0)
    a = 2 / 7 + 3j / 11
    b = np.exp(1j * np.pi / 5) / 3
    sentence = PauliSentence({word: a, identity_word: b})
    assert pauli_sentence(sentence) is sentence
    assert dict(sentence) == {word: a, identity_word: b}
    np.testing.assert_allclose(sentence.to_mat(wire_order=wires), a * np.kron(y, z) + b * np.eye(4), rtol=1e-12, atol=1e-12)
    empty = PauliSentence({})
    assert pauli_sentence(empty) is empty
    assert dict(empty) == {}

@pytest.mark.parametrize('empty', [False, True])
def test_qsc_noobs_r2_close_cached_representation_uses_none_not_truthiness_s3_13(empty):
    word = PauliWord({'q': 'Y'})
    coefficient = -2 / 7 + 5j / 13
    cached = PauliSentence({} if empty else {word: coefficient})
    operator = SimpleNamespace(pauli_rep=cached)
    assert is_pauli_sentence(operator) is True
    result = pauli_sentence(operator)
    assert result is cached
    assert dict(result) == ({} if empty else {word: coefficient})
    if not empty:
        np.testing.assert_allclose(result.to_mat(wire_order=['q']), coefficient * np.array([[0, -1j], [1j, 0]]), rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('left,right', list(product('IXYZ', repeat=2)))
def test_qsc_noobs_r2_close_ordered_product_dispatch_and_fractional_phase_s3_14(left, right):
    constructors = {'I': qp.Identity, 'X': qp.PauliX, 'Y': qp.PauliY, 'Z': qp.PauliZ}
    matrices = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.diag([1, -1]).astype(complex)}
    cross_products = {('X', 'Y'): ('Z', 1j), ('Y', 'X'): ('Z', -1j), ('Y', 'Z'): ('X', 1j), ('Z', 'Y'): ('X', -1j), ('Z', 'X'): ('Y', 1j), ('X', 'Z'): ('Y', -1j)}
    if left == 'I':
        label, multiplication_phase = (right, 1)
    elif right == 'I':
        label, multiplication_phase = (left, 1)
    elif left == right:
        label, multiplication_phase = ('I', 1)
    else:
        label, multiplication_phase = cross_products[left, right]
    scalar = np.exp(1j * np.pi / 7) / 3 - 2j / 5
    operator = qp.s_prod(scalar, qp.prod(constructors[left]('q'), constructors[right]('q'), lazy=True), lazy=True)
    word = PauliWord({} if label == 'I' else {'q': label})
    expected_coefficient = scalar * multiplication_phase
    reference = scalar * (matrices[left] @ matrices[right])
    for result in (_pauli_sentence(operator), pauli_sentence(operator)):
        assert set(result) == {word}
        np.testing.assert_allclose(result[word], expected_coefficient, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(result.to_mat(wire_order=['q']), reference, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_close_nested_sum_product_distributivity_and_order_s3_15():
    wires = ['right', -3]
    identity = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.diag([1, -1]).astype(complex)
    a = (2 + 3j) / 7
    b = (-1 + 4j) / 5
    c = 1 / 3 - 1j / 5
    d = 3 / 4 - 2j / 5
    e = (-2 + 1j) / 9
    f = np.exp(1j * np.pi / 5) / 2
    first = qp.sum(qp.s_prod(a, qp.X('right')), qp.s_prod(b, qp.Y('right')), qp.s_prod(c, qp.Identity('right')), lazy=True)
    second = qp.sum(qp.s_prod(d, qp.Z('right')), qp.s_prod(e, qp.X('right')), lazy=True)
    third = qp.sum(qp.Y(-3), qp.s_prod(f, qp.Z(-3)), lazy=True)
    operator = qp.prod(first, second, third, qp.X('right'), lazy=True)
    first_wire_coefficients = {'I': c * e + 1j * b * d, 'X': a * e, 'Y': b * e + 1j * c * d, 'Z': -a * d}
    expected = {PauliWord({'right': left, -3: right}): value * other_value for left, value in first_wire_coefficients.items() for right, other_value in {'Y': 1, 'Z': f}.items()}
    reference = np.kron((a * x + b * y + c * identity) @ (d * z + e * x) @ x, y + f * z)
    for result in (_pauli_sentence(operator), pauli_sentence(operator)):
        assert set(result) == set(expected)
        for word, value in expected.items():
            np.testing.assert_allclose(result[word], value, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(result.to_mat(wire_order=wires), reference, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_close_linear_combination_dispatch_merges_complex_duplicates_s3_16():
    wires = ['right', -3]
    coefficients = np.array([2 / 7 + 3j / 11, -1 / 5 + 2j / 13, np.exp(1j * np.pi / 7) / 3, 4 / 9 - 1j / 6, -2 / 11 + 3j / 8, 5 / 13 - 7j / 17], dtype=complex)
    operators = [qp.X('right'), qp.X('right'), qp.prod(qp.Y('right'), qp.Z(-3), lazy=True), qp.Identity('right'), qp.Identity(-3), qp.Z(-3)]
    operator = LinearCombination(coefficients, operators)
    expected = {PauliWord({'right': 'X'}): coefficients[0] + coefficients[1], PauliWord({'right': 'Y', -3: 'Z'}): coefficients[2], PauliWord({}): coefficients[3] + coefficients[4], PauliWord({-3: 'Z'}): coefficients[5]}
    identity = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.diag([1, -1]).astype(complex)
    reference = (coefficients[0] + coefficients[1]) * np.kron(x, identity) + coefficients[2] * np.kron(y, z) + (coefficients[3] + coefficients[4]) * np.eye(4) + coefficients[5] * np.kron(identity, z)
    assert is_pauli_sentence(operator) is True
    for result in (_pauli_sentence(operator), pauli_sentence(operator)):
        assert set(result) == set(expected)
        for word, value in expected.items():
            np.testing.assert_allclose(result[word], value, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(result.to_mat(wire_order=wires), reference, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('wrapper', ['none', 'sum', 'prod', 'sprod', 'linear'])
def test_qsc_noobs_r2_close_unsupported_dispatch_inside_arithmetic_s3_17(wrapper):
    unsupported = qp.RX(np.pi / 7, wires='q')
    if wrapper == 'none':
        operator = unsupported
    elif wrapper == 'sum':
        operator = qp.sum(qp.X('q'), unsupported, lazy=True)
    elif wrapper == 'prod':
        operator = qp.prod(qp.Y('q'), unsupported, lazy=True)
    elif wrapper == 'sprod':
        operator = qp.s_prod(2 / 7 + 3j / 11, unsupported, lazy=True)
    else:
        operator = LinearCombination([2 / 7 + 3j / 11, -5 / 13], [qp.Z('q'), unsupported])
    assert is_pauli_sentence(operator) is False
    for convert in (_pauli_sentence, pauli_sentence):
        with pytest.raises(ValueError, match='linear combination of Pauli operators only'):
            convert(operator)
