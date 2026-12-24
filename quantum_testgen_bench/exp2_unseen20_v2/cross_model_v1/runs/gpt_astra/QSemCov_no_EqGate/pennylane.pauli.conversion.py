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
import numpy as np
import pennylane as qp
import pennylane.pauli.conversion as conversion
import pytest
import scipy.sparse as sps
from pennylane.pauli.conversion import LinearCombination, PauliSentence, PauliWord, _check_hermitian_sparse, _generalized_pauli_decompose, _generalized_pauli_decompose_sparse, _pauli_sentence, _validate_and_normalize_decomposition_inputs, _validate_sparse_matrix_shape, is_pauli_sentence, pauli_decompose, pauli_sentence

def test_qsc_r1_dense_decomposition_reconstructs_generic_complex_matrix_s1_1():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    wire_order = ['left', 'right']
    coeffs, observables = _generalized_pauli_decompose(raw, wire_order=wire_order, pauli=False)
    reconstructed = np.zeros_like(raw, dtype=complex)
    for coeff, observable in zip(coeffs, observables):
        reconstructed += coeff * qp.matrix(observable, wire_order=wire_order)
    np.testing.assert_allclose(reconstructed, raw, rtol=1e-06, atol=1e-07)
    assert len(coeffs) == 16
    assert np.max(np.abs(np.imag(coeffs))) > 0.001
    pauli_coeffs, pauli_terms = _generalized_pauli_decompose(raw, wire_order=wire_order, pauli=True)
    reconstructed_from_words = np.zeros_like(raw, dtype=complex)
    for coeff, term in zip(pauli_coeffs, pauli_terms):
        factors = [conversion.op_map[char](wire) for char, wire in term]
        observable = factors[0] if len(factors) == 1 else qp.prod(*factors)
        reconstructed_from_words += coeff * qp.matrix(observable, wire_order=wire_order)
    np.testing.assert_allclose(reconstructed_from_words, raw, rtol=1e-06, atol=1e-07)

def test_qsc_r1_dense_decomposition_handles_odd_and_even_y_terms_and_wire_order_s1_2():
    wire_order = ['q1', 'q0']
    terms = [(0.3 + 0.7j, qp.prod(qp.PauliX('q1'), qp.PauliY('q0'))), (-0.4 + 0.2j, qp.prod(qp.PauliY('q1'), qp.PauliY('q0'))), (0.8 - 0.6j, qp.prod(qp.PauliY('q1'), qp.PauliZ('q0'))), (0.2 + 0.1j, qp.prod(qp.PauliZ('q1'), qp.PauliX('q0')))]
    raw = sum((coeff * qp.matrix(op, wire_order=wire_order) for coeff, op in terms))
    coeffs, observables = _generalized_pauli_decompose(raw, wire_order=wire_order, pauli=False)
    reconstructed = sum((coeff * qp.matrix(op, wire_order=wire_order) for coeff, op in zip(coeffs, observables)))
    np.testing.assert_allclose(reconstructed, raw, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(coeffs))) > 0.001

def test_qsc_r1_sparse_and_dense_decompositions_agree_on_complex_input_s1_3():
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    sparse_raw = sps.csr_matrix(raw)
    wire_order = ['a', 'b']
    dense_coeffs, dense_ops = _generalized_pauli_decompose(raw, wire_order=wire_order, pauli=False)
    sparse_coeffs, sparse_ops = _generalized_pauli_decompose_sparse(sparse_raw, wire_order=wire_order, pauli=False)
    dense_reconstruction = sum((coeff * qp.matrix(op, wire_order=wire_order) for coeff, op in zip(dense_coeffs, dense_ops)))
    sparse_reconstruction = sum((coeff * qp.matrix(op, wire_order=wire_order) for coeff, op in zip(sparse_coeffs, sparse_ops)))
    np.testing.assert_allclose(dense_reconstruction, raw, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sparse_reconstruction, raw, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sparse_reconstruction, dense_reconstruction, rtol=1e-06, atol=1e-07)

def test_qsc_r1_sparse_empty_and_padding_paths_s1_4():
    empty = sps.coo_matrix((0, 0), dtype=complex)
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _generalized_pauli_decompose_sparse(empty)
    rectangular = sps.csr_matrix(np.array([[1.0 + 2j, 3.0 - 1j, 0.5j], [2.0, -1j, 4.0]]))
    coeffs, observables = _generalized_pauli_decompose_sparse(rectangular, pauli=False, padding=True)
    reconstructed = sum((coeff * qp.matrix(op, wire_order=range(2)) for coeff, op in zip(coeffs, observables)))
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :3] = rectangular.toarray()
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_hide_identity_preserves_operator_and_elides_identity_factors_s1_5():
    wire_order = ['x', 'y']
    raw = 0.25 * np.eye(4) + 0.7 * qp.matrix(qp.PauliX('x'), wire_order=wire_order) - 0.3 * qp.matrix(qp.PauliZ('y'), wire_order=wire_order) + 0.2j * qp.matrix(qp.prod(qp.PauliY('x'), qp.PauliX('y')), wire_order=wire_order)
    coeffs, terms = _generalized_pauli_decompose(raw, wire_order=wire_order, hide_identity=True, pauli=True)
    reconstructed = np.zeros((4, 4), dtype=complex)
    for coeff, term in zip(coeffs, terms):
        if not term:
            observable_matrix = np.eye(4)
        else:
            factors = [conversion.op_map[char](wire) for char, wire in term]
            observable = factors[0] if len(factors) == 1 else qp.prod(*factors)
            observable_matrix = qp.matrix(observable, wire_order=wire_order)
        reconstructed += coeff * observable_matrix
    np.testing.assert_allclose(reconstructed, raw, rtol=1e-06, atol=1e-07)
    assert any((len(term) == 1 for term in terms))
    assert any((len(term) == 2 for term in terms))

def test_qsc_r1_decomposition_input_validation_contracts_s1_6():
    num_qubits, wires = _validate_and_normalize_decomposition_inputs((4, 4))
    assert num_qubits == 2
    assert list(wires) == [0, 1]
    num_qubits, wires = _validate_and_normalize_decomposition_inputs((2, 2), wire_order=['wire'])
    assert num_qubits == 1
    assert wires == ['wire']
    with pytest.raises(ValueError, match='The matrix should be square'):
        _validate_and_normalize_decomposition_inputs((2, 3))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_and_normalize_decomposition_inputs((3, 3))
    with pytest.raises(ValueError, match='not compatible'):
        _validate_and_normalize_decomposition_inputs((4, 4), wire_order=[0])
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_and_normalize_decomposition_inputs((0, 0), is_sparse=True)
    _validate_sparse_matrix_shape((2, 2))
    _validate_sparse_matrix_shape((8, 8))
    with pytest.raises(ValueError, match='Cannot decompose an empty matrix'):
        _validate_sparse_matrix_shape((0, 0))
    with pytest.raises(ValueError, match='The matrix should be square'):
        _validate_sparse_matrix_shape((2, 4))
    with pytest.raises(ValueError, match='power of 2'):
        _validate_sparse_matrix_shape((3, 3))

def test_qsc_r1_sparse_hermiticity_tolerance_and_public_validation_s1_7():
    hermitian = np.array([[1.0, 0.4 + 0.2j], [0.4 - 0.2j, -0.5]], dtype=complex)
    _check_hermitian_sparse(sps.csr_matrix(hermitian))
    near_hermitian = sps.csr_matrix(np.array([[1.0, 1e-09], [0.0, 2.0]], dtype=complex))
    _check_hermitian_sparse(near_hermitian)
    not_hermitian = sps.csr_matrix(np.array([[1.0, 2e-07j], [0.0, 2.0]], dtype=complex))
    with pytest.raises(ValueError, match='not Hermitian'):
        _check_hermitian_sparse(not_hermitian)
    bad_dense = np.array([[1.0, 1j], [0.0, 2.0]], dtype=complex)
    with pytest.raises(ValueError, match='not Hermitian'):
        pauli_decompose(bad_dense)
    good_dense = pauli_decompose(hermitian)
    np.testing.assert_allclose(qp.matrix(good_dense, wire_order=[0]), hermitian, rtol=1e-06, atol=1e-07)
    bad_shape = np.ones((2, 3), dtype=complex)
    with pytest.raises(ValueError, match='shape \\(2\\*\\*n, 2\\*\\*n\\)'):
        pauli_decompose(bad_shape)

def test_qsc_r1_public_pauli_decompose_dense_and_sparse_round_trip_s1_8():
    rng = np.random.default_rng(19)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    hermitian = raw + raw.conj().T
    wire_order = ['r', 's']
    dense_hamiltonian = pauli_decompose(hermitian, wire_order=wire_order)
    sparse_hamiltonian = pauli_decompose(sps.csr_matrix(hermitian), wire_order=wire_order)
    dense_ps = pauli_decompose(hermitian, wire_order=wire_order, pauli=True)
    sparse_ps = pauli_decompose(sps.csr_matrix(hermitian), wire_order=wire_order, pauli=True)
    for result in (dense_hamiltonian, sparse_hamiltonian):
        np.testing.assert_allclose(qp.matrix(result, wire_order=wire_order), hermitian, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(dense_ps.to_mat(wire_order=wire_order), hermitian, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sparse_ps.to_mat(wire_order=wire_order), hermitian, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(raw))) > 0.1
    assert np.max(np.abs(np.imag(dense_ps.to_mat(wire_order=wire_order)))) > 0.1

def test_qsc_r1_pauli_sentence_dispatch_for_words_and_arithmetic_ops_s1_9():
    word = PauliWord({'a': conversion.X, 'b': conversion.Y})
    word_sentence = pauli_sentence(word)
    assert len(word_sentence) == 1
    np.testing.assert_allclose(word_sentence[word], 1.0)
    sentence = PauliSentence({PauliWord({'a': conversion.Z}): 0.25 - 0.5j, PauliWord({}): -0.75 + 0.2j})
    assert pauli_sentence(sentence) is sentence
    operators = [qp.PauliX('a'), qp.PauliY('a'), qp.PauliZ('a'), qp.Identity('a'), qp.prod(qp.PauliY('a'), qp.PauliX('a')), qp.s_prod(0.3 + 0.8j, qp.PauliZ('a')), qp.Hamiltonian([0.4 + 0.2j, -0.7j], [qp.PauliX('a'), qp.PauliZ('a')]), qp.sum(qp.PauliX('a'), qp.PauliY('a'))]
    for op in operators:
        converted = pauli_sentence(op)
        expected = qp.matrix(op, wire_order=['a'])
        np.testing.assert_allclose(converted.to_mat(wire_order=['a']), expected, rtol=1e-06, atol=1e-07)
    assert is_pauli_sentence(qp.PauliX('a')) is True
    assert is_pauli_sentence(qp.Hamiltonian([1.0], [qp.PauliZ('a')])) is True
    assert is_pauli_sentence(qp.RX(0.37, wires='a')) is False

def test_qsc_r1_pauli_sentence_rejects_non_pauli_operators_s1_10():
    rotation = qp.RX(0.37, wires=0)
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        _pauli_sentence(rotation)
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        pauli_sentence(rotation)
    invalid_combination = LinearCombination([1.0], [rotation])
    with pytest.raises(ValueError, match='linear combination of Pauli operators'):
        _pauli_sentence(invalid_combination)

def test_qsc_r1_complex_phase_pauli_sentence_round_trip_s1_11():
    wire_order = [0, 1]
    operator = (0.6 + 0.8j) * qp.prod(qp.PauliX(0), qp.PauliY(1)) + (-0.3 + 0.5j) * qp.PauliZ(0) + (0.2 - 0.7j) * qp.Identity(1)
    sentence = pauli_sentence(operator)
    reconstructed = sentence.to_mat(wire_order=wire_order)
    expected = qp.matrix(operator, wire_order=wire_order)
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(reconstructed))) > 0.1

# === Segment 2 ===
from itertools import product
import numpy as np
import pennylane as qp
import pennylane.pauli.conversion as conversion
import pytest
import scipy.sparse as sps

@pytest.mark.parametrize('dimension,num_qubits', [(2, 1), (4, 2)])
@pytest.mark.parametrize('is_sparse', [False, True])
@pytest.mark.parametrize('explicit_wires', [False, True])
def test_qsc_r2_valid_power_of_two_shapes_and_wire_normalization_s2_1(dimension, num_qubits, is_sparse, explicit_wires):
    wire_order = ('right', -3)[:num_qubits] if explicit_wires else None
    actual_qubits, actual_wires = conversion._validate_and_normalize_decomposition_inputs((dimension, dimension), wire_order, is_sparse=is_sparse)
    assert actual_qubits == num_qubits
    assert tuple(actual_wires) == (wire_order if explicit_wires else tuple(range(num_qubits)))
    assert conversion._validate_sparse_matrix_shape((dimension, dimension)) is None

@pytest.mark.parametrize('is_sparse', [False, True])
@pytest.mark.parametrize('shape,wire_order,message', [((2, 3), None, "The matrix should be square, got (2, 3). Use 'padding=True' for rectangular matrices."), ((3, 3), None, "Dimension of the matrix should be a power of 2, got (3, 3). Use 'padding=True' for these matrices."), ((4, 4), ['only'], 'number of wires 1 is not compatible with the number of qubits 2'), ((2, 2), ('left', 'right'), 'number of wires 2 is not compatible with the number of qubits 1')])
def test_qsc_r2_shared_validator_exact_failure_contracts_s2_2(is_sparse, shape, wire_order, message):
    with pytest.raises(ValueError) as exc_info:
        conversion._validate_and_normalize_decomposition_inputs(shape, wire_order, is_sparse=is_sparse)
    assert str(exc_info.value) == message

def test_qsc_r2_shared_validator_rejects_empty_sparse_matrix_s2_3():
    with pytest.raises(ValueError) as exc_info:
        conversion._validate_and_normalize_decomposition_inputs((0, 0), None, is_sparse=True)
    assert str(exc_info.value) == 'Cannot decompose an empty matrix.'

@pytest.mark.parametrize('check_hermitian', [False, True])
@pytest.mark.parametrize('shape,message', [((0, 0), 'Cannot decompose an empty matrix.'), ((0, 2), 'Cannot decompose an empty matrix.'), ((2, 3), "The matrix should be square, got (2, 3). Use 'padding=True' for rectangular matrices."), ((3, 3), "Dimension of the matrix should be a power of 2, got (3, 3). Use 'padding=True' for these matrices.")])
def test_qsc_r2_sparse_shape_validation_precedes_hermiticity_and_padding_s2_4(check_hermitian, shape, message):
    with pytest.raises(ValueError) as exc_info:
        conversion._validate_sparse_matrix_shape(shape)
    assert str(exc_info.value) == message
    matrix = sps.csr_matrix(np.full(shape, 1.0 + 2j, dtype=complex))
    with pytest.raises(ValueError) as exc_info:
        conversion.pauli_decompose(matrix, check_hermitian=check_hermitian)
    assert str(exc_info.value) == message

@pytest.mark.parametrize('shape', [(3, 3), (2, 3), (3, 2)])
@pytest.mark.parametrize('hide_identity', [False, True])
def test_qsc_r2_generalized_padding_has_exact_dense_sparse_pauli_coefficients_s2_5(shape, hide_identity):
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    wire_order = ('right', -3)
    padded = np.zeros((4, 4), dtype=complex)
    padded[:shape[0], :shape[1]] = matrix
    single_paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.diag([1, -1]).astype(complex)}
    basis = {first + second: np.kron(single_paulis[first], single_paulis[second]) for first, second in product('IXYZ', repeat=2)}
    expected = {word: np.trace(pauli_matrix @ padded) / 4 for word, pauli_matrix in basis.items()}
    assert min((abs(coefficient) for coefficient in expected.values())) > 1e-06
    if shape[0] == shape[1]:
        rejection_message = f"Dimension of the matrix should be a power of 2, got {shape}. Use 'padding=True' for these matrices."
    else:
        rejection_message = f"The matrix should be square, got {shape}. Use 'padding=True' for rectangular matrices."
    coefficient_vectors = []
    implementations = [(conversion._generalized_pauli_decompose, matrix), (conversion._generalized_pauli_decompose_sparse, sps.csr_matrix(matrix))]
    for decompose, operand in implementations:
        with pytest.raises(ValueError) as exc_info:
            decompose(operand, wire_order=wire_order, padding=False)
        assert str(exc_info.value) == rejection_message
        coefficients, terms = decompose(operand, wire_order=wire_order, hide_identity=hide_identity, pauli=True, padding=True)
        assert np.shape(coefficients) == (16,)
        assert len(terms) == 16
        actual = {}
        for coefficient, term in zip(coefficients, terms):
            letters_by_wire = {wire: letter for letter, wire in term}
            word = ''.join((letters_by_wire.get(wire, 'I') for wire in wire_order))
            assert word not in actual
            drop_identity = hide_identity and word != 'II'
            assert term == [(letter, wire) for letter, wire in zip(word, wire_order) if not (drop_identity and letter == 'I')]
            actual[word] = coefficient
        assert set(actual) == set(expected)
        actual_vector = np.array([actual[word] for word in basis])
        np.testing.assert_allclose(actual_vector, [expected[word] for word in basis], rtol=1e-10, atol=1e-12)
        reconstructed = sum((actual[word] * basis[word] for word in basis), np.zeros_like(padded))
        np.testing.assert_allclose(reconstructed, padded, rtol=1e-10, atol=1e-12)
        coefficient_vectors.append(actual_vector)
    np.testing.assert_allclose(coefficient_vectors[0], coefficient_vectors[1], rtol=1e-10, atol=1e-12)
    public_result = conversion.pauli_decompose(matrix, wire_order=wire_order, hide_identity=hide_identity, check_hermitian=False)
    np.testing.assert_allclose(qp.matrix(public_result, wire_order=wire_order), padded, rtol=1e-10, atol=1e-12)
    with pytest.raises(ValueError) as exc_info:
        conversion.pauli_decompose(matrix, wire_order=wire_order)
    assert str(exc_info.value) == 'The matrix should have shape (2**n, 2**n), for any qubit number n>=1'

@pytest.mark.parametrize('check_hermitian', [False, True])
@pytest.mark.parametrize('hide_identity', [False, True])
def test_qsc_r2_public_decomposition_matches_independent_pauli_trace_oracle_s2_6(check_hermitian, hide_identity):
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    if check_hermitian:
        gram = raw @ raw.conj().T
        matrix = gram / np.trace(gram)
    else:
        matrix = raw
    wire_order = ('right', -3)
    single_paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.diag([1, -1]).astype(complex)}
    expected = {}
    for letters in product('IXYZ', repeat=2):
        pauli_matrix = np.kron(single_paulis[letters[0]], single_paulis[letters[1]])
        word = conversion.PauliWord({wire: letter for wire, letter in zip(wire_order, letters) if letter != 'I'})
        expected[word] = np.trace(pauli_matrix @ matrix) / 4
    assert min((abs(coefficient) for coefficient in expected.values())) > 1e-06
    swapped = matrix[np.ix_([0, 2, 1, 3], [0, 2, 1, 3])]
    assert np.linalg.norm(matrix - swapped) > 0.001
    assert np.linalg.norm(matrix.imag) > 0.001
    coefficient_vectors = []
    operands = (matrix, sps.csr_matrix(matrix), sps.csc_matrix(matrix), sps.coo_matrix(matrix))
    for operand in operands:
        for return_sentence in (False, True):
            result = conversion.pauli_decompose(operand, wire_order=wire_order, hide_identity=hide_identity, pauli=return_sentence, check_hermitian=check_hermitian)
            if return_sentence:
                assert isinstance(result, conversion.PauliSentence)
                sentence = result
                reconstructed = result.to_mat(wire_order=wire_order)
            else:
                assert isinstance(result, conversion.LinearCombination)
                sentence = conversion.pauli_sentence(result)
                reconstructed = qp.matrix(result, wire_order=wire_order)
            assert set(sentence) == set(expected)
            actual_vector = np.array([sentence[word] for word in expected])
            np.testing.assert_allclose(actual_vector, [expected[word] for word in expected], rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(reconstructed, matrix, rtol=1e-10, atol=1e-12)
            if check_hermitian:
                np.testing.assert_allclose(actual_vector.imag, 0.0, rtol=0.0, atol=1e-12)
            else:
                assert np.linalg.norm(actual_vector.imag) > 0.001
            coefficient_vectors.append(actual_vector)
    for actual_vector in coefficient_vectors[1:]:
        np.testing.assert_allclose(actual_vector, coefficient_vectors[0], rtol=1e-10, atol=1e-12)
