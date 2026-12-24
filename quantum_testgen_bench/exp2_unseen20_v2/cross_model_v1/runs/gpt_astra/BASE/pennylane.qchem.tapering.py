# === Segment 0 ===
import itertools
import numpy as np
import pennylane as qml
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import expm
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _build_callables, _build_generator, _kernel, _split_pauli_sentence, _taper_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation
ATOL = 1e-09
_PAULI = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.diag([1, -1]).astype(complex)}
_PROBLEMS = {'two_qubit': {'n': 2, 'terms': [('II', 0.23), ('ZI', 0.61), ('IZ', -0.37), ('XX', 0.19), ('YY', -0.11), ('XY', 0.17), ('YX', -0.07), ('ZZ', 0.04)], 'generators': ['ZZ'], 'x_wires': [1], 'discovered': ['ZZ']}, 'three_qubit_one_symmetry': {'n': 3, 'terms': [('III', 0.23), ('ZII', 0.61), ('IIZ', -0.37), ('XIX', 0.19), ('YIY', -0.11), ('XIY', 0.17), ('YIX', -0.07), ('IXI', 0.13), ('IYI', -0.21), ('IZI', 0.09), ('XZX', 0.15), ('ZZI', 0.12)], 'generators': ['ZIZ'], 'x_wires': [2], 'discovered': ['ZIZ']}, 'three_qubit_two_symmetries': {'n': 3, 'terms': [('III', 0.23), ('ZII', 0.61), ('IIZ', -0.37), ('XIX', 0.19), ('YIY', -0.11), ('XIY', 0.17), ('YIX', -0.07), ('IZI', 0.09), ('XZX', 0.15), ('ZZI', 0.12), ('ZIZ', 0.04)], 'generators': ['ZIZ', 'IZI'], 'x_wires': [2, 1], 'discovered': ['IZI', 'ZIZ']}}

def _kron_all(factors):
    result = np.array([1.0], dtype=complex)
    for factor in factors:
        result = np.kron(result, factor)
    return result

def _pauli_matrix(word):
    return _kron_all([_PAULI[letter] for letter in word])

def _word_operator(word):
    constructors = {'X': qml.X, 'Y': qml.Y, 'Z': qml.Z}
    factors = [constructors[letter](wire) for wire, letter in enumerate(word) if letter != 'I']
    if not factors:
        return qml.Identity(wires=list(range(len(word))))
    if len(factors) == 1:
        return factors[0]
    return qml.prod(*factors)

def _hamiltonian(terms):
    return qml.Hamiltonian([coefficient for _, coefficient in terms], [_word_operator(word) for word, _ in terms])

def _dense_hamiltonian(terms):
    dimension = 2 ** len(terms[0][0])
    return sum((coefficient * _pauli_matrix(word) for word, coefficient in terms), np.zeros((dimension, dimension), dtype=complex))

def _reference_clifford(n, generator_words, x_wires):
    result = np.eye(2 ** n, dtype=complex)
    for word, wire in zip(generator_words, x_wires):
        x_word = ''.join(('X' if i == wire else 'I' for i in range(n)))
        result = result @ ((_pauli_matrix(word) + _pauli_matrix(x_word)) / np.sqrt(2))
    return result

def _sector_embedding(n, x_wires, sector):
    """Embed the retained register into the requested joint X eigenspace."""
    kept_wires = [wire for wire in range(n) if wire not in x_wires]
    eigenvalues = dict(zip(x_wires, sector))
    columns = []
    for bits in itertools.product((0, 1), repeat=len(kept_wires)):
        kept_bits = dict(zip(kept_wires, bits))
        factors = []
        for wire in range(n):
            if wire in eigenvalues:
                factors.append(np.array([1, eigenvalues[wire]], dtype=complex) / np.sqrt(2))
            else:
                factors.append(np.eye(2, dtype=complex)[:, kept_bits[wire]])
        columns.append(_kron_all(factors))
    return np.column_stack(columns)

def _problem(name):
    specification = _PROBLEMS[name]
    generators = [_word_operator(word) for word in specification['generators']]
    x_ops = [qml.X(wire) for wire in specification['x_wires']]
    return (specification, _hamiltonian(specification['terms']), generators, x_ops)

def _circuit_matrix(operations, wire_order):
    result = np.eye(2 ** len(wire_order), dtype=complex)
    for operation in operations:
        result = np.asarray(qml.matrix(operation, wire_order=wire_order)) @ result
    return result

def _assert_equal_up_to_global_phase(actual, expected, atol=ATOL):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    overlap = np.vdot(expected, actual) / np.vdot(expected, expected)
    assert_allclose(abs(overlap), 1.0, atol=atol, rtol=0)
    assert_allclose(actual, overlap * expected, atol=atol, rtol=0)
_SECTOR_CASES = [pytest.param(name, sector, id=f'{name}-{sector}') for name, specification in _PROBLEMS.items() for sector in itertools.product((-1, 1), repeat=len(specification['generators']))]

@pytest.mark.parametrize('matrix, expected', [([[1, 0, 1, 1], [0, 1, 1, 0]], [[1, 1, 1, 0], [1, 0, 0, 1]]), ([[0, 1, 0, 1], [0, 0, 1, 1]], [[1, 0, 0, 0], [0, 1, 1, 1]]), ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], []), ([[1, 1]], [[1, 1]])])
def test_kernel_exact_basis_and_complete_binary_nullspace_s0_1(matrix, expected):
    matrix = np.asarray(matrix, dtype=int)
    original = matrix.copy()
    basis = _kernel(matrix)
    expected = np.asarray(expected, dtype=int).reshape(-1, matrix.shape[1])
    assert_array_equal(basis, expected)
    assert_array_equal(matrix, original)
    assert np.issubdtype(basis.dtype, np.integer)
    assert np.all((basis == 0) | (basis == 1))
    assert_array_equal(matrix @ basis.T % 2, np.zeros((matrix.shape[0], len(basis)), dtype=int))
    actual_nullspace = {tuple(vector) for vector in itertools.product((0, 1), repeat=matrix.shape[1]) if np.all(matrix @ np.asarray(vector) % 2 == 0)}
    span = {tuple(np.asarray(coefficients, dtype=int) @ basis % 2) for coefficients in itertools.product((0, 1), repeat=len(basis))}
    assert span == actual_nullspace
    assert len(span) == 2 ** len(basis)

@pytest.mark.parametrize('name', list(_PROBLEMS))
def test_symmetry_generators_are_expected_independent_commuting_involutions_s0_2(name):
    specification, hamiltonian, _, _ = _problem(name)
    n = specification['n']
    h_matrix = _dense_hamiltonian(specification['terms'])
    generators = symmetry_generators(hamiltonian)
    matrices = [np.asarray(qml.matrix(generator, wire_order=list(range(n)))) for generator in generators]
    assert len(matrices) == len(specification['discovered'])
    for actual, word in zip(matrices, specification['discovered']):
        assert_allclose(actual, _pauli_matrix(word), atol=ATOL, rtol=0)
        assert_allclose(actual.conj().T, actual, atol=ATOL, rtol=0)
        assert_allclose(actual @ actual, np.eye(2 ** n), atol=ATOL, rtol=0)
        assert_allclose(actual @ h_matrix, h_matrix @ actual, atol=ATOL, rtol=0)
    for first, second in itertools.combinations(matrices, 2):
        assert_allclose(first @ second, second @ first, atol=ATOL, rtol=0)
    products = []
    for exponents in itertools.product((0, 1), repeat=len(matrices)):
        value = np.eye(2 ** n, dtype=complex)
        for exponent, matrix in zip(exponents, matrices):
            if exponent:
                value = value @ matrix
        products.append(value)
    gram = np.array([[np.trace(a.conj().T @ b) / 2 ** n for b in products] for a in products])
    assert_allclose(gram, np.eye(len(products)), atol=ATOL, rtol=0)

@pytest.mark.parametrize('letter', ['X', 'Y', 'Z'])
def test_symmetry_generators_handle_each_single_qubit_pauli_s0_3(letter):
    generators = symmetry_generators(0.73 * _word_operator(letter))
    assert len(generators) == 1
    assert_allclose(qml.matrix(generators[0], wire_order=[0]), _PAULI[letter], atol=ATOL, rtol=0)

def test_symmetry_generators_return_empty_for_trivial_pauli_centralizer_s0_4():
    hamiltonian = qml.Hamiltonian([0.31, -0.27, 0.43], [qml.X(0), qml.Y(0), qml.Z(0)])
    assert symmetry_generators(hamiltonian) == []

@pytest.mark.parametrize('words, expected_wires', [(['ZIZ', 'IZI'], [2, 1]), (['ZZI', 'IZZ'], [0, 2]), (['ZZZ'], [2])])
def test_paulix_ops_select_highest_available_wire_with_correct_commutation_s0_5(words, expected_wires):
    n = len(words[0])
    generators = [_word_operator(word) for word in words]
    x_ops = paulix_ops(generators, n)
    assert [list(operation.wires) for operation in x_ops] == [[wire] for wire in expected_wires]
    for index, operation in enumerate(x_ops):
        x_matrix = qml.matrix(operation, wire_order=list(range(n)))
        expected_word = ''.join(('X' if wire == expected_wires[index] else 'I' for wire in range(n)))
        assert_allclose(x_matrix, _pauli_matrix(expected_word), atol=ATOL, rtol=0)
        for other_index, word in enumerate(words):
            generator_matrix = _pauli_matrix(word)
            sign = -1 if index == other_index else 1
            assert_allclose(x_matrix @ generator_matrix, sign * generator_matrix @ x_matrix, atol=ATOL, rtol=0)

def test_paulix_ops_return_no_candidate_for_an_x_only_generator_s0_6():
    assert paulix_ops([qml.X(0)], num_qubits=1) == []

@pytest.mark.parametrize('name', list(_PROBLEMS))
def test_clifford_matches_explicit_formula_and_exchanges_generators_with_x_s0_7(name):
    specification, _, generators, x_ops = _problem(name)
    n = specification['n']
    wire_order = list(range(n))
    actual = np.asarray(qml.matrix(clifford(generators, x_ops), wire_order=wire_order))
    expected = _reference_clifford(n, specification['generators'], specification['x_wires'])
    assert_allclose(actual, expected, atol=ATOL, rtol=0)
    assert_allclose(actual.conj().T @ actual, np.eye(2 ** n), atol=ATOL, rtol=0)
    assert_allclose(actual @ actual, np.eye(2 ** n), atol=ATOL, rtol=0)
    for generator, x_op in zip(generators, x_ops):
        g_matrix = qml.matrix(generator, wire_order=wire_order)
        x_matrix = qml.matrix(x_op, wire_order=wire_order)
        assert_allclose(actual @ g_matrix @ actual, x_matrix, atol=ATOL, rtol=0)
        assert_allclose(actual @ x_matrix @ actual, g_matrix, atol=ATOL, rtol=0)

@pytest.mark.parametrize('max_size', [1, 2, 3, 5, 20])
def test_split_pauli_sentence_preserves_order_coefficients_and_input_s0_8(max_size):
    sentence = PauliSentence({PauliWord({}): 0.2, PauliWord({0: 'X'}): -0.3j, PauliWord({1: 'Y'}): 0.7 + 0.1j, PauliWord({0: 'Z', 1: 'X'}): -0.4, PauliWord({0: 'Z', 1: 'Z'}): 0.9})
    original = list(sentence.items())
    chunks = list(_split_pauli_sentence(sentence, max_size=max_size))
    assert [len(chunk) for chunk in chunks] == [min(max_size, len(sentence) - start) for start in range(0, len(sentence), max_size)]
    assert [item for chunk in chunks for item in chunk.items()] == original
    assert list(sentence.items()) == original
    first_word = next(iter(chunks[0]))
    chunks[0][first_word] = 123.0
    assert list(sentence.items()) == original

def test_split_pauli_sentence_empty_input_and_zero_chunk_size_s0_9():
    assert list(_split_pauli_sentence(PauliSentence({}), max_size=2)) == []
    with pytest.raises(ValueError):
        list(_split_pauli_sentence(PauliSentence({PauliWord({0: 'X'}): 1.0}), max_size=0))

@pytest.mark.parametrize('name, sector', _SECTOR_CASES)
def test_taper_equals_independent_sector_projection_and_preserves_dynamics_s0_10(name, sector):
    specification, hamiltonian, generators, x_ops = _problem(name)
    n = specification['n']
    original_sentence = dict(pauli_sentence(hamiltonian))
    retained_wires = list(range(n - len(x_ops)))
    result = taper(hamiltonian, generators, x_ops, sector)
    actual = np.asarray(qml.matrix(result, wire_order=retained_wires))
    clifford_matrix = _reference_clifford(n, specification['generators'], specification['x_wires'])
    embedding = clifford_matrix @ _sector_embedding(n, specification['x_wires'], sector)
    h_matrix = _dense_hamiltonian(specification['terms'])
    expected = embedding.conj().T @ h_matrix @ embedding
    assert set(result.wires) == set(retained_wires)
    assert dict(pauli_sentence(hamiltonian)) == original_sentence
    assert_allclose(actual, expected, atol=ATOL, rtol=0)
    assert_allclose(actual.conj().T, actual, atol=ATOL, rtol=0)
    assert_allclose(embedding.conj().T @ embedding, np.eye(actual.shape[0]), atol=ATOL, rtol=0)
    assert_allclose(h_matrix @ embedding, embedding @ actual, atol=ATOL, rtol=0)
    rng = np.random.default_rng(42)
    state = rng.normal(size=actual.shape[0]) + 1j * rng.normal(size=actual.shape[0])
    state /= np.linalg.norm(state)
    full_state = embedding @ state
    assert_allclose(np.vdot(full_state, full_state), 1.0, atol=ATOL, rtol=0)
    assert_allclose(np.vdot(state, actual @ state), np.vdot(full_state, h_matrix @ full_state), atol=ATOL, rtol=0)
    assert_allclose(expm(-0.23j * h_matrix) @ full_state, embedding @ (expm(-0.23j * actual) @ state), atol=ATOL, rtol=0)
    for generator, eigenvalue in zip(generators, sector):
        assert_allclose(qml.matrix(generator, wire_order=list(range(n))) @ full_state, eigenvalue * full_state, atol=ATOL, rtol=0)

@pytest.mark.parametrize('name', list(_PROBLEMS))
def test_all_tapered_sectors_reconstruct_full_spectrum_and_trace_s0_11(name):
    specification, hamiltonian, generators, x_ops = _problem(name)
    reduced_wire_order = list(range(specification['n'] - len(x_ops)))
    eigenvalues = []
    trace_sum = 0j
    for sector in itertools.product((-1, 1), repeat=len(generators)):
        reduced = qml.matrix(taper(hamiltonian, generators, x_ops, sector), wire_order=reduced_wire_order)
        eigenvalues.extend(np.linalg.eigvalsh(reduced))
        trace_sum += np.trace(reduced)
    full_matrix = _dense_hamiltonian(specification['terms'])
    assert_allclose(np.sort(eigenvalues), np.linalg.eigvalsh(full_matrix), atol=ATOL, rtol=0)
    assert_allclose(trace_sum, np.trace(full_matrix), atol=ATOL, rtol=0)

def test_taper_chunking_matches_dense_projection_without_mutating_sentence_s0_12(monkeypatch):
    specification, hamiltonian, generators, x_ops = _problem('three_qubit_two_symmetries')
    sentence = pauli_sentence(hamiltonian)
    original = dict(sentence)
    monkeypatch.setattr('pennylane.qchem.tapering.PAULI_SENTENCE_MEMORY_SPLITTING_SIZE', 1)
    result = _taper_pauli_sentence(sentence, generators, x_ops, [-1, 1])
    embedding = _reference_clifford(3, specification['generators'], specification['x_wires']) @ _sector_embedding(3, specification['x_wires'], [-1, 1])
    expected = embedding.conj().T @ _dense_hamiltonian(specification['terms']) @ embedding
    assert_allclose(qml.matrix(result, wire_order=[0]), expected, atol=ATOL, rtol=0)
    assert dict(sentence) == original

@pytest.mark.parametrize('imaginary_part, expected_imaginary_part', [(1e-10, 0.0), (0.2, 0.2)])
def test_taper_discards_only_numerically_negligible_imaginary_coefficients_s0_13(imaginary_part, expected_imaginary_part):
    hamiltonian = qml.Hamiltonian([0.7 + 1j * imaginary_part, 0.2], [qml.Z(0), qml.Z(1)])
    result = taper(hamiltonian, [qml.Z(0) @ qml.Z(1)], [qml.X(1)], [-1])
    expected = (0.5 + 1j * expected_imaginary_part) * _PAULI['Z']
    assert_allclose(qml.matrix(result, wire_order=[0]), expected, atol=1e-12, rtol=0)
    coefficients = np.asarray(list(pauli_sentence(result).values()), dtype=complex)
    if expected_imaginary_part == 0:
        assert_array_equal(coefficients.imag, np.zeros(len(coefficients)))
    else:
        assert np.max(np.abs(coefficients.imag)) > 0.1

@pytest.mark.parametrize('case', ['unused_wire', 'constant', 'zero'])
def test_taper_retains_all_surviving_wires_after_cancellation_s0_14(case):
    if case == 'unused_wire':
        terms = [('ZII', 1.0), ('IZI', 1.0), ('IZZ', 1.0)]
        expected = _pauli_matrix('ZI')
    else:
        terms = [('ZII', 1.0), ('ZIZ', 1.0), ('IZI', 1.0), ('IZZ', 1.0)]
        if case == 'constant':
            terms.append(('IIZ', 0.25))
        expected = (-0.25 if case == 'constant' else 0.0) * np.eye(4)
    result = taper(_hamiltonian(terms), [qml.Z(2)], [qml.X(2)], [-1])
    assert set(result.wires) == {0, 1}
    assert_allclose(qml.matrix(result, wire_order=[0, 1]), expected, atol=ATOL, rtol=0)

@pytest.mark.parametrize('electrons, expected', [(1, [-1, 1]), (2, [-1, -1]), (3, [1, -1])])
def test_optimal_sector_matches_hartree_fock_generator_eigenvalues_s0_15(electrons, expected):
    _, hamiltonian, generators, _ = _problem('three_qubit_two_symmetries')
    result = optimal_sector(hamiltonian, generators, electrons)
    assert result == expected
    bits = [int(wire < electrons) for wire in range(3)]
    state = _kron_all([np.eye(2)[:, bit] for bit in bits])
    for generator, eigenvalue in zip(generators, result):
        assert_allclose(qml.matrix(generator, wire_order=[0, 1, 2]) @ state, eigenvalue * state, atol=ATOL, rtol=0)

@pytest.mark.parametrize('electrons', [-2, 0, 4])
def test_optimal_sector_rejects_invalid_electron_counts_s0_16(electrons):
    _, hamiltonian, generators, _ = _problem('three_qubit_two_symmetries')
    message = 'greater than zero' if electrons <= 0 else 'cannot be smaller'
    with pytest.raises(ValueError, match=message):
        optimal_sector(hamiltonian, generators, electrons)

def test_optimal_sector_with_no_generators_has_no_sector_labels_s0_17():
    assert optimal_sector(qml.Z(0), [], active_electrons=1) == []

@pytest.mark.parametrize('electrons', [0, 1, 2, 3])
@pytest.mark.parametrize('removed_wire', [0, 2])
def test_taper_hf_matches_projected_normalized_computational_state_s0_18(electrons, removed_wire):
    generators = [_word_operator('ZZZ')]
    x_ops = [qml.X(removed_wire)]
    sector = [(-1) ** electrons]
    original_bits = np.array([int(wire < electrons) for wire in range(3)])
    expected_bits = np.delete(original_bits, removed_wire)
    result = taper_hf(generators, x_ops, sector, electrons, num_wires=3)
    assert_array_equal(result, expected_bits)
    assert np.issubdtype(result.dtype, np.integer)
    assert np.all((result == 0) | (result == 1))
    full_state = _kron_all([np.eye(2)[:, bit] for bit in original_bits])
    expected_state = _kron_all([np.eye(2)[:, bit] for bit in expected_bits])
    embedding = _reference_clifford(3, ['ZZZ'], [removed_wire]) @ _sector_embedding(3, [removed_wire], sector)
    reduced_state = embedding.conj().T @ full_state
    assert_allclose(np.vdot(reduced_state, reduced_state), 1.0, atol=ATOL, rtol=0)
    _assert_equal_up_to_global_phase(reduced_state, expected_state)

@pytest.mark.parametrize('electrons', [1, 2, 3])
def test_taper_hf_handles_multiple_symmetries_s0_19(electrons):
    _, _, generators, x_ops = _problem('three_qubit_two_symmetries')
    bits = np.array([int(wire < electrons) for wire in range(3)])
    sector = [(-1) ** int(bits[0] + bits[2]), (-1) ** int(bits[1])]
    result = taper_hf(generators, x_ops, sector, electrons, num_wires=3)
    assert_array_equal(result, np.array([1], dtype=int))

def test_build_callables_leaves_instantiated_inputs_unchanged_s0_20():
    operation = qml.RX(0.37, wires=0)
    generator = -0.5 * qml.X(0)
    built_operation, built_generator = _build_callables(operation, op_gen=generator)
    assert built_operation is operation
    assert built_generator is generator
    assert_allclose(qml.matrix(built_operation), expm(-0.5j * 0.37 * _PAULI['X']), atol=ATOL, rtol=0)
    assert_allclose(qml.matrix(built_generator), -0.5 * _PAULI['X'], atol=ATOL)

def test_build_callables_instantiates_operation_and_generator_s0_21():

    def generator(wires):
        return -0.5 * qml.X(wires=wires)
    operation, built_generator = _build_callables(qml.RX, op_wires=[1], op_gen=generator)
    assert list(operation.wires) == [1]
    assert_array_equal(operation.parameters, [1.0])
    assert_allclose(qml.matrix(operation), expm(-0.5j * _PAULI['X']), atol=ATOL)
    assert_allclose(qml.matrix(built_generator), -0.5 * _PAULI['X'], atol=ATOL)

def test_build_callables_supplies_every_parameter_and_handles_parameterless_gates_s0_22():
    operation, generator = _build_callables(qml.Rot, op_wires=[0])
    rz = expm(-0.5j * _PAULI['Z'])
    ry = expm(-0.5j * _PAULI['Y'])
    assert_array_equal(operation.parameters, [1.0, 1.0, 1.0])
    assert_allclose(qml.matrix(operation), rz @ ry @ rz, atol=ATOL, rtol=0)
    assert generator is None
    operation, generator = _build_callables(qml.CNOT, op_wires=[0, 1])
    expected = 0.5 * (_pauli_matrix('II') + _pauli_matrix('ZI') + _pauli_matrix('IX') - _pauli_matrix('ZX'))
    assert operation.parameters == []
    assert_allclose(qml.matrix(operation, wire_order=[0, 1]), expected, atol=ATOL, rtol=0)
    assert generator is None

@pytest.mark.parametrize('callable_operation', [False, True])
def test_build_callables_requires_wires_for_either_callable_s0_23(callable_operation):
    operation = qml.RX if callable_operation else qml.RX(0.37, wires=0)
    generator = None if callable_operation else lambda wires: -0.5 * qml.X(wires=wires)
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(operation, op_gen=generator)

def test_build_callables_rejects_generator_with_additional_required_argument_s0_24():

    def invalid_generator(angle, wires):
        return angle * qml.Z(wires=wires)
    with pytest.raises(TypeError, match='only required keyword argument'):
        _build_callables(qml.RZ, op_wires=[0], op_gen=invalid_generator)

@pytest.mark.parametrize('constructor, letter', [(qml.RX, 'X'), (qml.RY, 'Y'), (qml.RZ, 'Z')])
def test_build_generator_for_rotations_has_correct_sign_and_scale_s0_25(constructor, letter):
    angle = 0.37
    operation = constructor(angle, wires=0)
    generator = _build_generator(operation, wire_order=[0])
    matrix = generator.to_mat(wire_order=[0])
    assert_allclose(matrix, -0.5 * _PAULI[letter], atol=ATOL, rtol=0)
    assert_allclose(expm(1j * angle * matrix), qml.matrix(operation), atol=ATOL, rtol=0)

@pytest.mark.parametrize('name', ['X', 'H', 'CNOT'])
def test_build_generator_for_parameterless_involutions_removes_global_phase_s0_26(name):
    if name == 'X':
        operation = qml.X(0)
        wire_order = [0]
        expected = np.pi / 2 * _PAULI['X']
    elif name == 'H':
        operation = qml.Hadamard(0)
        wire_order = [0]
        expected = np.pi / (2 * np.sqrt(2)) * (_PAULI['X'] + _PAULI['Z'])
    else:
        operation = qml.CNOT(wires=[0, 1])
        wire_order = [0, 1]
        expected = np.pi / 4 * (_pauli_matrix('ZI') + _pauli_matrix('IX') - _pauli_matrix('ZX'))
    generator = _build_generator(operation, wire_order=wire_order)
    matrix = generator.to_mat(wire_order=wire_order)
    assert PauliWord({}) not in generator
    assert_allclose(matrix, expected, atol=ATOL, rtol=0)
    assert_allclose(np.trace(matrix), 0.0, atol=ATOL, rtol=0)
    _assert_equal_up_to_global_phase(expm(1j * matrix), qml.matrix(operation, wire_order=wire_order))

@pytest.mark.parametrize('representation', ['sum', 'hamiltonian', 'sentence'])
def test_build_generator_accepts_equivalent_supplied_generators_up_to_global_phase_s0_27(representation):
    operation = qml.RX(0.37, wires=0)
    if representation == 'sum':
        supplied = -0.5 * qml.X(0) + 0.17 * qml.Identity(0)
    elif representation == 'hamiltonian':
        supplied = qml.Hamiltonian([-0.5, 0.17], [qml.X(0), qml.Identity(0)])
    else:
        supplied = PauliSentence({PauliWord({0: 'X'}): -0.5, PauliWord({}): 0.17})
    generator = _build_generator(operation, wire_order=[0], op_gen=supplied)
    expected = -0.5 * _PAULI['X'] + 0.17 * _PAULI['I']
    assert_allclose(generator.to_mat(wire_order=[0]), expected, atol=ATOL, rtol=0)
    _assert_equal_up_to_global_phase(expm(0.37j * expected), qml.matrix(operation))

@pytest.mark.parametrize('invalid', [0.5, np.eye(2), 'not an operator'])
def test_build_generator_rejects_invalid_generator_types_s0_28(invalid):
    with pytest.raises(ValueError, match='needs to be a valid operator'):
        _build_generator(qml.RX(0.37, wires=0), [0], op_gen=invalid)

def test_build_generator_rejects_incorrect_generator_s0_29():
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(qml.RX(0.37, wires=0), [0], op_gen=0.5 * qml.X(0))

def test_build_generator_reports_undefined_generator_s0_30():
    with pytest.raises(NotImplementedError, match='please provide it'):
        _build_generator(qml.Rot(0.2, 0.3, 0.4, wires=0), [0])

@pytest.mark.parametrize('wire', [0, 1])
def test_taper_operation_parameterless_gate_is_correct_up_to_global_phase_s0_31(wire):
    operations = taper_operation(qml.Z(wire), [qml.Z(0) @ qml.Z(1)], [qml.X(1)], [-1], wire_order=[0, 1])
    expected = _PAULI['Z'] if wire == 0 else -_PAULI['Z']
    assert len(operations) == 1
    _assert_equal_up_to_global_phase(_circuit_matrix(operations, [0]), expected)

def test_taper_operation_callable_reuses_generator_for_distinct_parameters_s0_32():

    def generator(wires):
        return -0.5 * qml.Z(wires=wires)
    tapered_rz = taper_operation(qml.RZ, [qml.Z(0) @ qml.Z(1)], [qml.X(1)], [-1], wire_order=[0, 1], op_wires=[1], op_gen=generator)
    for angle in [0.0, 0.23, -0.61]:
        operations = tapered_rz(angle)
        assert len(operations) == 1
        assert_allclose(_circuit_matrix(operations, [0]), expm(0.5j * angle * _PAULI['Z']), atol=ATOL, rtol=0)

def test_taper_operation_replaces_original_gate_in_active_queue_s0_33():
    generators = [qml.Z(0) @ qml.Z(1)]
    x_ops = [qml.X(1)]
    angle = 0.37
    with qml.queuing.AnnotatedQueue() as queue:
        original = qml.IsingXX(angle, wires=[0, 1])
        result = taper_operation(original, generators, x_ops, [-1], wire_order=[0, 1])
    tape = qml.tape.QuantumScript.from_queue(queue)
    assert result is None
    assert len(tape.operations) == 1
    assert all((operation is not original for operation in tape.operations))
    assert list(tape.operations[0].wires) == [0]
    assert_allclose(_circuit_matrix(tape.operations, [0]), expm(0.5j * angle * _PAULI['X']), atol=ATOL, rtol=0)

def test_taper_operation_removes_noncommuting_gate_from_active_queue_s0_34():
    generators = [qml.Z(0) @ qml.Z(1)]
    x_ops = [qml.X(1)]
    with qml.queuing.AnnotatedQueue() as queue:
        operation = qml.RX(0.37, wires=0)
        result = taper_operation(operation, generators, x_ops, [1], wire_order=[0, 1])
    tape = qml.tape.QuantumScript.from_queue(queue)
    assert result is None
    assert tape.operations == []
    assert_array_equal(_circuit_matrix(tape.operations, [0]), np.eye(2))

def test_taper_operation_callable_queues_only_requested_parameter_values_s0_35():
    tapered_rz = taper_operation(qml.RZ, [qml.Z(0) @ qml.Z(1)], [qml.X(1)], [-1], wire_order=[0, 1], op_wires=[1])
    with qml.queuing.AnnotatedQueue() as queue:
        first = tapered_rz(0.13)
        second = tapered_rz(-0.29)
    operations = qml.tape.QuantumScript.from_queue(queue).operations
    assert first is None
    assert second is None
    assert len(operations) == 2
    assert_allclose(qml.matrix(operations[0], wire_order=[0]), expm(0.5j * 0.13 * _PAULI['Z']), atol=ATOL, rtol=0)
    assert_allclose(qml.matrix(operations[1], wire_order=[0]), expm(-0.5j * 0.29 * _PAULI['Z']), atol=ATOL, rtol=0)
    assert_allclose(_circuit_matrix(operations, [0]), expm(0.5j * (0.13 - 0.29) * _PAULI['Z']), atol=ATOL, rtol=0)

def test_taper_preserves_autograd_coefficient_derivatives_s0_36():
    from pennylane import numpy as pnp
    generators = [qml.Z(0) @ qml.Z(1)]
    x_ops = [qml.X(1)]
    observables = [qml.Z(0), qml.Z(1), qml.X(0) @ qml.X(1)]
    state = np.array([np.sqrt(0.3), np.sqrt(0.7) * np.exp(0.43j)])

    def energy(parameter):
        coefficients = qml.math.stack([parameter, parameter ** 2, 0.3 * parameter])
        hamiltonian = qml.Hamiltonian(coefficients, observables)
        reduced = taper(hamiltonian, generators, x_ops, [-1])
        matrix = qml.matrix(reduced, wire_order=[0])
        return qml.math.real(qml.math.dot(np.conj(state), qml.math.dot(matrix, state)))
    parameter = pnp.array(0.37, requires_grad=True)
    z_expectation = -0.4
    x_expectation = 2 * np.sqrt(0.21) * np.cos(0.43)
    expected_energy = (0.37 - 0.37 ** 2) * z_expectation - 0.3 * 0.37 * x_expectation
    expected_gradient = (1 - 2 * 0.37) * z_expectation - 0.3 * x_expectation
    assert_allclose(energy(parameter), expected_energy, atol=ATOL, rtol=0)
    assert_allclose(qml.grad(energy)(parameter), expected_gradient, atol=ATOL, rtol=0)

# === Segment 1 ===
import numpy as np
import pennylane as qml
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm
from scipy.sparse import issparse
from pennylane.qchem.tapering import _build_generator, taper_operation
ATOL = 1e-09

def test_build_generator_retains_identity_component_for_parametrized_gate_s1_1():
    angle = 0.37
    operation = qml.PhaseShift(angle, wires=0)
    explicit_generator = qml.Hamiltonian([0.5, -0.5], [qml.Identity(0), qml.Z(0)])
    generator = _build_generator(operation, wire_order=[0], op_gen=explicit_generator)
    generator_matrix = generator.to_mat(wire_order=[0])
    assert_allclose(generator_matrix, np.diag([0.0, 1.0]), atol=ATOL, rtol=0)
    generated_unitary = expm(1j * angle * generator_matrix)
    assert_allclose(generated_unitary, np.diag([1.0, np.exp(1j * angle)]), atol=ATOL, rtol=0)
    assert_allclose(generated_unitary, qml.matrix(operation, wire_order=[0]), atol=ATOL, rtol=0)

@pytest.mark.parametrize('sector', [-1, 1])
@pytest.mark.parametrize('kind', ['rz_kept', 'rz_removed', 'xx', 'yy', 'zz', 'phase'])
def test_taper_operation_matches_exact_projected_unitary_s1_2(kind, sector):
    angle = 0.37
    identity = np.eye(2, dtype=complex)
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_z = np.diag([1.0, -1.0]).astype(complex)
    generators = [qml.Z(0) @ qml.Z(1)]
    x_ops = [qml.X(1)]
    generator_kwargs = {}
    if kind == 'rz_kept':
        operation = qml.RZ(angle, wires=0)
        expected = expm(-0.5j * angle * pauli_z)
    elif kind == 'rz_removed':
        operation = qml.RZ(angle, wires=1)
        expected = expm(-0.5j * angle * sector * pauli_z)
    elif kind == 'xx':
        operation = qml.IsingXX(angle, wires=[0, 1])
        expected = expm(-0.5j * angle * sector * pauli_x)
    elif kind == 'yy':
        operation = qml.IsingYY(angle, wires=[0, 1])
        expected = expm(0.5j * angle * pauli_x)
    elif kind == 'zz':
        operation = qml.IsingZZ(angle, wires=[0, 1])
        expected = np.exp(-0.5j * angle * sector) * identity
    else:
        operation = qml.PhaseShift(angle, wires=0)
        generator_kwargs['op_gen'] = qml.Hamiltonian([0.5, -0.5], [qml.Identity(0), qml.Z(0)])
        expected = np.diag([1.0, np.exp(1j * angle)])
    operations = taper_operation(operation, generators, x_ops, [sector], wire_order=[0, 1], **generator_kwargs)
    assert len(operations) >= 1
    assert all((set(op.wires).issubset({0}) for op in operations))
    actual = identity.copy()
    for op in operations:
        matrix = qml.matrix(op, wire_order=[0])
        if issparse(matrix):
            matrix = matrix.toarray()
        matrix = np.asarray(matrix, dtype=complex)
        if matrix.ndim == 0:
            assert len(op.wires) == 0
            matrix = matrix.item() * identity
        assert matrix.shape == (2, 2)
        assert_allclose(matrix.conj().T @ matrix, identity, atol=ATOL, rtol=0)
        actual = matrix @ actual
    reference_clifford = (np.kron(identity, pauli_x) + np.kron(pauli_z, pauli_z)) / np.sqrt(2)
    sector_state = np.array([1.0, sector], dtype=complex) / np.sqrt(2)
    sector_embedding = np.kron(identity, sector_state[:, None])
    embedding = reference_clifford @ sector_embedding
    assert_allclose(embedding.conj().T @ embedding, identity, atol=ATOL, rtol=0)
    projected = embedding.conj().T @ qml.matrix(operation, wire_order=[0, 1]) @ embedding
    assert_allclose(projected, expected, atol=ATOL, rtol=0)
    assert_allclose(actual, expected, atol=ATOL, rtol=0)
    assert_allclose(actual, projected, atol=ATOL, rtol=0)
    assert_allclose(actual.conj().T @ actual, identity, atol=ATOL, rtol=0)
