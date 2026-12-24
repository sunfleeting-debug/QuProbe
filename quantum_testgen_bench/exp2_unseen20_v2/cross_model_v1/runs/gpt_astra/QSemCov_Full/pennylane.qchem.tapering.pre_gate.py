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

# === Segment 2 ===
import importlib
import itertools
import numpy as np
import pennylane as qml
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import expm
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _build_callables, _build_generator, _kernel, _split_pauli_sentence, _taper_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation
_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.diag([1, -1]).astype(complex)
_PAULIS = {'I': _I, 'X': _X, 'Y': _Y, 'Z': _Z}

@pytest.mark.parametrize('matrix', [np.array([[1, 0, 1, 1], [0, 1, 1, 0]], dtype=int), np.array([[0, 1, 0, 1, 1], [0, 0, 1, 0, 1]], dtype=int), np.eye(3, dtype=int)])
def test_qsc_r1_kernel_matches_exhaustive_binary_nullspace_s2_1(matrix):
    original = matrix.copy()
    basis = _kernel(matrix)
    nullity = matrix.shape[1] - matrix.shape[0]
    assert basis.shape == (nullity, matrix.shape[1])
    assert np.all((basis == 0) | (basis == 1))
    assert_array_equal(matrix @ basis.T % 2, np.zeros((matrix.shape[0], nullity)))
    assert_array_equal(matrix, original)
    expected = {bits for bits in itertools.product((0, 1), repeat=matrix.shape[1]) if not np.any(matrix @ np.asarray(bits, dtype=int) % 2)}
    actual = {tuple(np.asarray(bits, dtype=int) @ basis % 2) for bits in itertools.product((0, 1), repeat=nullity)}
    assert actual == expected
    assert len(actual) == 2 ** nullity

@pytest.mark.parametrize('observable, expected', [(qml.X, _X), (qml.Y, _Y), (qml.Z, _Z)], ids=['X', 'Y', 'Z'])
def test_qsc_r1_single_qubit_symmetry_has_exact_pauli_semantics_s2_2(observable, expected):
    hamiltonian = qml.Hamiltonian([0.23, 0.67], [qml.Identity(0), observable(0)])
    generators = symmetry_generators(hamiltonian)
    assert len(generators) == 1
    actual = qml.matrix(generators[0], wire_order=[0])
    assert_allclose(actual, expected, rtol=1e-07, atol=1e-09)
    assert_allclose(actual @ actual, _I, atol=1e-09)
    assert_allclose(np.trace(actual), 0.0, atol=1e-09)
    h_ref = 0.23 * _I + 0.67 * expected
    assert_allclose(actual @ h_ref - h_ref @ actual, 0.0, atol=1e-09)

@pytest.mark.parametrize('chunk_size', [1, 3])
def test_qsc_r1_complex_parity_hamiltonian_taper_matches_sector_projection_s2_3(monkeypatch, chunk_size):
    module = importlib.import_module('pennylane.qchem.tapering')
    monkeypatch.setattr(module, 'PAULI_SENTENCE_MEMORY_SPLITTING_SIZE', chunk_size)
    coefficients = [0.23, 0.43, -0.31, 0.57, 0.37, -0.19, 0.11]
    labels = ['II', 'ZI', 'IZ', 'XX', 'XY', 'YX', 'YY']
    operators = [qml.Identity(wires=[0, 1]), qml.Z(0), qml.Z(1), qml.X(0) @ qml.X(1), qml.X(0) @ qml.Y(1), qml.Y(0) @ qml.X(1), qml.Y(0) @ qml.Y(1)]
    hamiltonian = qml.Hamiltonian(coefficients, operators)
    h_ref = sum((coefficient * np.kron(_PAULIS[label[0]], _PAULIS[label[1]]) for coefficient, label in zip(coefficients, labels)), np.zeros((4, 4), dtype=complex))
    assert_allclose(qml.matrix(hamiltonian, wire_order=[0, 1]), h_ref, atol=1e-09)
    assert np.max(np.abs(h_ref.imag)) > 0.1
    generators = symmetry_generators(hamiltonian)
    assert len(generators) == 1
    symmetry = np.kron(_Z, _Z)
    assert_allclose(qml.matrix(generators[0], wire_order=[0, 1]), symmetry, atol=1e-09)
    for label in labels:
        term = np.kron(_PAULIS[label[0]], _PAULIS[label[1]])
        assert_allclose(symmetry @ term, term @ symmetry, atol=1e-09)
    x_ops = paulix_ops(generators, 2)
    assert len(x_ops) == 1
    assert list(x_ops[0].wires) == [1]
    c_ref = (np.kron(_I, _X) + symmetry) / np.sqrt(2)
    assert_allclose(qml.matrix(clifford(generators, x_ops), wire_order=[0, 1]), c_ref, atol=1e-09)
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    sector_eigenvalues = []
    for sector in (-1, 1):
        x_eigenstate = np.array([1.0, sector]) / np.sqrt(2)
        embedding = np.kron(_I, x_eigenstate[:, None])
        isometry = c_ref @ embedding
        expected = isometry.conj().T @ h_ref @ isometry
        public_result = taper(hamiltonian, generators, x_ops, [sector])
        private_result = _taper_pauli_sentence(pauli_sentence(hamiltonian), generators, x_ops, [sector])
        actual = qml.matrix(public_result, wire_order=[0])
        assert_allclose(actual, expected, rtol=1e-07, atol=1e-09)
        assert_allclose(qml.matrix(private_result, wire_order=[0]), expected, atol=1e-09)
        assert_allclose(actual, actual.conj().T, atol=1e-09)
        assert np.max(np.abs(actual.imag)) > 0.1
        assert_allclose(isometry.conj().T @ isometry, _I, atol=1e-09)
        assert_allclose(symmetry @ isometry, sector * isometry, atol=1e-09)
        embedded_rho = isometry @ rho @ isometry.conj().T
        assert_allclose(np.trace(actual @ rho), np.trace(h_ref @ embedded_rho), rtol=1e-07, atol=1e-09)
        sector_eigenvalues.extend(np.linalg.eigvalsh(actual))
    assert_allclose(np.sort(sector_eigenvalues), np.linalg.eigvalsh(h_ref), atol=1e-09)

@pytest.mark.parametrize('complex_generators', [False, True])
def test_qsc_r1_paulix_selection_and_clifford_intertwine_multiple_symmetries_s2_4(complex_generators):
    if complex_generators:
        generators = [qml.Y(0) @ qml.Z(2), qml.Y(1)]
        g_matrices = [np.kron(np.kron(_Y, _I), _Z), np.kron(np.kron(_I, _Y), _I)]
    else:
        generators = [qml.Z(0) @ qml.Z(2), qml.Z(1)]
        g_matrices = [np.kron(np.kron(_Z, _I), _Z), np.kron(np.kron(_I, _Z), _I)]
    x_ops = paulix_ops(generators, 3)
    assert [list(op.wires) for op in x_ops] == [[2], [1]]
    x_matrices = [np.kron(np.kron(_I, _I), _X), np.kron(np.kron(_I, _X), _I)]
    for index, op in enumerate(x_ops):
        actual = qml.matrix(op, wire_order=[0, 1, 2])
        assert_allclose(actual, x_matrices[index], atol=1e-09)
        for other_index, generator in enumerate(g_matrices):
            sign = -1 if index == other_index else 1
            assert_allclose(actual @ generator, sign * generator @ actual, atol=1e-09)
    expected = (x_matrices[0] + g_matrices[0]) @ (x_matrices[1] + g_matrices[1]) / 2
    actual = qml.matrix(clifford(generators, x_ops), wire_order=[0, 1, 2])
    assert_allclose(actual, expected, atol=1e-09)
    assert_allclose(actual.conj().T @ actual, np.eye(8), atol=1e-09)
    assert_allclose(actual, actual.conj().T, atol=1e-09)
    for generator, x_matrix in zip(g_matrices, x_matrices):
        assert_allclose(actual @ generator @ actual.conj().T, x_matrix, atol=1e-09)
    if complex_generators:
        assert np.max(np.abs(actual.imag)) > 0.1

@pytest.mark.parametrize('max_size', [1, 3, 8, 20])
def test_qsc_r1_split_pauli_sentence_preserves_complex_coefficients_and_order_s2_5(max_size):
    labels = list(itertools.product('IXYZ', repeat=2))
    coefficients = [0.17 * (index + 1) + 1j * (-0.11 + 0.07 * index) for index in range(len(labels))]
    sentence = PauliSentence({PauliWord({0: first, 1: second}): coefficient for (first, second), coefficient in zip(labels, coefficients)})
    original_items = list(sentence.items())
    chunks = list(_split_pauli_sentence(sentence, max_size=max_size))
    assert [len(chunk) for chunk in chunks] == [min(max_size, len(sentence) - start) for start in range(0, len(sentence), max_size)]
    assert [item for chunk in chunks for item in chunk.items()] == original_items
    assert list(sentence.items()) == original_items
    expected = sum((coefficient * np.kron(_PAULIS[first], _PAULIS[second]) for (first, second), coefficient in zip(labels, coefficients)), np.zeros((4, 4), dtype=complex))
    actual = sum((chunk.to_mat(wire_order=[0, 1]) for chunk in chunks), np.zeros((4, 4), dtype=complex))
    assert_allclose(actual.real, expected.real, atol=1e-09)
    assert_allclose(actual.imag, expected.imag, atol=1e-09)
    assert list(_split_pauli_sentence(PauliSentence({}), max_size=max_size)) == []

@pytest.mark.parametrize('sector', [-1, 1])
def test_qsc_r1_taper_preserves_retained_identity_wire_after_sector_cancellation_s2_6(sector):
    hamiltonian = qml.Hamiltonian([0.23, 0.67, 0.31, 0.19, 0.41, -0.41 * sector], [qml.Identity(wires=[0, 1, 2]), qml.Y(0) @ qml.Z(2), qml.Z(2), qml.Z(0), qml.Z(1), qml.Z(1) @ qml.Z(2)])
    result = taper(hamiltonian, [qml.Z(2)], [qml.X(2)], [sector])
    expected = (0.23 + 0.31 * sector) * np.eye(4) + 0.67 * sector * np.kron(_Y, _I) + 0.19 * np.kron(_Z, _I)
    assert set(result.wires) == {0, 1}
    actual = qml.matrix(result, wire_order=[0, 1])
    assert_allclose(actual, expected, rtol=1e-07, atol=1e-09)
    assert_allclose(np.max(np.abs(actual.imag)), 0.67, atol=1e-09)

@pytest.mark.parametrize('num_electrons', [1, 2, 3])
def test_qsc_r1_optimal_sector_and_taper_hf_match_dense_projected_state_s2_7(num_electrons):
    generators = [qml.Z(0), qml.Z(1) @ qml.Z(2)]
    x_ops = [qml.X(0), qml.X(2)]
    hamiltonian = qml.Hamiltonian([0.23, 0.37, -0.19, 0.41], [qml.Identity(wires=[0, 1, 2]), qml.Z(0), qml.Z(2), qml.X(1) @ qml.Y(2)])
    hf_bits = (np.arange(3) < num_electrons).astype(int)
    hf_index = int(hf_bits @ np.array([4, 2, 1]))
    hf_state = np.eye(8, dtype=complex)[:, hf_index]
    sector = optimal_sector(hamiltonian, generators, num_electrons)
    expected_sector = [-1, (-1) ** (num_electrons - 1)]
    assert sector == expected_sector
    for generator, eigenvalue in zip(generators, sector):
        matrix = qml.matrix(generator, wire_order=[0, 1, 2])
        assert_allclose(matrix @ hf_state, eigenvalue * hf_state, atol=1e-09)
    c_ref = np.kron(np.kron(_X + _Z, _I), _I) @ (np.kron(np.kron(_I, _I), _X) + np.kron(np.kron(_I, _Z), _Z)) / 2
    first_x_state = np.array([1, sector[0]])[:, None] / np.sqrt(2)
    last_x_state = np.array([1, sector[1]])[:, None] / np.sqrt(2)
    embedding = np.kron(first_x_state, np.kron(_I, last_x_state))
    reference_state = embedding.conj().T @ c_ref @ hf_state
    assert_allclose(np.vdot(reference_state, reference_state), 1.0, atol=1e-09)
    result = taper_hf(generators, x_ops, sector, num_electrons, 3)
    assert_array_equal(result, np.array([hf_bits[1]], dtype=int))
    actual_state = np.eye(2, dtype=complex)[:, result[0]]
    assert_allclose(np.outer(actual_state, actual_state.conj()), np.outer(reference_state, reference_state.conj()), atol=1e-09)
    assert_allclose(np.vdot(actual_state, _Y @ actual_state), np.vdot(reference_state, _Y @ reference_state), atol=1e-09)

@pytest.mark.parametrize('electrons, message', [(0, 'greater than zero'), (-1, 'greater than zero'), (4, 'cannot be smaller')])
def test_qsc_r1_optimal_sector_rejects_invalid_electron_counts_s2_8(electrons, message):
    hamiltonian = qml.Z(0) + 0.37 * qml.Z(1) + 0.73 * qml.Z(2)
    with pytest.raises(ValueError, match=message):
        optimal_sector(hamiltonian, [qml.Z(0) @ qml.Z(2)], electrons)

@pytest.mark.parametrize('exponent', [0.37, -0.61, 1.27])
@pytest.mark.parametrize('pauli_word', ['Y', 'XY'])
def test_qsc_r1_build_generator_fractional_nonparametric_gate_has_imaginary_entries_s2_9(exponent, pauli_word):
    if pauli_word == 'Y':
        base = qml.Y('beta')
        wire_order = ['spectator', 'beta']
        pauli_matrix = np.kron(_I, _Y)
        expected_word = PauliWord({'beta': 'Y'})
    else:
        base = qml.X('alpha') @ qml.Y('beta')
        wire_order = ['beta', 'alpha']
        pauli_matrix = np.kron(_Y, _X)
        expected_word = PauliWord({'alpha': 'X', 'beta': 'Y'})
    operation = qml.pow(base, exponent)
    assert operation.num_params == 0
    identity = np.eye(4, dtype=complex)
    phase = np.angle(np.exp(1j * np.pi * exponent))
    unitary_ref = (identity + pauli_matrix) / 2 + np.exp(1j * np.pi * exponent) * (identity - pauli_matrix) / 2
    assert_allclose(qml.matrix(operation, wire_order=wire_order), unitary_ref, rtol=1e-07, atol=1e-09)
    result = _build_generator(operation, wire_order)
    expected = phase * pauli_matrix / 2
    actual = result.to_mat(wire_order=wire_order)
    assert set(result) == {expected_word}
    assert_allclose(result[expected_word], phase / 2, atol=1e-09)
    assert_allclose(actual.real, expected.real, atol=1e-09)
    assert_allclose(actual.imag, expected.imag, atol=1e-09)
    assert_allclose(np.max(np.abs(actual.imag)), abs(phase) / 2, atol=1e-09)
    assert np.max(np.abs(actual.imag)) > 0.5
    assert_allclose(actual, actual.conj().T, atol=1e-09)
    assert_allclose(np.trace(actual), 0.0, atol=1e-09)
    full_principal_generator = expected - phase * identity / 2
    assert_allclose(expm(-1j * full_principal_generator), unitary_ref, atol=1e-09)
    assert_allclose(expm(-1j * actual), np.exp(-0.5j * phase) * unitary_ref, rtol=1e-07, atol=1e-09)

def test_qsc_r1_build_generator_noncommuting_fractional_product_and_adjoint_s2_10():
    fractions = (0.17, -0.29, 0.23)
    operation = qml.prod(qml.pow(qml.X('spin'), fractions[0]), qml.pow(qml.Y('spin'), fractions[1]), qml.pow(qml.Z('spin'), fractions[2]))
    assert operation.num_params == 0
    special_unitary = _I.copy()
    for fraction, matrix in zip(fractions, (_X, _Y, _Z)):
        special_unitary = special_unitary @ expm(-0.5j * np.pi * fraction * matrix)
    global_phase = np.pi * sum(fractions) / 2
    unitary_ref = np.exp(1j * global_phase) * special_unitary
    angle = np.arccos(np.clip(np.trace(special_unitary).real / 2, -1, 1))
    expected = 1j * angle / (2 * np.sin(angle)) * (special_unitary - special_unitary.conj().T)
    assert np.max(np.abs(expected.imag)) > 0.1
    assert np.max(np.abs(expected.real)) > 0.1
    actual = _build_generator(operation, ['spin']).to_mat(wire_order=['spin'])
    inverse = _build_generator(qml.adjoint(operation), ['spin']).to_mat(wire_order=['spin'])
    assert_allclose(qml.matrix(operation), unitary_ref, atol=1e-09)
    assert_allclose(actual.real, expected.real, atol=1e-09)
    assert_allclose(actual.imag, expected.imag, atol=1e-09)
    assert_allclose(actual, actual.conj().T, atol=1e-09)
    assert_allclose(inverse, -expected, atol=1e-09)
    assert_allclose(expm(-1j * actual), special_unitary, atol=1e-09)
    assert_allclose(expm(-1j * inverse) @ expm(-1j * actual), _I, atol=1e-09)

@pytest.mark.parametrize('word', ['Y', 'XY', 'YY'])
def test_qsc_r1_build_generator_parameterized_pauli_rotation_matches_exponential_s2_11(word):
    theta = 0.37
    wires = list(range(len(word)))
    wire_order = wires[::-1]
    operation = qml.PauliRot(theta, word, wires=wires)
    pauli_matrix = np.ones((1, 1), dtype=complex)
    for letter in word[::-1]:
        pauli_matrix = np.kron(pauli_matrix, _PAULIS[letter])
    expected = -0.5 * pauli_matrix
    result = _build_generator(operation, wire_order)
    actual = result.to_mat(wire_order=wire_order)
    assert_allclose(actual, expected, atol=1e-09)
    assert_allclose(actual, actual.conj().T, atol=1e-09)
    assert_allclose(expm(1j * theta * actual), qml.matrix(operation, wire_order=wire_order), rtol=1e-07, atol=1e-09)

@pytest.mark.parametrize('identity_shift', [0.0, 0.29])
def test_qsc_r1_build_generator_accepts_correct_generator_up_to_global_phase_s2_12(identity_shift):
    theta = -0.73
    operation = qml.RY(theta, wires='spin')
    supplied = qml.Hamiltonian([-0.5, identity_shift], [qml.Y('spin'), qml.Identity('spin')])
    expected = -0.5 * _Y + identity_shift * _I
    result = _build_generator(operation, ['spin'], op_gen=supplied)
    actual = result.to_mat(wire_order=['spin'])
    assert_allclose(actual, expected, atol=1e-09)
    assert_allclose(expm(1j * theta * actual), np.exp(1j * theta * identity_shift) * expm(-0.5j * theta * _Y), atol=1e-09)

@pytest.mark.parametrize('invalid_generator', [pytest.param(np.eye(2), id='raw-matrix'), pytest.param([0.5, -0.5], id='list'), pytest.param('Y', id='string')])
def test_qsc_r1_build_generator_rejects_nonoperator_generators_s2_13(invalid_generator):
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(qml.RY(0.37, 0), [0], op_gen=invalid_generator)

def test_qsc_r1_build_generator_rejects_relative_phase_error_s2_14():
    with pytest.raises(ValueError, match='correct generator'):
        _build_generator(qml.RY(0.37, 0), [0], op_gen=0.5 * qml.Y(0))

@pytest.mark.parametrize('kind', ['rot', 'unitary'])
def test_qsc_r1_build_generator_requires_explicit_unsupported_generator_s2_15(kind):
    if kind == 'rot':
        operation = qml.Rot(0.17, 0.37, 0.73, wires=0)
    else:
        operation = qml.QubitUnitary(expm(-0.37j * _Y), wires=0)
    with pytest.raises(NotImplementedError, match='not implemented'):
        _build_generator(operation, [0])

def test_qsc_r1_build_callables_instantiates_and_preserves_fixed_objects_s2_16():
    operation, generator = _build_callables(qml.RY, op_wires=['spin'], op_gen=lambda wires: -0.5 * qml.Y(wires=wires))
    assert list(operation.wires) == ['spin']
    assert_allclose(operation.parameters, [1.0], atol=0.0)
    assert_allclose(qml.matrix(operation), expm(-0.5j * _Y), atol=1e-09)
    assert_allclose(qml.matrix(generator), -0.5 * _Y, atol=1e-09)
    returned_operation, returned_generator = _build_callables(operation, op_gen=generator)
    assert returned_operation is operation
    assert returned_generator is generator
    assert_allclose(expm(1j * qml.matrix(returned_generator)), qml.matrix(returned_operation), atol=1e-09)

@pytest.mark.parametrize('callable_argument', ['operation', 'generator'])
def test_qsc_r1_build_callables_requires_wires_for_either_callable_s2_17(callable_argument):
    operation = qml.RY if callable_argument == 'operation' else qml.RY(0.37, 0)
    generator = (lambda wires: -0.5 * qml.Y(wires=wires)) if callable_argument == 'generator' else None
    with pytest.raises(ValueError, match='op_wires'):
        _build_callables(operation, op_gen=generator)

def test_qsc_r1_build_callables_rejects_generator_with_extra_required_argument_s2_18():
    with pytest.raises(TypeError, match='only required keyword argument'):
        _build_callables(qml.RY(0.37, 0), op_wires=[0], op_gen=lambda theta, wires: theta * qml.Y(wires=wires))

@pytest.mark.parametrize('sector', [-1, 1])
@pytest.mark.parametrize('theta', [0.37, -0.73])
def test_qsc_r1_taper_operation_odd_y_rotation_matches_sector_dynamics_s2_19(sector, theta):
    generators = [qml.Z(0) @ qml.Z(1)]
    x_ops = [qml.X(1)]
    operation = qml.PauliRot(theta, 'YX', wires=[0, 1])
    result = taper_operation(operation, generators, x_ops, [sector], [0, 1])
    assert len(result) == 1
    actual = qml.matrix(result[0], wire_order=[0])
    c_ref = (np.kron(_I, _X) + np.kron(_Z, _Z)) / np.sqrt(2)
    x_state = np.array([1, sector])[:, None] / np.sqrt(2)
    embedding = np.kron(_I, x_state)
    full_unitary = expm(-0.5j * theta * np.kron(_Y, _X))
    expected = embedding.conj().T @ c_ref @ full_unitary @ c_ref @ embedding
    assert_allclose(expected, expm(-0.5j * theta * sector * _Y), atol=1e-09)
    assert_allclose(actual.conj().T @ actual, _I, atol=1e-09)
    assert_allclose(abs(np.trace(expected.conj().T @ actual)) / 2, 1.0, atol=1e-09)
    for observable in (_X, _Y, _Z):
        assert_allclose(actual.conj().T @ observable @ actual, expected.conj().T @ observable @ expected, atol=1e-09)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    assert_allclose(actual @ rho @ actual.conj().T, expected @ rho @ expected.conj().T, atol=1e-09)

@pytest.mark.parametrize('queued', [False, True])
@pytest.mark.parametrize('theta', [0.37, -0.73])
def test_qsc_r1_taper_operation_callable_respects_parameter_and_queue_s2_20(queued, theta):
    generators = [qml.Z(1)]
    x_ops = [qml.X(1)]
    if queued:
        with qml.queuing.AnnotatedQueue() as queue:
            tapered_callable = taper_operation(qml.RY, generators, x_ops, [-1], [0, 1], op_wires=[0])
            tapered_callable(theta)
        operations = list(queue.queue)
    else:
        tapered_callable = taper_operation(qml.RY, generators, x_ops, [-1], [0, 1], op_wires=[0])
        operations = tapered_callable(theta)
    assert len(operations) == 1
    assert list(operations[0].wires) == [0]
    actual = qml.matrix(operations[0], wire_order=[0])
    expected = expm(-0.5j * theta * _Y)
    assert_allclose(abs(np.trace(expected.conj().T @ actual)) / 2, 1.0, atol=1e-09)
    for observable in (_X, _Y, _Z):
        assert_allclose(actual.conj().T @ observable @ actual, expected.conj().T @ observable @ expected, atol=1e-09)

def test_qsc_r1_taper_operation_replaces_original_queued_gate_s2_21():
    generators = [qml.Z(0) @ qml.Z(1)]
    x_ops = [qml.X(1)]
    theta = 0.37
    with qml.queuing.AnnotatedQueue() as queue:
        original = qml.PauliRot(theta, 'YX', wires=[0, 1])
        taper_operation(original, generators, x_ops, [-1], [0, 1])
    operations = list(queue.queue)
    assert len(operations) == 1
    assert all((operation is not original for operation in operations))
    assert list(operations[0].wires) == [0]
    actual = qml.matrix(operations[0], wire_order=[0])
    expected = expm(0.5j * theta * _Y)
    assert_allclose(abs(np.trace(expected.conj().T @ actual)) / 2, 1.0, atol=1e-09)
    assert_allclose(actual.conj().T @ _Z @ actual, expected.conj().T @ _Z @ expected, atol=1e-09)

# === Segment 3 ===
import numpy as np
import pennylane as qml
import pytest
from numpy.testing import assert_allclose
from pennylane.qchem.tapering import taper_operation

@pytest.mark.parametrize('kind', ['noncommuting', 'identity'])
def test_qsc_r1_taper_operation_omits_noncommuting_or_zero_generators_s3_1(kind):
    identity = np.eye(2, dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.diag([1, -1]).astype(complex)
    generators = [qml.Z(0) @ qml.Z(1)]
    x_ops = [qml.X(1)]
    operation = qml.RY(0.37, 0) if kind == 'noncommuting' else qml.Identity(0)
    kwargs = {}
    if kind == 'noncommuting':
        symmetry = np.kron(pauli_z, pauli_z)
        generator = -0.5 * np.kron(pauli_y, identity)
        assert np.linalg.norm(symmetry @ generator - generator @ symmetry) > 1.0
    else:
        assert_allclose(qml.matrix(operation), identity, rtol=0, atol=0)
        zero_generator = qml.Hamiltonian([0.0], [qml.Identity(0)])
        assert_allclose(qml.matrix(zero_generator, wire_order=[0, 1]), np.zeros((4, 4), dtype=complex), rtol=0, atol=0)
        kwargs['op_gen'] = zero_generator
    result = taper_operation(operation, generators, x_ops, [1], [0, 1], **kwargs)
    assert result == []
    with qml.queuing.AnnotatedQueue() as queue:
        queued_operation = qml.RY(0.37, 0) if kind == 'noncommuting' else qml.Identity(0)
        taper_operation(queued_operation, generators, x_ops, [1], [0, 1], **kwargs)
    assert list(queue.queue) == []

# === Segment 4 ===
import importlib
from unittest.mock import Mock
import numpy as np
import pennylane as qml
import pytest
from numpy.testing import assert_allclose
from pennylane.pauli import PauliSentence, PauliWord
tapering = importlib.import_module('pennylane.qchem.tapering')

@pytest.mark.parametrize('sector', [-1, 1])
def test_qsc_r2_taper_pauli_sentence_abstract_dispatch_dense_oracle_s4_1(monkeypatch, sector):
    """Test abstract-coefficient dispatch without requiring an optional JAX install."""
    identity = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.diag([1.0, -1.0]).astype(complex)
    paulis = {'I': identity, 'X': x, 'Y': y, 'Z': z}
    labels = ('II', 'ZI', 'IZ', 'ZZ', 'XX', 'YY', 'XY', 'YX')
    words = tuple((PauliWord({wire: letter for wire, letter in enumerate(label) if letter != 'I'}) for label in labels))
    dense_terms = np.stack([np.kron(paulis[label[0]], paulis[label[1]]) for label in labels])
    operators = [word.operation(wire_order=[0, 1]) for word in words]
    generators = [qml.Z(0) @ qml.Z(1)]
    paulixops = [qml.X(1)]
    symmetry = np.kron(z, z)
    unitary = (np.kron(identity, x) + symmetry) / np.sqrt(2)
    sector_ket = np.array([1.0, sector], dtype=complex) / np.sqrt(2)
    embedding = unitary @ np.kron(identity, sector_ket[:, None])
    assert_allclose(embedding.conj().T @ embedding, identity, rtol=0, atol=1e-14)
    assert_allclose(symmetry @ embedding, sector * embedding, rtol=0, atol=1e-14)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    embedded_psi = embedding @ psi
    coefficient_sets = (np.array([0.23, 0.41, -0.37, 0.19, 0.31, -0.29, 0.17, -0.11]), np.array([-0.13, 0.27, 0.09, -0.21, -0.19, 0.05, -0.23, 0.33]), np.array([0.19, 0.11, -sector * 0.11, -sector * 0.19, 0.23, sector * 0.23, 0.17, -sector * 0.17]))
    for index, coefficients in enumerate(coefficient_sets):
        sentence = PauliSentence(dict(zip(words, coefficients)))
        full_matrix = np.einsum('k,kij->ij', coefficients, dense_terms)
        expected = embedding.conj().T @ full_matrix @ embedding
        assert_allclose(full_matrix @ symmetry, symmetry @ full_matrix, rtol=0, atol=1e-14)
        if index == 2:
            assert np.linalg.norm(full_matrix) > 0.5
            assert_allclose(expected, np.zeros((2, 2)), rtol=0, atol=1e-14)
        else:
            assert np.linalg.norm(expected.imag) > 0.05
        eager = tapering._taper_pauli_sentence(sentence, generators, paulixops, [sector])
        public = tapering.taper(qml.Hamiltonian(coefficients, operators), generators, paulixops, [sector])
        qp_proxy = Mock(wraps=qml)
        qp_proxy.math.get_deep_interface.return_value = 'jax'
        qp_proxy.math.is_abstract.return_value = True
        qp_proxy.math.array.side_effect = lambda values, *, like: np.asarray(values)
        with monkeypatch.context() as patch:
            patch.setattr(tapering, 'qp', qp_proxy)
            abstract_result = tapering._taper_pauli_sentence(sentence, generators, paulixops, [sector])
        qp_proxy.math.get_deep_interface.assert_called_once()
        assert_allclose(qp_proxy.math.get_deep_interface.call_args.args[0], coefficients, rtol=0, atol=0)
        qp_proxy.math.array.assert_called_once()
        assert qp_proxy.math.array.call_args.kwargs == {'like': 'jax'}
        qp_proxy.math.is_abstract.assert_called_once()
        qp_proxy.sum.assert_called_once()
        qp_proxy.dot.assert_not_called()
        qp_proxy.simplify.assert_not_called()
        qp_proxy.math.all.assert_not_called()
        for result in (abstract_result, eager, public):
            assert set(result.wires) == {0}
            actual = np.asarray(qml.matrix(result, wire_order=[0]))
            assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
            assert_allclose(actual, actual.conj().T, rtol=1e-06, atol=1e-07)
            assert_allclose(np.vdot(psi, actual @ psi), np.vdot(embedded_psi, full_matrix @ embedded_psi), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('sector', [(-1, -1), (-1, 1), (1, -1), (1, 1)])
def test_qsc_r2_taper_pauli_sentence_abstract_chunking_two_symmetries_s4_2(monkeypatch, sector):
    """Check chunk accumulation and sector ordering against an 8-by-8 oracle."""
    identity = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.diag([1.0, -1.0]).astype(complex)
    paulis = {'I': identity, 'X': x, 'Y': y, 'Z': z}
    labels = ('III', 'ZII', 'IIZ', 'IZI', 'ZIZ', 'ZZZ', 'XIX', 'YIY', 'XIY', 'YZX')
    words = tuple((PauliWord({wire: letter for wire, letter in enumerate(label) if letter != 'I'}) for label in labels))
    dense_terms = np.stack([np.kron(np.kron(paulis[label[0]], paulis[label[1]]), paulis[label[2]]) for label in labels])
    coefficients = np.array([0.23, 0.41, -0.37, 0.19, 0.31, -0.29, 0.17, -0.11, 0.27, -0.13])
    sentence = PauliSentence(dict(zip(words, coefficients)))
    full_matrix = np.einsum('k,kij->ij', coefficients, dense_terms)
    generators = [qml.Z(0) @ qml.Z(2), qml.Z(1)]
    paulixops = [qml.X(2), qml.X(1)]
    symmetry_0 = np.kron(np.kron(z, identity), z)
    symmetry_1 = np.kron(np.kron(identity, z), identity)
    x_on_2 = np.kron(np.kron(identity, identity), x)
    x_on_1 = np.kron(np.kron(identity, x), identity)
    unitary = (x_on_2 + symmetry_0) / np.sqrt(2) @ ((x_on_1 + symmetry_1) / np.sqrt(2))
    ket_on_2 = np.array([1.0, sector[0]], dtype=complex) / np.sqrt(2)
    ket_on_1 = np.array([1.0, sector[1]], dtype=complex) / np.sqrt(2)
    embedding = unitary @ np.kron(identity, np.kron(ket_on_1[:, None], ket_on_2[:, None]))
    assert_allclose(embedding.conj().T @ embedding, identity, rtol=0, atol=1e-14)
    for symmetry, eigenvalue in zip((symmetry_0, symmetry_1), sector):
        assert_allclose(symmetry @ embedding, eigenvalue * embedding, rtol=0, atol=1e-14)
        assert_allclose(full_matrix @ symmetry, symmetry @ full_matrix, rtol=0, atol=1e-14)
    expected = embedding.conj().T @ full_matrix @ embedding
    assert np.linalg.norm(expected.imag) > 0.1
    eager = tapering._taper_pauli_sentence(sentence, generators, paulixops, list(sector))
    qp_proxy = Mock(wraps=qml)
    qp_proxy.math.get_deep_interface.return_value = 'jax'
    qp_proxy.math.is_abstract.return_value = True
    qp_proxy.math.array.side_effect = lambda values, *, like: np.asarray(values)
    with monkeypatch.context() as patch:
        patch.setattr(tapering, 'qp', qp_proxy)
        patch.setattr(tapering, 'PAULI_SENTENCE_MEMORY_SPLITTING_SIZE', 2)
        chunked = tapering._taper_pauli_sentence(sentence, generators, paulixops, list(sector))
    qp_proxy.math.array.assert_called_once()
    assert qp_proxy.math.array.call_args.kwargs == {'like': 'jax'}
    qp_proxy.math.is_abstract.assert_called_once()
    qp_proxy.sum.assert_called_once()
    qp_proxy.dot.assert_not_called()
    qp_proxy.simplify.assert_not_called()
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    embedded_rho = embedding @ rho @ embedding.conj().T
    for result in (eager, chunked):
        assert set(result.wires) == {0}
        actual = np.asarray(qml.matrix(result, wire_order=[0]))
        assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
        assert_allclose(actual, actual.conj().T, rtol=1e-06, atol=1e-07)
        assert_allclose(np.trace(actual @ rho), np.trace(full_matrix @ embedded_rho), rtol=1e-06, atol=1e-07)
