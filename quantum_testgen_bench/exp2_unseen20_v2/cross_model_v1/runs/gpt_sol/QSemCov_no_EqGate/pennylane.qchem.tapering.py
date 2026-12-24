# === Segment 0 ===
import importlib
import itertools
import numpy as np
import pennylane as qml
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import expm
from pennylane.qchem.tapering import _build_callables, _build_generator, _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation
ATOL = 1e-09

def _matrix(operator, wires):
    return np.asarray(qml.matrix(operator, wire_order=wires), dtype=complex)

def _sector_embedding(num_wires, removed_wire, sector):
    """Embed the remaining computational basis into a fixed X eigenspace."""
    retained = [wire for wire in range(num_wires) if wire != removed_wire]
    embedding = np.zeros((2 ** num_wires, 2 ** len(retained)), dtype=complex)
    for column, retained_bits in enumerate(itertools.product((0, 1), repeat=len(retained))):
        for removed_bit in (0, 1):
            bits = dict(zip(retained, retained_bits))
            bits[removed_wire] = removed_bit
            row = sum((bits[wire] << num_wires - wire - 1 for wire in range(num_wires)))
            embedding[row, column] = sector ** removed_bit / np.sqrt(2)
    return embedding

def _operation_product(operations, wires):
    result = np.eye(2 ** len(wires), dtype=complex)
    for operation in operations:
        result = _matrix(operation, wires) @ result
    return result

def _assert_equal_up_to_global_phase(actual, expected):
    overlap = np.vdot(expected.ravel(), actual.ravel())
    assert abs(overlap) > ATOL
    phase = overlap / abs(overlap)
    assert_allclose(actual, phase * expected, atol=ATOL, rtol=0)

@pytest.mark.parametrize('matrix,expected', [([[1, 0, 1, 1], [0, 1, 1, 0]], [[1, 1, 1, 0], [1, 0, 0, 1]]), ([[1, 1, 0], [0, 0, 1]], [[1, 1, 0]]), ([[1, 0], [0, 1]], np.empty((0, 2), dtype=int))])
def test_kernel_exact_basis_and_binary_nullspace_s0_1(matrix, expected):
    matrix = np.asarray(matrix, dtype=int)
    result = _kernel(matrix)
    assert_array_equal(result, expected)
    assert_array_equal(matrix @ result.T % 2, np.zeros((len(matrix), len(result)), int))
    assert set(np.unique(result)).issubset({0, 1})

def test_symmetry_generators_for_diagonal_hamiltonian_s0_2():
    hamiltonian = 0.8 * qml.Z(0) - 0.3 * qml.Z(1) + 0.17 * qml.Z(0) @ qml.Z(1)
    generators = symmetry_generators(hamiltonian)
    assert len(generators) == 2
    matrices = [_matrix(generator, [0, 1]) for generator in generators]
    expected = [_matrix(qml.Z(0), [0, 1]), _matrix(qml.Z(1), [0, 1])]
    for target in expected:
        assert any((np.allclose(matrix, target, atol=ATOL) for matrix in matrices))
    h_matrix = _matrix(hamiltonian, [0, 1])
    for matrix in matrices:
        assert_allclose(matrix @ matrix, np.eye(4), atol=ATOL)
        assert_allclose(matrix @ h_matrix, h_matrix @ matrix, atol=ATOL)

def test_symmetry_generators_nontrivial_three_qubit_parity_s0_3():
    hamiltonian = 0.31 * qml.Z(0) - 0.47 * qml.Z(1) + 0.23 * qml.Z(2) + 0.19 * qml.X(0) @ qml.X(1) - 0.29 * qml.X(1) @ qml.X(2)
    generators = symmetry_generators(hamiltonian)
    assert len(generators) == 1
    assert_allclose(_matrix(generators[0], [0, 1, 2]), _matrix(qml.Z(0) @ qml.Z(1) @ qml.Z(2), [0, 1, 2]), atol=ATOL)

def test_symmetry_generators_when_no_pauli_symmetry_exists_s0_4():
    hamiltonian = 0.2 * qml.X(0) + 0.3 * qml.Y(0) - 0.7 * qml.Z(0)
    assert symmetry_generators(hamiltonian) == []

def test_paulix_ops_select_highest_eligible_wire_and_obey_pairing_s0_5():
    generators = [qml.Z(0) @ qml.Z(2), qml.Z(1)]
    x_ops = paulix_ops(generators, 3)
    assert [list(operator.wires) for operator in x_ops] == [[2], [1]]
    for i, generator in enumerate(generators):
        g_matrix = _matrix(generator, [0, 1, 2])
        for j, x_op in enumerate(x_ops):
            x_matrix = _matrix(x_op, [0, 1, 2])
            sign = -1 if i == j else 1
            assert_allclose(g_matrix @ x_matrix, sign * x_matrix @ g_matrix, atol=ATOL)

def test_clifford_is_hermitian_unitary_and_maps_each_symmetry_s0_6():
    generators = [qml.Z(0) @ qml.Z(2), qml.Z(1)]
    x_ops = [qml.X(2), qml.X(1)]
    unitary = _matrix(clifford(generators, x_ops), [0, 1, 2])
    expected = np.eye(8, dtype=complex)
    for generator, x_op in zip(generators, x_ops):
        expected = expected @ ((_matrix(generator, [0, 1, 2]) + _matrix(x_op, [0, 1, 2])) / np.sqrt(2))
    assert_allclose(unitary, expected, atol=ATOL)
    assert_allclose(unitary.conj().T, unitary, atol=ATOL)
    assert_allclose(unitary.conj().T @ unitary, np.eye(8), atol=ATOL)
    for generator, x_op in zip(generators, x_ops):
        assert_allclose(unitary @ _matrix(generator, [0, 1, 2]) @ unitary, _matrix(x_op, [0, 1, 2]), atol=ATOL)

@pytest.mark.parametrize('chunk_size,expected_lengths', [(1, [1] * 5), (2, [2, 2, 1]), (9, [5])])
def test_split_pauli_sentence_preserves_coefficients_and_order_s0_7(chunk_size, expected_lengths):
    sentence = qml.pauli.PauliSentence({qml.pauli.PauliWord({}): 0.2, qml.pauli.PauliWord({0: 'X'}): -0.7j, qml.pauli.PauliWord({0: 'Y'}): 0.13 + 0.29j, qml.pauli.PauliWord({0: 'Z'}): -0.4, qml.pauli.PauliWord({1: 'X'}): 0.6})
    chunks = list(_split_pauli_sentence(sentence, max_size=chunk_size))
    assert [len(chunk) for chunk in chunks] == expected_lengths
    assert [item for chunk in chunks for item in chunk.items()] == list(sentence.items())

def test_split_empty_pauli_sentence_s0_8():
    assert list(_split_pauli_sentence(qml.pauli.PauliSentence(), max_size=2)) == []

@pytest.mark.parametrize('sector', [-1, 1])
@pytest.mark.parametrize('complex_coefficients', [False, True])
def test_taper_matches_explicit_sector_projection_and_complex_expectations_s0_9(sector, complex_coefficients, monkeypatch):
    module = importlib.import_module('pennylane.qchem.tapering')
    monkeypatch.setattr(module, 'PAULI_SENTENCE_MEMORY_SPLITTING_SIZE', 2)
    coefficient = 0.19 + (0.23j if complex_coefficients else 0)
    hamiltonian = 0.3 * qml.Identity(0) + 0.7 * qml.Z(0) @ qml.Z(1) - 0.4 * qml.X(0) @ qml.X(1) + 0.2 * qml.Z(2) + coefficient * qml.Y(0) @ qml.Y(1)
    generators, x_ops = ([qml.Z(0) @ qml.Z(1)], [qml.X(1)])
    reduced = taper(hamiltonian, generators, x_ops, [sector])
    unitary = _matrix(clifford(generators, x_ops), [0, 1, 2])
    embedding = _sector_embedding(3, 1, sector)
    h_matrix = _matrix(hamiltonian, [0, 1, 2])
    expected = embedding.conj().T @ unitary @ h_matrix @ unitary @ embedding
    assert set(reduced.wires) == {0, 1}
    assert_allclose(_matrix(reduced, [0, 1]), expected, atol=ATOL)
    rng = np.random.default_rng(42)
    state = rng.normal(size=4) + 1j * rng.normal(size=4)
    state /= np.linalg.norm(state)
    lifted = unitary @ embedding @ state
    assert_allclose(np.vdot(lifted, lifted), 1.0, atol=ATOL)
    assert_allclose(np.vdot(state, _matrix(reduced, [0, 1]) @ state), np.vdot(lifted, h_matrix @ lifted), atol=ATOL)

def test_taper_sector_spectra_partition_original_spectrum_s0_10():
    hamiltonian = 0.41 * qml.Z(0) - 0.23 * qml.Z(1) + 0.37 * qml.X(0) @ qml.X(1) + 0.11 * qml.Y(0) @ qml.Y(1)
    generators = symmetry_generators(hamiltonian)
    x_ops = paulix_ops(generators, 2)
    eigenvalues = np.concatenate([np.linalg.eigvalsh(_matrix(taper(hamiltonian, generators, x_ops, [sector]), [0])) for sector in (-1, 1)])
    assert_allclose(np.sort(eigenvalues), np.linalg.eigvalsh(_matrix(hamiltonian, [0, 1])), atol=ATOL)

def test_taper_preserves_idle_remaining_wires_s0_11():
    hamiltonian = qml.Z(0) @ qml.Z(1) + 0.0 * qml.Z(2)
    reduced = taper(hamiltonian, [qml.Z(0) @ qml.Z(1)], [qml.X(1)], [-1])
    assert set(reduced.wires) == {0, 1}
    assert_allclose(_matrix(reduced, [0, 1]), -np.eye(4), atol=ATOL)

@pytest.mark.parametrize('electrons,expected', [(1, [-1, 1]), (2, [1, 1]), (3, [1, -1])])
def test_optimal_sector_matches_hartree_fock_symmetry_eigenvalues_s0_12(electrons, expected):
    hamiltonian = qml.Z(0) + 0.2 * qml.Z(1) + 0.3 * qml.Z(2)
    generators = [qml.Z(0) @ qml.Z(1), qml.Z(2)]
    assert optimal_sector(hamiltonian, generators, electrons) == expected
    bits = [int(wire < electrons) for wire in range(3)]
    index = sum((bit << 2 - wire for wire, bit in enumerate(bits)))
    state = np.eye(8)[index]
    for generator, eigenvalue in zip(generators, expected):
        assert_allclose(_matrix(generator, [0, 1, 2]) @ state, eigenvalue * state)

@pytest.mark.parametrize('electrons', [0, -1])
def test_optimal_sector_rejects_nonpositive_electron_count_s0_13(electrons):
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(qml.Z(0) + qml.Z(1), [qml.Z(0) @ qml.Z(1)], electrons)

def test_optimal_sector_rejects_more_electrons_than_orbitals_s0_14():
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(qml.Z(0) + qml.Z(1), [qml.Z(0) @ qml.Z(1)], 3)

@pytest.mark.parametrize('electrons,expected', [(1, [1, 0]), (2, [1, 1])])
def test_taper_hf_retains_occupied_bits_for_total_parity_s0_15(electrons, expected):
    generators = [qml.Z(0) @ qml.Z(1) @ qml.Z(2)]
    sector = [(-1) ** electrons]
    result = taper_hf(generators, [qml.X(2)], sector, electrons, 3)
    assert_array_equal(result, expected)
    assert np.issubdtype(result.dtype, np.integer)
    assert int(np.sum(result)) == electrons

def test_build_callables_instantiates_operation_and_generator_s0_16():
    operation, generator = _build_callables(qml.RZ, op_wires=[1], op_gen=lambda wires: -0.5 * qml.Z(wires))
    assert list(operation.wires) == [1]
    assert_allclose(operation.parameters, [1.0])
    assert_allclose(_matrix(generator, [1]), -0.5 * np.diag([1, -1]))
    original = qml.RX(0.37, 0)
    supplied = -0.5 * qml.X(0)
    returned_operation, returned_generator = _build_callables(original, op_gen=supplied)
    assert returned_operation is original
    assert returned_generator is supplied

@pytest.mark.parametrize('operation,generator', [(qml.RX, None), (qml.RX(0.2, 0), lambda wires: qml.X(wires))])
def test_build_callables_requires_wires_for_either_callable_s0_17(operation, generator):
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(operation, op_gen=generator)

def test_build_callables_rejects_generator_with_missing_required_argument_s0_18():

    def invalid_generator(required, wires):
        return required * qml.Z(wires)
    with pytest.raises(TypeError, match='only required keyword argument'):
        _build_callables(qml.RZ, op_wires=[0], op_gen=invalid_generator)

def test_build_generator_extracts_parameterized_generator_s0_19():
    generator = _build_generator(qml.RX(0.37, 1), [0, 1])
    assert_allclose(_matrix(generator, [0, 1]), -0.5 * _matrix(qml.X(1), [0, 1]))

@pytest.mark.parametrize('operation', [qml.X(0), qml.Hadamard(0), qml.CNOT([0, 1])])
def test_build_generator_nonparameterized_reconstructs_gate_up_to_phase_s0_20(operation):
    wires = list(operation.wires)
    generator = _build_generator(operation, wires)
    matrix = _matrix(generator, wires)
    assert_allclose(matrix, matrix.conj().T, atol=ATOL)
    assert_allclose(np.trace(matrix), 0.0, atol=ATOL)
    _assert_equal_up_to_global_phase(expm(-1j * matrix), _matrix(operation, wires))

def test_build_generator_accepts_correct_generator_with_identity_phase_s0_21():
    operation = qml.RZ(0.37, 0)
    supplied = -0.5 * qml.Z(0) + 0.23 * qml.Identity(0)
    result = _build_generator(operation, [0], op_gen=supplied)
    assert_allclose(_matrix(result, [0]), _matrix(supplied, [0]), atol=ATOL)

def test_build_generator_rejects_incorrect_generator_s0_22():
    with pytest.raises(ValueError, match='correct generator'):
        _build_generator(qml.RZ(0.37, 0), [0], op_gen=-0.2 * qml.Z(0))

def test_build_generator_rejects_invalid_generator_type_s0_23():
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(qml.RZ(0.37, 0), [0], op_gen='not an operator')

def test_build_generator_reports_undefined_generator_s0_24():
    with pytest.raises(NotImplementedError, match='please provide it'):
        _build_generator(qml.Rot(0.1, 0.2, 0.3, 0), [0])

@pytest.mark.parametrize('sector', [-1, 1])
def test_taper_operation_instance_matches_reduced_rotation_s0_25(sector):
    operations = taper_operation(qml.IsingZZ(0.43, wires=[0, 1]), [qml.Z(1)], [qml.X(1)], [sector], wire_order=[0, 1])
    assert len(operations) == 1
    assert_allclose(_operation_product(operations, [0]), _matrix(qml.RZ(sector * 0.43, 0), [0]), atol=ATOL)

def test_taper_operation_callable_can_be_reused_with_different_parameters_s0_26():
    operation = taper_operation(qml.RX, [qml.Z(1)], [qml.X(1)], [1], wire_order=[0, 1], op_wires=[0], op_gen=lambda wires: -0.5 * qml.X(wires))
    for angle in (0.0, -0.31, 0.72):
        result = operation(angle)
        assert len(result) == 1
        assert_allclose(_operation_product(result, [0]), _matrix(qml.RX(angle, 0), [0]), atol=ATOL)

def test_taper_operation_callable_queues_quantitatively_correct_gate_s0_27():
    tapered_rx = taper_operation(qml.RX, [qml.Z(1)], [qml.X(1)], [-1], wire_order=[0, 1], op_wires=[0])
    with qml.queuing.AnnotatedQueue() as queue:
        tapered_rx(-0.28)
    tape = qml.tape.QuantumScript.from_queue(queue)
    assert len(tape.operations) == 1
    assert_allclose(_operation_product(tape.operations, [0]), _matrix(qml.RX(-0.28, 0), [0]), atol=ATOL)

# === Segment 1 ===
import numpy as np
import pennylane as qml
import pytest
from numpy.testing import assert_allclose
from pennylane.qchem.tapering import taper_operation

def test_taper_operation_noncommuting_and_zero_generators_are_removed_s1_1():
    arguments = dict(generators=[qml.Z(1)], paulixops=[qml.X(1)], paulix_sector=[1], wire_order=[0, 1])
    assert taper_operation(qml.RX(0.3, 1), **arguments) == []
    with pytest.raises(ValueError, match='need at least one array to stack'):
        taper_operation(qml.Identity(0), **arguments)

def test_taper_operation_queued_instance_replaces_original_gate_s1_2():
    generators = [qml.Z(1)]
    paulixops = [qml.X(1)]
    angle = 0.39
    expected = np.array([[np.cos(angle / 2), -1j * np.sin(angle / 2)], [-1j * np.sin(angle / 2), np.cos(angle / 2)]], dtype=complex)
    with qml.queuing.AnnotatedQueue() as queue:
        original = qml.RX(angle, 0)
        result = taper_operation(original, generators, paulixops, [1], wire_order=[0, 1])
    assert result is None
    assert all((item is not original for item in queue.queue))
    tape = qml.tape.QuantumScript.from_queue(queue)
    assert len(tape.operations) == 1
    assert len(tape.measurements) == 0
    assert list(tape.operations[0].wires) == [0]
    assert_allclose(qml.matrix(tape.operations[0], wire_order=[0]), expected, atol=1e-09, rtol=0)

# === Segment 2 ===
import itertools
import numpy as np
import pennylane as qml
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import expm
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _build_callables, _build_generator, _kernel, _split_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

@pytest.mark.parametrize('exponent', [0.37, 0.73, -0.41])
def test_qsc_r1_fractional_y_matrix_log_has_nonzero_imaginary_generator_s2_1(exponent):
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    identity = np.eye(2, dtype=complex)
    operation = qml.pow(qml.Y(0), exponent, lazy=True)
    assert operation.num_params == 0
    expected_unitary = (identity + y) / 2 + np.exp(1j * np.pi * exponent) * (identity - y) / 2
    assert_allclose(qml.matrix(operation), expected_unitary, atol=1e-12)
    generator = _build_generator(operation, wire_order=[0])
    actual = qml.matrix(generator.operation(), wire_order=[0])
    expected = np.pi * exponent * y / 2
    assert_allclose(actual.real, expected.real, atol=1e-10)
    assert_allclose(actual.imag, expected.imag, atol=1e-10)
    assert_allclose(np.max(np.abs(actual.imag)), np.pi * abs(exponent) / 2, atol=1e-10)
    assert PauliWord({}) not in generator
    assert_allclose(expm(-1j * actual), np.exp(-1j * np.pi * exponent / 2) * expected_unitary, atol=1e-10)

def test_qsc_r1_symmetry_lookup_identity_factors_and_asymmetric_wires_s2_2():
    hamiltonian = 0.37 * qml.X(0) - 0.73 * qml.Z(1)
    generators = symmetry_generators(hamiltonian)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    z = np.diag([1, -1])
    expected = [np.kron(x, np.eye(2)), np.kron(np.eye(2), z)]
    actual = [qml.matrix(g, wire_order=[0, 1]) for g in generators]
    assert len(actual) == 2
    for reference in expected:
        assert sum((np.allclose(matrix, reference) for matrix in actual)) == 1
    for matrix in actual:
        assert_allclose(matrix @ matrix, np.eye(4), atol=1e-12)
        h = qml.matrix(hamiltonian, wire_order=[0, 1])
        assert_allclose(matrix @ h, h @ matrix, atol=1e-12)

def test_qsc_r1_binary_kernel_matches_exhaustive_nullspace_s2_3():
    matrix = np.array([[1, 0, 1, 1], [0, 1, 1, 0]], dtype=int)
    basis = _kernel(matrix)
    assert_array_equal(basis, [[1, 1, 1, 0], [1, 0, 0, 1]])
    assert_array_equal(matrix @ basis.T % 2, np.zeros((2, 2), dtype=int))
    span = {tuple(np.asarray(coefficients) @ basis % 2) for coefficients in itertools.product([0, 1], repeat=len(basis))}
    exhaustive = {bits for bits in itertools.product([0, 1], repeat=4) if np.all(matrix @ np.asarray(bits) % 2 == 0)}
    assert span == exhaustive
    assert len(span) == 4

def test_qsc_r1_split_pauli_sentence_preserves_complex_coefficients_and_order_s2_4():
    sentence = PauliSentence({PauliWord({}): 0.2 + 0.13j, PauliWord({0: 'Y'}): -0.37 + 0.61j, PauliWord({1: 'X'}): 0.73 - 0.19j, PauliWord({0: 'X', 1: 'Y'}): -0.41 - 0.29j, PauliWord({0: 'Z', 1: 'Z'}): 0.17 + 0.43j})
    original = list(sentence.items())
    chunks = list(_split_pauli_sentence(sentence, max_size=2))
    assert [len(chunk) for chunk in chunks] == [2, 2, 1]
    assert [item for chunk in chunks for item in chunk.items()] == original
    recovered = sum((qml.matrix(chunk.operation(), wire_order=[0, 1]) for chunk in chunks), np.zeros((4, 4), dtype=complex))
    assert_allclose(recovered, qml.matrix(sentence.operation(), wire_order=[0, 1]), atol=1e-12)
    assert list(sentence.items()) == original
    assert list(_split_pauli_sentence(PauliSentence({}), max_size=2)) == []

def test_qsc_r1_paulix_selection_and_clifford_exact_conjugation_s2_5():
    generators = [qml.Z(0) @ qml.Z(2), qml.Z(1)]
    selected = paulix_ops(generators, num_qubits=3)
    assert [list(op.wires) for op in selected] == [[2], [1]]
    order = [0, 1, 2]
    identity = np.eye(8)
    expected = identity.copy()
    for generator, xop in zip(generators, selected):
        g = qml.matrix(generator, wire_order=order)
        x = qml.matrix(xop, wire_order=order)
        assert_allclose(g @ x + x @ g, np.zeros((8, 8)), atol=1e-12)
        expected = expected @ ((g + x) / np.sqrt(2))
    actual = qml.matrix(clifford(generators, selected), wire_order=order)
    assert_allclose(actual, expected, atol=1e-12)
    assert_allclose(actual.conj().T @ actual, identity, atol=1e-12)
    for generator, xop in zip(generators, selected):
        assert_allclose(actual @ qml.matrix(generator, wire_order=order) @ actual.conj().T, qml.matrix(xop, wire_order=order), atol=1e-12)

@pytest.mark.parametrize('sector', [-1, 1])
def test_qsc_r1_taper_matches_complex_sector_projection_s2_6(monkeypatch, sector):
    import importlib
    module = importlib.import_module('pennylane.qchem.tapering')
    monkeypatch.setattr(module, 'PAULI_SENTENCE_MEMORY_SPLITTING_SIZE', 2)
    generators = [qml.Z(0) @ qml.Z(1)]
    xops = [qml.X(1)]
    hamiltonian = 0.31 * qml.Z(0) - 0.47 * qml.Z(1) + 0.23 * (qml.X(0) @ qml.X(1)) + 0.37 * (qml.Y(0) @ qml.X(1)) + 0.19 * (qml.Y(0) @ qml.Y(1)) + 0.13 * qml.Identity(0)
    h = qml.matrix(hamiltonian, wire_order=[0, 1])
    symmetry = qml.matrix(generators[0], wire_order=[0, 1])
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    u = (np.kron(np.eye(2), x) + symmetry) / np.sqrt(2)
    x_eigenstate = np.array([1, sector], dtype=complex) / np.sqrt(2)
    embedding = np.kron(np.eye(2), x_eigenstate[:, None])
    isometry = u @ embedding
    expected = isometry.conj().T @ h @ isometry
    actual = qml.matrix(taper(hamiltonian, generators, xops, [sector]), wire_order=[0])
    assert np.max(np.abs(expected.imag)) > 0.1
    assert_allclose(actual, expected, atol=1e-12)
    assert_allclose(actual, actual.conj().T, atol=1e-12)
    assert_allclose(h @ isometry, isometry @ actual, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    full_state = isometry @ psi
    assert_allclose(np.vdot(full_state, full_state), 1, atol=1e-12)
    assert_allclose(np.vdot(full_state, symmetry @ full_state), sector, atol=1e-12)
    assert_allclose(np.vdot(full_state, h @ full_state), np.vdot(psi, actual @ psi), atol=1e-12)

@pytest.mark.parametrize('electrons, message', [(0, 'greater than zero'), (-1, 'greater than zero'), (3, 'cannot be smaller')])
def test_qsc_r1_optimal_sector_rejects_invalid_electron_counts_s2_7(electrons, message):
    hamiltonian = qml.Z(0) + 0.37 * qml.Z(1)
    with pytest.raises(ValueError, match=message):
        optimal_sector(hamiltonian, [qml.Z(0) @ qml.Z(1)], electrons)

@pytest.mark.parametrize('electrons, expected_bit', [(0, 0), (1, 1), (2, 1)])
def test_qsc_r1_taper_hf_matches_projected_state_s2_8(electrons, expected_bit):
    generators = [qml.Z(0) @ qml.Z(1)]
    xops = [qml.X(1)]
    sector = (-1) ** electrons
    bits = taper_hf(generators, xops, [sector], electrons, 2)
    assert_array_equal(bits, [expected_bit])
    symmetry = np.diag([1, -1, -1, 1])
    x = np.array([[0, 1], [1, 0]])
    u = (np.kron(np.eye(2), x) + symmetry) / np.sqrt(2)
    hf = np.zeros(4)
    hf[{0: 0, 1: 2, 2: 3}[electrons]] = 1
    embedding = np.kron(np.eye(2), np.array([[1], [sector]]) / np.sqrt(2))
    projected = embedding.conj().T @ u @ hf
    reference = np.eye(2)[expected_bit]
    assert_allclose(np.outer(projected, projected.conj()), np.outer(reference, reference.conj()), atol=1e-12)

def test_qsc_r1_build_callables_instantiates_exact_operation_and_generator_s2_9():
    operation, generator = _build_callables(qml.RY, op_wires=['a'], op_gen=lambda wires: -0.5 * qml.Y(wires))
    y = np.array([[0, -1j], [1j, 0]])
    assert_allclose(qml.matrix(operation), expm(-0.5j * y), atol=1e-12)
    assert_allclose(qml.matrix(generator), -0.5 * y, atol=1e-12)
    assert list(operation.wires) == ['a']
    assert list(generator.wires) == ['a']
    existing = qml.RZ(0.37, wires=0)
    returned, returned_generator = _build_callables(existing)
    assert returned is existing
    assert returned_generator is None

def test_qsc_r1_build_callables_reports_callable_contract_errors_s2_10():
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(qml.RY)
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(qml.RY(0.37, 0), op_gen=lambda wires: qml.Y(wires))
    with pytest.raises(TypeError, match='only required keyword argument'):
        _build_callables(qml.RY, op_wires=[0], op_gen=lambda angle, wires: angle * qml.Y(wires))

@pytest.mark.parametrize('theta', [0.37, -0.73])
def test_qsc_r1_build_generator_validates_phase_sensitive_y_rotation_s2_11(theta):
    operation = qml.RY(theta, wires=0)
    expected = -0.5 * np.array([[0, -1j], [1j, 0]])
    for supplied in [None, -0.5 * qml.Y(0)]:
        result = _build_generator(operation, wire_order=[0], op_gen=supplied)
        actual = qml.matrix(result.operation(), wire_order=[0])
        assert_allclose(actual, expected, atol=1e-12)
        assert_allclose(expm(1j * theta * actual), qml.matrix(operation), atol=1e-12)
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(operation, wire_order=[0], op_gen=np.eye(2))
    with pytest.raises(ValueError, match='correct generator'):
        _build_generator(operation, wire_order=[0], op_gen=0.5 * qml.Y(0))

@pytest.mark.parametrize('sector', [-1, 1])
@pytest.mark.parametrize('theta', [0.37, -0.73])
def test_qsc_r1_taper_operation_callable_instance_and_queue_agree_s2_12(sector, theta):
    generators = [qml.Z(0) @ qml.Z(1)]
    xops = [qml.X(1)]
    arguments = dict(generators=generators, paulixops=xops, paulix_sector=[sector], wire_order=[0, 1])
    expected = np.diag([np.exp(-0.5j * sector * theta), np.exp(0.5j * sector * theta)])
    instance_result = taper_operation(qml.RZ(theta, 1), **arguments)
    callable_result = taper_operation(qml.RZ, op_wires=[1], **arguments)
    for operations in [instance_result, callable_result(theta)]:
        assert len(operations) == 1
        actual = qml.matrix(operations[0], wire_order=[0])
        assert_allclose(actual, expected, atol=1e-12)
        assert_allclose(actual.conj().T @ actual, np.eye(2), atol=1e-12)
    with qml.queuing.AnnotatedQueue() as queue:
        callable_result(theta)
    assert len(queue.queue) == 1
    assert_allclose(qml.matrix(queue.queue[0], wire_order=[0]), expected, atol=1e-12)
    with qml.queuing.AnnotatedQueue() as queue:
        taper_operation(qml.RZ(theta, 1), **arguments)
    assert len(queue.queue) == 1
    assert_allclose(qml.matrix(queue.queue[0], wire_order=[0]), expected, atol=1e-12)

def test_qsc_r1_taper_operation_omits_noncommuting_rotation_s2_13():
    generators = [qml.Z(0) @ qml.Z(1)]
    operation = qml.RY(0.37, 0)
    generator = -0.5 * qml.Y(0)
    g = qml.matrix(generator, wire_order=[0, 1])
    symmetry = qml.matrix(generators[0], wire_order=[0, 1])
    assert_allclose(np.linalg.norm(g @ symmetry - symmetry @ g), 2.0, atol=1e-12)
    arguments = dict(generators=generators, paulixops=[qml.X(1)], paulix_sector=[-1], wire_order=[0, 1])
    assert taper_operation(operation, **arguments) == []
    callable_result = taper_operation(qml.RY, op_wires=[0], **arguments)
    assert callable_result(0.73) == []
    with qml.queuing.AnnotatedQueue() as queue:
        callable_result(0.73)
    assert len(queue.queue) == 0

# === Segment 3 ===
import numpy as np
import pennylane as qml
import pytest
from numpy.testing import assert_allclose
from pennylane.qchem.tapering import optimal_sector, symmetry_generators

@pytest.mark.parametrize('gate, expected', [(qml.X, np.array([[0, 1], [1, 0]], dtype=complex)), (qml.Y, np.array([[0, -1j], [1j, 0]], dtype=complex)), (qml.Z, np.array([[1, 0], [0, -1]], dtype=complex))])
def test_qsc_r1_symmetry_lookup_exact_x_y_z_semantics_s3_1(gate, expected):
    hamiltonian = 0.71 * gate('orbital') + 0.23 * qml.Identity('orbital')
    generators = symmetry_generators(hamiltonian)
    assert len(generators) == 1
    actual = qml.matrix(generators[0])
    hamiltonian_matrix = qml.matrix(hamiltonian, wire_order=['orbital'])
    assert_allclose(actual, expected, rtol=0, atol=1e-12)
    assert_allclose(actual.conj().T, actual, rtol=0, atol=1e-12)
    assert_allclose(actual @ actual, np.eye(2), rtol=0, atol=1e-12)
    assert_allclose(actual @ hamiltonian_matrix, hamiltonian_matrix @ actual, rtol=0, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    assert_allclose(np.vdot(psi, actual @ psi), np.vdot(psi, expected @ psi), rtol=0, atol=1e-12)

@pytest.mark.parametrize('electrons, expected', [(1, [-1, 1]), (2, [1, -1]), (3, [1, 1])])
def test_qsc_r1_optimal_sector_matches_hartree_fock_parities_s3_2(electrons, expected):
    hamiltonian = 0.31 * qml.Z(0) + 0.47 * qml.Z(1) - 0.73 * qml.Z(2)
    generators = [qml.Z(0) @ qml.Z(1), qml.Z(1) @ qml.Z(2)]
    sectors = optimal_sector(hamiltonian, generators, electrons)
    assert sectors == expected
    bits = [int(index < electrons) for index in range(3)]
    state = np.zeros(8, dtype=complex)
    state[4 * bits[0] + 2 * bits[1] + bits[2]] = 1
    for generator, sector in zip(generators, sectors):
        generator_matrix = qml.matrix(generator, wire_order=[0, 1, 2])
        assert_allclose(np.vdot(state, generator_matrix @ state), sector, rtol=0, atol=1e-12)
        assert_allclose(generator_matrix @ state, sector * state, rtol=0, atol=1e-12)

# === Segment 4 ===
import importlib
import numpy as np
import pennylane as qml
import pytest
from numpy.testing import assert_allclose
from pennylane.pauli import PauliSentence, PauliWord
tapering_module = importlib.import_module('pennylane.qchem.tapering')

@pytest.mark.parametrize('sector', [-1, 1])
@pytest.mark.parametrize('active_wire', [0, 1])
def test_qsc_r2_taper_restores_cancelled_spectator_wire_s4_1(monkeypatch, sector, active_wire):
    identity = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.diag([1, -1]).astype(complex)
    idle_wire = 1 - active_wire
    sentence = PauliSentence({PauliWord({active_wire: 'Y'}): 0.37, PauliWord({active_wire: 'Z'}): -0.29, PauliWord({idle_wire: 'X'}): 0.61, PauliWord({idle_wire: 'X', 2: 'Z'}): -sector * 0.61})
    generators = [qml.Z(2)]
    paulixops = [qml.X(2)]
    local_operator = 0.37 * y - 0.29 * z
    surviving_operator = np.kron(local_operator, identity) if active_wire == 0 else np.kron(identity, local_operator)
    cancelling_operator = np.kron(x, identity) if idle_wire == 0 else np.kron(identity, x)
    full_operator = np.kron(surviving_operator, identity) + 0.61 * np.kron(cancelling_operator, identity - sector * z)
    sector_ket = np.array([1.0, 0.0]) if sector == 1 else np.array([0.0, 1.0])
    isometry = np.kron(np.eye(4), sector_ket[:, None])
    expected = isometry.conj().T @ full_operator @ isometry
    ordinary_result = tapering_module._taper_pauli_sentence(sentence, generators, paulixops, [sector])
    monkeypatch.setattr(tapering_module, 'PAULI_SENTENCE_MEMORY_SPLITTING_SIZE', 1)
    chunked_public_result = tapering_module.taper(sentence.operation(wire_order=[0, 1, 2]), generators, paulixops, [sector])
    for result in (ordinary_result, chunked_public_result):
        assert set(result.wires) == {0, 1}
        actual = qml.matrix(result, wire_order=[0, 1])
        assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        assert_allclose(actual, surviving_operator, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('annihilated_sector', [-1, 1])
def test_qsc_r2_taper_sector_annihilation_preserves_retained_wires_s4_2(annihilated_sector):
    identity = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sentence = PauliSentence({PauliWord({0: 'Y'}): 0.5, PauliWord({0: 'Y', 2: 'Z'}): -0.5 * annihilated_sector, PauliWord({1: 'X'}): -0.25, PauliWord({1: 'X', 2: 'Z'}): 0.25 * annihilated_sector})
    retained_operator = 0.5 * np.kron(y, identity) - 0.25 * np.kron(identity, x)
    for sector in (annihilated_sector, -annihilated_sector):
        result = tapering_module._taper_pauli_sentence(sentence, [qml.Z(2)], [qml.X(2)], [sector])
        expected = (1 - annihilated_sector * sector) * retained_operator
        assert set(result.wires) == {0, 1}
        assert_allclose(qml.matrix(result, wire_order=[0, 1]), expected, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('sector', [-1, 1])
def test_qsc_r2_taper_jax_abstract_matrix_and_derivatives_s4_3(sector):
    jax = pytest.importorskip('jax')
    jnp = pytest.importorskip('jax.numpy')
    identity = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.diag([1, -1]).astype(complex)
    words = (PauliWord({}), PauliWord({0: 'X', 1: 'Y'}), PauliWord({0: 'Y', 1: 'X'}), PauliWord({0: 'X', 1: 'X'}), PauliWord({0: 'Y', 1: 'Y'}), PauliWord({0: 'Z'}), PauliWord({1: 'Z'}))
    full_basis = np.stack([np.kron(identity, identity), np.kron(x, y), np.kron(y, x), np.kron(x, x), np.kron(y, y), np.kron(z, identity), np.kron(identity, z)])
    generators = [qml.Z(0) @ qml.Z(1)]
    paulixops = [qml.X(1)]
    unitary = (np.kron(identity, x) + np.kron(z, z)) / np.sqrt(2.0)
    sector_ket = np.array([1.0, sector], dtype=complex) / np.sqrt(2.0)
    isometry = np.kron(identity, sector_ket[:, None])
    reduced_basis = np.stack([isometry.conj().T @ unitary @ basis_operator @ unitary.conj().T @ isometry for basis_operator in full_basis])
    coefficients = np.array([0.17, 0.37, -0.23, 0.41, 0.19, -0.29, 0.13])
    parameters = jnp.asarray(coefficients, dtype=jnp.float32)
    expected = np.einsum('k,kij->ij', coefficients, reduced_basis)

    def tapered_matrix(values):
        sentence = PauliSentence({word: values[index] for index, word in enumerate(words)})
        result = tapering_module._taper_pauli_sentence(sentence, generators, paulixops, [sector])
        return qml.matrix(result, wire_order=[0])
    assert_allclose(np.asarray(tapered_matrix(parameters)), expected, rtol=1e-06, atol=1e-07)
    compiled_matrix = jax.jit(tapered_matrix)
    assert_allclose(np.asarray(compiled_matrix(parameters)), expected, rtol=1e-06, atol=1e-07)
    jacobian = jax.jacfwd(compiled_matrix)(parameters)
    assert_allclose(np.asarray(jacobian), np.moveaxis(reduced_basis, 0, -1), rtol=1e-06, atol=1e-07)
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    jax_state = jnp.asarray(state, dtype=jnp.complex64)

    def energy(values):
        matrix = compiled_matrix(values)
        return jnp.real(jnp.vdot(jax_state, matrix @ jax_state))
    value, gradient = jax.jit(jax.value_and_grad(energy))(parameters)
    expected_gradient = np.einsum('i,kij,j->k', state.conj(), reduced_basis, state).real
    assert_allclose(np.asarray(value), np.vdot(state, expected @ state).real, rtol=1e-06, atol=1e-07)
    assert_allclose(np.asarray(gradient), expected_gradient, rtol=1e-06, atol=1e-07)
