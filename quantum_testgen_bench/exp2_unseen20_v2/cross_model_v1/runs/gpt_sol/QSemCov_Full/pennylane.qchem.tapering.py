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
import numpy as np
import pennylane as qml
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import expm
from pennylane.qchem.tapering import _build_callables, _build_generator, _kernel, _split_pauli_sentence, symmetry_generators, taper
import pytest

def test_qsc_r1_kernel_binary_nullspace_has_exact_gf2_basis_s2_1():
    binary = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=int)
    nullspace = _kernel(binary)
    assert nullspace.shape == (2, 4)
    assert_array_equal(np.mod(binary @ nullspace.T, 2), np.zeros((2, 2), dtype=int))
    assert_array_equal(np.mod(nullspace, 2), np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=int))

def test_qsc_r1_split_pauli_sentence_preserves_complex_coefficients_and_chunks_s2_2():
    sentence = qml.pauli.PauliSentence({qml.pauli.PauliWord({0: 'X'}): 0.37 + 0.19j, qml.pauli.PauliWord({0: 'Y'}): -0.41 + 0.23j, qml.pauli.PauliWord({1: 'Z'}): 0.11 - 0.29j})
    chunks = list(_split_pauli_sentence(sentence, max_size=2))
    assert [len(chunk) for chunk in chunks] == [2, 1]
    reconstructed = qml.pauli.PauliSentence()
    for chunk in chunks:
        reconstructed += chunk
    assert set(reconstructed.keys()) == set(sentence.keys())
    for word in sentence:
        assert_allclose(reconstructed[word], sentence[word], rtol=1e-12, atol=1e-12)

def test_qsc_r1_build_callables_materializes_operation_and_generator_s2_3():

    def operation_factory(angle, wires):
        return qml.RZ(angle, wires=wires)
    operation_factory.num_params = 1

    def generator_factory(wires):
        return qml.Z(wires=wires[0])
    operation, generator = _build_callables(operation_factory, op_wires=[0], op_gen=generator_factory)
    assert isinstance(operation, qml.RZ)
    assert operation.wires.tolist() == [0]
    assert_allclose(operation.parameters[0], 1.0, rtol=1e-12, atol=1e-12)
    assert isinstance(generator, qml.PauliZ)
    assert generator.wires.tolist() == [0]

def test_qsc_r1_build_generator_rejects_incorrect_user_generator_s2_4():
    operation = qml.RX(0.37, wires=0)
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(operation, wire_order=[0], op_gen=qml.Z(0))

def test_qsc_r1_build_callables_requires_wires_for_callable_operation_s2_5():

    def operation_factory(angle, wires):
        return qml.RZ(angle, wires=wires)
    operation_factory.num_params = 1
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        _build_callables(operation_factory)

# === Segment 3 ===
import numpy as np
import pennylane as qml
from numpy.testing import assert_allclose
from scipy.linalg import expm
from pennylane.qchem.tapering import _build_generator, symmetry_generators, taper

def test_qsc_r1_build_generator_for_complex_nontrivial_nonparametric_gate_s3_1():
    operation = qml.S(wires=0)
    generator = _build_generator(operation, wire_order=[0])
    operation_matrix = qml.matrix(operation, wire_order=[0])
    generator_matrix = qml.matrix(generator, wire_order=[0])
    expected_generator = np.diag([0.0, -np.pi / 2])
    expected_generator -= np.trace(expected_generator) / 2 * np.eye(2)
    assert np.max(np.abs(np.imag(operation_matrix))) > 0.5
    assert_allclose(generator_matrix, expected_generator, rtol=1e-07, atol=1e-08)
    reconstructed = expm(-1j * generator_matrix)
    assert_allclose(abs(np.trace(operation_matrix.conj().T @ reconstructed)) / 2, 1.0, rtol=1e-07, atol=1e-08)
    paulis = [qml.matrix(op) for op in (qml.X(0), qml.Y(0), qml.Z(0))]
    expected_transfer = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for unitary in (operation_matrix, reconstructed):
        transfer = np.array([[np.real(np.trace(unitary.conj().T @ p @ unitary @ q)) / 2 for q in paulis] for p in paulis])
        assert_allclose(transfer, expected_transfer, rtol=1e-07, atol=1e-08)

def test_qsc_r1_build_generator_fractional_y_power_has_complex_generator_s3_2():
    exponent = 0.37
    operation = qml.pow(qml.Y(wires=0), exponent)
    generator = _build_generator(operation, wire_order=[0])
    operation_matrix = qml.matrix(operation, wire_order=[0])
    generator_matrix = qml.matrix(generator, wire_order=[0])
    pauli_y = np.array([[0.0, -1j], [1j, 0.0]])
    angle = np.pi * exponent
    expected_generator = angle / 2 * pauli_y
    assert_allclose(generator_matrix, expected_generator, rtol=1e-07, atol=1e-08)
    assert_allclose(np.max(np.abs(np.imag(generator_matrix))), angle / 2, rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(np.imag(generator_matrix))) > 0.5
    assert np.max(np.abs(np.imag(operation_matrix))) > 0.1
    reconstructed = expm(-1j * generator_matrix)
    assert_allclose(abs(np.trace(operation_matrix.conj().T @ reconstructed)) / 2, 1.0, rtol=1e-07, atol=1e-08)
    paulis = [qml.matrix(op) for op in (qml.X(0), qml.Y(0), qml.Z(0))]
    expected_transfer = np.array([[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]])
    for unitary in (operation_matrix, reconstructed):
        transfer = np.array([[np.real(np.trace(unitary.conj().T @ p @ unitary @ q)) / 2 for q in paulis] for p in paulis])
        assert_allclose(transfer, expected_transfer, rtol=1e-07, atol=1e-08)

def test_qsc_r1_taper_exactly_replaces_a_symmetry_eigenvalue_s3_3():
    hamiltonian = qml.sum(qml.Z(0), 0.5 * qml.X(1))
    generators = [qml.Z(0)]
    paulix_ops = [qml.X(0)]
    tapered = taper(hamiltonian, generators, paulix_ops, [1])
    expected = np.eye(2) + 0.5 * qml.matrix(qml.X(0))
    actual = qml.matrix(tapered, wire_order=[0])
    assert tapered.wires.tolist() == [0]
    assert_allclose(actual, expected, rtol=1e-07, atol=1e-08)
    assert_allclose(np.linalg.eigvalsh(actual), [0.5, 1.5], rtol=1e-07, atol=1e-08)

def test_qsc_r1_complex_pauli_sentence_taper_preserves_imaginary_coefficients_s3_4():
    hamiltonian = qml.pauli.PauliSentence({qml.pauli.PauliWord({0: 'Z'}): 0.25 + 0.13j, qml.pauli.PauliWord({1: 'X'}): -0.7 + 0.21j})
    tapered = taper(hamiltonian, [qml.Z(0)], [qml.X(0)], [1])
    actual = qml.matrix(tapered, wire_order=[0])
    expected = (0.25 + 0.13j) * np.eye(2)
    expected += (-0.7 + 0.21j) * qml.matrix(qml.X(0))
    assert tapered.wires.tolist() == [0]
    assert_allclose(actual, expected, rtol=1e-07, atol=1e-08)
    assert_allclose(np.trace(actual) / 2, 0.25 + 0.13j, rtol=1e-07, atol=1e-08)
    assert_allclose(np.max(np.abs(np.imag(actual))), 0.21, rtol=1e-07, atol=1e-08)
