# === Segment 0 ===
import numpy as np
import pennylane as qml
import pytest
from pennylane import numpy as pnp
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _build_callables, _build_generator, _kernel, _split_pauli_sentence, _taper_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def test_kernel_handles_full_rank_and_redundant_rows_s0_1():
    full_rank = np.eye(3, dtype=int)
    assert _kernel(full_rank).shape == (0, 3)
    redundant = np.array([[1, 0, 1], [1, 0, 1]], dtype=int)
    basis = _kernel(redundant)
    assert basis.shape == (2, 3)
    assert np.array_equal(redundant @ basis.T % 2, np.zeros((2, 2), dtype=int))
    assert np.linalg.matrix_rank(basis.astype(float)) == 2

def test_clifford_is_unitary_and_maps_generator_to_x_s0_2():
    generator = qml.Z(0)
    x_operator = qml.X(0)
    cliff = clifford([generator], [x_operator])
    matrix = qml.matrix(cliff, wire_order=[0])
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(2), atol=1e-10)
    np.testing.assert_allclose(matrix @ qml.matrix(generator, wire_order=[0]) @ matrix, qml.matrix(x_operator, wire_order=[0]), atol=1e-10)

def test_split_pauli_sentence_preserves_terms_and_chunk_limits_s0_3():
    sentence = PauliSentence({PauliWord({0: 'I'}): 1.0, PauliWord({0: 'X'}): 2.0, PauliWord({0: 'Y'}): -3.0, PauliWord({0: 'Z'}): 4.0, PauliWord({1: 'X'}): 5.0})
    chunks = list(_split_pauli_sentence(sentence, max_size=2))
    assert [len(chunk) for chunk in chunks] == [2, 2, 1]
    assert sum((chunk for chunk in chunks), PauliSentence({})) == sentence
    assert list(_split_pauli_sentence(sentence, max_size=10)) == [sentence]

def test_taper_removes_single_qubit_when_x_sector_is_fixed_s0_4():
    hamiltonian = 2.0 * qml.Z(0) + 0.5 * qml.Identity(0)
    tapered = taper(hamiltonian, [qml.Z(0)], [qml.X(0)], [1])
    np.testing.assert_allclose(qml.matrix(tapered), np.array([[2.5]]), atol=1e-10)

def test_taper_pauli_sentence_respects_negative_sector_s0_5():
    sentence = PauliSentence({PauliWord({0: 'Z'}): 3.0})
    tapered = _taper_pauli_sentence(sentence, [qml.Z(0)], [qml.X(0)], [-1])
    np.testing.assert_allclose(qml.matrix(tapered), np.array([[-3.0]]), atol=1e-10)

def test_optimal_sector_matches_hartree_fock_z_parities_s0_6():
    hamiltonian = qml.Z(0) + qml.Z(1) + qml.Z(2)
    generators = [qml.Z(0) @ qml.Z(1), qml.Z(1) @ qml.Z(2)]
    assert optimal_sector(hamiltonian, generators, active_electrons=2) == [1, -1]

@pytest.mark.parametrize('electrons', [0, -1])
def test_optimal_sector_rejects_nonpositive_electron_count_s0_7(electrons):
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(qml.Z(0), [qml.Z(0)], electrons)

def test_optimal_sector_rejects_more_electrons_than_wires_s0_8():
    with pytest.raises(ValueError, match='cannot be smaller'):
        optimal_sector(qml.Z(0), [qml.Z(0)], active_electrons=2)

def test_taper_hf_returns_valid_compact_binary_state_s0_9():
    state = taper_hf(generators=[qml.Z(0) @ qml.Z(1)], paulixops=[qml.X(0)], paulix_sector=[1], num_electrons=1, num_wires=2)
    assert state.dtype == int
    assert state.shape == (1,)
    assert set(state.tolist()) <= {0, 1}

def test_build_callables_instantiates_operation_and_generator_s0_10():
    operation, generator = _build_callables(qml.RX, op_wires=[0], op_gen=lambda wires: qml.X(wires[0]))
    np.testing.assert_allclose(operation.parameters, [1.0])
    assert operation.wires.tolist() == [0]
    assert generator.wires.tolist() == [0]

def test_build_callables_requires_wires_for_factories_s0_11():
    with pytest.raises(ValueError, match='op_wires'):
        _build_callables(qml.RX)

def test_build_callables_reports_bad_generator_factory_signature_s0_12():

    def bad_generator():
        return qml.X(0)
    with pytest.raises(TypeError, match='wires'):
        _build_callables(qml.RX, op_wires=[0], op_gen=bad_generator)

def test_build_generator_uses_rx_generator_and_checks_user_generator_s0_13():
    operation = qml.RX(0.37, wires=0)
    generated = _build_generator(operation, wire_order=[0])
    np.testing.assert_allclose(qml.matrix(generated, wire_order=[0]), qml.matrix(-0.5 * qml.X(0), wire_order=[0]), atol=1e-10)
    supplied = _build_generator(operation, [0], op_gen=-0.5 * qml.X(0))
    np.testing.assert_allclose(qml.matrix(supplied, wire_order=[0]), qml.matrix(-0.5 * qml.X(0), wire_order=[0]), atol=1e-10)

def test_build_generator_rejects_invalid_and_inconsistent_generators_s0_14():
    operation = qml.RX(0.2, wires=0)
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(operation, [0], op_gen='not an operator')
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        _build_generator(operation, [0], op_gen=0.5 * qml.X(0))

def test_taper_operation_returns_identity_when_generator_is_not_commuting_s0_15():
    operation = qml.RX(0.31, wires=0)
    tapered_ops = taper_operation(operation, [qml.Z(0)], [qml.X(0)], [1], wire_order=[0])
    assert tapered_ops == []

def test_taper_operation_callable_produces_correct_tapered_rotation_s0_16():
    tapered_factory = taper_operation(qml.RZ, [qml.Z(0)], [qml.X(0)], [1], wire_order=[0], op_wires=[0])
    tapered_ops = tapered_factory(0.4)
    assert len(tapered_ops) == 1
    np.testing.assert_allclose(qml.matrix(tapered_ops[0]), np.array([[np.exp(-0.2j)]]), atol=1e-10)

def test_taper_pauli_sentence_handles_complex_coefficients_s0_17():
    sentence = PauliSentence({PauliWord({0: 'Z'}): 1.0 + 2j, PauliWord({0: 'I'}): 0.25})
    tapered = _taper_pauli_sentence(sentence, [qml.Z(0)], [qml.X(0)], [1])
    np.testing.assert_allclose(qml.matrix(tapered), np.array([[1.25 + 2j]]), atol=1e-10)

# === Segment 1 ===
import numpy as np
import pennylane as qml
from pennylane.qchem.tapering import _kernel, paulix_ops, symmetry_generators

def test_kernel_returns_observed_binary_basis_s1_1():
    matrix = np.array([[1, 1, 0], [0, 1, 1]], dtype=int)
    basis = _kernel(matrix)
    assert basis.shape == (1, 3)
    np.testing.assert_array_equal(basis, np.array([[0, 1, 1]]))
    assert np.all((basis == 0) | (basis == 1))

def test_symmetry_generators_find_individual_z_symmetries_for_diagonal_hamiltonian_s1_2():
    hamiltonian = qml.dot([1.25, -0.75], [qml.Z(0), qml.Z(1)])
    wire_order = [0, 1]
    hamiltonian_matrix = qml.matrix(hamiltonian, wire_order=wire_order)
    generators = symmetry_generators(hamiltonian)
    assert len(generators) == 2
    expected = [qml.Z(0), qml.Z(1)]
    for generator, expected_generator in zip(generators, expected):
        generator_matrix = qml.matrix(generator, wire_order=wire_order)
        np.testing.assert_allclose(generator_matrix, qml.matrix(expected_generator, wire_order=wire_order), atol=1e-10)
        np.testing.assert_allclose(generator_matrix @ hamiltonian_matrix, hamiltonian_matrix @ generator_matrix, atol=1e-10)

def test_paulix_ops_selects_second_wire_for_two_wire_z_parity_s1_3():
    generators = [qml.Z(0) @ qml.Z(1)]
    operators = paulix_ops(generators, 2)
    assert len(operators) == 1
    np.testing.assert_allclose(qml.matrix(operators[0], wire_order=[0, 1]), qml.matrix(qml.X(1), wire_order=[0, 1]), atol=1e-10)
    generator_matrix = qml.matrix(generators[0], wire_order=[0, 1])
    operator_matrix = qml.matrix(operators[0], wire_order=[0, 1])
    np.testing.assert_allclose(generator_matrix @ operator_matrix, -(operator_matrix @ generator_matrix), atol=1e-10)

# === Segment 2 ===
import numpy as np
import pennylane as qml
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _build_generator, taper_hf, taper_operation

def test_build_generator_for_nonparametrized_pauli_x_s2_1():
    """A zero-parameter gate's generator is recovered from its matrix logarithm."""
    generator = _build_generator(qml.PauliX(0), wire_order=[0])
    assert isinstance(generator, PauliSentence)
    assert set(generator) == {PauliWord({0: 'X'})}
    assert generator[PauliWord({0: 'X'})] == pytest.approx(np.pi / 2)

def test_build_generator_rejects_gate_with_undefined_generator_s2_2():
    """A parameterized operation without a defined generator asks the caller to provide one."""
    with pytest.raises(NotImplementedError, match="provide it with 'op_gen'"):
        _build_generator(qml.QubitUnitary(np.eye(2), wires=[0]), wire_order=[0])

# === Segment 3 ===
import numpy as np
import pennylane as qml
import pytest
import scipy.linalg
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _build_callables, _build_generator, _kernel, _split_pauli_sentence, _taper_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)

def test_qsc_r1_kernel_returns_exact_gf2_nullspace_basis_s3_1():
    matrix = np.array([[1, 0, 1, 1], [0, 1, 1, 0]], dtype=int)
    expected = np.array([[1, 1, 1, 0], [1, 0, 0, 1]], dtype=int)
    result = _kernel(matrix)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(matrix @ result.T % 2, np.zeros((2, 2), dtype=int))
    assert np.linalg.matrix_rank(result.astype(float)) == 2

@pytest.mark.parametrize(('hamiltonian', 'expected'), [(qml.X(0), X), (qml.Y(0), Y), (qml.Z(0), Z)])
def test_qsc_r1_symmetry_lookup_reads_x_y_and_z_with_exact_phases_s3_2(hamiltonian, expected):
    generators = symmetry_generators(hamiltonian)
    assert len(generators) == 1
    actual = np.asarray(qml.matrix(generators[0], wire_order=[0]))
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual @ np.asarray(qml.matrix(hamiltonian)), np.asarray(qml.matrix(hamiltonian)) @ actual, rtol=1e-06, atol=1e-07)
    if np.array_equal(expected, Y):
        np.testing.assert_allclose(actual[0, 1], -1j, atol=1e-07)
        np.testing.assert_allclose(actual[1, 0], 1j, atol=1e-07)

def test_qsc_r1_paulix_ops_and_clifford_have_exact_two_qubit_action_s3_3():
    generators = [qml.Z(0), qml.Z(1)]
    partners = paulix_ops(generators, 2)
    assert len(partners) == 2
    for partner, wire in zip(partners, [0, 1], strict=True):
        np.testing.assert_allclose(qml.matrix(partner, wire_order=[0, 1]), np.kron(X, I) if wire == 0 else np.kron(I, X), rtol=1e-06, atol=1e-07)
    unitary = np.asarray(qml.matrix(clifford(generators, partners), wire_order=[0, 1]))
    hadamard = (X + Z) / np.sqrt(2)
    np.testing.assert_allclose(unitary, np.kron(hadamard, hadamard), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_split_pauli_sentence_preserves_complex_coefficients_s3_4():
    words = [PauliWord({0: 'I'}), PauliWord({0: 'X'}), PauliWord({0: 'Y'}), PauliWord({0: 'Z'}), PauliWord({0: 'X', 1: 'Y'})]
    coefficients = [0.3 + 0.2j, -0.7j, 1.1, -0.4 + 0.6j, 0.8 - 0.3j]
    sentence = PauliSentence(dict(zip(words, coefficients, strict=True)))
    chunks = list(_split_pauli_sentence(sentence, max_size=2))
    assert [len(chunk) for chunk in chunks] == [2, 2, 1]
    assert [word for chunk in chunks for word in chunk] == words
    for chunk in chunks:
        for word, coefficient in chunk.items():
            np.testing.assert_allclose(coefficient, sentence[word], atol=1e-07)

@pytest.mark.parametrize('sector', [-1, 1])
def test_qsc_r1_taper_matches_complex_matrix_sector_projection_s3_5(sector):
    hamiltonian = 0.23 * qml.I(0) + 0.31 * qml.X(1) + 0.47 * (qml.Z(0) @ qml.Y(1)) + 0.19 * (qml.Z(0) @ qml.Z(1))
    generators, partners = ([qml.Z(0)], [qml.X(0)])
    expected = 0.23 * I + 0.31 * X + sector * (0.47 * Y + 0.19 * Z)
    direct = np.asarray(qml.matrix(taper(hamiltonian, generators, partners, [sector]), wire_order=[0]))
    from_sentence = np.asarray(qml.matrix(_taper_pauli_sentence(hamiltonian.pauli_rep, generators, partners, [sector]), wire_order=[0]))
    np.testing.assert_allclose(direct, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(from_sentence, expected, rtol=1e-06, atol=1e-07)
    assert abs(expected[0, 1].imag) > 0.4
    hadamard = (X + Z) / np.sqrt(2)
    transformed = np.kron(hadamard, I) @ np.asarray(qml.matrix(hamiltonian, wire_order=[0, 1])) @ np.kron(hadamard, I)
    selector = np.array([1, sector], dtype=complex) / np.sqrt(2)
    embedding = np.kron(selector[:, None], I)
    np.testing.assert_allclose(embedding.conj().T @ transformed @ embedding, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_optimal_sector_and_invalid_electron_counts_s3_6():
    hamiltonian = qml.Z(0) + 0.4 * qml.Z(1) + 0.2 * qml.Z(2)
    generators = [qml.Z(0) @ qml.Z(1), qml.Z(1) @ qml.Z(2)]
    assert optimal_sector(hamiltonian, generators, 2) == [1, -1]
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(hamiltonian, generators, 0)
    with pytest.raises(ValueError, match='active orbitals'):
        optimal_sector(hamiltonian, generators, 4)

def test_qsc_r1_taper_hf_retains_occupied_untapered_wire_s3_7():
    bits = np.asarray(taper_hf([qml.Z(0)], [qml.X(0)], [-1], 2, 2))
    np.testing.assert_array_equal(bits, np.array([1], dtype=int))

def test_qsc_r1_build_generator_fixed_cy_has_nonzero_imaginary_entries_s3_8():
    gate = qml.CY(wires=[0, 1])
    gate_matrix = np.asarray(qml.matrix(gate, wire_order=[0, 1]))
    logarithmic_generator = 1j * scipy.linalg.logm(gate_matrix)
    assert np.max(np.abs(logarithmic_generator.imag)) > 0.5
    expected = np.pi / 4 * (np.kron(Z, I) + np.kron(I, Y) - np.kron(Z, Y))
    sentence = _build_generator(gate, wire_order=[0, 1])
    actual = np.asarray(qml.matrix(sentence.operation(wire_order=[0, 1]), wire_order=[0, 1]))
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(logarithmic_generator, expected - np.pi / 4 * np.kron(I, I), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual[2, 3], -0.5j * np.pi, atol=1e-07)
    np.testing.assert_allclose(actual[3, 2], 0.5j * np.pi, atol=1e-07)

def test_qsc_r1_build_generator_parameterized_and_rejects_wrong_generator_s3_9():
    angle = 0.73
    gate = qml.RY(angle, wires=0)
    actual = _build_generator(gate, wire_order=[0])
    np.testing.assert_allclose(qml.matrix(actual.operation(wire_order=[0]), wire_order=[0]), -0.5 * Y, rtol=1e-06, atol=1e-07)
    valid = _build_generator(gate, wire_order=[0], op_gen=-0.5 * qml.Y(0))
    np.testing.assert_allclose(qml.matrix(valid.operation(wire_order=[0]), wire_order=[0]), -0.5 * Y, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='correct generator'):
        _build_generator(gate, wire_order=[0], op_gen=qml.Z(0))
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(gate, wire_order=[0], op_gen='Y')

def test_qsc_r1_build_callables_enforces_wire_and_generator_contracts_s3_10():
    with pytest.raises(ValueError, match='op_wires'):
        _build_callables(qml.RY)
    operation, generator = _build_callables(qml.RY, op_wires=[1], op_gen=lambda wires: -0.5 * qml.Y(wires[0]))
    np.testing.assert_allclose(qml.matrix(operation), scipy.linalg.expm(-0.5j * Y))
    np.testing.assert_allclose(qml.matrix(generator), -0.5 * Y)
    with pytest.raises(TypeError, match='wires'):
        _build_callables(qml.RY, op_wires=[1], op_gen=lambda wires, required: qml.Y(wires[0]))

def test_qsc_r1_taper_operation_queued_exp_has_quantitative_complex_phase_s3_11():
    theta = 0.73
    tapered_gate = taper_operation(qml.RY, [qml.Z(0)], [qml.X(0)], [1], wire_order=[0, 1], op_wires=[1])
    expected = scipy.linalg.expm(-0.5j * theta * Y)
    returned = tapered_gate(theta)
    assert len(returned) == 1
    np.testing.assert_allclose(qml.matrix(returned[0], wire_order=[0]), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(expected[0, 1], -np.sin(theta / 2), atol=1e-07)
    assert abs(returned[0].coeff.imag) > 0.3
    with qml.queuing.AnnotatedQueue() as queue:
        tapered_gate(theta)
    operations = qml.tape.QuantumScript.from_queue(queue).operations
    assert len(operations) == 1
    np.testing.assert_allclose(qml.matrix(operations[0], wire_order=[0]), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(operations[0].coeff, -0.5j * theta, atol=1e-07)

def test_qsc_r1_taper_operation_discards_noncommuting_generator_s3_12():
    tapered_gate = taper_operation(qml.RX, [qml.Z(0)], [qml.X(0)], [1], wire_order=[0, 1], op_wires=[0])
    assert tapered_gate(0.37) == []
    with qml.queuing.AnnotatedQueue() as queue:
        tapered_gate(0.37)
    assert qml.tape.QuantumScript.from_queue(queue).operations == []

# === Segment 4 ===
import numpy as np
import pennylane as qml

def test_qsc_r1_close_taper_operation_fractional_phase_nonrecording_s4_1():
    theta = 0.73
    tapered = qml.qchem.taper_operation(qml.RZ, [qml.Z(0)], [qml.X(0)], [1], wire_order=[0], op_wires=[0])
    tapered_ops = tapered(theta)
    assert len(tapered_ops) == 1
    matrix = np.asarray(qml.matrix(tapered_ops[0]), dtype=complex)
    expected = np.exp(-0.5j * theta) * np.eye(matrix.shape[0], dtype=complex)
    np.testing.assert_allclose(matrix, expected, rtol=1e-07, atol=1e-08)
    assert abs(np.imag(matrix.flat[0])) > 0.1
    assert not np.allclose(matrix, np.eye(matrix.shape[0]), rtol=1e-07, atol=1e-08)

def test_qsc_r1_close_taper_operation_fractional_phase_recording_branch_s4_2():
    theta = 0.61
    tapered = qml.qchem.taper_operation(qml.RZ, [qml.Z(0)], [qml.X(0)], [1], wire_order=[0], op_wires=[0])
    with qml.tape.QuantumTape() as tape:
        result = tapered(theta)
    assert result is None
    assert len(tape.operations) == 1
    matrix = np.asarray(qml.matrix(tape.operations[0]), dtype=complex)
    expected = np.exp(-0.5j * theta) * np.eye(matrix.shape[0], dtype=complex)
    np.testing.assert_allclose(matrix, expected, rtol=1e-07, atol=1e-08)
    assert abs(np.imag(matrix.flat[0])) > 0.1
    assert not np.allclose(matrix, np.eye(matrix.shape[0]), rtol=1e-07, atol=1e-08)

# === Segment 5 ===
import importlib
import numpy as np
import pennylane as qml
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _taper_pauli_sentence, taper, taper_hf

@pytest.mark.parametrize('active_wire', [0, 1])
@pytest.mark.parametrize('sector', [-1, 1])
def test_qsc_r2_taper_pauli_sentence_preserves_cancelled_spectator_wires_s5_1(active_wire, sector, monkeypatch):
    """Sector cancellation must not remove an untapered wire from the result."""
    identity = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.diag([1.0, -1.0]).astype(complex)
    spectator_wire = 1 - active_wire
    sentence = PauliSentence({PauliWord({active_wire: 'Y'}): 0.37, PauliWord({active_wire: 'Z'}): -0.61, PauliWord({spectator_wire: 'X'}): 1.13, PauliWord({spectator_wire: 'X', 2: 'Z'}): 1.13})
    generators = [qml.Z(2)]
    paulixops = [qml.X(2)]
    direct = _taper_pauli_sentence(sentence, generators, paulixops, [sector])
    tapering_module = importlib.import_module('pennylane.qchem.tapering')
    with monkeypatch.context() as patch:
        patch.setattr(tapering_module, 'PAULI_SENTENCE_MEMORY_SPLITTING_SIZE', 1)
        partitioned = _taper_pauli_sentence(sentence, generators, paulixops, [sector])
    public_result = taper(sentence.operation(), generators, paulixops, [sector])
    local_active = 0.37 * y - 0.61 * z
    if active_wire == 0:
        active_matrix = np.kron(local_active, identity)
        spectator_x = np.kron(identity, x)
    else:
        active_matrix = np.kron(identity, local_active)
        spectator_x = np.kron(x, identity)
    expected = active_matrix + 1.13 * (1 + sector) * spectator_x
    full_matrix = np.kron(active_matrix, identity) + 1.13 * np.kron(spectator_x, identity + z)
    clifford_reference = np.kron(np.eye(4), (x + z) / np.sqrt(2))
    sector_ket = np.array([1.0, sector], dtype=complex) / np.sqrt(2)
    embedding = np.kron(np.eye(4), sector_ket[:, None])
    projected = embedding.conj().T @ clifford_reference @ full_matrix @ clifford_reference.conj().T @ embedding
    np.testing.assert_allclose(projected, expected, rtol=1e-06, atol=1e-07)
    for result in (direct, partitioned, public_result):
        assert result.wires.toset() == {0, 1}
        assert qml.matrix(result).shape == (4, 4)
        actual = qml.matrix(result, wire_order=[0, 1])
        np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(actual, actual.conj().T, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('z_wires,removed_wire,num_electrons,expected_bits', [((0,), 0, 1, (0, 0)), ((0,), 0, 2, (1, 0)), ((0, 1), 1, 2, (1, 0))])
def test_qsc_r2_taper_hf_pads_identity_supported_empty_orbitals_s5_2(z_wires, removed_wire, num_electrons, expected_bits):
    """Explicit identity factors retain empty orbitals requiring zero padding."""
    num_wires = 3
    generator = qml.prod(*(qml.Z(wire) if wire in z_wires else qml.Identity(wire) for wire in range(num_wires)))
    assert generator.wires.toset() == {0, 1, 2}
    hf_bits = (np.arange(num_wires) < num_electrons).astype(int)
    sector = int((-1) ** sum((hf_bits[wire] for wire in z_wires)))
    result = taper_hf(generators=[generator], paulixops=[qml.X(removed_wire)], paulix_sector=[sector], num_electrons=num_electrons, num_wires=num_wires)
    np.testing.assert_array_equal(result, np.array(expected_bits, dtype=int))
    assert np.issubdtype(result.dtype, np.integer)
    identity = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    z = np.diag([1.0, -1.0]).astype(complex)
    sector_ket = np.array([1.0, sector], dtype=complex) / np.sqrt(2)
    tau_matrix = np.ones((1, 1), dtype=complex)
    x_matrix = np.ones((1, 1), dtype=complex)
    embedding = np.ones((1, 1), dtype=complex)
    for wire in range(num_wires):
        tau_matrix = np.kron(tau_matrix, z if wire in z_wires else identity)
        x_matrix = np.kron(x_matrix, x if wire == removed_wire else identity)
        embedding = np.kron(embedding, sector_ket[:, None] if wire == removed_wire else identity)
    hf_state = np.zeros(8, dtype=complex)
    hf_state[int(np.dot(hf_bits, [4, 2, 1]))] = 1.0
    np.testing.assert_allclose(tau_matrix @ hf_state, sector * hf_state, rtol=1e-06, atol=1e-07)
    clifford_reference = (x_matrix + tau_matrix) / np.sqrt(2)
    projected_state = embedding.conj().T @ clifford_reference @ hf_state
    np.testing.assert_allclose(np.vdot(projected_state, projected_state), 1.0, rtol=1e-06, atol=1e-07)
    prepared_state = np.zeros(4, dtype=complex)
    prepared_state[int(np.dot(result, [2, 1]))] = 1.0
    np.testing.assert_allclose(np.outer(prepared_state, prepared_state.conj()), np.outer(projected_state, projected_state.conj()), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('sector', [-1, 1])
def test_qsc_r2_taper_pauli_sentence_jax_abstract_values_and_jacobian_s5_3(sector):
    """JIT-traced coefficients must yield the correct complex operator and derivative."""
    jax = pytest.importorskip('jax')
    jnp = pytest.importorskip('jax.numpy')
    identity = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.diag([1.0, -1.0]).astype(complex)
    words = (PauliWord({}), PauliWord({0: 'Z'}), PauliWord({1: 'Z'}), PauliWord({0: 'Z', 1: 'Z'}), PauliWord({0: 'X', 1: 'X'}), PauliWord({0: 'Y', 1: 'X'}), PauliWord({0: 'Y', 1: 'Y'}))
    full_basis = (np.kron(identity, identity), np.kron(z, identity), np.kron(identity, z), np.kron(z, z), np.kron(x, x), np.kron(y, x), np.kron(y, y))
    generators = [qml.Z(0) @ qml.Z(1)]
    paulixops = [qml.X(1)]

    def matrix_from_coefficients(coefficients):
        sentence = PauliSentence({word: coefficients[index] for index, word in enumerate(words)})
        result = _taper_pauli_sentence(sentence, generators, paulixops, [sector])
        return qml.matrix(result, wire_order=[0])

    def value_and_jacobian(coefficients):
        return (matrix_from_coefficients(coefficients), jax.jacfwd(matrix_from_coefficients)(coefficients))
    compiled = jax.jit(value_and_jacobian)
    clifford_reference = (np.kron(identity, x) + np.kron(z, z)) / np.sqrt(2)
    sector_ket = np.array([1.0, sector], dtype=complex) / np.sqrt(2)
    embedding = np.kron(identity, sector_ket[:, None])
    reduced_basis = np.stack([embedding.conj().T @ clifford_reference @ basis_matrix @ clifford_reference.conj().T @ embedding for basis_matrix in full_basis], axis=-1)
    examples = (np.array([0.19, -0.43, 0.71, 0.83, 0.37, -0.29, 0.17]), np.array([-0.31, 0.27, -0.59, 0.11, -0.73, 0.41, 0.67]), np.zeros(len(words)))
    for coefficients in examples:
        actual, jacobian = compiled(jnp.asarray(coefficients))
        expected = np.einsum('ijk,k->ij', reduced_basis, coefficients)
        np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.asarray(jacobian), reduced_basis, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.asarray(actual), np.asarray(actual).conj().T, rtol=1e-06, atol=1e-07)
    eager_sentence = PauliSentence({word: examples[0][index] for index, word in enumerate(words)})
    eager_result = _taper_pauli_sentence(eager_sentence, generators, paulixops, [sector])
    expected_eager = np.einsum('ijk,k->ij', reduced_basis, examples[0])
    np.testing.assert_allclose(qml.matrix(eager_result, wire_order=[0]), expected_eager, rtol=1e-06, atol=1e-07)
