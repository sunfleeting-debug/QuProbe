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
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _build_callables, _build_generator, _kernel, _split_pauli_sentence, _taper_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)

def test_qsc_r1_symmetry_generators_read_x_and_y_lookup_keys_s3_1():
    for h, expected in ((qml.X(0), X), (qml.Y(0), Y)):
        generators = symmetry_generators(h)
        assert len(generators) == 1
        actual = np.asarray(qml.matrix(generators[0], wire_order=[0]))
        np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
        assert np.max(np.abs(actual - I)) > 0.5
    y_matrix = np.asarray(qml.matrix(symmetry_generators(qml.Y(0))[0]))
    np.testing.assert_allclose(y_matrix[0, 1], -1j, atol=1e-07)
    np.testing.assert_allclose(y_matrix[1, 0], 1j, atol=1e-07)

def test_qsc_r1_taper_operation_queues_phase_rich_exponential_s3_2():
    theta = 0.73
    generators = [qml.Z(0)]
    x_ops = [qml.X(0)]
    tapered = taper_operation(qml.RZ, generators, x_ops, [-1], wire_order=[0, 1], op_wires=1)
    with qml.queuing.AnnotatedQueue() as queue:
        tapered(theta)
    assert len(queue.queue) == 1
    queued_matrix = np.asarray(qml.matrix(queue.queue[0], wire_order=[0]))
    expected = np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])
    np.testing.assert_allclose(queued_matrix, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(queued_matrix.imag)) > 0.3
    returned = tapered(theta)
    assert len(returned) == 1
    np.testing.assert_allclose(np.asarray(qml.matrix(returned[0], wire_order=[0])), expected, rtol=1e-06, atol=1e-07)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    evolved = queued_matrix @ plus
    np.testing.assert_allclose(np.vdot(evolved, X @ evolved).real, np.cos(theta), atol=1e-07)
    np.testing.assert_allclose(np.vdot(evolved, Y @ evolved).real, np.sin(theta), atol=1e-07)

def test_qsc_r1_binary_kernel_has_exact_nontrivial_gf2_basis_s3_3():
    reduced = np.array([[1, 0, 1, 1], [0, 1, 1, 0]], dtype=int)
    basis = _kernel(reduced)
    expected = np.array([[1, 1, 1, 0], [1, 0, 0, 1]], dtype=int)
    np.testing.assert_array_equal(basis, expected)
    np.testing.assert_array_equal(reduced @ basis.T % 2, np.zeros((2, 2), dtype=int))
    assert np.linalg.matrix_rank(basis.astype(float)) == 2

def test_qsc_r1_pauli_sentence_split_preserves_complex_coefficients_s3_4():
    sentence = PauliSentence({PauliWord({0: 'I'}): 0.13 + 0.07j, PauliWord({0: 'X'}): -0.31 + 0.19j, PauliWord({0: 'Y'}): 0.41 - 0.23j, PauliWord({0: 'Z'}): -0.29})
    chunks = list(_split_pauli_sentence(sentence, max_size=2))
    assert [len(chunk) for chunk in chunks] == [2, 2]
    reconstructed = PauliSentence({})
    for chunk in chunks:
        reconstructed += chunk
    for word, coefficient in sentence.items():
        np.testing.assert_allclose(reconstructed[word], coefficient, atol=1e-12)
    assert reconstructed[PauliWord({0: 'Y'})].imag == pytest.approx(-0.23)

def test_qsc_r1_clifford_and_taper_have_exact_odd_y_matrix_and_sectors_s3_5():
    generators = [qml.Z(0)]
    x_ops = paulix_ops(generators, 2)
    assert len(x_ops) == 1
    np.testing.assert_allclose(np.asarray(qml.matrix(x_ops[0], wire_order=[0])), X, atol=1e-07)
    unitary = np.asarray(qml.matrix(clifford(generators, x_ops), wire_order=[0]))
    expected_unitary = (X + Z) / np.sqrt(2)
    np.testing.assert_allclose(unitary, expected_unitary, atol=1e-07)
    np.testing.assert_allclose(unitary @ Z @ unitary.conj().T, X, atol=1e-07)
    h = qml.sum(qml.s_prod(0.37, qml.Y(1)), qml.s_prod(0.23, qml.Z(0) @ qml.Z(1)), qml.s_prod(0.11, qml.Z(0)))
    for sector in (-1, 1):
        expected = 0.37 * Y + sector * (0.23 * Z + 0.11 * I)
        from_public = np.asarray(qml.matrix(taper(h, generators, x_ops, [sector]), wire_order=[0]))
        from_sentence = np.asarray(qml.matrix(_taper_pauli_sentence(pauli_sentence(h), generators, x_ops, [sector]), wire_order=[0]))
        np.testing.assert_allclose(from_public, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(from_sentence, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(from_public[0, 1], -0.37j, atol=1e-07)
        np.testing.assert_allclose(from_public[1, 0], 0.37j, atol=1e-07)

def test_qsc_r1_optimal_sector_tracks_hartree_fock_parity_and_rejects_bounds_s3_6():
    h = qml.Z(0) + qml.Z(1) + qml.Z(2)
    generators = [qml.Z(0) @ qml.Z(2), qml.Z(1) @ qml.Z(2)]
    assert optimal_sector(h, generators, active_electrons=1) == [-1, 1]
    assert optimal_sector(h, generators, active_electrons=2) == [-1, -1]
    assert optimal_sector(h, generators, active_electrons=3) == [1, 1]
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(h, generators, active_electrons=0)
    with pytest.raises(ValueError, match='orbitals'):
        optimal_sector(h, generators, active_electrons=4)

def test_qsc_r1_build_callables_and_explicit_generator_validate_gate_semantics_s3_7():
    operation, generator = _build_callables(qml.RZ, op_wires=0, op_gen=lambda *, wires: qml.s_prod(-0.5, qml.Z(wires)))
    expected_gate = np.diag([np.exp(-0.5j), np.exp(0.5j)])
    np.testing.assert_allclose(np.asarray(qml.matrix(operation)), expected_gate, atol=1e-07)
    np.testing.assert_allclose(np.asarray(qml.matrix(generator)), -0.5 * Z, atol=1e-07)
    checked = _build_generator(operation, wire_order=[0], op_gen=generator)
    np.testing.assert_allclose(np.asarray(qml.matrix(checked.operation(wire_order=[0]))), -0.5 * Z, atol=1e-07)
    with pytest.raises(ValueError, match='op_wires'):
        _build_callables(qml.RZ)
    with pytest.raises(ValueError, match='correct generator'):
        _build_generator(qml.RZ(0.73, wires=0), [0], op_gen=qml.X(0))

# === Segment 4 ===
import numpy as np
import pennylane as qml
from pennylane.qchem.tapering import _build_generator, taper_hf
I = np.eye(2, dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)

def test_qsc_r1_nonparametric_complex_gate_logarithm_has_imaginary_generator_s4_1():
    gate = qml.CY(wires=[0, 1])
    generator = _build_generator(gate, wire_order=[0, 1])
    actual = np.asarray(qml.matrix(generator.operation(wire_order=[0, 1]), wire_order=[0, 1]))
    expected = np.pi / 4 * (np.kron(Z, I) + np.kron(I, Y) - np.kron(Z, Y))
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(actual), 0, atol=1e-07)
    np.testing.assert_allclose(actual[2, 3], -0.5j * np.pi, atol=1e-07)
    np.testing.assert_allclose(actual[3, 2], 0.5j * np.pi, atol=1e-07)
    assert np.max(np.abs(actual.imag)) > 0.7

def test_qsc_r1_tapered_hartree_fock_unoccupied_surviving_wire_s4_2():
    bits = taper_hf(generators=[qml.Z(0)], paulixops=[qml.X(0)], paulix_sector=[-1], num_electrons=1, num_wires=2)
    np.testing.assert_array_equal(np.asarray(bits), np.array([], dtype=int))

# === Segment 5 ===
import numpy as np
import pennylane as qml
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _taper_pauli_sentence, taper_hf

def test_qsc_r2_taper_hf_maps_occupied_remaining_wire_and_pads_tapered_state_s5_1():
    generators = [qml.PauliZ(0)]
    paulix_ops = [qml.PauliX(0)]
    tapered_hf = taper_hf(generators, paulix_ops, [-1], num_electrons=2, num_wires=2)
    np.testing.assert_array_equal(tapered_hf, np.array([1], dtype=int))
    assert tapered_hf.dtype.kind == 'i'
    assert tapered_hf.shape == (1,)

def test_qsc_r2_taper_pauli_sentence_restores_missing_identity_wires_s5_2():
    ps_h = PauliSentence({PauliWord({1: 'I'}): 2.0})
    generators = [qml.PauliZ(0)]
    paulix_ops = [qml.PauliX(0)]
    tapered = _taper_pauli_sentence(ps_h, generators, paulix_ops, [-1])
    np.testing.assert_allclose(qml.matrix(tapered), np.array(2.0 + 0j), rtol=1e-06, atol=1e-07)
    assert set(tapered.wires) == set()
