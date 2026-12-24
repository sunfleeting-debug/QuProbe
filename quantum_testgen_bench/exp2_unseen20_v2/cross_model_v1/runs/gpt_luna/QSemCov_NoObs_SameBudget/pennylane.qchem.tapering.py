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
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _build_callables, _build_generator, _kernel, _split_pauli_sentence, _taper_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)

def test_qsc_noobs_r1_kernel_gf2_basis_and_residuals_s3_1():
    matrix = np.array([[1, 0, 1, 1], [0, 1, 1, 0]], dtype=int)
    vectors = _kernel(matrix)
    np.testing.assert_array_equal(vectors, np.array([[1, 1, 1, 0], [1, 0, 0, 1]], dtype=int))
    np.testing.assert_array_equal(matrix @ vectors.T % 2, np.zeros((2, 2), dtype=int))

def test_qsc_noobs_r1_pauli_sentence_chunks_preserve_complex_coefficients_s3_2():
    coefficients = [0.3 + 0.2j, -0.7j, 1.1, -0.4 + 0.6j, 0.9 - 0.1j]
    words = [PauliWord({0: 'I'}), PauliWord({0: 'X'}), PauliWord({0: 'Y'}), PauliWord({0: 'Z'}), PauliWord({0: 'X', 1: 'Y'})]
    sentence = PauliSentence(dict(zip(words, coefficients)))
    chunks = list(_split_pauli_sentence(sentence, max_size=2))
    assert [len(chunk) for chunk in chunks] == [2, 2, 1]
    assert list(_split_pauli_sentence(PauliSentence({}), max_size=2)) == []
    assert [word for chunk in chunks for word in chunk] == words
    np.testing.assert_allclose([chunk[word] for chunk in chunks for word in chunk], coefficients, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_symmetry_generator_commutes_with_phase_rich_hamiltonian_s3_3():
    h = 0.37 * qml.X(0) + 0.23 * qml.Y(0) - 0.41 * qml.Z(1)
    generators = symmetry_generators(h)
    assert len(generators) == 1
    np.testing.assert_allclose(qml.matrix(generators[0], wire_order=[0, 1]), np.kron(I, Z), rtol=1e-06, atol=1e-07)
    h_matrix = qml.matrix(h, wire_order=[0, 1])
    g_matrix = qml.matrix(generators[0], wire_order=[0, 1])
    np.testing.assert_allclose(h_matrix @ g_matrix, g_matrix @ h_matrix, atol=1e-07)

@pytest.mark.parametrize('sector', [-1, 1])
def test_qsc_noobs_r1_taper_complex_pauli_coefficients_both_sectors_s3_4(sector):
    coefficients = {PauliWord({0: 'I'}): 0.37, PauliWord({0: 'Z'}): 0.2 + 0.13j, PauliWord({1: 'Y'}): -0.41 + 0.22j, PauliWord({0: 'Z', 1: 'X'}): 0.17 - 0.08j, PauliWord({1: 'Z'}): 0.09}
    sentence = PauliSentence(coefficients)
    generators, x_ops = ([qml.Z(0)], [qml.X(0)])
    expected = (0.37 + sector * (0.2 + 0.13j)) * I + (-0.41 + 0.22j) * Y + sector * (0.17 - 0.08j) * X + 0.09 * Z
    for result in (_taper_pauli_sentence(sentence, generators, x_ops, [sector]), taper(sentence.operation(wire_order=[0, 1]), generators, x_ops, [sector])):
        np.testing.assert_allclose(qml.matrix(result, wire_order=[0]), expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_optimal_sector_parity_and_electron_preconditions_s3_5():
    h = qml.Z(0) + 0.3 * qml.Z(1) - 0.2 * qml.Z(2)
    generators = [qml.Z(0) @ qml.Z(1), qml.Z(1) @ qml.Z(2)]
    assert optimal_sector(h, generators, active_electrons=1) == [-1, 1]
    assert optimal_sector(h, generators, active_electrons=2) == [1, -1]
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(h, generators, active_electrons=0)
    with pytest.raises(ValueError, match='active orbitals'):
        optimal_sector(h, generators, active_electrons=4)

def test_qsc_noobs_r1_taper_hf_preserves_untapered_occupied_orbital_s3_6():
    bits = taper_hf(generators=[qml.Z(1)], paulixops=[qml.X(1)], paulix_sector=[1], num_electrons=1, num_wires=2)
    np.testing.assert_array_equal(bits, np.array([1]))

def test_qsc_noobs_r1_build_callables_and_validate_generator_contract_s3_7():
    operation, generator = _build_callables(qml.RX, op_wires=[0], op_gen=lambda wires: -0.5 * qml.X(wires=wires))
    np.testing.assert_allclose(qml.matrix(operation), qml.matrix(qml.RX(1.0, wires=0)))
    np.testing.assert_allclose(qml.matrix(generator), -0.5 * X)
    with pytest.raises(ValueError, match='op_wires'):
        _build_callables(qml.RX)
    with pytest.raises(TypeError, match='only required keyword argument'):
        _build_callables(qml.RX, op_wires=[0], op_gen=lambda parameter, wires: parameter)

def test_qsc_noobs_r1_taper_operation_phase_sensitive_action_and_commutator_s3_8():
    generators, x_ops, sector = ([qml.Z(0)], [qml.X(0)], [1])
    angle = 0.73
    tapered = taper_operation(qml.RX(angle, wires=1), generators, x_ops, sector, wire_order=[0, 1])
    product = np.eye(2, dtype=complex)
    for op in tapered:
        product = product @ qml.matrix(op, wire_order=[0])
    np.testing.assert_allclose(product, np.cos(angle / 2) * I - 1j * np.sin(angle / 2) * X, rtol=1e-06, atol=1e-07)
    assert abs(product[0, 1].imag) > 0.1
    callable_tapered = taper_operation(qml.RX, generators, x_ops, sector, wire_order=[0, 1], op_wires=[1])
    callable_product = np.eye(2, dtype=complex)
    for op in callable_tapered(angle):
        callable_product = callable_product @ qml.matrix(op, wire_order=[0])
    np.testing.assert_allclose(callable_product, product, rtol=1e-06, atol=1e-07)
    assert taper_operation(qml.RX(angle, wires=0), generators, x_ops, sector, wire_order=[0, 1]) == []

# === Segment 4 ===
import numpy as np
import pennylane as qml
import pytest
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _build_callables, _build_generator, _kernel, _split_pauli_sentence, _taper_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)

def test_qsc_noobs_r1_generator_parametric_and_nonparametric_phase_semantics_s4_1():
    rx_generator = _build_generator(qml.RX(0.73, wires=0), wire_order=[0])
    np.testing.assert_allclose(qml.matrix(rx_generator, wire_order=[0]), -0.5 * X)
    s_generator = _build_generator(qml.S(0), wire_order=[0])
    np.testing.assert_allclose(qml.matrix(s_generator, wire_order=[0]), np.pi / 4 * Z, atol=1e-07)
    generated = qml.matrix(qml.exp(s_generator.operation(), -1j), wire_order=[0])
    target = qml.matrix(qml.S(0), wire_order=[0])
    np.testing.assert_allclose(abs(np.trace(target.conj().T @ generated)) / 2, 1.0, atol=1e-07)
    with pytest.raises(ValueError, match='correct generator'):
        _build_generator(qml.RX(0.73, wires=0), [0], op_gen=0.5 * qml.X(0))
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(qml.RX(0.73, wires=0), [0], op_gen='X')

# === Segment 5 ===
import numpy as np
import pennylane as qml
import pytest
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _taper_pauli_sentence, taper_hf, taper_operation

def test_qsc_noobs_r2_taper_operation_queues_only_the_tapered_exponential_s5_1():
    theta = 0.73
    generator = qml.Z(0)
    pauli_x = qml.X(0)
    with qml.queuing.AnnotatedQueue() as queue:
        original = qml.RX(theta, wires=1)
        returned = taper_operation(original, [generator], [pauli_x], [1], wire_order=[0, 1])
    queued = list(queue.queue)
    assert original not in queued
    assert returned is None
    assert len(queued) == 1
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = np.cos(theta / 2) * np.eye(2) - 1j * np.sin(theta / 2) * x
    np.testing.assert_allclose(qml.matrix(queued[0], wire_order=[0]), expected, rtol=1e-06, atol=1e-07)
    unqueued = taper_operation(qml.RX(theta, wires=1), [generator], [pauli_x], [1], wire_order=[0, 1])
    assert len(unqueued) == 1
    np.testing.assert_allclose(qml.matrix(unqueued[0], wire_order=[0]), expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_taper_pauli_sentence_retains_an_idle_output_wire_s5_2():
    sentence = PauliSentence({PauliWord({1: 'Z'}): 0.7, PauliWord({0: 'X', 2: 'Z'}): 0.2, PauliWord({2: 'Z'}): -0.2})
    tapered = _taper_pauli_sentence(sentence, [qml.Z(0)], [qml.X(0)], [1])
    assert tapered.wires.toset() == {0, 1}
    z = np.diag([1.0, -1.0])
    np.testing.assert_allclose(qml.matrix(tapered, wire_order=[0, 1]), 0.7 * np.kron(z, np.eye(2)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_taper_hf_pads_an_unoccupied_remaining_wire_s5_3():
    tapered_bits = taper_hf([qml.Z(0) @ qml.Z(1) @ qml.Z(2)], [qml.X(2)], [1], num_electrons=1, num_wires=3)
    np.testing.assert_array_equal(tapered_bits, np.array([1, 0]))

def test_qsc_noobs_r2_taper_pauli_sentence_with_abstract_jax_coefficient_s5_4():
    jax = pytest.importorskip('jax')
    jnp = pytest.importorskip('jax.numpy')

    def tapered_matrix(coefficient):
        sentence = PauliSentence({PauliWord({1: 'Y'}): coefficient})
        operator = _taper_pauli_sentence(sentence, [qml.Z(0)], [qml.X(0)], [1])
        return qml.matrix(operator, wire_order=[0])
    coefficient = 0.37
    result = np.asarray(jax.jit(tapered_matrix)(jnp.asarray(coefficient)))
    expected = coefficient * np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from pennylane.pauli import PauliSentence, PauliWord
from pennylane.qchem.tapering import _build_callables, _build_generator, _kernel, _split_pauli_sentence, _taper_pauli_sentence, clifford, optimal_sector, paulix_ops

def test_qsc_noobs_r2_close_kernel_rank_and_nullspace_identity_s6_1():
    binary = np.array([[1, 0, 1], [0, 1, 1]], dtype=int)
    nullspace = _kernel(binary)
    np.testing.assert_array_equal(nullspace, np.array([[1, 1, 1]], dtype=int))
    np.testing.assert_array_equal(binary @ nullspace.T % 2, np.zeros((2, 1), dtype=int))
    assert nullspace.shape == (1, 3)
    assert np.linalg.matrix_rank(binary.astype(float)) == 2

def test_qsc_noobs_r2_close_split_pauli_sentence_preserves_complex_coefficients_s6_2():
    sentence = PauliSentence({PauliWord({0: 'X'}): 0.25 + 0.75j, PauliWord({0: 'Y'}): -1.5 + 0.125j, PauliWord({1: 'Z'}): 2.0 - 0.5j, PauliWord({0: 'Z', 1: 'X'}): -0.375 - 0.625j, PauliWord({}): 0.2j})
    chunks = list(_split_pauli_sentence(sentence, max_size=2))
    assert [len(chunk) for chunk in chunks] == [2, 2, 1]
    reconstructed = PauliSentence({})
    for chunk in chunks:
        reconstructed += chunk
    assert set(reconstructed.keys()) == set(sentence.keys())
    for word in sentence:
        np.testing.assert_allclose(reconstructed[word], sentence[word], rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_close_clifford_hadamard_conjugation_quantitatively_s6_3():
    generators = [qml.Z(0)]
    paulix_ops = [qml.X(0)]
    transformed = clifford(generators, paulix_ops)
    expected = (qml.X(0) + qml.Z(0)) / np.sqrt(2)
    actual_matrix = qml.matrix(transformed, wire_order=[0])
    expected_matrix = qml.matrix(expected, wire_order=[0])
    overlap = abs(np.trace(expected_matrix.conj().T @ actual_matrix)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-07, atol=1e-08)
    for pauli in (qml.X(0), qml.Y(0), qml.Z(0)):
        pauli_matrix = qml.matrix(pauli, wire_order=[0])
        heisenberg = np.real(np.trace(actual_matrix.conj().T @ pauli_matrix @ actual_matrix @ pauli_matrix)) / 2
        expected_heisenberg = np.real(np.trace(expected_matrix.conj().T @ pauli_matrix @ expected_matrix @ pauli_matrix)) / 2
        np.testing.assert_allclose(heisenberg, expected_heisenberg, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r2_close_taper_complex_fractional_pauli_coefficients_s6_4():
    coeff_z = 0.375 + 0.625j
    coeff_x = -1.25 + 0.2j
    sentence = PauliSentence({PauliWord({0: 'Z'}): coeff_z, PauliWord({1: 'X'}): coeff_x})
    tapered = _taper_pauli_sentence(sentence, generators=[qml.Z(0)], paulixops=[qml.X(0)], paulix_sector=[-1])
    actual = qml.matrix(tapered, wire_order=[0])
    expected = qml.matrix(-coeff_z * qml.Identity(0) + coeff_x * qml.X(0), wire_order=[0])
    np.testing.assert_allclose(actual, expected, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.trace(actual), -2.0 * coeff_z, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(np.trace(qml.matrix(qml.X(0), wire_order=[0]).conj().T @ actual) / 2, coeff_x, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r2_close_optimal_sector_parity_for_fractional_electron_sectors_s6_5():
    hamiltonian = qml.Hamiltonian([0.7, -0.2, 0.31], [qml.Z(0) @ qml.Z(1), qml.Z(1) @ qml.Z(2), qml.X(0)])
    generators = [qml.Z(0) @ qml.Z(1), qml.Z(1) @ qml.Z(2)]
    np.testing.assert_array_equal(optimal_sector(hamiltonian, generators, active_electrons=1), np.array([-1, 1]))
    np.testing.assert_array_equal(optimal_sector(hamiltonian, generators, active_electrons=2), np.array([1, -1]))

def test_qsc_noobs_r2_close_build_callables_instantiates_operation_and_generator_s6_6():
    operation, generator = _build_callables(qml.RX, op_wires=[0], op_gen=lambda wires: qml.PauliZ(wires[0]))
    assert isinstance(operation, qml.RX)
    assert operation.wires.tolist() == [0]
    np.testing.assert_allclose(operation.parameters, np.array([1.0]))
    assert isinstance(generator, qml.PauliZ)
    assert generator.wires.tolist() == [0]
