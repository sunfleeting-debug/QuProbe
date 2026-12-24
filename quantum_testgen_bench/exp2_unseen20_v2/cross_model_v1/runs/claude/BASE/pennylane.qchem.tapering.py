# === Segment 0 ===
import numpy as np
import pennylane as qml
import pytest
from pennylane.qchem.tapering import _build_callables, _build_generator, _kernel, _split_pauli_sentence, _taper_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def test_kernel_returns_exact_binary_nullspace_and_handles_full_rank_matrix_s0_1():
    rref = np.array([[1, 0, 1, 1], [0, 1, 1, 0]], dtype=int)
    nullspace = _kernel(rref)
    expected = np.array([[1, 1, 1, 0], [1, 0, 0, 1]], dtype=int)
    assert np.array_equal(nullspace, expected)
    assert np.array_equal(rref @ nullspace.T % 2, np.zeros((2, 2), dtype=int))
    assert np.linalg.matrix_rank(nullspace.astype(float)) == 2
    full_rank_nullspace = _kernel(np.eye(3, dtype=int))
    assert full_rank_nullspace.shape == (0, 3)
    assert full_rank_nullspace.dtype == int

def test_symmetry_generators_finds_unique_generator_and_commutes_with_hamiltonian_s0_2():
    hamiltonian = 0.1 * qml.Identity(0) + 0.7 * qml.Z(0) + 0.3 * qml.Z(1) + 0.2 * (qml.X(0) @ qml.X(1))
    generators = symmetry_generators(hamiltonian)
    assert len(generators) == 1
    generator_matrix = qml.matrix(generators[0], wire_order=[0, 1])
    expected_generator = np.kron(qml.matrix(qml.Z(0)), qml.matrix(qml.Z(0)))
    hamiltonian_matrix = qml.matrix(hamiltonian, wire_order=[0, 1])
    assert np.allclose(generator_matrix, expected_generator, atol=1e-10)
    assert np.allclose(generator_matrix.conj().T, generator_matrix, atol=1e-10)
    assert np.allclose(generator_matrix @ generator_matrix, np.eye(4), atol=1e-10)
    assert np.allclose(generator_matrix @ hamiltonian_matrix, hamiltonian_matrix @ generator_matrix, atol=1e-10)

def test_paulix_ops_selects_anticommuting_wire_and_clifford_has_expected_action_s0_3():
    generator = qml.Z(0) @ qml.Z(1)
    generators = [generator]
    x_ops = paulix_ops(generators, num_qubits=2)
    assert len(x_ops) == 1
    assert list(x_ops[0].wires) == [1]
    generator_matrix = qml.matrix(generator, wire_order=[0, 1])
    x_matrix = qml.matrix(x_ops[0], wire_order=[0, 1])
    assert np.allclose(generator_matrix @ x_matrix + x_matrix @ generator_matrix, 0.0)
    cliff = clifford(generators, x_ops)
    cliff_matrix = qml.matrix(cliff, wire_order=[0, 1])
    expected = (np.kron(np.eye(2), qml.matrix(qml.X(0))) + np.kron(qml.matrix(qml.Z(0)), qml.matrix(qml.Z(0)))) / np.sqrt(2)
    assert np.allclose(cliff_matrix, expected, atol=1e-10)
    assert np.allclose(cliff_matrix.conj().T, cliff_matrix, atol=1e-10)
    assert np.allclose(cliff_matrix @ cliff_matrix, np.eye(4), atol=1e-10)
    assert np.allclose(cliff_matrix @ generator_matrix @ cliff_matrix, x_matrix, atol=1e-10)
    rng = np.random.default_rng(42)
    state = rng.normal(size=4) + 1j * rng.normal(size=4)
    state /= np.linalg.norm(state)
    transformed = cliff_matrix @ state
    assert np.isclose(np.linalg.norm(transformed), 1.0, atol=1e-12)
    assert np.allclose(cliff_matrix @ transformed, state, atol=1e-10)

def test_split_pauli_sentence_preserves_order_coefficients_and_all_terms_s0_4():
    words = [qml.pauli.PauliWord({}), qml.pauli.PauliWord({0: 'X'}), qml.pauli.PauliWord({0: 'Y'}), qml.pauli.PauliWord({0: 'Z'}), qml.pauli.PauliWord({0: 'X', 1: 'Z'})]
    coefficients = [0.25, -1.5, 2j, 3.25, -0.75 + 0.5j]
    sentence = qml.pauli.PauliSentence(dict(zip(words, coefficients, strict=True)))
    chunks = list(_split_pauli_sentence(sentence, max_size=2))
    assert [len(chunk) for chunk in chunks] == [2, 2, 1]
    assert [word for chunk in chunks for word in chunk] == words
    assert np.allclose([value for chunk in chunks for value in chunk.values()], coefficients, atol=0.0)
    reconstructed = qml.pauli.PauliSentence()
    for chunk in chunks:
        reconstructed += chunk
    assert reconstructed == sentence
    with pytest.raises(ValueError):
        list(_split_pauli_sentence(sentence, max_size=0))

@pytest.mark.parametrize('sector', [-1, 1])
def test_taper_matches_analytic_reduced_hamiltonian_in_each_symmetry_sector_s0_5(sector):
    hamiltonian = 0.1 * qml.Identity(0) + 0.7 * qml.Z(0) + 0.3 * qml.Z(1) + 0.2 * (qml.X(0) @ qml.X(1))
    generators = [qml.Z(0) @ qml.Z(1)]
    x_ops = [qml.X(1)]
    tapered = taper(hamiltonian, generators, x_ops, [sector])
    tapered_matrix = qml.matrix(tapered, wire_order=[0])
    expected = 0.1 * np.eye(2) + (0.7 + 0.3 * sector) * qml.matrix(qml.Z(0)) + 0.2 * sector * qml.matrix(qml.X(0))
    expected_eigenvalues = 0.1 + np.array([-np.sqrt((0.7 + 0.3 * sector) ** 2 + 0.2 ** 2), np.sqrt((0.7 + 0.3 * sector) ** 2 + 0.2 ** 2)])
    assert list(tapered.wires) == [0]
    assert np.allclose(tapered_matrix, expected, atol=1e-10)
    assert np.allclose(tapered_matrix, tapered_matrix.conj().T, atol=1e-10)
    assert np.allclose(np.linalg.eigvalsh(tapered_matrix), expected_eigenvalues, atol=1e-10)
    assert np.isclose(np.trace(tapered_matrix), 0.2, atol=1e-10)

def test_taper_preserves_complex_coefficients_and_retains_inactive_identity_wire_s0_6():
    generators = [qml.Z(0) @ qml.Z(1)]
    x_ops = [qml.X(1)]
    coefficient = 1.25 - 0.4j
    nonhermitian = coefficient * (qml.X(0) @ qml.X(1))
    tapered_complex = taper(nonhermitian, generators, x_ops, [-1])
    expected_complex = -coefficient * qml.matrix(qml.X(0))
    assert np.allclose(qml.matrix(tapered_complex, wire_order=[0]), expected_complex, atol=1e-10)
    tapered_scalar = taper(qml.Z(0) @ qml.Z(1), generators, x_ops, [-1])
    assert list(tapered_scalar.wires) == [0]
    assert np.allclose(qml.matrix(tapered_scalar, wire_order=[0]), -np.eye(2), atol=1e-10)

def test_private_taper_pauli_sentence_agrees_with_public_taper_s0_7():
    hamiltonian = -0.2 * qml.Identity(0) + 0.6 * qml.Z(0) - 0.4 * qml.Z(1) + 0.15 * (qml.X(0) @ qml.X(1))
    generators = [qml.Z(0) @ qml.Z(1)]
    x_ops = [qml.X(1)]
    sentence = qml.pauli.pauli_sentence(hamiltonian)
    private_result = _taper_pauli_sentence(sentence, generators, x_ops, [1])
    public_result = taper(hamiltonian, generators, x_ops, [1])
    assert np.allclose(qml.matrix(private_result, wire_order=[0]), qml.matrix(public_result, wire_order=[0]), atol=1e-10)

def test_optimal_sector_matches_hartree_fock_parities_and_validates_electron_count_s0_8():
    qubit_operator = 0.4 * qml.Z(0) - 0.2 * qml.Z(1) + 0.1 * (qml.X(0) @ qml.X(1))
    parity_generator = qml.Z(0) @ qml.Z(1)
    assert optimal_sector(qubit_operator, [parity_generator], active_electrons=1) == [-1]
    assert optimal_sector(qubit_operator, [parity_generator], active_electrons=2) == [1]
    single_wire_generators = [qml.Z(0), qml.Z(1)]
    assert optimal_sector(qubit_operator, single_wire_generators, active_electrons=1) == [-1, 1]
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(qubit_operator, [parity_generator], active_electrons=0)
    with pytest.raises(ValueError, match='active orbitals'):
        optimal_sector(qubit_operator, [parity_generator], active_electrons=3)

def test_taper_hf_returns_expected_reduced_occupation_states_s0_9():
    generators = [qml.Z(0) @ qml.Z(1)]
    x_ops = [qml.X(1)]
    vacuum = taper_hf(generators, x_ops, paulix_sector=[1], num_electrons=0, num_wires=2)
    one_electron = taper_hf(generators, x_ops, paulix_sector=[-1], num_electrons=1, num_wires=2)
    two_electron = taper_hf(generators, x_ops, paulix_sector=[1], num_electrons=2, num_wires=2)
    assert np.array_equal(vacuum, np.array([0], dtype=int))
    assert np.array_equal(one_electron, np.array([1], dtype=int))
    assert np.array_equal(two_electron, np.array([1], dtype=int))
    assert vacuum.dtype == int
    assert one_electron.dtype == int
    assert two_electron.dtype == int

def test_build_callables_instantiates_operation_and_generator_and_checks_arguments_s0_10():

    def generator_fn(wires):
        return -0.5 * qml.X(wires=wires)
    operation, generator = _build_callables(qml.RX, op_wires=[0], op_gen=generator_fn)
    assert isinstance(operation, qml.RX)
    assert list(operation.wires) == [0]
    assert np.allclose(operation.parameters, [1.0])
    assert np.allclose(qml.matrix(operation), qml.matrix(qml.RX(1.0, wires=0)), atol=1e-10)
    assert np.allclose(qml.matrix(generator, wire_order=[0]), -0.5 * qml.matrix(qml.X(0)), atol=1e-10)
    unchanged_operation = qml.RY(0.37, wires=1)
    returned_operation, returned_generator = _build_callables(unchanged_operation)
    assert returned_operation is unchanged_operation
    assert returned_generator is None
    with pytest.raises(ValueError, match='Wires for the operation'):
        _build_callables(qml.RX)

    def invalid_generator(required_argument, wires):
        return required_argument * qml.Z(wires=wires)
    with pytest.raises(TypeError, match='only required keyword argument'):
        _build_callables(qml.RX(0.2, wires=0), op_wires=[0], op_gen=invalid_generator)

def test_build_generator_handles_parametric_nonparametric_and_user_supplied_generators_s0_11():
    rx_generator = _build_generator(qml.RX(0.37, wires=0), wire_order=[0])
    rx_generator_matrix = qml.matrix(rx_generator.operation(), wire_order=[0])
    assert np.allclose(rx_generator_matrix, -0.5 * qml.matrix(qml.X(0)), atol=1e-10)
    hadamard_generator = _build_generator(qml.Hadamard(0), wire_order=[0])
    hadamard_generator_matrix = qml.matrix(hadamard_generator.operation(), wire_order=[0])
    expected_hadamard_generator = np.pi / (2 * np.sqrt(2)) * (qml.matrix(qml.X(0)) + qml.matrix(qml.Z(0)))
    assert np.allclose(hadamard_generator_matrix, expected_hadamard_generator, atol=1e-09)
    generated_hadamard = qml.math.expm(1j * hadamard_generator_matrix)
    hadamard_matrix = qml.matrix(qml.Hadamard(0))
    phase = np.vdot(hadamard_matrix, generated_hadamard) / np.vdot(hadamard_matrix, hadamard_matrix)
    assert np.isclose(abs(phase), 1.0, atol=1e-10)
    assert np.allclose(generated_hadamard, phase * hadamard_matrix, atol=1e-09)
    supplied_generator = -0.5 * qml.X(0)
    validated = _build_generator(qml.RX(0.37, wires=0), wire_order=[0], op_gen=supplied_generator)
    assert np.allclose(qml.matrix(validated.operation(), wire_order=[0]), -0.5 * qml.matrix(qml.X(0)), atol=1e-10)
    with pytest.raises(ValueError, match='valid operator'):
        _build_generator(qml.RX(0.2, wires=0), wire_order=[0], op_gen=np.eye(2))
    with pytest.raises(ValueError, match='correct generator'):
        _build_generator(qml.RX(0.2, wires=0), wire_order=[0], op_gen=-0.5 * qml.Z(0))
    with pytest.raises(NotImplementedError, match='not implemented'):
        _build_generator(qml.QubitUnitary(np.eye(2, dtype=complex), wires=0), wire_order=[0])

def test_taper_operation_noncallable_matches_analytic_reduced_rotation_s0_12():
    generators = [qml.Z(0) @ qml.Z(1)]
    x_ops = [qml.X(1)]
    theta = 0.43
    tapered_ops = taper_operation(qml.IsingXX(theta, wires=[0, 1]), generators, x_ops, paulix_sector=[-1], wire_order=[0, 1])
    assert len(tapered_ops) == 1
    actual = qml.matrix(tapered_ops[0], wire_order=[0])
    expected = qml.matrix(qml.RX(-theta, wires=0))
    assert np.allclose(actual, expected, atol=1e-10)
    assert np.allclose(actual.conj().T @ actual, np.eye(2), atol=1e-10)
    assert np.isclose(np.linalg.det(actual), 1.0, atol=1e-10)

def test_taper_operation_callable_returns_correct_ops_and_queues_them_s0_13():
    generators = [qml.Z(0) @ qml.Z(1)]
    x_ops = [qml.X(1)]
    theta = -0.29
    tapered_ising_xx = taper_operation(qml.IsingXX, generators, x_ops, paulix_sector=[-1], wire_order=[0, 1], op_wires=[0, 1])
    returned_ops = tapered_ising_xx(theta)
    assert len(returned_ops) == 1
    assert np.allclose(qml.matrix(returned_ops[0], wire_order=[0]), qml.matrix(qml.RX(-theta, wires=0)), atol=1e-10)
    with qml.tape.QuantumTape() as tape:
        tapered_ising_xx(theta)
    assert len(tape.operations) == 1
    assert np.allclose(qml.matrix(tape.operations[0], wire_order=[0]), qml.matrix(qml.RX(-theta, wires=0)), atol=1e-10)

def test_taper_operation_supports_callable_generator_and_discards_noncommuting_gate_s0_14():
    generators = [qml.Z(0) @ qml.Z(1)]
    x_ops = [qml.X(1)]
    theta = 0.61

    def rz_generator(wires):
        return -0.5 * qml.Z(wires=wires)
    tapered_rz = taper_operation(qml.RZ, generators, x_ops, paulix_sector=[-1], wire_order=[0, 1], op_wires=0, op_gen=rz_generator)
    rz_ops = tapered_rz(theta)
    assert len(rz_ops) == 1
    assert np.allclose(qml.matrix(rz_ops[0], wire_order=[0]), qml.matrix(qml.RZ(theta, wires=0)), atol=1e-10)
    tapered_rx = taper_operation(qml.RX, generators, x_ops, paulix_sector=[-1], wire_order=[0, 1], op_wires=0)
    assert tapered_rx(theta) == []
    with qml.tape.QuantumTape() as tape:
        tapered_rx(theta)
    assert len(tape.operations) == 0

def test_taper_operation_nonparametric_gate_is_reproduced_up_to_global_phase_s0_15():
    generators = [qml.Z(0) @ qml.Z(1)]
    x_ops = [qml.X(1)]
    tapered_ops = taper_operation(qml.Z(0), generators, x_ops, paulix_sector=[-1], wire_order=[0, 1])
    assert len(tapered_ops) == 1
    actual = qml.matrix(tapered_ops[0], wire_order=[0])
    target = qml.matrix(qml.Z(0))
    phase = np.vdot(target, actual) / np.vdot(target, target)
    assert np.isclose(abs(phase), 1.0, atol=1e-10)
    assert np.allclose(actual, phase * target, atol=1e-09)
    assert np.allclose(actual.conj().T @ actual, np.eye(2), atol=1e-10)
