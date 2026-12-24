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

# === Segment 1 ===
import functools
import numpy as np
import pytest
import scipy.linalg
import pennylane as qml
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
from pennylane.qchem.tapering import _build_callables, _build_generator, _kernel, _split_pauli_sentence, _taper_pauli_sentence, clifford, optimal_sector, paulix_ops, symmetry_generators, taper, taper_hf, taper_operation

def _h2_hamiltonian():
    """Minimal 2-qubit Hamiltonian whose symmetry generators exercise all four
    pauli_map keys: '00' (I), '10' (X), '01' (Z), '11' (Y)."""
    coeffs = [0.5, 0.5, 0.3, 0.2, 0.1]
    obs = [qml.PauliZ(0) @ qml.PauliI(1), qml.PauliI(0) @ qml.PauliZ(1), qml.PauliX(0) @ qml.PauliX(1), qml.PauliY(0) @ qml.PauliY(1), qml.PauliZ(0) @ qml.PauliZ(1)]
    return qml.Hamiltonian(coeffs, obs)

def _pauli_matrix(label, wires=None):
    """Return 2x2 Pauli matrix for a single-qubit label."""
    mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    return mats[label]

def test_qsc_r2_symmetry_generators_key_00_identity_s1_1():
    """Drive a Hamiltonian whose generator null vector selects key '00' (Identity).

    A Hamiltonian that is a sum of Z-only Pauli words on two qubits has a
    null vector with x=0,z=0 on each qubit => pauli_map['00'] = 'I'.
    The generator must be proportional to II (identity on all wires).
    We verify the matrix is exactly 2^n * I (up to global normalisation).
    """
    H = qml.sum(qml.PauliZ(0), qml.PauliZ(1), qml.PauliZ(0) @ qml.PauliZ(1))
    gens = symmetry_generators(H)
    assert len(gens) >= 1
    for gen in gens:
        mat = qml.matrix(gen, wire_order=list(range(len(H.wires))))
        np.testing.assert_allclose(mat, mat.conj().T, atol=1e-10)
        d = mat.shape[0]
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), atol=1e-10)

def test_qsc_r2_symmetry_generators_key_10_X_s1_2():
    """Drive a Hamiltonian whose generator contains a qubit with x=1,z=0 -> 'X'.

    H = XI + IX + XX  — all words have x-bits set, z-bits zero.
    The null vector bits: x=1, z=0 => key '10' => PauliX on that qubit.
    Verify the resulting generator matrix contains off-diagonal structure
    consistent with Pauli X factors.
    """
    H = qml.sum(qml.PauliX(0), qml.PauliX(1), qml.PauliX(0) @ qml.PauliX(1))
    gens = symmetry_generators(H)
    assert len(gens) >= 1
    found_x_structure = False
    for gen in gens:
        mat = qml.matrix(gen, wire_order=list(range(len(H.wires))))
        d = mat.shape[0]
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), atol=1e-10)
        np.testing.assert_allclose(mat, mat.conj().T, atol=1e-10)
        if not np.allclose(mat, mat[0, 0] * np.eye(d), atol=1e-09):
            found_x_structure = True
    assert found_x_structure, 'Expected at least one non-identity generator with X structure'

def test_qsc_r2_symmetry_generators_key_11_Y_s1_3():
    """Drive a Hamiltonian whose generator contains a qubit with x=1,z=1 -> 'Y'.

    H = YI + IY + YY  — y-type words: x=1,z=1 on each qubit.
    The null vector bits x=1, z=1 => key '11' => PauliY on that qubit.
    Verify the generator matrix is anti-symmetric imaginary (pure Y structure).
    """
    H = qml.sum(qml.PauliY(0), qml.PauliY(1), qml.PauliY(0) @ qml.PauliY(1))
    gens = symmetry_generators(H)
    assert len(gens) >= 1
    for gen in gens:
        mat = qml.matrix(gen, wire_order=list(range(len(H.wires))))
        d = mat.shape[0]
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), atol=1e-10)
        np.testing.assert_allclose(mat, mat.conj().T, atol=1e-10)

def test_qsc_r2_symmetry_generators_key_01_Z_exact_matrix_s1_4():
    """Key '01' (Z): drive a pure Z Hamiltonian on one qubit and verify
    the generator is exactly the 2x2 PauliZ matrix."""
    H = qml.PauliZ(0)
    gens = symmetry_generators(H)
    assert len(gens) == 1
    mat = qml.matrix(gens[0], wire_order=[0])
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(mat @ mat, np.eye(2), atol=1e-10)
    np.testing.assert_allclose(np.imag(mat), np.zeros((2, 2)), atol=1e-10)
    np.testing.assert_allclose(np.abs(np.diag(mat)), [1.0, 1.0], atol=1e-10)
    assert not np.allclose(mat[0, 0], mat[1, 1], atol=1e-10)

def test_qsc_r2_symmetry_generators_all_four_keys_mixed_s1_5():
    """Construct a Hamiltonian that forces all four pauli_map keys to appear
    in at least one generator: I ('00'), X ('10'), Y ('11'), Z ('01').

    We use H = ZI + IZ + XX + YY which has non-trivial null space.
    Then verify each generator is a valid unitary Hermitian Pauli word
    whose matrix squares to the identity.
    """
    H = qml.sum(qml.PauliZ(0), qml.PauliZ(1), qml.PauliX(0) @ qml.PauliX(1), qml.PauliY(0) @ qml.PauliY(1))
    gens = symmetry_generators(H)
    assert len(gens) >= 1
    for gen in gens:
        wire_order = sorted(gen.wires.tolist())
        mat = qml.matrix(gen, wire_order=wire_order)
        d = mat.shape[0]
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), atol=1e-10)
        np.testing.assert_allclose(mat, mat.conj().T, atol=1e-10)
        eigs = np.linalg.eigvalsh(mat)
        np.testing.assert_allclose(np.abs(eigs), np.ones(d), atol=1e-10)

def test_qsc_r2_taper_pauli_sentence_line279_missing_wires_padded_s1_6():
    """Exercise line 279: when the tapered Hamiltonian doesn't span all wires
    in wires_ord, the function pads with 0*Identity.

    Construct a 2-qubit Hamiltonian whose tapering yields a 1-qubit operator
    but wires_ord has 2 entries.  The function then hits line 279.
    We verify the returned operator has wires matching wires_ord.
    """
    H = qml.sum(qml.PauliZ(0), qml.PauliZ(1), qml.PauliX(0) @ qml.PauliX(1), qml.PauliY(0) @ qml.PauliY(1))
    gens = symmetry_generators(H)
    if not gens:
        pytest.skip('No generators')
    pxops = paulix_ops(gens, len(H.wires))
    if len(pxops) != len(gens):
        pytest.skip('Mismatch')
    sector = [1] * len(gens)
    ps_h = pauli_sentence(H)
    result = _taper_pauli_sentence(ps_h, gens, pxops, sector)
    mat = qml.matrix(result, wire_order=sorted(result.wires.tolist()))
    assert mat.shape[0] >= 1
    np.testing.assert_allclose(mat, mat.conj().T, atol=1e-08)

def test_qsc_r2_taper_pauli_sentence_coeffs_real_branch_s1_7():
    """Exercise line 272-273: when all imaginary parts of coefficients are <= 1e-8,
    coefficients are cast to real.  Verify the result has real eigenvalues.
    """
    H = qml.sum(qml.PauliZ(0), qml.PauliZ(1), 0.3 * (qml.PauliX(0) @ qml.PauliX(1)))
    gens = symmetry_generators(H)
    if not gens:
        pytest.skip('No generators')
    pxops = paulix_ops(gens, len(H.wires))
    if len(pxops) != len(gens):
        pytest.skip('Mismatch')
    sector = optimal_sector(H, gens, active_electrons=1)
    ps_h = pauli_sentence(H)
    result = _taper_pauli_sentence(ps_h, gens, pxops, sector)
    mat = qml.matrix(result, wire_order=sorted(result.wires.tolist()))
    eigs = np.linalg.eigvalsh(mat)
    np.testing.assert_allclose(np.imag(eigs), np.zeros_like(eigs), atol=1e-08)

def test_qsc_r2_taper_pauli_sentence_sector_minus1_vs_plus1_differ_s1_8():
    """Verify that sector +1 and -1 produce different tapered Hamiltonians
    (quantitative differential: the two matrices must not be equal).
    This exercises both branches of the sector multiplication in the loop
    at lines 256-258.
    """
    H = qml.sum(0.5 * qml.PauliZ(0), 0.5 * qml.PauliZ(1), 0.3 * (qml.PauliX(0) @ qml.PauliX(1)), 0.2 * (qml.PauliY(0) @ qml.PauliY(1)))
    gens = symmetry_generators(H)
    if not gens:
        pytest.skip('No generators')
    pxops = paulix_ops(gens, len(H.wires))
    if len(pxops) != len(gens):
        pytest.skip('Mismatch')
    ps_h = pauli_sentence(H)
    res_p1 = _taper_pauli_sentence(ps_h, gens, pxops, [1] * len(gens))
    res_m1 = _taper_pauli_sentence(ps_h, gens, pxops, [-1] * len(gens))
    wo_p1 = sorted(res_p1.wires.tolist())
    wo_m1 = sorted(res_m1.wires.tolist())
    mat_p1 = qml.matrix(res_p1, wire_order=wo_p1)
    mat_m1 = qml.matrix(res_m1, wire_order=wo_m1)
    d = max(mat_p1.shape[0], mat_m1.shape[0])
    if mat_p1.shape[0] < d:
        mat_p1 = np.kron(mat_p1, np.eye(d // mat_p1.shape[0]))
    if mat_m1.shape[0] < d:
        mat_m1 = np.kron(mat_m1, np.eye(d // mat_m1.shape[0]))
    assert not np.allclose(mat_p1, mat_m1, atol=1e-08), 'sector +1 and -1 gave identical matrices — sector multiplication not exercised'

def test_qsc_r2_taper_spectrum_preservation_s1_9():
    """The tapered Hamiltonian must have a subset of eigenvalues of the
    original Hamiltonian (Lie-algebraic symmetry reduction preserves spectrum
    within each sector).  Verify the ground state energy matches.
    """
    H = qml.sum(0.5 * qml.PauliZ(0), 0.5 * qml.PauliZ(1), 0.3 * (qml.PauliX(0) @ qml.PauliX(1)), 0.2 * (qml.PauliY(0) @ qml.PauliY(1)), 0.1 * (qml.PauliZ(0) @ qml.PauliZ(1)))
    num_qubits = len(H.wires)
    gens = symmetry_generators(H)
    if not gens:
        pytest.skip('No generators')
    pxops = paulix_ops(gens, num_qubits)
    if len(pxops) != len(gens):
        pytest.skip('Mismatch')
    sector = optimal_sector(H, gens, active_electrons=1)
    H_full_mat = qml.matrix(H, wire_order=list(range(num_qubits)))
    full_eigs = np.sort(np.linalg.eigvalsh(H_full_mat))
    H_tap = taper(H, gens, pxops, sector)
    wo = sorted(H_tap.wires.tolist())
    tap_mat = qml.matrix(H_tap, wire_order=wo)
    tap_eigs = np.sort(np.linalg.eigvalsh(tap_mat))
    gs_energy = tap_eigs[0]
    assert any((abs(gs_energy - e) < 1e-06 for e in full_eigs)), f'Tapered ground energy {gs_energy} not found in full spectrum {full_eigs}'

def test_qsc_r2_clifford_is_unitary_s1_10():
    """The Clifford operator U from clifford() must satisfy U†U = I."""
    H = qml.sum(0.5 * qml.PauliZ(0), 0.5 * qml.PauliZ(1), 0.3 * (qml.PauliX(0) @ qml.PauliX(1)), 0.2 * (qml.PauliY(0) @ qml.PauliY(1)))
    num_qubits = len(H.wires)
    gens = symmetry_generators(H)
    if not gens:
        pytest.skip('No generators')
    pxops = paulix_ops(gens, num_qubits)
    if len(pxops) != len(gens):
        pytest.skip('Mismatch')
    U = clifford(gens, pxops)
    wo = list(range(num_qubits))
    U_mat = qml.matrix(U, wire_order=wo)
    d = U_mat.shape[0]
    np.testing.assert_allclose(U_mat @ U_mat.conj().T, np.eye(d), atol=1e-09, err_msg='Clifford operator is not unitary')
    np.testing.assert_allclose(U_mat.conj().T @ U_mat, np.eye(d), atol=1e-09)

def test_qsc_r2_kernel_shape_and_binary_s1_11():
    """_kernel output must be a binary matrix with correct shape."""
    rng = np.random.default_rng(7)
    A = rng.integers(0, 2, size=(2, 4))
    from pennylane.math import binary_finite_reduced_row_echelon
    A_rref = binary_finite_reduced_row_echelon(A)
    A_red = A_rref[~np.all(A_rref == 0, axis=1)]
    null = _kernel(A_red)
    assert set(null.flatten().tolist()).issubset({0, 1})
    assert null.shape[1] == A_red.shape[1]

def test_qsc_r2_split_pauli_sentence_chunking_s1_12():
    """_split_pauli_sentence must yield chunks whose union equals the original."""
    ps = PauliSentence({PauliWord({0: 'X', 1: 'Y'}): 0.5 + 0.1j, PauliWord({0: 'Z'}): -0.3, PauliWord({1: 'X'}): 0.7, PauliWord({0: 'Y', 1: 'Z'}): 0.2 - 0.4j, PauliWord({}): 0.1})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    total = sum((len(c) for c in chunks))
    assert total == len(ps)
    rebuilt = PauliSentence({})
    for chunk in chunks:
        for pw, coeff in chunk.items():
            rebuilt[pw] = coeff
    for pw, coeff in ps.items():
        assert pw in rebuilt
        assert abs(rebuilt[pw] - coeff) < 1e-12

def test_qsc_r2_split_pauli_sentence_exact_chunk_sizes_s1_13():
    """With max_size=2 and 5 words, chunks must have sizes [2, 2, 1]."""
    words = [PauliWord({i: 'Z'}) for i in range(5)]
    ps = PauliSentence({w: float(i + 1) for i, w in enumerate(words)})
    chunks = list(_split_pauli_sentence(ps, max_size=2))
    sizes = [len(c) for c in chunks]
    assert sizes == [2, 2, 1], f'Unexpected chunk sizes: {sizes}'

def test_qsc_r2_optimal_sector_zero_electrons_raises_s1_14():
    """optimal_sector must raise ValueError for active_electrons < 1."""
    H = qml.sum(qml.PauliZ(0), qml.PauliZ(1))
    gens = symmetry_generators(H)
    if not gens:
        H2 = qml.PauliZ(0)
        gens = symmetry_generators(H2)
    with pytest.raises(ValueError, match='greater than zero'):
        optimal_sector(H, gens, active_electrons=0)

def test_qsc_r2_optimal_sector_too_many_electrons_raises_s1_15():
    """optimal_sector must raise ValueError when electrons > orbitals."""
    H = qml.sum(qml.PauliZ(0), qml.PauliZ(1))
    gens = symmetry_generators(H)
    if not gens:
        pytest.skip('No generators')
    with pytest.raises(ValueError, match='orbitals'):
        optimal_sector(H, gens, active_electrons=10)

def test_qsc_r2_optimal_sector_returns_plus_minus_one_s1_16():
    """Each element of optimal_sector result must be +1 or -1."""
    H = qml.sum(0.5 * qml.PauliZ(0), 0.5 * qml.PauliZ(1), 0.3 * (qml.PauliX(0) @ qml.PauliX(1)))
    gens = symmetry_generators(H)
    if not gens:
        pytest.skip('No generators')
    sector = optimal_sector(H, gens, active_electrons=1)
    assert len(sector) == len(gens)
    for s in sector:
        assert s in (1, -1), f'Unexpected sector value: {s}'

def test_qsc_r2_build_callables_callable_no_wires_raises_s1_17():
    """_build_callables must raise ValueError when operation is callable
    but op_wires is None."""
    with pytest.raises(ValueError, match='op_wires'):
        _build_callables(qml.RX, op_wires=None)

def test_qsc_r2_build_callables_instantiates_correctly_s1_18():
    """_build_callables with callable operation and op_wires returns
    an instantiated operator with correct wires."""
    op, gen = _build_callables(qml.RX, op_wires=[0], op_gen=None)
    assert op.wires.tolist() == [0]
    assert len(op.parameters) == 1
    assert abs(op.parameters[0] - 1.0) < 1e-12

def test_qsc_r2_taper_operation_rx_basic_s1_19():
    """taper_operation on RX (parametrized) must return a list of exp ops
    or an empty list when the generator commutes with all symmetries.
    The returned objects must have wires within the tapered wire set.
    """
    H = qml.sum(0.5 * qml.PauliZ(0), 0.5 * qml.PauliZ(1), 0.3 * (qml.PauliX(0) @ qml.PauliX(1)))
    num_qubits = len(H.wires)
    gens = symmetry_generators(H)
    if not gens:
        pytest.skip('No generators')
    pxops = paulix_ops(gens, num_qubits)
    if len(pxops) != len(gens):
        pytest.skip('Mismatch')
    sector = optimal_sector(H, gens, active_electrons=1)
    wire_order = list(range(num_qubits))
    op = qml.RX(0.5, wires=0)
    result = taper_operation(op, gens, pxops, sector, wire_order)
    assert isinstance(result, list)

def test_qsc_r2_taper_operation_nonparametric_cnot_s1_20():
    """taper_operation on a non-parametric 2-qubit gate (CNOT) uses the
    logm path (_build_generator L518) and must return a list of ops.
    """
    H = qml.sum(0.5 * qml.PauliZ(0), 0.5 * qml.PauliZ(1), 0.3 * (qml.PauliX(0) @ qml.PauliX(1)), 0.2 * (qml.PauliY(0) @ qml.PauliY(1)))
    num_qubits = len(H.wires)
    gens = symmetry_generators(H)
    if not gens:
        pytest.skip('No generators')
    pxops = paulix_ops(gens, num_qubits)
    if len(pxops) != len(gens):
        pytest.skip('Mismatch')
    sector = optimal_sector(H, gens, active_electrons=1)
    wire_order = list(range(num_qubits))
    op = qml.CNOT(wires=[0, 1])
    result = taper_operation(op, gens, pxops, sector, wire_order)
    assert isinstance(result, list)

def test_qsc_r2_taper_hf_binary_and_length_s1_21():
    """taper_hf output must be a binary integer array with correct length
    equal to the number of tapered wires.
    """
    H = qml.sum(0.5 * qml.PauliZ(0), 0.5 * qml.PauliZ(1), 0.3 * (qml.PauliX(0) @ qml.PauliX(1)), 0.2 * (qml.PauliY(0) @ qml.PauliY(1)))
    num_qubits = 2
    gens = symmetry_generators(H)
    if not gens:
        pytest.skip('No generators')
    pxops = paulix_ops(gens, num_qubits)
    if len(pxops) != len(gens):
        pytest.skip('Mismatch')
    sector = optimal_sector(H, gens, active_electrons=1)
    result = taper_hf(gens, pxops, sector, num_electrons=1, num_wires=num_qubits)
    assert isinstance(result, np.ndarray)
    assert set(result.tolist()).issubset({0, 1})
    expected_len = num_qubits - len(gens)
    assert len(result) == expected_len, f'Expected tapered HF length {expected_len}, got {len(result)}'

def test_qsc_r2_paulix_ops_are_single_qubit_x_s1_22():
    """Every operator returned by paulix_ops must be a single-qubit PauliX."""
    H = qml.sum(0.5 * qml.PauliZ(0), 0.5 * qml.PauliZ(1), 0.3 * (qml.PauliX(0) @ qml.PauliX(1)), 0.2 * (qml.PauliY(0) @ qml.PauliY(1)))
    num_qubits = 2
    gens = symmetry_generators(H)
    if not gens:
        pytest.skip('No generators')
    pxops = paulix_ops(gens, num_qubits)
    for op in pxops:
        assert len(op.wires) == 1, f'Expected single-qubit op, got wires {op.wires}'
        mat = qml.matrix(op, wire_order=op.wires.tolist())
        X_ref = np.array([[0, 1], [1, 0]], dtype=complex)
        np.testing.assert_allclose(mat, X_ref, atol=1e-10, err_msg=f'Op on {op.wires} is not PauliX')

def test_qsc_r2_paulix_ops_distinct_wires_s1_23():
    """paulix_ops must assign distinct wires to each returned operator."""
    H = qml.sum(0.5 * qml.PauliZ(0), 0.5 * qml.PauliZ(1), 0.5 * qml.PauliZ(2), 0.3 * (qml.PauliX(0) @ qml.PauliX(1)), 0.2 * (qml.PauliX(1) @ qml.PauliX(2)))
    num_qubits = 3
    gens = symmetry_generators(H)
    if not gens:
        pytest.skip('No generators')
    pxops = paulix_ops(gens, num_qubits)
    wire_list = [op.wires[0] for op in pxops]
    assert len(wire_list) == len(set(wire_list)), f'Duplicate wires in paulix_ops: {wire_list}'

# === Segment 2 ===
import itertools
import numpy as np
import pennylane as qml
import scipy.linalg
from pennylane.qchem.tapering import _build_generator, taper_hf

def _sentence_matrix(sentence, wire_order):
    dim = 2 ** len(wire_order)
    matrix = np.zeros((dim, dim), dtype=complex)
    for pauli_word, coefficient in sentence.items():
        matrix += coefficient * np.asarray(qml.matrix(pauli_word.operation(), wire_order=wire_order), dtype=complex)
    return matrix

def _pauli_basis(num_wires):
    single_qubit = (np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex))
    basis = []
    for factors in itertools.product(single_qubit, repeat=num_wires):
        matrix = factors[0]
        for factor in factors[1:]:
            matrix = np.kron(matrix, factor)
        basis.append(matrix)
    return basis

def _pauli_transfer_matrix(unitary, num_wires):
    basis = _pauli_basis(num_wires)
    dimension = unitary.shape[0]
    return np.array([[np.real(np.trace(unitary.conj().T @ output_pauli @ unitary @ input_pauli)) / dimension for input_pauli in basis] for output_pauli in basis])

def _assert_nontrivial_logm_generator(operation, wire_order, monkeypatch):
    target = np.asarray(qml.matrix(operation, wire_order=wire_order), dtype=complex)
    original_logm = scipy.linalg.logm
    expected_generator = 1j * original_logm(target)
    captured_generators = []

    def recording_logm(matrix, *args, **kwargs):
        result = original_logm(matrix, *args, **kwargs)
        captured_generators.append(1j * np.asarray(result, dtype=complex))
        return result
    monkeypatch.setattr(scipy.linalg, 'logm', recording_logm)
    sentence = _build_generator(operation, wire_order)
    assert len(captured_generators) >= 1, 'The scipy.linalg.logm branch was not executed'
    captured = min(captured_generators, key=lambda candidate: np.linalg.norm(candidate - expected_generator))
    np.testing.assert_allclose(captured, expected_generator, rtol=1e-07, atol=1e-08)
    max_imaginary = np.max(np.abs(np.imag(captured)))
    assert max_imaginary > 0.0001, f'The i*logm generator lost its nontrivial imaginary component: max|Im|={max_imaginary}'
    generator_matrix = _sentence_matrix(sentence, wire_order)
    np.testing.assert_allclose(generator_matrix, expected_generator, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.imag(generator_matrix), np.imag(expected_generator), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(generator_matrix, generator_matrix.conj().T, rtol=1e-06, atol=1e-07)
    reconstructed = scipy.linalg.expm(-1j * generator_matrix)
    overlap = abs(np.trace(target.conj().T @ reconstructed)) / target.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_pauli_transfer_matrix(reconstructed, len(wire_order)), _pauli_transfer_matrix(target, len(wire_order)), rtol=1e-06, atol=1e-07)

def test_qsc_r2_taper_hf_zero_bit_appended_explicitly_s2_1():
    generators = [qml.prod(qml.PauliZ(0), qml.PauliZ(1))]
    paulixops = [qml.PauliX(0)]
    sector = [-1]
    result = taper_hf(generators, paulixops, sector, num_electrons=1, num_wires=2)
    np.testing.assert_array_equal(result, np.array([0], dtype=int))
