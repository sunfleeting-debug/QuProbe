# === Segment 0 ===
import importlib
import numpy as np
import pytest
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
tapering = importlib.import_module('pennylane.qchem.tapering')

def _assert_equal_up_to_global_phase(actual, expected):
    """Assert that two matrices differ only by a unit-modulus global phase."""
    actual = np.asarray(actual, dtype=complex)
    expected = np.asarray(expected, dtype=complex)
    np.testing.assert_allclose(actual.shape, expected.shape, err_msg='matrix shapes differ')
    nonzero = np.abs(actual) > 1e-12
    assert np.any(nonzero), 'the actual matrix must not be identically zero'
    ratio = actual[nonzero][0] / expected[nonzero][0]
    assert np.isclose(np.abs(ratio), 1.0, atol=1e-10)
    np.testing.assert_allclose(actual, ratio * expected, atol=1e-10, rtol=1e-10)

def test_taper_operation_callable_operation_requires_op_wires_s0_1():
    """A callable operation without wire information is rejected deterministically."""
    with pytest.raises(ValueError, match='op_wires'):
        tapering.taper_operation(qp.PauliZ, [], [], [], [0, 1])

def test_taper_operation_raises_when_generator_cannot_be_computed_s0_2():
    """Operations without an internal generator produce a clear NotImplementedError."""
    operation = qp.QubitUnitary(np.eye(2), wires=0)
    with pytest.raises(NotImplementedError):
        tapering.taper_operation(operation, [], [], [], [0, 1])

def test_taper_operation_rejects_invalid_generator_type_s0_3():
    """Only Hamiltonian and PauliSentence generators are accepted."""
    with pytest.raises((TypeError, ValueError)):
        tapering.taper_operation(qp.PauliZ(0), [], [], [], [0, 1], op_gen=1.0)

def test_taper_operation_rejects_generator_outside_wire_order_s0_4():
    """A generator acting outside the supplied wire order is invalid."""
    op_gen = PauliSentence({PauliWord({2: 'Z'}): 1.0})
    with pytest.raises(ValueError):
        tapering.taper_operation(qp.PauliZ(0), [], [], [], [0, 1], op_gen=op_gen)

def test_taper_operation_discards_generator_not_commuting_with_symmetry_s0_5():
    """A generator violating the molecular Z2 symmetry is discarded as an identity."""
    h = qp.Hamiltonian([1.0, 0.5], [qp.PauliZ(0) @ qp.PauliZ(1), qp.PauliX(0) @ qp.PauliX(1)])
    generators = tapering.symmetry_generators(h)
    paulixops = tapering.paulix_ops(generators, 2)
    sector = tapering.optimal_sector(h, generators, 1)
    tapered = tapering.taper_operation(qp.PauliY(0), generators, paulixops, sector, [0, 1])
    if tapered:
        assert isinstance(tapered[0], qp.Exp)
        actual = qp.matrix(tapered[0], wire_order=tapered[0].wires)
        np.testing.assert_allclose(actual, np.eye(actual.shape[0]), atol=1e-10)
    else:
        assert tapered == []

# === Segment 1 ===
import importlib
import numpy as np
import pytest
import pennylane as qp
tapering = importlib.import_module('pennylane.qchem.tapering')

def _symmetry_data():
    generator = qp.prod(qp.Z(0), qp.Z(1))
    return (generator, qp.X(1))

def test_clifford_is_unitary_and_matches_generator_paulix_product_s1_1():
    generator, paulix = _symmetry_data()
    clifford = tapering.clifford([generator], [paulix])
    actual = qp.matrix(clifford, wire_order=[0, 1])
    expected = (qp.matrix(generator, wire_order=[0, 1]) + qp.matrix(paulix, wire_order=[0, 1])) / np.sqrt(2.0)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(4), atol=1e-12)
    np.testing.assert_allclose(actual, actual.conj().T, atol=1e-12)

def test_clifford_requires_one_paulix_operator_per_generator_s1_2():
    generator, paulix = _symmetry_data()
    with pytest.raises(IndexError):
        tapering.clifford([generator, qp.Z(0)], [paulix])

def test_taper_hf_returns_binary_occupied_state_s1_3():
    generator, paulix = _symmetry_data()
    result = tapering.taper_hf(generators=[generator], paulixops=[paulix], paulix_sector=[-1], num_electrons=1, num_wires=2)
    values = np.asarray(result)
    assert values.ndim == 1
    assert values.size >= 1
    assert np.all((values == 0) | (values == 1))
    assert np.count_nonzero(values) == 1

def test_taper_operation_callable_requires_wires_s1_4():
    generator, paulix = _symmetry_data()

    def operation(wires):
        return qp.PauliZ(wires[0])
    with pytest.raises(ValueError):
        tapering.taper_operation(operation, generators=[generator], paulixops=[paulix], paulix_sector=[-1], wire_order=[0, 1])

def test_taper_operation_rejects_invalid_generator_type_s1_5():
    generator, paulix = _symmetry_data()
    with pytest.raises(ValueError):
        tapering.taper_operation(qp.PauliZ(0), generators=[generator], paulixops=[paulix], paulix_sector=[-1], wire_order=[0, 1], op_gen=object())

def test_taper_operation_rejects_generator_callable_without_wires_keyword_s1_6():
    generator, paulix = _symmetry_data()

    def operation_generator(wire):
        return tapering.pauli_sentence(qp.PauliZ(wire))
    with pytest.raises(TypeError):
        tapering.taper_operation(qp.PauliZ(0), generators=[generator], paulixops=[paulix], paulix_sector=[-1], wire_order=[0, 1], op_wires=[0], op_gen=operation_generator)

# === Segment 2 ===
import importlib
import numpy as np
import pytest
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord
tapering = importlib.import_module('pennylane.qchem.tapering')

def test_taper_pauli_sentence_uses_paulix_sector_eigenvalue_s2_1(monkeypatch):
    """The Pauli-X sector eigenvalue multiplies the tapered coefficient."""
    monkeypatch.setattr(tapering, 'clifford', lambda generators, paulixops: qp.Identity(wires=[]))
    ps = PauliSentence({PauliWord({1: 'X'}): 1.0})
    tapered = tapering._taper_pauli_sentence(ps, generators=[], paulixops=[qp.PauliX(1)], paulix_sector=[-1])
    coefficient = next(iter(tapered.pauli_rep.values()))
    np.testing.assert_allclose(coefficient, -1.0, atol=1e-12)

# === Segment 3 ===
import importlib
import numpy as np
import pytest
import scipy.linalg
import pennylane as qp
from pennylane.pauli import PauliSentence, PauliWord
tapering = importlib.import_module('pennylane.qchem.tapering')
_PAULI_MATRICES = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _pauli_matrix(word):
    """Return the exact matrix of a two-qubit Pauli word."""
    return np.kron(_PAULI_MATRICES[word[0]], _PAULI_MATRICES[word[1]])

def _reference_tapered_matrix(hamiltonian, clifford_matrix, sector):
    """Compute the tapered operator directly from the Clifford-conjugated matrix."""
    h_matrix = qp.matrix(hamiltonian, wire_order=[0, 1])
    transformed = clifford_matrix @ h_matrix @ clifford_matrix
    expected = np.zeros((2, 2), dtype=complex)
    for p0 in ('I', 'X', 'Y', 'Z'):
        for p1 in ('I', 'X', 'Y', 'Z'):
            coefficient = np.trace(_pauli_matrix(p0 + p1) @ transformed) / 4.0
            if p0 == 'X':
                coefficient *= sector[0]
            expected += coefficient * _PAULI_MATRICES[p1]
    return expected

def test_qsc_noobs_r1_symmetry_generators_preserve_hamiltonian_s3_1():
    hamiltonian = (0.37 + 0.11j) * (qp.X(0) @ qp.Z(1)) + (0.37 - 0.11j) * (qp.Z(0) @ qp.X(1))
    generators = tapering.symmetry_generators(hamiltonian)
    assert len(generators) > 0
    h_matrix = qp.matrix(hamiltonian, wire_order=[0, 1])
    for generator in generators:
        generator_matrix = qp.matrix(generator, wire_order=[0, 1])
        assert generator_matrix.shape == (4, 4)
        np.testing.assert_allclose(generator_matrix @ h_matrix, h_matrix @ generator_matrix, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(generator_matrix.conj().T @ generator_matrix, np.eye(4), rtol=1e-06, atol=1e-07)
        assert np.allclose(generator_matrix, np.conj(generator_matrix.T), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_split_pauli_sentence_preserves_coefficients_s3_2():
    words = [PauliWord({0: 'X'}), PauliWord({0: 'Y'}), PauliWord({0: 'Z'})]
    sentence = PauliSentence({words[0]: 0.37 + 0.11j, words[1]: -0.23 + 0.07j, words[2]: 0.41})
    chunks = list(tapering._split_pauli_sentence(sentence, max_size=2))
    assert [len(chunk) for chunk in chunks] == [2, 1]
    reconstructed = PauliSentence()
    for chunk in chunks:
        reconstructed += chunk
    assert set(reconstructed.keys()) == set(sentence.keys())
    for word, coefficient in sentence.items():
        np.testing.assert_allclose(reconstructed[word], coefficient, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_optimal_sector_matches_occupation_overlap_s3_3():
    qubit_op = qp.Z(0) + qp.X(0)
    generators = [qp.X(0)]
    assert tapering.optimal_sector(qubit_op, generators, active_electrons=1) == [-1]
    with pytest.raises(ValueError, match='greater than zero'):
        tapering.optimal_sector(qubit_op, generators, active_electrons=0)
    with pytest.raises(ValueError, match='active electrons'):
        tapering.optimal_sector(qubit_op, generators, active_electrons=2)

def test_qsc_noobs_r1_build_callables_requires_wires_for_callables_s3_4():

    class RXFactory:
        num_params = 1

        def __call__(self, *args, **kwargs):
            return qp.RX(*args, **kwargs)
    operation, op_gen = tapering._build_callables(RXFactory(), op_wires=[0])
    assert isinstance(operation, qp.RX)
    assert operation.wires.tolist() == [0]
    np.testing.assert_allclose(operation.parameters, [1.0], rtol=1e-06, atol=1e-07)
    assert op_gen is None
    with pytest.raises(ValueError, match='Wires for the operation must be provided'):
        tapering._build_callables(RXFactory(), op_wires=None)

def test_qsc_noobs_r1_build_callables_instantiates_generator_s3_5():
    operation, op_gen = tapering._build_callables(qp.Z(0), op_wires=[0], op_gen=lambda wires: qp.Z(wires[0]))
    assert operation.wires.tolist() == [0]
    assert op_gen.wires.tolist() == [0]
    np.testing.assert_allclose(qp.matrix(op_gen, wire_order=[0]), _PAULI_MATRICES['Z'], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_build_generator_rejects_incorrect_user_generator_s3_6():
    operation = qp.RZ(0.73, wires=0)
    with pytest.raises(ValueError, match="doesn't seem to be the correct generator"):
        tapering._build_generator(operation, wire_order=[0], op_gen=qp.X(0))
