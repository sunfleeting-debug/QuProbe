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
from pennylane.pauli import PauliSentence, PauliWord, pauli_sentence
tapering = importlib.import_module('pennylane.qchem.tapering')

def test_qsc_r2_taper_hf_uses_transpose_and_returns_distinguishing_sector_s3_1():
    """A two-electron Hartree-Fock state distinguishes fermop_mat.T from fermop_mat."""
    generators = [qp.Z(0) @ qp.Z(1)]
    paulixops = [qp.X(1)]
    tapered_hf = tapering.taper_hf(generators=generators, paulixops=paulixops, paulix_sector=[1], num_electrons=2, num_wires=2)
    np.testing.assert_array_equal(tapered_hf, np.array([1]))
    assert tapered_hf.dtype.kind in 'iu'
    assert tapered_hf.shape == (1,)

def test_qsc_r2_taper_operator_path_returns_exact_tapered_hamiltonian_s3_2():
    """Exercise the operator-to-PauliSentence conversion path with an exact oracle."""
    generators = [qp.Z(0)]
    paulixops = [qp.X(1)]
    sector = [1]
    tapered = tapering.taper(qp.Z(0), generators, paulixops, sector)
    expected = np.array([[2.0, 0.0], [0.0, 0.0]], dtype=complex)
    actual = qp.matrix(tapered, wire_order=[0])
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    tapered_ps = tapering.taper(pauli_sentence(qp.Z(0)), generators, paulixops, sector)
    np.testing.assert_allclose(qp.matrix(tapered_ps, wire_order=[0]), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_build_generator_uses_expm_and_validates_complex_phase_s3_3():
    """The supplied-generator path must agree with the exact matrix exponential."""
    theta = np.pi / 3
    operation = qp.RX(theta, wires=0)
    supplied_generator = operation.generator()
    generator_matrix = qp.matrix(supplied_generator, wire_order=[0])
    expected_matrix = scipy.linalg.expm(1j * theta * generator_matrix)
    np.testing.assert_allclose(qp.matrix(operation, wire_order=[0]), expected_matrix, rtol=1e-06, atol=1e-07)
    built_generator = tapering._build_generator(operation, wire_order=[0], op_gen=supplied_generator)
    expected_rep = supplied_generator.pauli_rep
    assert isinstance(built_generator, PauliSentence)
    assert built_generator == expected_rep
    np.testing.assert_allclose(qp.matrix(built_generator, wire_order=[0]), generator_matrix, rtol=1e-06, atol=1e-07)
    independently_built = tapering._build_generator(operation, wire_order=[0])
    assert independently_built == expected_rep
