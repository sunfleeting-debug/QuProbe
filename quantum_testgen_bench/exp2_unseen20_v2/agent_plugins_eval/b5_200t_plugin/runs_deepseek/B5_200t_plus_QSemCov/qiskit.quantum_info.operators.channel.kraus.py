# === Segment 0 ===
"""Deterministic unit tests for qiskit.quantum_info.operators.channel.kraus."""

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.circuit.library import CXGate, HGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import (
    Chi,
    Choi,
    Clifford,
    DensityMatrix,
    Operator,
    Pauli,
    PTM,
    ScalarOp,
    Statevector,
    SuperOp,
)
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
I4 = np.eye(4, dtype=complex)


def depolarizing_kraus():
    """Return Kraus operators of the 1-qubit depolarizing channel (p=1)."""
    return [I2 / np.sqrt(2), X / np.sqrt(2)]


def amplitude_damping_kraus(gamma=0.3):
    """Return Kraus operators of the amplitude damping channel."""
    return [
        np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex),
        np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex),
    ]


def generalized_kraus():
    """Return a generalized (non-CPTP) Kraus pair."""
    return ([I2, X], [I2, Z])


# ---------------------------------------------------------------------------
# _is_matrix helper
# ---------------------------------------------------------------------------


class TestIsMatrix:
    def test_2d_ndarray_is_matrix(self):
        assert _is_matrix(I2) is True

    def test_nested_list_is_matrix(self):
        assert _is_matrix([[1, 0], [0, 1]]) is True

    def test_list_of_matrices_is_not_matrix(self):
        assert _is_matrix([I2, X]) is False

    def test_tuple_of_matrices_is_not_matrix(self):
        assert _is_matrix((I2, X)) is False

    def test_empty_list_is_not_matrix(self):
        assert _is_matrix([]) is False

    def test_3d_ndarray_is_not_matrix(self):
        assert _is_matrix(np.array([I2, X])) is False

    def test_scalar_is_not_matrix(self):
        assert _is_matrix(5) is False

    def test_generalized_pair_is_not_matrix(self):
        assert _is_matrix(([I2, X], [I2, X])) is False

    def test_tuple_with_none_is_not_matrix(self):
        assert _is_matrix(([I2, X], None)) is False


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestInit:
    def test_single_matrix_ndarray(self):
        kraus = Kraus(X)
        assert isinstance(kraus.data, list)
        assert len(kraus.data) == 1
        np.testing.assert_allclose(kraus.data[0], X)
        assert kraus.input_dims() == (2,)
        assert kraus.output_dims() == (2,)

    def test_single_matrix_nested_list(self):
        kraus = Kraus([[1, 0], [0, 1]])
        assert len(kraus.data) == 1
        np.testing.assert_allclose(kraus.data[0], I2)

    def test_list_of_kraus_operators(self):
        ops = depolarizing_kraus()
        kraus = Kraus(ops)
        assert isinstance(kraus.data, list)
        assert len(kraus.data) == 2
        for expected, actual in zip(ops, kraus.data):
            np.testing.assert_allclose(actual, expected)

    def test_single_element_list(self):
        kraus = Kraus([I2])
        assert len(kraus.data) == 1
        np.testing.assert_allclose(kraus.data[0], I2)

    def test_tuple_left_with_none(self):
        kraus = Kraus(([I2, X], None))
        assert isinstance(kraus.data, list)
        assert len(kraus.data) == 2

    def test_generalized_pair(self):
        left, right = generalized_kraus()
        kraus = Kraus((left, right))
        assert isinstance(kraus.data, tuple)
        assert len(kraus.data) == 2
        assert len(kraus.data[0]) == len(left)
        assert len(kraus.data[1]) == len(right)
        for expected, actual in zip(left, kraus.data[0]):
            np.testing.assert_allclose(actual, expected)
        for expected, actual in zip(right, kraus.data[1]):
            np.testing.assert_allclose(actual, expected)

    def test_generalized_pair_equal_collapses_to_standard(self):
        ops = depolarizing_kraus()
        kraus = Kraus((ops, [op.copy() for op in ops]))
        assert isinstance(kraus.data, list)
        assert len(kraus.data) == 2
        assert kraus.is_cptp()

    def test_generalized_pair_unequal_stays_tuple(self):
        left = depolarizing_kraus()
        right = [op.copy() for op in left]
        right[1] = -right[1]
        kraus = Kraus((left, right))
        assert isinstance(kraus.data, tuple)

    def test_nested_python_list_generalized(self):
        left = [[[1, 0], [0, 1]], [[0, 1], [1, 0]]]
        right = [[[1, 0], [0, 1]], [[1, 0], [0, -1]]]
        kraus = Kraus((left, right))
        assert isinstance(kraus.data, tuple)
        assert len(kraus.data[0]) == 2
        assert len(kraus.data[1]) == 2

    def test_integer_inputs_cast_to_complex(self):
        kraus = Kraus([[1, 0], [0, 1]])
        assert kraus.data[0].dtype == complex

    def test_explicit_dims(self):
        kraus = Kraus([I2], input_dims=(2,), output_dims=(2,))
        assert kraus.input_dims() == (2,)
        assert kraus.output_dims() == (2,)

    def test_explicit_dims_as_lists(self):
        kraus = Kraus([I2], input_dims=[2], output_dims=[2])
        assert kraus.input_dims() == (2,)
        assert kraus.output_dims() == (2,)

    def test_auto_dims_two_qubit(self):
        kraus = Kraus([I4])
        assert kraus.input_dims() == (2, 2)
        assert kraus.output_dims() == (2, 2)
        assert kraus.num_qubits == 2

    def test_auto_dims_non_qubit_dimension(self):
        kraus = Kraus([np.eye(3)])
        assert kraus.input_dims() == (3,)
        assert kraus.output_dims() == (3,)
        assert kraus.num_qubits is None

    def test_auto_dims_rectangular_isometry(self):
        iso = np.zeros((4, 2), dtype=complex)
        iso[0, 0] = 1.0
        iso[1, 1] = 1.0
        kraus = Kraus([iso])
        assert kraus.input_dims() == (2,)
        assert kraus.output_dims() == (2, 2)

    def test_different_dimensions_in_list_raises(self):
        with pytest.raises(QiskitError, match="different dimensions"):
            Kraus([I2, np.eye(3)])

    def test_different_dimensions_in_tuple_left_raises(self):
        with pytest.raises(QiskitError, match="different dimensions"):
            Kraus(([I2, np.eye(3)], None))

    def test_different_dimensions_in_tuple_right_raises(self):
        with pytest.raises(QiskitError, match="different dimensions"):
            Kraus(([I2], [I2, np.eye(3)]))

    def test_empty_list_raises(self):
        with pytest.raises(QiskitError, match="Invalid input for Kraus channel"):
            Kraus([])

    def test_empty_tuple_raises(self):
        with pytest.raises(QiskitError, match="Invalid input for Kraus channel"):
            Kraus(())

    def test_single_element_tuple_raises(self):
        with pytest.raises(QiskitError, match="Invalid input for Kraus channel"):
            Kraus((I2,))

    def test_three_dimensional_array_raises(self):
        with pytest.raises(QiskitError, match="Invalid input for Kraus channel"):
            Kraus(np.array([I2, X]))

    def test_one_dimensional_array_raises(self):
        with pytest.raises(QiskitError, match="Invalid input for Kraus channel"):
            Kraus(np.array([1, 0]))

    def test_scalar_ndarray_raises(self):
        with pytest.raises(QiskitError, match="Invalid input for Kraus channel"):
            Kraus(np.array(5))

    def test_empty_left_generalized_raises(self):
        with pytest.raises(QiskitError, match="Invalid input for Kraus channel"):
            Kraus(([], [I2]))

    def test_mismatched_output_dims_raises(self):
        with pytest.raises(QiskitError):
            Kraus([I2], input_dims=(2,), output_dims=(4,))

    def test_mismatched_input_dims_raises(self):
        with pytest.raises(QiskitError):
            Kraus([I2], input_dims=(4,), output_dims=(2,))

    def test_mismatched_qubit_dims_raises(self):
        with pytest.raises(QiskitError):
            Kraus([I2], input_dims=(2, 2), output_dims=(2, 2))

    def test_from_operator(self):
        kraus = Kraus(Operator(X))
        assert len(kraus.data) == 1
        np.testing.assert_allclose(kraus.data[0], X)
        assert kraus.is_cptp()

    def test_from_two_qubit_operator(self):
        op = Operator(np.kron(X, Z))
        kraus = Kraus(op)
        assert kraus.input_dims() == (2, 2)
        assert kraus.output_dims() == (2, 2)
        assert kraus.num_qubits == 2
        assert kraus.is_cptp()

    def test_from_quantum_circuit(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        kraus = Kraus(qc)
        assert len(kraus.data) == 1
        assert kraus.is_cptp()
        # Kraus representation is only defined up to a global phase
        np.testing.assert_allclose(
            SuperOp(kraus).data, SuperOp(Operator(qc)).data, atol=1e-8
        )

    def test_from_instruction(self):
        kraus = Kraus(HGate())
        assert len(kraus.data) == 1
        assert kraus.is_cptp()

    def test_from_two_qubit_instruction(self):
        kraus = Kraus(CXGate())
        assert len(kraus.data) == 1
        assert kraus.is_cptp()
        assert kraus.input_dims() == (2, 2)

    def test_from_choi(self):
        original = Kraus(depolarizing_kraus())
        kraus = Kraus(Choi(original))
        assert kraus.is_cptp()
        np.testing.assert_allclose(
            SuperOp(kraus).data, SuperOp(original).data, atol=1e-8
        )

    def test_from_superop(self):
        original = Kraus(depolarizing_kraus())
        kraus = Kraus(SuperOp(original))
        assert kraus.is_cptp()
        np.testing.assert_allclose(
            SuperOp(kraus).data, SuperOp(original).data, atol=1e-8
        )

    def test_from_chi(self):
        original = Kraus(depolarizing_kraus())
        kraus = Kraus(Chi(original))
        assert kraus.is_cptp()
        np.testing.assert_allclose(
            SuperOp(kraus).data, SuperOp(original).data, atol=1e-8
        )

    def test_from_ptm(self):
        original = Kraus(depolarizing_kraus())
        kraus = Kraus(PTM(original))
        assert kraus.is_cptp()
        np.testing.assert_allclose(
            SuperOp(kraus).data, SuperOp(original).data, atol=1e-8
        )

    def test_from_kraus_roundtrip(self):
        original = Kraus(depolarizing_kraus())
        copy_kraus = Kraus(original)
        assert len(copy_kraus.data) == len(original.data)
        assert copy_kraus.is_cptp()
        np.testing.assert_allclose(copy_kraus.data[0], original.data[0])

    def test_from_generalized_kraus_roundtrip(self):
        original = Kraus(generalized_kraus())
        copy_kraus = Kraus(original)
        assert isinstance(copy_kraus.data, tuple)
        assert not copy_kraus.is_cptp()

    def test_from_density_matrix(self):
        dm = DensityMatrix([1, 0])
        kraus = Kraus(dm)
        assert len(kraus.data) == 1
        np.testing.assert_allclose(kraus.data[0], np.array([[1, 0], [0, 0]]))

    def test_from_pauli(self):
        kraus = Kraus(Pauli("X"))
        assert len(kraus.data) == 1
        assert kraus.is_cptp()

    def test_from_clifford(self):
        clifford = Clifford(np.eye(2))
        kraus = Kraus(clifford)
        assert len(kraus.data) == 1
        assert kraus.is_cptp()

    def test_from_scalar_op(self):
        kraus = Kraus(ScalarOp(2, 0.5))
        assert len(kraus.data) == 1
        assert not kraus.is_cptp()

    def test_from_object_with_to_quantumchannel(self):
        class FakeChannel:
            def to_quantumchannel(self):
                return Choi(Kraus(depolarizing_kraus()))

        kraus = Kraus(FakeChannel())
        assert kraus.is_cptp()
        np.testing.assert_allclose(
            SuperOp(kraus).data,
            SuperOp(Kraus(depolarizing_kraus())).data,
            atol=1e-8,
        )

    def test_from_object_with_to_channel(self):
        class FakeChannel:
            def to_channel(self):
                return Choi(Kraus(depolarizing_kraus()))

        kraus = Kraus(FakeChannel())
        assert kraus.is_cptp()

    def test_from_invalid_object_raises(self):
        with pytest.raises(QiskitError):
            Kraus("not a valid input")

    def test_from_none_raises(self):
        with pytest.raises(QiskitError):
            Kraus(None)

    def test_from_dict_raises(self):
        with pytest.raises(QiskitError):
            Kraus({"a": 1})

    def test_from_circuit_with_measurement_raises(self):
        qc = QuantumCircuit(1, 1)
        qc.h(0)
        qc.measure(0, 0)
        with pytest.raises(QiskitError):
            Kraus(qc)

    def test_generalized_pair_nearly_equal_collapses(self):
        left = depolarizing_kraus()
        right = [op + 1e-12 for op in left]
        kraus = Kraus((left, right))
        assert isinstance(kraus.data, list)

    def test_generalized_left_right_different_counts(self):
        kraus = Kraus(([I2, X], [I2]))
        assert isinstance(kraus.data, tuple)
        assert len(kraus.data[0]) == 2
        assert len(kraus.data[1]) == 1
        assert kraus.is_cptp() is False

    def test_nested_three_dimensional_list_raises(self):
        with pytest.raises(QiskitError):
            Kraus([[I2, X]])

    def test_from_two_qubit_circuit(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        kraus = Kraus(qc)
        assert kraus.input_dims() == (2, 2)
        assert kraus.output_dims() == (2, 2)
        assert kraus.is_cptp()
        np.testing.assert_allclose(
            SuperOp(kraus).data, SuperOp(qc).data, atol=1e-8
        )

    def test_non_qubit_dimension_choi_roundtrip(self):
        original = Kraus([np.eye(3)])
        roundtrip = Kraus(Choi(original))
        assert roundtrip.input_dims() == (3,)
        assert roundtrip.output_dims() == (3,)
        assert roundtrip.is_cptp()
        np.testing.assert_allclose(SuperOp(roundtrip).data, SuperOp(original).data, atol=1e-8)

    def test_generalized_choi_roundtrip(self):
        original = Kraus(generalized_kraus())
        roundtrip = Kraus(Choi(original))
        assert isinstance(roundtrip.data, tuple)
        np.testing.assert_allclose(Choi(roundtrip).data, Choi(original).data, atol=1e-8)

    def test_generalized_superop_roundtrip(self):
        original = Kraus(generalized_kraus())
        roundtrip = Kraus(SuperOp(original))
        assert isinstance(roundtrip.data, tuple)
        np.testing.assert_allclose(
            SuperOp(roundtrip).data, SuperOp(original).data, atol=1e-8
        )

    def test_channel_rep_is_kraus(self):
        assert Kraus([I2])._channel_rep == "Kraus"

    def test_is_quantum_channel_subclass(self):
        from qiskit.quantum_info.operators.channel.quantum_channel import QuantumChannel

        assert isinstance(Kraus([I2]), QuantumChannel)

    def test_from_statevector(self):
        # Statevector is converted via Operator to a rank-1 Kraus operator
        kraus = Kraus(Statevector([1, 0]))
        assert len(kraus.data) == 1
        np.testing.assert_allclose(kraus.data[0], np.array([[1, 0], [0, 0]]))


# ---------------------------------------------------------------------------
# data property
# ---------------------------------------------------------------------------


class TestData:
    def test_standard_returns_list(self):
        kraus = Kraus(depolarizing_kraus())
        assert isinstance(kraus.data, list)
        assert len(kraus.data) == 2

    def test_generalized_returns_tuple(self):
        kraus = Kraus(generalized_kraus())
        assert isinstance(kraus.data, tuple)
        assert len(kraus.data) == 2

    def test_data_is_internal_reference(self):
        kraus = Kraus(depolarizing_kraus())
        assert kraus.data is kraus._data[0]

    def test_generalized_data_is_internal_tuple(self):
        kraus = Kraus(generalized_kraus())
        assert kraus.data is kraus._data


    def test_internal_data_is_pair_tuple(self):
        kraus = Kraus(depolarizing_kraus())
        assert isinstance(kraus._data, tuple)
        assert len(kraus._data) == 2
        assert kraus._data[1] is None

    def test_internal_data_generalized_pair(self):
        kraus = Kraus(generalized_kraus())
        assert isinstance(kraus._data, tuple)
        assert kraus._data[1] is not None
        assert len(kraus._data[0]) == 2
        assert len(kraus._data[1]) == 2

    def test_data_elements_are_ndarrays(self):
        kraus = Kraus(depolarizing_kraus())
        assert all(isinstance(op, np.ndarray) for op in kraus.data)
        assert all(op.shape == (2, 2) for op in kraus.data)


# ---------------------------------------------------------------------------
# is_cptp
# ---------------------------------------------------------------------------


class TestIsCptp:
    def test_depolarizing_is_cptp(self):
        assert Kraus(depolarizing_kraus()).is_cptp() is True

    def test_amplitude_damping_is_cptp(self):
        assert Kraus(amplitude_damping_kraus()).is_cptp() is True

    def test_unitary_is_cptp(self):
        assert Kraus(X).is_cptp() is True

    def test_non_trace_preserving_is_not_cptp(self):
        kraus = Kraus([np.sqrt(2) * I2])
        assert kraus.is_cptp() is False

    def test_generalized_is_never_cptp(self):
        kraus = Kraus(generalized_kraus())
        assert kraus.is_cptp() is False

    def test_generalized_with_large_atol_still_false(self):
        kraus = Kraus(generalized_kraus())
        assert kraus.is_cptp(atol=10.0, rtol=10.0) is False

    def test_slightly_non_tp_atol(self):
        kraus = Kraus([1.001 * I2])
        assert kraus.is_cptp() is False
        assert kraus.is_cptp(atol=1e-2) is True
        assert kraus.is_cptp(rtol=1e-2) is True

    def test_isometry_is_cptp(self):
        iso = np.zeros((4, 2), dtype=complex)
        iso[0, 0] = 1.0
        iso[1, 1] = 1.0
        assert Kraus([iso]).is_cptp() is True

    def test_cptp_returns_bool(self):
        assert isinstance(Kraus(depolarizing_kraus()).is_cptp(), bool)


# ---------------------------------------------------------------------------
# _evolve
# ---------------------------------------------------------------------------


class TestEvolve:
    def test_evolve_density_matrix(self):
        kraus = Kraus(depolarizing_kraus())
        dm = DensityMatrix([1, 0])
        out = kraus._evolve(dm)
        assert isinstance(out, DensityMatrix)
        np.testing.assert_allclose(out.data, np.eye(2) / 2, atol=1e-8)

    def test_evolve_matches_superop(self):
        kraus = Kraus(amplitude_damping_kraus())
        dm = DensityMatrix(np.array([[0.7, 0.2], [0.2, 0.3]]))
        expected = SuperOp(kraus)._evolve(dm)
        actual = kraus._evolve(dm)
        np.testing.assert_allclose(actual.data, expected.data, atol=1e-8)

    def test_evolve_with_qargs(self):
        kraus = Kraus(depolarizing_kraus())
        dm = DensityMatrix.from_label("00")
        out = kraus._evolve(dm, qargs=[0])
        expected = SuperOp(kraus)._evolve(dm, qargs=[0])
        np.testing.assert_allclose(out.data, expected.data, atol=1e-8)

    def test_evolve_statevector_returns_density_matrix(self):
        kraus = Kraus(depolarizing_kraus())
        out = kraus._evolve(Statevector([1, 0]))
        assert isinstance(out, DensityMatrix)
        np.testing.assert_allclose(out.data, np.eye(2) / 2, atol=1e-8)


# ---------------------------------------------------------------------------
# conjugate / transpose / adjoint
# ---------------------------------------------------------------------------


class TestConjugateTransposeAdjoint:
    def test_conjugate_standard(self):
        ops = depolarizing_kraus()
        kraus = Kraus(ops)
        conj = kraus.conjugate()
        assert isinstance(conj, Kraus)
        assert len(conj.data) == 2
        for expected, actual in zip(ops, conj.data):
            np.testing.assert_allclose(actual, np.conj(expected))

    def test_conjugate_generalized(self):
        left, right = generalized_kraus()
        kraus = Kraus((left, right))
        conj = kraus.conjugate()
        assert isinstance(conj.data, tuple)
        for expected, actual in zip(left, conj.data[0]):
            np.testing.assert_allclose(actual, np.conj(expected))
        for expected, actual in zip(right, conj.data[1]):
            np.testing.assert_allclose(actual, np.conj(expected))

    def test_conjugate_does_not_mutate_original(self):
        kraus = Kraus([1j * I2])
        original = kraus.data[0].copy()
        _ = kraus.conjugate()
        np.testing.assert_allclose(kraus.data[0], original)

    def test_conjugate_matches_choi(self):
        kraus = Kraus(amplitude_damping_kraus())
        np.testing.assert_allclose(
            Choi(kraus.conjugate()).data, Choi(kraus).conjugate().data, atol=1e-8
        )

    def test_transpose_standard(self):
        ops = [np.array([[1, 2j], [3, 4]], dtype=complex)]
        kraus = Kraus(ops)
        trans = kraus.transpose()
        np.testing.assert_allclose(trans.data[0], ops[0].T)

    def test_transpose_generalized(self):
        kraus = Kraus(generalized_kraus())
        trans = kraus.transpose()
        assert isinstance(trans.data, tuple)
        np.testing.assert_allclose(trans.data[0][0], I2.T)
        np.testing.assert_allclose(trans.data[1][1], Z.T)

    def test_transpose_swaps_op_shape(self):
        iso = np.zeros((4, 2), dtype=complex)
        iso[0, 0] = 1.0
        iso[1, 1] = 1.0
        kraus = Kraus([iso])
        trans = kraus.transpose()
        assert trans.input_dims() == kraus.output_dims()
        assert trans.output_dims() == kraus.input_dims()

    def test_transpose_matches_choi(self):
        kraus = Kraus(amplitude_damping_kraus())
        np.testing.assert_allclose(
            Choi(kraus.transpose()).data, Choi(kraus).transpose().data, atol=1e-8
        )

    def test_adjoint_standard(self):
        ops = amplitude_damping_kraus()
        kraus = Kraus(ops)
        adj = kraus.adjoint()
        assert isinstance(adj, Kraus)
        for expected, actual in zip(ops, adj.data):
            np.testing.assert_allclose(actual, expected.conj().T)

    def test_adjoint_generalized(self):
        left, right = generalized_kraus()
        kraus = Kraus((left, right))
        adj = kraus.adjoint()
        assert isinstance(adj.data, tuple)
        for expected, actual in zip(left, adj.data[0]):
            np.testing.assert_allclose(actual, expected.conj().T)
        for expected, actual in zip(right, adj.data[1]):
            np.testing.assert_allclose(actual, expected.conj().T)

    def test_adjoint_swaps_op_shape(self):
        iso = np.zeros((4, 2), dtype=complex)
        iso[0, 0] = 1.0
        iso[1, 1] = 1.0
        kraus = Kraus([iso])
        adj = kraus.adjoint()
        assert adj.input_dims() == kraus.output_dims()
        assert adj.output_dims() == kraus.input_dims()
        assert adj.data[0].shape == (2, 4)

    def test_adjoint_of_cptp_is_cp(self):
        kraus = Kraus(amplitude_damping_kraus())
        assert bool(kraus.adjoint().is_cp()) is True

    def test_adjoint_of_unitary_is_cptp(self):
        kraus = Kraus(Operator(X))
        assert kraus.adjoint().is_cptp()

    def test_adjoint_matches_choi(self):
        kraus = Kraus(amplitude_damping_kraus())
        np.testing.assert_allclose(
            Choi(kraus.adjoint()).data, Choi(kraus).adjoint().data, atol=1e-8
        )

    def test_double_adjoint_identity(self):
        kraus = Kraus(amplitude_damping_kraus())
        double = kraus.adjoint().adjoint()
        for expected, actual in zip(kraus.data, double.data):
            np.testing.assert_allclose(actual, expected, atol=1e-8)

    def test_double_conjugate_identity(self):
        kraus = Kraus(amplitude_damping_kraus())
        double = kraus.conjugate().conjugate()
        for expected, actual in zip(kraus.data, double.data):
            np.testing.assert_allclose(actual, expected, atol=1e-8)


# ---------------------------------------------------------------------------
# compose
# ---------------------------------------------------------------------------


class TestCompose:
    def test_compose_standard(self):
        kraus = Kraus(depolarizing_kraus())
        composed = kraus.compose(kraus)
        assert isinstance(composed, Kraus)
        assert composed.is_cptp()
        assert len(composed.data) == 4

    def test_compose_matches_superop(self):
        k1 = Kraus(amplitude_damping_kraus(0.2))
        k2 = Kraus(amplitude_damping_kraus(0.5))
        composed = k1.compose(k2)
        expected = SuperOp(k1).compose(SuperOp(k2))
        np.testing.assert_allclose(SuperOp(composed).data, expected.data, atol=1e-8)

    def test_compose_front_matches_superop(self):
        k1 = Kraus(amplitude_damping_kraus(0.2))
        k2 = Kraus(amplitude_damping_kraus(0.5))
        composed = k1.compose(k2, front=True)
        expected = SuperOp(k1).compose(SuperOp(k2), front=True)
        np.testing.assert_allclose(SuperOp(composed).data, expected.data, atol=1e-8)

    def test_compose_front_order_differs(self):
        k1 = Kraus(amplitude_damping_kraus(0.2))
        k2 = Kraus(depolarizing_kraus())
        back = k1.compose(k2)
        front = k1.compose(k2, front=True)
        assert not np.allclose(SuperOp(back).data, SuperOp(front).data)

    def test_compose_with_operator(self):
        kraus = Kraus(depolarizing_kraus())
        composed = kraus.compose(Operator(X))
        assert isinstance(composed, Kraus)
        assert composed.is_cptp()
        np.testing.assert_allclose(
            SuperOp(composed).data,
            SuperOp(kraus).compose(SuperOp(Operator(X))).data,
            atol=1e-8,
        )

    def test_compose_with_choi(self):
        kraus = Kraus(depolarizing_kraus())
        composed = kraus.compose(Choi(kraus))
        assert isinstance(composed, Kraus)
        assert composed.is_cptp()

    def test_compose_with_superop(self):
        kraus = Kraus(depolarizing_kraus())
        composed = kraus.compose(SuperOp(kraus))
        assert isinstance(composed, Kraus)
        assert composed.is_cptp()

    def test_compose_generalized_with_standard(self):
        kg = Kraus(generalized_kraus())
        kn = Kraus(depolarizing_kraus())
        composed = kg.compose(kn)
        assert isinstance(composed.data, tuple)
        expected = SuperOp(kg).compose(SuperOp(kn))
        np.testing.assert_allclose(SuperOp(composed).data, expected.data, atol=1e-8)

    def test_compose_standard_with_generalized(self):
        kg = Kraus(generalized_kraus())
        kn = Kraus(depolarizing_kraus())
        composed = kn.compose(kg)
        assert isinstance(composed.data, tuple)
        expected = SuperOp(kn).compose(SuperOp(kg))
        np.testing.assert_allclose(SuperOp(composed).data, expected.data, atol=1e-8)

    def test_compose_generalized_with_generalized(self):
        kg = Kraus(generalized_kraus())
        composed = kg.compose(kg)
        assert isinstance(composed.data, tuple)
        expected = SuperOp(kg).compose(SuperOp(kg))
        np.testing.assert_allclose(SuperOp(composed).data, expected.data, atol=1e-8)

    def test_compose_generalized_front(self):
        kg = Kraus(generalized_kraus())
        kn = Kraus(depolarizing_kraus())
        composed = kg.compose(kn, front=True)
        expected = SuperOp(kg).compose(SuperOp(kn), front=True)
        np.testing.assert_allclose(SuperOp(composed).data, expected.data, atol=1e-8)

    def test_compose_standard_front_with_generalized(self):
        # Exercises the ka_r is None branch of compose (front=True, self standard)
        kg = Kraus(generalized_kraus())
        kn = Kraus(depolarizing_kraus())
        composed = kn.compose(kg, front=True)
        assert isinstance(composed.data, tuple)
        expected = SuperOp(kn).compose(SuperOp(kg), front=True)
        np.testing.assert_allclose(SuperOp(composed).data, expected.data, atol=1e-8)

    def test_compose_with_qargs(self):
        k2q = Kraus([I4 / np.sqrt(2), np.kron(X, X) / np.sqrt(2)])
        k1q = Kraus(depolarizing_kraus())
        composed = k2q.compose(k1q, qargs=[0])
        assert composed.input_dims() == (2, 2)
        assert composed.output_dims() == (2, 2)
        expected = SuperOp(k2q).compose(SuperOp(k1q), qargs=[0])
        np.testing.assert_allclose(SuperOp(composed).data, expected.data, atol=1e-8)

    def test_compose_with_qargs_front(self):
        k2q = Kraus([I4 / np.sqrt(2), np.kron(X, X) / np.sqrt(2)])
        k1q = Kraus(depolarizing_kraus())
        composed = k2q.compose(k1q, qargs=[0], front=True)
        expected = SuperOp(k2q).compose(SuperOp(k1q), qargs=[0], front=True)
        np.testing.assert_allclose(SuperOp(composed).data, expected.data, atol=1e-8)

    def test_compose_uses_other_qargs_attribute(self):
        k2q = Kraus([I4 / np.sqrt(2), np.kron(X, X) / np.sqrt(2)])
        k1q = Kraus(depolarizing_kraus())
        k1q._qargs = [0]
        composed = k2q.compose(k1q)
        expected = SuperOp(k2q).compose(SuperOp(k1q), qargs=[0])
        np.testing.assert_allclose(SuperOp(composed).data, expected.data, atol=1e-8)

    def test_compose_dimension_mismatch_raises(self):
        k1q = Kraus(depolarizing_kraus())
        k2q = Kraus([I4 / np.sqrt(2), np.kron(X, X) / np.sqrt(2)])
        with pytest.raises(QiskitError):
            k1q.compose(k2q)

    def test_compose_with_ndarray(self):
        kraus = Kraus(depolarizing_kraus())
        composed = kraus.compose(X)
        assert isinstance(composed, Kraus)
        assert composed.is_cptp()

    def test_compose_two_qubit_with_full_qargs(self):
        k2q = Kraus([I4 / np.sqrt(2), np.kron(X, X) / np.sqrt(2)])
        composed = k2q.compose(k2q, qargs=[0, 1])
        assert composed.input_dims() == (2, 2)
        assert composed.is_cptp()
        expected = SuperOp(k2q).compose(SuperOp(k2q), qargs=[0, 1])
        np.testing.assert_allclose(SuperOp(composed).data, expected.data, atol=1e-8)

    def test_compose_too_many_qargs_raises(self):
        k2q = Kraus([I4 / np.sqrt(2), np.kron(X, X) / np.sqrt(2)])
        with pytest.raises(QiskitError):
            k2q.compose(k2q, qargs=[0])

    def test_compose_preserves_dims(self):
        kraus = Kraus(depolarizing_kraus())
        composed = kraus.compose(kraus)
        assert composed.input_dims() == (2,)
        assert composed.output_dims() == (2,)


# ---------------------------------------------------------------------------
# tensor / expand
# ---------------------------------------------------------------------------


class TestTensorExpand:
    def test_tensor_standard(self):
        k1 = Kraus(depolarizing_kraus())
        k2 = Kraus(amplitude_damping_kraus())
        tensored = k1.tensor(k2)
        assert isinstance(tensored, Kraus)
        assert tensored.is_cptp()
        assert tensored.input_dims() == (2, 2)
        assert tensored.output_dims() == (2, 2)
        assert len(tensored.data) == 4

    def test_tensor_matches_superop(self):
        k1 = Kraus(depolarizing_kraus())
        k2 = Kraus(amplitude_damping_kraus())
        tensored = k1.tensor(k2)
        expected = SuperOp(k1).tensor(SuperOp(k2))
        np.testing.assert_allclose(SuperOp(tensored).data, expected.data, atol=1e-8)

    def test_tensor_kron_ordering(self):
        k1 = Kraus([X])
        k2 = Kraus([Z])
        tensored = k1.tensor(k2)
        np.testing.assert_allclose(tensored.data[0], np.kron(X, Z))

    def test_expand_kron_ordering(self):
        k1 = Kraus([X])
        k2 = Kraus([Z])
        expanded = k1.expand(k2)
        np.testing.assert_allclose(expanded.data[0], np.kron(Z, X))

    def test_expand_matches_superop(self):
        k1 = Kraus(depolarizing_kraus())
        k2 = Kraus(amplitude_damping_kraus())
        expanded = k1.expand(k2)
        expected = SuperOp(k1).expand(SuperOp(k2))
        np.testing.assert_allclose(SuperOp(expanded).data, expected.data, atol=1e-8)

    def test_tensor_with_operator(self):
        kraus = Kraus(depolarizing_kraus())
        tensored = kraus.tensor(Operator(X))
        assert isinstance(tensored, Kraus)
        assert tensored.is_cptp()
        assert tensored.input_dims() == (2, 2)

    def test_expand_with_operator(self):
        kraus = Kraus(depolarizing_kraus())
        expanded = kraus.expand(Operator(X))
        assert isinstance(expanded, Kraus)
        assert expanded.is_cptp()
        assert expanded.input_dims() == (2, 2)

    def test_tensor_generalized_with_standard(self):
        kg = Kraus(generalized_kraus())
        kn = Kraus(depolarizing_kraus())
        tensored = kg.tensor(kn)
        assert isinstance(tensored.data, tuple)
        expected = SuperOp(kg).tensor(SuperOp(kn))
        np.testing.assert_allclose(SuperOp(tensored).data, expected.data, atol=1e-8)

    def test_tensor_standard_with_generalized(self):
        kg = Kraus(generalized_kraus())
        kn = Kraus(depolarizing_kraus())
        tensored = kn.tensor(kg)
        assert isinstance(tensored.data, tuple)
        expected = SuperOp(kn).tensor(SuperOp(kg))
        np.testing.assert_allclose(SuperOp(tensored).data, expected.data, atol=1e-8)

    def test_tensor_generalized_with_generalized(self):
        kg = Kraus(generalized_kraus())
        tensored = kg.tensor(kg)
        assert isinstance(tensored.data, tuple)
        expected = SuperOp(kg).tensor(SuperOp(kg))
        np.testing.assert_allclose(SuperOp(tensored).data, expected.data, atol=1e-8)

    def test_tensor_with_ndarray(self):
        kraus = Kraus(depolarizing_kraus())
        tensored = kraus.tensor(X)
        assert isinstance(tensored, Kraus)
        assert tensored.is_cptp()
        assert tensored.input_dims() == (2, 2)

    def test_expand_with_ndarray(self):
        kraus = Kraus(depolarizing_kraus())
        expanded = kraus.expand(X)
        assert isinstance(expanded, Kraus)
        assert expanded.is_cptp()
        assert expanded.input_dims() == (2, 2)
        np.testing.assert_allclose(
            SuperOp(expanded).data,
            SuperOp(kraus).expand(SuperOp(Operator(X))).data,
            atol=1e-8,
        )

    def test_tensor_does_not_mutate_self(self):
        k1 = Kraus(depolarizing_kraus())
        k2 = Kraus(amplitude_damping_kraus())
        before = [op.copy() for op in k1.data]
        _ = k1.tensor(k2)
        for expected, actual in zip(before, k1.data):
            np.testing.assert_allclose(actual, expected)

    def test_tensor_classmethod(self):
        k1 = Kraus([X])
        k2 = Kraus([Z])
        tensored = Kraus._tensor(k1, k2)
        assert isinstance(tensored, Kraus)
        np.testing.assert_allclose(tensored.data[0], np.kron(X, Z))

    def test_tensor_different_dimension_subsystems(self):
        # tensor concatenates subsystem dims, including non-qubit dims
        k1 = Kraus([I2])
        k2 = Kraus([np.eye(3)])
        tensored = k1.tensor(k2)
        assert tensored.input_dims() == (3, 2)
        assert tensored.output_dims() == (3, 2)
        np.testing.assert_allclose(tensored.data[0], np.kron(I2, np.eye(3)))

    def test_expand_different_dimension_subsystems(self):
        k1 = Kraus([I2])
        k2 = Kraus([np.eye(3)])
        expanded = k1.expand(k2)
        assert expanded.input_dims() == (2, 3)
        np.testing.assert_allclose(expanded.data[0], np.kron(np.eye(3), I2))

    def test_tensor_one_and_two_qubit(self):
        k1q = Kraus(depolarizing_kraus())
        k2q = Kraus([I4 / np.sqrt(2), np.kron(X, X) / np.sqrt(2)])
        tensored = k1q.tensor(k2q)
        assert tensored.input_dims() == (2, 2, 2)
        assert tensored.is_cptp()
        expected = SuperOp(k1q).tensor(SuperOp(k2q))
        np.testing.assert_allclose(SuperOp(tensored).data, expected.data, atol=1e-8)


# ---------------------------------------------------------------------------
# addition / subtraction
# ---------------------------------------------------------------------------


class TestAddSub:
    def test_add_two_kraus(self):
        k1 = Kraus(depolarizing_kraus())
        k2 = Kraus(amplitude_damping_kraus())
        result = k1 + k2
        assert isinstance(result, Kraus)
        np.testing.assert_allclose(
            Choi(result).data, Choi(k1).data + Choi(k2).data, atol=1e-8
        )

    def test_sub_two_kraus(self):
        k1 = Kraus(depolarizing_kraus())
        k2 = Kraus(amplitude_damping_kraus())
        result = k1 - k2
        assert isinstance(result, Kraus)
        np.testing.assert_allclose(
            Choi(result).data, Choi(k1).data - Choi(k2).data, atol=1e-8
        )

    def test_add_with_operator(self):
        kraus = Kraus(depolarizing_kraus())
        result = kraus + Operator(X)
        assert isinstance(result, Kraus)
        np.testing.assert_allclose(
            Choi(result).data, Choi(kraus).data + Choi(Operator(X)).data, atol=1e-8
        )

    def test_sub_with_operator(self):
        kraus = Kraus(depolarizing_kraus())
        result = kraus - Operator(X)
        assert isinstance(result, Kraus)
        np.testing.assert_allclose(
            Choi(result).data, Choi(kraus).data - Choi(Operator(X)).data, atol=1e-8
        )

    def test_add_with_choi(self):
        kraus = Kraus(depolarizing_kraus())
        result = kraus + Choi(kraus)
        assert isinstance(result, Kraus)
        np.testing.assert_allclose(
            Choi(result).data, 2 * Choi(kraus).data, atol=1e-8
        )

    def test_add_with_superop(self):
        kraus = Kraus(depolarizing_kraus())
        result = kraus + SuperOp(kraus)
        assert isinstance(result, Kraus)

    def test_add_generalized(self):
        kg = Kraus(generalized_kraus())
        kn = Kraus(depolarizing_kraus())
        result = kg + kn
        assert isinstance(result, Kraus)
        np.testing.assert_allclose(
            Choi(result).data, Choi(kg).data + Choi(kn).data, atol=1e-8
        )

    def test_sub_generalized(self):
        kg = Kraus(generalized_kraus())
        kn = Kraus(depolarizing_kraus())
        result = kg - kn
        assert isinstance(result, Kraus)
        np.testing.assert_allclose(
            Choi(result).data, Choi(kg).data - Choi(kn).data, atol=1e-8
        )

    def test_add_doubles(self):
        kraus = Kraus(depolarizing_kraus())
        result = kraus + kraus
        np.testing.assert_allclose(
            Choi(result).data, 2 * Choi(kraus).data, atol=1e-8
        )

    def test_sub_self_is_zero(self):
        kraus = Kraus(depolarizing_kraus())
        result = kraus - kraus
        np.testing.assert_allclose(Choi(result).data, np.zeros((4, 4)), atol=1e-8)

    def test_add_invalid_raises(self):
        kraus = Kraus(depolarizing_kraus())
        with pytest.raises(QiskitError):
            _ = kraus + 1

    def test_add_uses_other_qargs_attribute(self):
        k2q = Kraus([I4 / np.sqrt(2), np.kron(X, X) / np.sqrt(2)])
        k1q = Kraus(depolarizing_kraus())
        k1q._qargs = [0]
        result = k2q + k1q
        assert isinstance(result, Kraus)
        expected = Choi(k2q)._add(Choi(k1q), qargs=[0])
        np.testing.assert_allclose(Choi(result).data, expected.data, atol=1e-8)

    def test_sub_uses_other_qargs_attribute(self):
        k2q = Kraus([I4 / np.sqrt(2), np.kron(X, X) / np.sqrt(2)])
        k1q = Kraus(depolarizing_kraus())
        k1q._qargs = [0]
        result = k2q - k1q
        assert isinstance(result, Kraus)
        expected = Choi(k2q)._add(-Choi(k1q), qargs=[0])
        np.testing.assert_allclose(Choi(result).data, expected.data, atol=1e-8)

    def test_add_method_direct(self):
        k1 = Kraus(depolarizing_kraus())
        k2 = Kraus(amplitude_damping_kraus())
        result = k1._add(k2)
        assert isinstance(result, Kraus)
        np.testing.assert_allclose(
            Choi(result).data, Choi(k1).data + Choi(k2).data, atol=1e-8
        )


# ---------------------------------------------------------------------------
# scalar multiplication
# ---------------------------------------------------------------------------


class TestMultiply:
    def test_multiply_positive_real(self):
        kraus = Kraus(depolarizing_kraus())
        result = kraus._multiply(2)
        assert isinstance(result, Kraus)
        assert isinstance(result.data, list)
        np.testing.assert_allclose(
            Choi(result).data, 2 * Choi(kraus).data, atol=1e-8
        )

    def test_multiply_positive_real_uses_sqrt(self):
        kraus = Kraus(depolarizing_kraus())
        result = kraus._multiply(4)
        np.testing.assert_allclose(result.data[0], 2 * kraus.data[0])

    def test_multiply_fraction(self):
        kraus = Kraus(depolarizing_kraus())
        result = kraus._multiply(0.5)
        np.testing.assert_allclose(
            Choi(result).data, 0.5 * Choi(kraus).data, atol=1e-8
        )

    def test_multiply_zero(self):
        kraus = Kraus(depolarizing_kraus())
        result = kraus._multiply(0)
        np.testing.assert_allclose(Choi(result).data, np.zeros((4, 4)), atol=1e-8)

    def test_multiply_negative_real(self):
        kraus = Kraus(depolarizing_kraus())
        result = kraus._multiply(-1)
        assert isinstance(result.data, tuple)
        np.testing.assert_allclose(
            Choi(result).data, -Choi(kraus).data, atol=1e-8
        )

    def test_multiply_complex(self):
        kraus = Kraus(depolarizing_kraus())
        result = kraus._multiply(1j)
        assert isinstance(result.data, tuple)
        np.testing.assert_allclose(
            Choi(result).data, 1j * Choi(kraus).data, atol=1e-8
        )

    def test_multiply_generalized(self):
        kg = Kraus(generalized_kraus())
        for factor in (2, 0.5, -1, 1j):
            result = kg._multiply(factor)
            assert isinstance(result.data, tuple)
            np.testing.assert_allclose(
                Choi(result).data, factor * Choi(kg).data, atol=1e-8
            )

    def test_multiply_numpy_scalar(self):
        kraus = Kraus(depolarizing_kraus())
        result = kraus._multiply(np.float64(2.0))
        assert isinstance(result, Kraus)
        np.testing.assert_allclose(
            Choi(result).data, 2 * Choi(kraus).data, atol=1e-8
        )

    def test_multiply_operator_syntax(self):
        kraus = Kraus(depolarizing_kraus())
        np.testing.assert_allclose(
            Choi(kraus * 2).data, 2 * Choi(kraus).data, atol=1e-8
        )
        np.testing.assert_allclose(
            Choi(2 * kraus).data, 2 * Choi(kraus).data, atol=1e-8
        )

    def test_multiply_non_number_raises(self):
        kraus = Kraus(depolarizing_kraus())
        with pytest.raises(QiskitError, match="not a number"):
            kraus._multiply("a")

    def test_multiply_does_not_mutate_original(self):
        kraus = Kraus(depolarizing_kraus())
        before = [op.copy() for op in kraus.data]
        _ = kraus._multiply(2)
        for expected, actual in zip(before, kraus.data):
            np.testing.assert_allclose(actual, expected)


# ---------------------------------------------------------------------------
# Inherited / misc behaviour
# ---------------------------------------------------------------------------


class TestMisc:
    def test_is_cp_is_tp(self):
        kraus = Kraus(depolarizing_kraus())
        assert bool(kraus.is_cp()) is True
        assert bool(kraus.is_tp()) is True

    def test_generalized_is_not_cp_or_tp(self):
        kraus = Kraus(generalized_kraus())
        assert bool(kraus.is_cp()) is False
        assert bool(kraus.is_tp()) is False

    def test_generalized_cp_not_tp(self):
        kraus = Kraus(([I2], [2 * I2]))
        assert bool(kraus.is_cp()) is True
        assert bool(kraus.is_tp()) is False
        assert kraus.is_cptp() is False

    def test_is_unitary(self):
        assert Kraus(X).is_unitary() is True
        assert Kraus(depolarizing_kraus()).is_unitary() is False

    def test_is_unitary_generalized(self):
        assert Kraus(generalized_kraus()).is_unitary() is False

    def test_power(self):
        kraus = Kraus(depolarizing_kraus())
        squared = kraus.power(2)
        assert isinstance(squared, Kraus)
        assert squared.is_cptp()
        np.testing.assert_allclose(
            SuperOp(squared).data,
            np.linalg.matrix_power(SuperOp(kraus).data, 2),
            atol=1e-8,
        )

    def test_power_zero_is_identity(self):
        kraus = Kraus(amplitude_damping_kraus())
        identity = kraus.power(0)
        np.testing.assert_allclose(SuperOp(identity).data, np.eye(4), atol=1e-8)

    def test_dot(self):
        kraus = Kraus(depolarizing_kraus())
        result = kraus.dot(kraus)
        assert isinstance(result, Kraus)
        assert result.is_cptp()

    def test_copy(self):
        kraus = Kraus(depolarizing_kraus())
        copied = kraus.copy()
        assert isinstance(copied, Kraus)
        assert copied == kraus
        assert copied is not kraus

    def test_equality(self):
        k1 = Kraus(depolarizing_kraus())
        k2 = Kraus(depolarizing_kraus())
        assert k1 == k2
        assert not (k1 != k2)

    def test_equality_different_data(self):
        assert Kraus([I2]) != Kraus([X])

    def test_equality_generalized(self):
        assert Kraus(generalized_kraus()) == Kraus(generalized_kraus())

    def test_unhashable(self):
        with pytest.raises(TypeError):
            hash(Kraus([I2]))

    def test_settings(self):
        kraus = Kraus(depolarizing_kraus())
        settings = kraus.settings
        assert settings["input_dims"] == (2,)
        assert settings["output_dims"] == (2,)
        assert len(settings["data"]) == 2

    def test_dim_property(self):
        kraus = Kraus(depolarizing_kraus())
        assert kraus.dim == (2, 2)

    def test_num_qubits(self):
        assert Kraus(depolarizing_kraus()).num_qubits == 1
        assert Kraus([I4]).num_qubits == 2

    def test_to_operator_for_unitary(self):
        kraus = Kraus(Operator(X))
        op = kraus.to_operator()
        assert isinstance(op, Operator)
        np.testing.assert_allclose(op.data, X)

    def test_to_operator_for_non_unitary_raises(self):
        kraus = Kraus(depolarizing_kraus())
        with pytest.raises(QiskitError):
            kraus.to_operator()

    def test_to_instruction_for_cptp(self):
        kraus = Kraus(depolarizing_kraus())
        instr = kraus.to_instruction()
        assert isinstance(instr, Instruction)

    def test_to_instruction_for_generalized_raises(self):
        kraus = Kraus(generalized_kraus())
        with pytest.raises(QiskitError):
            kraus.to_instruction()

    def test_reshape(self):
        kraus = Kraus(depolarizing_kraus())
        reshaped = kraus.reshape((2,), (2,))
        assert isinstance(reshaped, Kraus)
        assert reshaped.input_dims() == (2,)
        assert reshaped.output_dims() == (2,)

    def test_repr_standard(self):
        text = repr(Kraus([I2]))
        assert text.startswith("Kraus(")
        assert "input_dims=(2,)" in text
        assert "output_dims=(2,)" in text

    def test_repr_generalized(self):
        text = repr(Kraus(generalized_kraus()))
        assert text.startswith("Kraus(")

    def test_atol_rtol_defaults(self):
        kraus = Kraus([I2])
        assert kraus.atol == 1e-8
        assert kraus.rtol == 1e-5

    def test_is_cp_is_tp_with_atol(self):
        # Scaling identity is CP but not TP
        kraus = Kraus([1.001 * I2])
        assert bool(kraus.is_cp()) is True
        assert bool(kraus.is_tp()) is False
        assert bool(kraus.is_tp(atol=1e-2)) is True

    def test_power_of_unitary(self):
        kraus = Kraus(Operator(X))
        cubed = kraus.power(3)
        np.testing.assert_allclose(
            SuperOp(cubed).data,
            np.linalg.matrix_power(SuperOp(kraus).data, 3),
            atol=1e-8,
        )

    def test_dot_with_operator(self):
        kraus = Kraus(depolarizing_kraus())
        result = kraus.dot(Operator(X))
        assert isinstance(result, Kraus)
        assert result.is_cptp()

    def test_multiply_bool_true(self):
        kraus = Kraus(depolarizing_kraus())
        result = kraus._multiply(True)
        assert isinstance(result.data, list)
        assert result.is_cptp()

    def test_evolve_generalized_matches_superop(self):
        kg = Kraus(generalized_kraus())
        dm = DensityMatrix([1, 0])
        out = kg._evolve(dm)
        expected = SuperOp(kg)._evolve(dm)
        np.testing.assert_allclose(out.data, expected.data, atol=1e-8)

    def test_data_dtype_is_complex(self):
        assert Kraus([I2]).data[0].dtype == complex

    def test_kraus_trace_preserving_condition(self):
        # sum_i K_i^dagger K_i == I for a CPTP channel
        for ops in (depolarizing_kraus(), amplitude_damping_kraus(0.4)):
            kraus = Kraus(ops)
            accum = sum(op.conj().T @ op for op in kraus.data)
            np.testing.assert_allclose(accum, I2, atol=1e-8)

    def test_kraus_channel_action_on_density_matrix(self):
        # E(rho) = sum_i K_i rho K_i^dagger
        ops = amplitude_damping_kraus(0.25)
        kraus = Kraus(ops)
        rho = np.array([[0.6, 0.1], [0.1, 0.4]], dtype=complex)
        expected = sum(op @ rho @ op.conj().T for op in ops)
        actual = kraus._evolve(DensityMatrix(rho)).data
        np.testing.assert_allclose(actual, expected, atol=1e-8)

    def test_generalized_channel_action(self):
        # G(rho) = sum_i A_i rho B_i^dagger
        left, right = generalized_kraus()
        kraus = Kraus((left, right))
        rho = np.array([[0.5, 0.2], [0.2, 0.5]], dtype=complex)
        expected = sum(a @ rho @ b.conj().T for a, b in zip(left, right))
        actual = kraus._evolve(DensityMatrix(rho)).data
        np.testing.assert_allclose(actual, expected, atol=1e-8)

    def test_kraus_roundtrip_through_all_representations(self):
        original = Kraus(amplitude_damping_kraus(0.3))
        for rep_cls in (Choi, SuperOp, Chi, PTM):
            roundtrip = Kraus(rep_cls(original))
            assert roundtrip.is_cptp()
            np.testing.assert_allclose(
                SuperOp(roundtrip).data, SuperOp(original).data, atol=1e-8
            )

    def test_compose_associativity_on_superop(self):
        k1 = Kraus(amplitude_damping_kraus(0.1))
        k2 = Kraus(amplitude_damping_kraus(0.2))
        k3 = Kraus(depolarizing_kraus())
        lhs = k1.compose(k2).compose(k3)
        rhs = k1.compose(k2.compose(k3))
        np.testing.assert_allclose(SuperOp(lhs).data, SuperOp(rhs).data, atol=1e-8)

    def test_tensor_and_expand_relation(self):
        k1 = Kraus(amplitude_damping_kraus(0.2))
        k2 = Kraus(depolarizing_kraus())
        np.testing.assert_allclose(
            SuperOp(k1.tensor(k2)).data,
            SuperOp(k2.expand(k1)).data,
            atol=1e-8,
        )

    def test_adjoint_is_involution_for_generalized(self):
        kraus = Kraus(generalized_kraus())
        double = kraus.adjoint().adjoint()
        assert isinstance(double.data, tuple)
        for expected, actual in zip(kraus.data[0], double.data[0]):
            np.testing.assert_allclose(actual, expected, atol=1e-8)
        for expected, actual in zip(kraus.data[1], double.data[1]):
            np.testing.assert_allclose(actual, expected, atol=1e-8)

    def test_equality_ignores_global_kraus_phase(self):
        # Kraus representations are not unique; equality is data-based
        k1 = Kraus([I2])
        k2 = Kraus([-I2])
        assert k1 != k2
        # but they define the same channel
        np.testing.assert_allclose(Choi(k1).data, Choi(k2).data, atol=1e-8)

    def test_qargs_default_none(self):
        assert Kraus(depolarizing_kraus()).qargs is None

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.circuit.library import CXGate, HGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Chi, Choi, Clifford, DensityMatrix, Operator, Pauli, PTM, ScalarOp, Statevector, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

def _generic_complex_matrix(d, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _generic_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_mixed_rho(d, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _channel_action(kraus_ops, rho):
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def _choi_from_kraus(kraus_ops, d):
    """Explicit Choi matrix J = sum_ij |i><j| (x) E(|i><j|)."""
    J = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = np.zeros((d, d), dtype=complex)
            Eij[i, j] = 1.0
            out = _channel_action(kraus_ops, Eij)
            J += np.kron(Eij, out)
    return J

def test_qsc_r1_is_cptp_complex_conj_non_degenerate_s1_1():
    """L187: np.conj(op) must be non-trivial; use complex non-real Kraus ops."""
    U = _generic_unitary(2, seed=101)
    assert not np.allclose(U, U.conj())
    kraus = Kraus([U])
    assert kraus.is_cptp() is True
    K1 = 0.5 * U
    K2 = 0.5 * U.conj()
    kraus_bad = Kraus([K1, K2])
    assert kraus_bad.is_cptp() is False
    accum = sum((np.dot(np.transpose(np.conj(op)), op) for op in [K1, K2]))
    np.testing.assert_allclose(accum, 0.5 * np.eye(2), rtol=1e-06, atol=1e-07)
    accum_no_conj = sum((np.dot(np.transpose(op), op) for op in [K1, K2]))
    assert not np.allclose(accum, accum_no_conj)

def test_qsc_r1_init_from_list_and_matrix_s1_2():
    """Kraus init from a single matrix and from a list of matrices."""
    U = _generic_unitary(2, seed=808)
    k_single = Kraus(U)
    np.testing.assert_allclose(k_single.data[0], U, rtol=1e-06, atol=1e-07)
    K1 = 0.5 * U
    K2 = 0.5 * _generic_unitary(2, seed=809)
    k_list = Kraus([K1, K2])
    assert len(k_list.data) == 2
    np.testing.assert_allclose(k_list.data[0], K1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(k_list.data[1], K2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_init_dimension_mismatch_raises_s1_3():
    """Kraus init raises QiskitError on mismatched Kraus operator shapes."""
    A = _generic_complex_matrix(2, seed=901)
    B = _generic_complex_matrix(3, seed=902)
    with pytest.raises(QiskitError):
        Kraus([A, B])

def test_qsc_r1_init_invalid_input_raises_s1_4():
    """Kraus init raises QiskitError on invalid input."""
    with pytest.raises(QiskitError):
        Kraus('not a valid input')

def test_qsc_r1_init_from_operator_and_choi_s1_5():
    """Kraus init from Operator and Choi representations."""
    U = _generic_unitary(2, seed=1001)
    op = Operator(U)
    k_from_op = Kraus(op)
    rho = _complex_mixed_rho(2, seed=1002)
    expected = U @ rho @ U.conj().T
    actual = _channel_action(k_from_op.data, rho)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    choi = Choi(k_from_op)
    k_from_choi = Kraus(choi)
    np.testing.assert_allclose(Choi(k_from_choi).data, choi.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_init_from_circuit_s1_6():
    """Kraus init from a QuantumCircuit with complex-phase gates."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.rz(0.37, 0)
    qc.s(0)
    qc.rx(0.73, 0)
    kraus = Kraus(qc)
    U = Operator(qc).data
    rho = _complex_mixed_rho(2, seed=1101)
    expected = U @ rho @ U.conj().T
    actual = _channel_action(kraus.data, rho)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolve_density_matrix_s1_7():
    """Kraus._evolve on a complex mixed density matrix."""
    U = _generic_unitary(2, seed=1201)
    kraus = Kraus([U])
    rho = _complex_mixed_rho(2, seed=1202)
    dm = DensityMatrix(rho)
    evolved = kraus._evolve(dm)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(evolved.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_tensor_and_expand_s1_8():
    """Kraus.tensor and Kraus.expand with complex unitaries."""
    U1 = _generic_unitary(2, seed=1501)
    U2 = _generic_unitary(2, seed=1502)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    tensored = k1.tensor(k2)
    expected_kron = np.kron(U1, U2)
    rho = _complex_mixed_rho(4, seed=1503)
    expected = expected_kron @ rho @ expected_kron.conj().T
    actual = _channel_action(tensored.data, rho)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    expanded = k1.expand(k2)
    expected_kron_exp = np.kron(U2, U1)
    expected_exp = expected_kron_exp @ rho @ expected_kron_exp.conj().T
    actual_exp = _channel_action(expanded.data, rho)
    np.testing.assert_allclose(actual_exp, expected_exp, rtol=1e-06, atol=1e-07)

def test_qsc_r1_add_sub_channels_s1_9():
    """Kraus.__add__ and __sub__ with complex channels."""
    U1 = _generic_unitary(2, seed=1601)
    U2 = _generic_unitary(2, seed=1602)
    k1 = Kraus([U1])
    k2 = Kraus([U2])
    added = k1 + k2
    expected_choi = Choi(k1).data + Choi(k2).data
    np.testing.assert_allclose(Choi(added).data, expected_choi, rtol=1e-06, atol=1e-07)
    subbed = k1 - k2
    expected_choi_sub = Choi(k1).data - Choi(k2).data
    np.testing.assert_allclose(Choi(subbed).data, expected_choi_sub, rtol=1e-06, atol=1e-07)

def test_qsc_r1_multiply_invalid_raises_s1_10():
    """Kraus._multiply raises QiskitError for non-number input."""
    U = _generic_unitary(2, seed=1801)
    kraus = Kraus([U])
    with pytest.raises(QiskitError):
        kraus._multiply('not a number')

def test_qsc_r1_is_matrix_helper_s1_11():
    """_is_matrix distinguishes 2D arrays from other shapes."""
    assert _is_matrix(np.eye(2)) is True
    assert _is_matrix(np.zeros((2, 2, 2))) is False
    assert _is_matrix(np.array([1, 2, 3])) is False
    assert _is_matrix([[1, 2], [3, 4]]) is True

def test_qsc_r1_choi_roundtrip_complex_channel_s1_12():
    """Kraus -> Choi -> Kraus round-trip preserves channel action."""
    U1 = _generic_unitary(2, seed=1901)
    U2 = _generic_unitary(2, seed=1902)
    K1 = 0.6 * U1
    K2 = 0.8 * U2
    kraus = Kraus([K1, K2])
    choi = Choi(kraus)
    kraus_rt = Kraus(choi)
    rho = _complex_mixed_rho(2, seed=1903)
    expected = _channel_action([K1, K2], rho)
    actual = _channel_action(kraus_rt.data, rho)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_superop_roundtrip_s1_13():
    """Kraus -> SuperOp -> Kraus round-trip preserves channel action."""
    U = _generic_unitary(2, seed=2001)
    kraus = Kraus([U])
    superop = SuperOp(kraus)
    kraus_rt = Kraus(superop)
    rho = _complex_mixed_rho(2, seed=2002)
    expected = U @ rho @ U.conj().T
    actual = _channel_action(kraus_rt.data, rho)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_ptm_roundtrip_s1_14():
    """Kraus -> PTM -> Kraus round-trip preserves channel action."""
    U = _generic_unitary(2, seed=2101)
    kraus = Kraus([U])
    ptm = PTM(kraus)
    kraus_rt = Kraus(ptm)
    rho = _complex_mixed_rho(2, seed=2102)
    expected = U @ rho @ U.conj().T
    actual = _channel_action(kraus_rt.data, rho)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_chi_roundtrip_s1_15():
    """Kraus -> Chi -> Kraus round-trip preserves channel action."""
    U = _generic_unitary(2, seed=2201)
    kraus = Kraus([U])
    chi = Chi(kraus)
    kraus_rt = Kraus(chi)
    rho = _complex_mixed_rho(2, seed=2202)
    expected = U @ rho @ U.conj().T
    actual = _channel_action(kraus_rt.data, rho)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_choi_explicit_reference_s1_16():
    """Verify Choi matrix against explicit first-principles construction."""
    U = _generic_unitary(2, seed=2301)
    kraus = Kraus([U])
    choi = Choi(kraus)
    expected_choi = _choi_from_kraus([U], 2)
    np.testing.assert_allclose(choi.data, expected_choi, rtol=1e-06, atol=1e-07)

def test_qsc_r1_adjoint_equivariance_with_choi_s1_17():
    """Adjoint channel's Choi equals swap-transformed Choi."""
    U = _generic_unitary(2, seed=2401)
    kraus = Kraus([U])
    adj = kraus.adjoint()
    rho = _complex_mixed_rho(2, seed=2402)
    expected = U.conj().T @ rho @ U
    actual = _channel_action(adj.data, rho)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_conjugate_equivariance_s1_18():
    """Conjugate channel action equals U* rho U^T."""
    U = _generic_unitary(2, seed=2501)
    kraus = Kraus([U])
    conj = kraus.conjugate()
    rho = _complex_mixed_rho(2, seed=2502)
    expected = U.conj() @ rho @ U.conj().conj().T
    actual = _channel_action(conj.data, rho)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpose_equivariance_s1_19():
    """Transpose channel action equals U^T rho U*."""
    U = _generic_unitary(2, seed=2601)
    kraus = Kraus([U])
    trans = kraus.transpose()
    rho = _complex_mixed_rho(2, seed=2602)
    expected = U.T @ rho @ U.T.conj().T
    actual = _channel_action(trans.data, rho)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_is_cptp_amplitude_damping_s1_20():
    """is_cptp on a genuine non-unitary CPTP channel (amplitude damping)."""
    gamma = 0.3
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    kraus = Kraus([K0, K1])
    assert kraus.is_cptp() is True
    accum = sum((np.dot(np.transpose(np.conj(op)), op) for op in [K0, K1]))
    np.testing.assert_allclose(accum, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_is_cptp_complex_phase_damping_s1_21():
    """is_cptp on a complex-phase channel with non-real Kraus ops."""
    U = _generic_unitary(2, seed=2701)
    gamma = 0.25
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - gamma)]], dtype=complex) @ U
    K1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex) @ U
    kraus = Kraus([K0, K1])
    assert kraus.is_cptp() is True
    assert not np.allclose(K0, K0.conj())
    assert not np.allclose(K1, K1.conj())

def test_qsc_r1_data_property_single_and_pair_s1_22():
    """Kraus.data returns list for single-sided and tuple for two-sided."""
    U = _generic_unitary(2, seed=2801)
    k_single = Kraus([U])
    assert isinstance(k_single.data, list)
    assert len(k_single.data) == 1
    A = _generic_complex_matrix(2, seed=2802)
    B = _generic_complex_matrix(2, seed=2803)
    k_pair = Kraus(([A], [B]))
    assert isinstance(k_pair.data, tuple)
    assert k_pair.data[1] is not None

def test_qsc_r1_init_tuple_with_none_right_s1_23():
    """Kraus init with (left, None) tuple collapses to single-sided."""
    U = _generic_unitary(2, seed=2901)
    k = Kraus(([U], None))
    assert isinstance(k.data, list)
    np.testing.assert_allclose(k.data[0], U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_init_tuple_equal_left_right_collapses_s1_24():
    """Kraus init with equal left/right lists collapses to single-sided."""
    U = _generic_unitary(2, seed=3001)
    k = Kraus(([U], [U]))
    assert isinstance(k.data, list)
    np.testing.assert_allclose(k.data[0], U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_tensor_with_non_kraus_input_s1_25():
    """Kraus.tensor with a raw matrix converts via Kraus(other)."""
    U = _generic_unitary(2, seed=3801)
    V = _generic_unitary(2, seed=3802)
    k = Kraus([U])
    tensored = k.tensor(V)
    expected_kron = np.kron(U, V)
    rho = _complex_mixed_rho(4, seed=3803)
    expected = expected_kron @ rho @ expected_kron.conj().T
    actual = _channel_action(tensored.data, rho)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_expand_with_non_kraus_input_s1_26():
    """Kraus.expand with a raw matrix converts via Kraus(other)."""
    U = _generic_unitary(2, seed=3901)
    V = _generic_unitary(2, seed=3902)
    k = Kraus([U])
    expanded = k.expand(V)
    expected_kron = np.kron(V, U)
    rho = _complex_mixed_rho(4, seed=3903)
    expected = expected_kron @ rho @ expected_kron.conj().T
    actual = _channel_action(expanded.data, rho)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_choi_consistency_with_superop_s1_27():
    """Choi and SuperOp representations agree on channel action."""
    U = _generic_unitary(2, seed=4101)
    kraus = Kraus([U])
    choi = Choi(kraus)
    superop = SuperOp(kraus)
    rho = _complex_mixed_rho(2, seed=4102)
    out_choi = choi._evolve(DensityMatrix(rho)).data
    out_superop = superop._evolve(DensityMatrix(rho)).data
    np.testing.assert_allclose(out_choi, out_superop, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.circuit.library import CXGate, HGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Chi, Choi, Clifford, DensityMatrix, Operator, Pauli, PTM, ScalarOp, Statevector, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

def _generic_complex_matrix_s2(d, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _generic_unitary_s2(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_mixed_rho_s2(d, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _channel_action_s2(kraus_ops, rho):
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def _choi_from_kraus_s2(kraus_ops, d):
    """Explicit Choi matrix J = sum_ij |i><j| (x) E(|i><j|)."""
    J = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = np.zeros((d, d), dtype=complex)
            Eij[i, j] = 1.0
            out = _channel_action_s2(kraus_ops, Eij)
            J += np.kron(Eij, out)
    return J

def test_qsc_r1_conjugate_distinguishing_complex_asymmetric_s2_1():
    """Kraus.conjugate must actually conjugate complex, non-symmetric Kraus ops."""
    K = _generic_complex_matrix_s2(2, seed=4101)
    assert not np.allclose(K, K.conj())
    assert not np.allclose(K, K.T)
    k = Kraus([K])
    conj_k = k.conjugate()
    rho = _complex_mixed_rho_s2(2, seed=4102)
    expected = _channel_action_s2([K.conj()], rho)
    actual = _channel_action_s2(conj_k.data, rho)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    original = _channel_action_s2([K], rho)
    assert not np.allclose(actual, original, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(conj_k).data, _choi_from_kraus_s2([K.conj()], 2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpose_distinguishing_complex_asymmetric_s2_2():
    """Kraus.transpose must actually transpose complex, non-symmetric Kraus ops."""
    K = _generic_complex_matrix_s2(2, seed=4201)
    assert not np.allclose(K, K.T)
    assert not np.allclose(K, K.conj())
    k = Kraus([K])
    trans_k = k.transpose()
    rho = _complex_mixed_rho_s2(2, seed=4202)
    expected = _channel_action_s2([K.T], rho)
    actual = _channel_action_s2(trans_k.data, rho)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    original = _channel_action_s2([K], rho)
    assert not np.allclose(actual, original, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(trans_k).data, _choi_from_kraus_s2([K.T], 2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_adjoint_distinguishing_complex_asymmetric_s2_3():
    """Kraus.adjoint must actually conjugate-transpose complex, non-symmetric ops."""
    K = _generic_complex_matrix_s2(2, seed=4301)
    assert not np.allclose(K, K.T)
    assert not np.allclose(K, K.conj())
    assert not np.allclose(K, K.conj().T)
    k = Kraus([K])
    adj_k = k.adjoint()
    rho = _complex_mixed_rho_s2(2, seed=4302)
    expected = _channel_action_s2([K.conj().T], rho)
    actual = _channel_action_s2(adj_k.data, rho)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    original = _channel_action_s2([K], rho)
    conj_only = _channel_action_s2([K.conj()], rho)
    trans_only = _channel_action_s2([K.T], rho)
    assert not np.allclose(actual, original, rtol=1e-06, atol=1e-07)
    assert not np.allclose(actual, conj_only, rtol=1e-06, atol=1e-07)
    assert not np.allclose(actual, trans_only, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(adj_k).data, _choi_from_kraus_s2([K.conj().T], 2), rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.circuit.library import CXGate, HGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Chi, Choi, Clifford, DensityMatrix, Operator, Pauli, PTM, ScalarOp, Statevector, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

def _generic_complex_matrix_s3(d, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _generic_unitary_s3(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_mixed_rho_s3(d, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _channel_action_s3(kraus_ops, rho):
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def _choi_from_kraus_s3(kraus_ops):
    d = kraus_ops[0].shape[0]
    choi = np.zeros((d * d, d * d), dtype=complex)
    for K in kraus_ops:
        vec = K.reshape(-1, 1)
        choi += vec @ vec.conj().T
    return choi

def test_qsc_r2_conjugate_involution_s3_1():
    """Conjugating twice must recover the original Kraus operators."""
    K = _generic_complex_matrix_s3(2, seed=111)
    chan = Kraus([K])
    round_trip = chan.conjugate().conjugate()
    np.testing.assert_allclose(round_trip.data[0], K, rtol=1e-06, atol=1e-07)

def test_qsc_r2_adjoint_involution_s3_2():
    """Adjoint twice must recover the original Kraus operators."""
    K = _generic_complex_matrix_s3(2, seed=113)
    chan = Kraus([K])
    round_trip = chan.adjoint().adjoint()
    np.testing.assert_allclose(round_trip.data[0], K, rtol=1e-06, atol=1e-07)

def test_qsc_r2_conjugate_channel_action_on_complex_rho_s3_3():
    """Conjugate channel action must match elementwise-conjugated Kraus action."""
    K = _generic_complex_matrix_s3(2, seed=115)
    rho = _complex_mixed_rho_s3(2, seed=116)
    chan = Kraus([K])
    conj_chan = chan.conjugate()
    expected = _channel_action_s3([K.conj()], rho)
    actual = conj_chan._evolve(DensityMatrix(rho)).data
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_transpose_channel_action_on_complex_rho_s3_4():
    """Transpose channel action must match transposed-Kraus action."""
    K = _generic_complex_matrix_s3(2, seed=117)
    rho = _complex_mixed_rho_s3(2, seed=118)
    chan = Kraus([K])
    trans_chan = chan.transpose()
    expected = _channel_action_s3([K.T], rho)
    actual = trans_chan._evolve(DensityMatrix(rho)).data
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_adjoint_channel_action_on_complex_rho_s3_5():
    """Adjoint channel action must match conjugate-transposed Kraus action."""
    K = _generic_complex_matrix_s3(2, seed=119)
    rho = _complex_mixed_rho_s3(2, seed=120)
    chan = Kraus([K])
    adj_chan = chan.adjoint()
    expected = _channel_action_s3([K.conj().T], rho)
    actual = adj_chan._evolve(DensityMatrix(rho)).data
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_is_matrix_contracts_s3_6():
    """_is_matrix must distinguish 2D arrays from lists of matrices."""
    assert _is_matrix(np.eye(2, dtype=complex)) is True
    assert _is_matrix(np.array([np.eye(2), np.eye(2)])) is False
    assert _is_matrix([np.eye(2, dtype=complex)]) is False
    assert _is_matrix([np.eye(2), np.eye(2)]) is False
    assert _is_matrix(np.array([1.0, 2.0])) is False

def test_qsc_r2_constructor_rejects_mismatched_kraus_shapes_s3_7():
    """Kraus constructor must reject Kraus operators with different shapes."""
    K1 = np.eye(2, dtype=complex)
    K2 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus([K1, K2])

def test_qsc_r2_constructor_rejects_mismatched_right_kraus_shapes_s3_8():
    """Kraus constructor must reject right Kraus operators with different shapes."""
    K_l = np.eye(2, dtype=complex)
    K_r1 = np.eye(2, dtype=complex)
    K_r2 = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus(([K_l], [K_r1, K_r2]))

def test_qsc_r2_constructor_rejects_invalid_input_s3_9():
    """Kraus constructor must reject invalid input types."""
    with pytest.raises(QiskitError, match='Invalid input'):
        Kraus('not a valid input')

def test_qsc_r2_multiply_rejects_non_number_s3_10():
    """Kraus._multiply must reject non-numeric scalars."""
    chan = Kraus([np.eye(2, dtype=complex)])
    with pytest.raises(QiskitError, match='other is not a number'):
        chan._multiply('not a number')

def test_qsc_r2_multiply_negative_scalar_s3_11():
    """Negative scalar must go through Choi path and produce valid Kraus."""
    K = _generic_complex_matrix_s3(2, seed=125)
    chan = Kraus([K])
    scaled = chan._multiply(-1.0)
    choi_scaled = Choi(scaled).data
    choi_orig = Choi(chan).data
    np.testing.assert_allclose(choi_scaled, -choi_orig, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multiply_complex_scalar_s3_12():
    """Complex scalar must go through Choi path and produce valid Kraus."""
    K = _generic_complex_matrix_s3(2, seed=126)
    chan = Kraus([K])
    scaled = chan._multiply(1j)
    choi_scaled = Choi(scaled).data
    choi_orig = Choi(chan).data
    np.testing.assert_allclose(choi_scaled, 1j * choi_orig, rtol=1e-06, atol=1e-07)

def test_qsc_r2_evolve_on_complex_superposition_statevector_s3_13():
    """Kraus._evolve on a complex superposition statevector must match explicit action."""
    K = _generic_complex_matrix_s3(2, seed=145)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    chan = Kraus([K])
    evolved = chan._evolve(Statevector(psi))
    rho = np.outer(psi, psi.conj())
    expected = K @ rho @ K.conj().T
    np.testing.assert_allclose(evolved.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_is_cptp_true_for_valid_channel_s3_14():
    """is_cptp must return True for a valid CPTP channel with complex Kraus ops."""
    U = _generic_unitary_s3(2, seed=149)
    chan = Kraus([U])
    assert chan.is_cptp() is True

def test_qsc_r2_is_cptp_false_for_non_trace_preserving_s3_15():
    """is_cptp must return False when Kraus ops do not satisfy sum K†K = I."""
    K = 2.0 * _generic_complex_matrix_s3(2, seed=150)
    chan = Kraus([K])
    assert chan.is_cptp() is False

def test_qsc_r2_is_cptp_false_for_right_kraus_s3_16():
    """is_cptp must return False when right Kraus operators are present."""
    K_l = _generic_unitary_s3(2, seed=151)
    K_r = _generic_unitary_s3(2, seed=152)
    chan = Kraus(([K_l], [K_r]))
    assert chan.is_cptp() is False

def test_qsc_r2_add_complex_channels_s3_17():
    """Adding two Kraus channels must match Choi addition."""
    A = _generic_complex_matrix_s3(2, seed=153)
    B = _generic_complex_matrix_s3(2, seed=154)
    chan_a = Kraus([A])
    chan_b = Kraus([B])
    added = chan_a + chan_b
    choi_added = Choi(added).data
    choi_expected = Choi(chan_a).data + Choi(chan_b).data
    np.testing.assert_allclose(choi_added, choi_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sub_complex_channels_s3_18():
    """Subtracting two Kraus channels must match Choi subtraction."""
    A = _generic_complex_matrix_s3(2, seed=155)
    B = _generic_complex_matrix_s3(2, seed=156)
    chan_a = Kraus([A])
    chan_b = Kraus([B])
    subbed = chan_a - chan_b
    choi_subbed = Choi(subbed).data
    choi_expected = Choi(chan_a).data - Choi(chan_b).data
    np.testing.assert_allclose(choi_subbed, choi_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_kraus_choi_superop_round_trip_s3_19():
    """Kraus -> Choi -> Kraus and Kraus -> SuperOp -> Kraus must preserve channel action."""
    K1 = _generic_complex_matrix_s3(2, seed=157)
    K2 = _generic_complex_matrix_s3(2, seed=158)
    chan = Kraus([K1, K2])
    rho = _complex_mixed_rho_s3(2, seed=159)
    chan_via_choi = Kraus(Choi(chan))
    chan_via_superop = Kraus(SuperOp(chan))
    expected = _channel_action_s3([K1, K2], rho)
    np.testing.assert_allclose(chan_via_choi._evolve(DensityMatrix(rho)).data, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(chan_via_superop._evolve(DensityMatrix(rho)).data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_two_qubit_channel_evolve_on_entangled_state_s3_20():
    """2-qubit Kraus channel action on an entangled state must match explicit formula."""
    K = _generic_complex_matrix_s3(4, seed=163)
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    chan = Kraus([K])
    evolved = chan._evolve(Statevector(psi))
    rho = np.outer(psi, psi.conj())
    expected = K @ rho @ K.conj().T
    np.testing.assert_allclose(evolved.data, expected, rtol=1e-06, atol=1e-07)
