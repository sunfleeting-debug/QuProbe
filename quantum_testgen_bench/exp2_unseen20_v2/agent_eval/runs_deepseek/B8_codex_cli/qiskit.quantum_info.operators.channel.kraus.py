"""Comprehensive pytest unit tests for qiskit.quantum_info.operators.channel.kraus.

Every symbol under test is imported from the real installed ``qiskit`` package
(never from ``target_source_readonly``).  The suite is deterministic, fast and
self contained: no randomness, no network, no external files.
"""

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit.instruction import Instruction
from qiskit.circuit.library import XGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import DensityMatrix, Operator, Statevector
from qiskit.quantum_info.operators.channel import Choi, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

# ---------------------------------------------------------------------------
# Small deterministic reference operators
# ---------------------------------------------------------------------------
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S = np.array([[1, 0], [0, 1j]], dtype=complex)
I4 = np.eye(4, dtype=complex)


def choi(kraus):
    """Return the Choi matrix of a channel-like object as a numpy array."""
    return np.asarray(Choi(kraus).data)


def same_channel(a, b):
    """True if two channels describe the same map (compare Choi matrices)."""
    return np.allclose(choi(a), choi(b))


# ---------------------------------------------------------------------------
# _is_matrix helper
# ---------------------------------------------------------------------------
class TestIsMatrix:
    def test_2d_numpy_array(self):
        assert _is_matrix(np.eye(2)) is True

    def test_2d_list_of_lists(self):
        assert _is_matrix([[1, 0], [0, 1]]) is True

    def test_2d_tuple_of_tuples(self):
        assert _is_matrix(((1, 0), (0, 1))) is True

    def test_1d_list(self):
        assert _is_matrix([1, 0]) is False

    def test_3d_list(self):
        assert _is_matrix([[[1, 0], [0, 1]]]) is False

    def test_ragged_list(self):
        # Inconsistent inner lengths -> object array is 1-d
        assert _is_matrix([[1, 0], [0]]) is False

    def test_list_of_matrices_is_not_matrix(self):
        assert _is_matrix([X, I2]) is False

    def test_scalar(self):
        assert _is_matrix(5) is False

    def test_nested_square_blocks(self):
        assert _is_matrix([[1, 2], [3, 4]]) is True


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------
class TestInit:
    def test_single_matrix(self):
        kraus = Kraus(X)
        assert len(kraus.data) == 1
        assert np.allclose(kraus.data[0], X)
        assert kraus.input_dims() == (2,)
        assert kraus.output_dims() == (2,)

    def test_single_matrix_dims_and_qubits(self):
        kraus = Kraus(I2)
        assert kraus.dim == (2, 2)
        assert kraus.num_qubits == 1

    def test_list_of_matrix(self):
        kraus = Kraus([X, I2])
        assert len(kraus.data) == 2
        assert np.allclose(kraus.data[0], X)
        assert np.allclose(kraus.data[1], I2)

    def test_list_of_lists(self):
        kraus = Kraus([[[1, 0], [0, 1]], [[0, 1], [1, 0]]])
        assert len(kraus.data) == 2
        assert np.allclose(kraus.data[0], I2)
        assert np.allclose(kraus.data[1], X)

    def test_tuple_single_matrix(self):
        # A tuple-of-tuples that is a single 2-d matrix.
        kraus = Kraus(((1, 0), (0, 1)))
        assert len(kraus.data) == 1
        assert np.allclose(kraus.data[0], I2)

    def test_generalized_kraus_tuple(self):
        a = [np.array([[1, 0], [0, 1]], dtype=complex)]
        b = [np.array([[1, 0], [0, 2]], dtype=complex)]
        kraus = Kraus((a, b))
        assert isinstance(kraus.data, tuple)
        assert len(kraus.data) == 2
        assert np.allclose(kraus.data[0][0], a[0])
        assert np.allclose(kraus.data[1][0], b[0])
        # A != B so it must remain a general (non-CPTP) map
        assert kraus.is_cptp() is False
        assert isinstance(kraus.data, tuple)

    def test_generalized_equal_sets_collapse_to_single(self):
        # When the two sets are close the channel collapses to a standard map.
        kraus = Kraus(([X, I2], [X, I2]))
        assert kraus._data[1] is None
        assert isinstance(kraus.data, list)
        assert len(kraus.data) == 2

    def test_generalized_left_list_with_none(self):
        kraus = Kraus(([X, I2], None))
        assert isinstance(kraus.data, list)
        assert len(kraus.data) == 2

    def test_complex_dtype_conversion(self):
        kraus = Kraus([[1, 0], [0, 1]])  # int list of lists
        assert kraus.data[0].dtype == complex

    def test_input_output_dims_explicit(self):
        kraus = Kraus(X, input_dims=(2,), output_dims=(2,))
        assert kraus.input_dims() == (2,)
        assert kraus.output_dims() == (2,)

    def test_qutrit_dims(self):
        kraus = Kraus(np.eye(3, dtype=complex))
        assert kraus.input_dims() == (3,)
        assert kraus.dim == (3, 3)
        # A single qutrit is not a qubit system.
        assert kraus.num_qubits is None

    def test_two_qubit_matrix_dims(self):
        kraus = Kraus(I4)
        assert kraus.input_dims() == (2, 2)
        assert kraus.output_dims() == (2, 2)
        assert kraus.dim == (4, 4)
        assert kraus.num_qubits == 2

    def test_from_operator(self):
        kraus = Kraus(Operator(X))
        assert kraus.num_qubits == 1
        assert np.allclose(kraus.to_operator().data, X)
        assert kraus.is_cptp()

    def test_from_kraus_roundtrip_choi(self):
        kraus = Kraus([np.sqrt(0.5) * X, np.sqrt(0.5) * I2])
        roundtrip = Kraus(Choi(kraus))
        assert same_channel(roundtrip, kraus)
        assert roundtrip.is_cptp()

    def test_from_kraus_roundtrip_superop(self):
        kraus = Kraus([np.sqrt(0.5) * X, np.sqrt(0.5) * I2])
        roundtrip = Kraus(SuperOp(kraus))
        assert same_channel(roundtrip, kraus)

    def test_from_circuit(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        kraus = Kraus(qc)
        assert kraus.num_qubits == 2
        assert kraus.is_cptp()

    def test_from_empty_circuit_is_identity_channel(self):
        # An empty circuit is the identity channel (Kraus reps differ by a
        # global phase, so compare at the channel level).
        identity = Kraus(QuantumCircuit(1))
        assert identity.is_cptp()
        assert same_channel(identity, Kraus(Operator(I2)))
        assert np.allclose(identity._evolve(DensityMatrix.from_label("1")).probabilities(),
                           [0.0, 1.0])

    def test_from_instruction(self):
        inst = XGate()
        assert isinstance(inst, Instruction)
        kraus = Kraus(inst)
        assert kraus.num_qubits == 1
        # The channel must match the X conjugation channel.
        assert same_channel(kraus, Kraus(Operator(X)))

    def test_from_kraus_copy(self):
        kraus = Kraus(X)
        copy = Kraus(kraus)
        assert np.allclose(copy.data, kraus.data)

    def test_data_is_list_for_single_set(self):
        kraus = Kraus(X)
        assert isinstance(kraus.data, list)

    def test_channel_rep(self):
        assert Kraus(X)._channel_rep == "Kraus"

    def test_dims_with_explicit_1d(self):
        kraus = Kraus([X], input_dims=(2,), output_dims=(2,))
        assert kraus.input_dims() == (2,)
        assert kraus.output_dims() == (2,)


# ---------------------------------------------------------------------------
# Error conditions
# ---------------------------------------------------------------------------
class TestInitErrors:
    def test_empty_list_raises(self):
        with pytest.raises(QiskitError, match="Invalid input"):
            Kraus([])

    def test_empty_tuple_raises(self):
        with pytest.raises(QiskitError, match="Invalid input"):
            Kraus(())

    def test_invalid_int_raises(self):
        with pytest.raises(QiskitError):
            Kraus(5)

    def test_invalid_string_raises(self):
        with pytest.raises(QiskitError):
            Kraus("not a channel")

    def test_none_raises(self):
        with pytest.raises(QiskitError):
            Kraus(None)

    def test_mismatched_dimensions_list(self):
        with pytest.raises(QiskitError, match="different dimensions"):
            Kraus([np.eye(2), np.eye(3)])

    def test_mismatched_dimensions_three_operators(self):
        with pytest.raises(QiskitError, match="different dimensions"):
            Kraus([np.eye(2), np.eye(2), np.eye(3)])

    def test_ragged_list_raises(self):
        # Ragged input -> first "operator" is 1-d, next differs.
        with pytest.raises(QiskitError):
            Kraus([[1, 0], [0]])

    def test_invalid_object_raises(self):
        with pytest.raises(QiskitError):
            Kraus(object())


# ---------------------------------------------------------------------------
# Properties / predicates
# ---------------------------------------------------------------------------
class TestProperties:
    def test_data_lengths(self):
        assert len(Kraus(X).data) == 1
        assert len(Kraus([X, I2]).data) == 2

    def test_is_cptp_unitary(self):
        assert Kraus(X).is_cptp() is True

    def test_is_cptp_kraus_set(self):
        assert Kraus([np.sqrt(0.5) * X, np.sqrt(0.5) * I2]).is_cptp() is True

    def test_is_cptp_not_tp(self):
        assert Kraus([np.sqrt(0.7) * X, np.sqrt(0.2) * I2]).is_cptp() is False

    def test_is_cptp_generalized_false(self):
        assert Kraus(([X], [Z])).is_cptp() is False

    def test_is_cptp_tolerances(self):
        kraus = Kraus([np.sqrt(0.5 + 1e-9) * X, np.sqrt(0.5) * I2])
        assert kraus.is_cptp(atol=1e-5, rtol=1e-5) is True
        assert kraus.is_cptp(atol=1e-13, rtol=1e-13) is False

    def test_is_cptp_default_tolerances_match_explicit(self):
        kraus = Kraus([np.sqrt(0.5) * X, np.sqrt(0.5) * I2])
        assert kraus.is_cptp() == kraus.is_cptp(atol=kraus.atol, rtol=kraus.rtol)

    def test_is_cp(self):
        assert Kraus(X).is_cp() is True

    def test_is_tp(self):
        assert Kraus(X).is_tp()
        assert not Kraus([np.sqrt(0.7) * X, np.sqrt(0.2) * I2]).is_tp()

    def test_is_unitary(self):
        assert Kraus(X).is_unitary() is True
        assert Kraus([np.sqrt(0.5) * X, np.sqrt(0.5) * I2]).is_unitary() is False


# ---------------------------------------------------------------------------
# conjugate / transpose / adjoint
# ---------------------------------------------------------------------------
class TestConjugation:
    def test_conjugate(self):
        kraus = Kraus(1j * S)
        conj = kraus.conjugate()
        assert np.allclose(conj.data[0], np.conj(1j * S))
        # original untouched
        assert np.allclose(kraus.data[0], 1j * S)

    def test_conjugate_returns_kraus(self):
        assert isinstance(Kraus(S).conjugate(), Kraus)

    def test_conjugate_generalized(self):
        a = [np.array([[1, 1j], [0, 1]], dtype=complex)]
        b = [np.array([[1, 0], [1j, 1]], dtype=complex)]
        kraus = Kraus((a, b))
        conj = kraus.conjugate()
        assert isinstance(conj.data, tuple)
        assert np.allclose(conj.data[0][0], np.conj(a[0]))
        assert np.allclose(conj.data[1][0], np.conj(b[0]))

    def test_transpose(self):
        data = np.array([[1, 2], [3, 4]], dtype=complex)
        kraus = Kraus(data)
        trans = kraus.transpose()
        assert np.allclose(trans.data[0], data.T)
        assert trans.input_dims() == kraus.output_dims()
        assert trans.output_dims() == kraus.input_dims()

    def test_transpose_does_not_mutate_original(self):
        data = np.array([[1, 2], [3, 4]], dtype=complex)
        kraus = Kraus(data)
        kraus.transpose()
        assert np.allclose(kraus.data[0], data)

    def test_adjoint_is_conjugate_transpose(self):
        data = np.array([[1, 2j], [3, 4]], dtype=complex)
        kraus = Kraus(data)
        adj = kraus.adjoint()
        assert np.allclose(adj.data[0], data.conj().T)

    def test_adjoint_generalized(self):
        a = [np.array([[1, 2j], [3, 4]], dtype=complex)]
        b = [np.array([[5, 6j], [7, 8]], dtype=complex)]
        kraus = Kraus((a, b))
        adj = kraus.adjoint()
        assert np.allclose(adj.data[0][0], a[0].conj().T)
        assert np.allclose(adj.data[1][0], b[0].conj().T)

    def test_unitary_adjoint_roundtrip(self):
        kraus = Kraus(H)
        assert np.allclose(kraus.adjoint().to_operator().data, H.conj().T)

    def test_transpose_generalized(self):
        a = [np.array([[1, 2], [3, 4]], dtype=complex)]
        b = [np.array([[5, 6], [7, 8]], dtype=complex)]
        kraus = Kraus((a, b))
        trans = kraus.transpose()
        assert np.allclose(trans.data[0][0], a[0].T)
        assert np.allclose(trans.data[1][0], b[0].T)


# ---------------------------------------------------------------------------
# compose
# ---------------------------------------------------------------------------
class TestCompose:
    def test_compose_returns_kraus(self):
        assert isinstance(Kraus(X).compose(Kraus(Z)), Kraus)

    def test_compose_matches_operator_compose(self):
        result = Kraus(X).compose(Kraus(Z))
        expected = Operator(X).compose(Operator(Z)).data
        assert np.allclose(result.data[0], expected)

    def test_compose_front_matches_operator_compose(self):
        result = Kraus(X).compose(Kraus(Z), front=True)
        expected = Operator(X).compose(Operator(Z), front=True).data
        assert np.allclose(result.data[0], expected)

    def test_compose_front_differs_from_back(self):
        back = Kraus(X).compose(Kraus(Z)).data[0]
        front = Kraus(X).compose(Kraus(Z), front=True).data[0]
        assert not np.allclose(back, front)

    def test_compose_with_operator(self):
        result = Kraus(X).compose(Operator(Z))
        assert isinstance(result, Kraus)
        assert np.allclose(result.data[0], Operator(X).compose(Operator(Z)).data)

    def test_compose_with_matrix(self):
        result = Kraus(X).compose(Z)
        assert np.allclose(result.data[0], Operator(X).compose(Operator(Z)).data)

    def test_compose_dims(self):
        result = Kraus(I2).compose(Kraus(I2))
        assert result.input_dims() == (2,)
        assert result.output_dims() == (2,)

    def test_compose_with_qargs(self):
        kraus = Kraus(QuantumCircuit(2))
        result = kraus.compose(Kraus(X), qargs=[0])
        assert isinstance(result, Kraus)
        assert result.num_qubits == 2

    def test_compose_complex_kraus_sets(self):
        a = Kraus([np.sqrt(0.5) * X, np.sqrt(0.5) * I2])
        b = Kraus([np.sqrt(0.5) * Z, np.sqrt(0.5) * I2])
        result = a.compose(b)
        assert len(result.data) == 4

    def test_compose_generalized_keeps_general_form(self):
        a = Kraus(([X], [Z]))
        b = Kraus(I2)
        result = a.compose(b)
        assert isinstance(result.data, tuple)


# ---------------------------------------------------------------------------
# tensor / expand
# ---------------------------------------------------------------------------
class TestTensorExpand:
    def test_tensor(self):
        result = Kraus(X).tensor(Kraus(Z))
        assert np.allclose(result.data[0], np.kron(X, Z))

    def test_tensor_dims(self):
        result = Kraus(I2).tensor(Kraus(I2))
        assert result.input_dims() == (2, 2)
        assert result.output_dims() == (2, 2)

    def test_tensor_with_matrix(self):
        result = Kraus(X).tensor(Z)
        assert np.allclose(result.data[0], np.kron(X, Z))

    def test_expand_order(self):
        result = Kraus(X).expand(Kraus(Z))
        assert np.allclose(result.data[0], np.kron(Z, X))

    def test_expand_with_matrix(self):
        result = Kraus(X).expand(Z)
        assert np.allclose(result.data[0], np.kron(Z, X))

    def test_expand_is_tensor_reversed(self):
        a, b = Kraus(X), Kraus(Z)
        assert np.allclose(a.expand(b).data[0], b.tensor(a).data[0])

    def test_tensor_kraus_sets(self):
        result = Kraus([X, I2]).tensor(Kraus([Z, I2]))
        assert len(result.data) == 4

    def test_tensor_generalized_right(self):
        a = Kraus([X, Z])
        b = Kraus(([I2], [S]))
        result = a.tensor(b)
        assert isinstance(result.data, tuple)
        assert len(result.data[0]) == 2
        assert len(result.data[1]) == 2
        assert result.input_dims() == (2, 2)

    def test_tensor_generalized_both_sides(self):
        a = Kraus(([X], [Z]))
        b = Kraus(([I2], [S]))
        result = a.tensor(b)
        assert isinstance(result.data, tuple)
        assert np.allclose(result.data[0][0], np.kron(X, I2))
        assert np.allclose(result.data[1][0], np.kron(Z, S))


# ---------------------------------------------------------------------------
# arithmetic
# ---------------------------------------------------------------------------
class TestArithmetic:
    def test_add_two_channels(self):
        a, b = Kraus(X), Kraus(Z)
        result = a + b
        assert isinstance(result, Kraus)
        assert np.allclose(choi(result), choi(a) + choi(b))

    def test_add_with_operator(self):
        a = Kraus(X)
        result = a + Operator(Z)
        assert isinstance(result, Kraus)
        assert np.allclose(choi(result), choi(a) + choi(Operator(Z)))

    def test_add_with_raw_matrix_raises_shape_error(self):
        # Adding a bare 2x2 array is converted to a Choi with incompatible
        # left dimension and must raise a QiskitError.
        with pytest.raises(QiskitError):
            Kraus(X) + Z

    def test_sub_two_channels(self):
        a, b = Kraus(X), Kraus(Z)
        result = a - b
        assert isinstance(result, Kraus)
        assert np.allclose(choi(result), choi(a) - choi(b))

    def test_sub_with_raw_matrix_raises_shape_error(self):
        with pytest.raises(QiskitError):
            Kraus(X) - Z

    def test_multiply_real_positive(self):
        result = Kraus(X) * 0.25
        assert np.allclose(result.data[0], 0.5 * X)

    def test_multiply_integer(self):
        result = Kraus(X) * 4
        assert np.allclose(result.data[0], 2.0 * X)

    def test_multiply_real_positive_generalized(self):
        kraus = Kraus(([X], [Z]))
        result = kraus * 0.25
        assert isinstance(result.data, tuple)
        assert np.allclose(result.data[0][0], 0.5 * X)
        assert np.allclose(result.data[1][0], 0.5 * Z)

    def test_multiply_negative_uses_choi(self):
        a = Kraus(X)
        result = a * -1.0
        assert isinstance(result, Kraus)
        assert np.allclose(choi(result), choi(a) * -1.0)

    def test_multiply_complex_uses_choi(self):
        a = Kraus(X)
        result = a * 1j
        assert isinstance(result, Kraus)
        assert np.allclose(choi(result), choi(a) * 1j)

    def test_multiply_zero(self):
        result = Kraus(X) * 0
        assert np.allclose(result.data[0], np.zeros((2, 2)))

    def test_multiply_non_number_raises(self):
        with pytest.raises(QiskitError, match="not a number"):
            Kraus(X) * "a"

    def test_multiply_by_array_raises(self):
        with pytest.raises(QiskitError, match="not a number"):
            Kraus(X) * np.array([1, 2])

    def test_rmul(self):
        result = 0.25 * Kraus(X)
        assert np.allclose(result.data[0], 0.5 * X)

    def test_power_squared_unitary(self):
        assert np.allclose((Kraus(X) ** 2).to_operator().data, I2)

    def test_power_one(self):
        assert same_channel(Kraus(X) ** 1, Kraus(X))


# ---------------------------------------------------------------------------
# Delegated behaviour / introspection
# ---------------------------------------------------------------------------
class TestDelegated:
    def test_to_operator(self):
        kraus = Kraus(H)
        assert isinstance(kraus.to_operator(), Operator)
        assert np.allclose(kraus.to_operator().data, H)

    def test_choi_conversion_roundtrip(self):
        kraus = Kraus([np.sqrt(0.5) * X, np.sqrt(0.5) * I2])
        roundtrip = Kraus(Choi(kraus))
        assert np.allclose(choi(roundtrip), choi(kraus))

    def test_to_instruction(self):
        assert isinstance(Kraus(X).to_instruction(), Instruction)

    def test_evolve_density_matrix(self):
        result = Kraus(X)._evolve(DensityMatrix.from_label("0"))
        assert np.allclose(result.probabilities(), [0.0, 1.0])

    def test_evolve_identity_channel(self):
        result = Kraus(I2)._evolve(DensityMatrix.from_label("+"))
        assert np.allclose(result.probabilities(), [0.5, 0.5])

    def test_equality_single_vs_list(self):
        assert Kraus(X) == Kraus([X])

    def test_equality_copy(self):
        kraus = Kraus(X)
        assert kraus == kraus.copy()

    def test_inequality(self):
        assert Kraus(X) != Kraus(Z)

    def test_num_qubits_two(self):
        assert Kraus(QuantumCircuit(2)).num_qubits == 2

    def test_settings_keys(self):
        settings = Kraus(X).settings
        assert set(settings) == {"data", "input_dims", "output_dims"}

    def test_copy_independent(self):
        kraus = Kraus(X)
        clone = kraus.copy()
        assert clone == kraus
        assert clone is not kraus


# ---------------------------------------------------------------------------
# Refinement pass: extra branches, scalar types and reference semantics
# ---------------------------------------------------------------------------
class TestScalarTypes:
    def test_multiply_numpy_float(self):
        result = Kraus(X) * np.float64(0.25)
        assert np.allclose(result.data[0], 0.5 * X)

    def test_multiply_numpy_int(self):
        result = Kraus(X) * np.int64(4)
        assert np.allclose(result.data[0], 2.0 * X)

    def test_multiply_numpy_complex_routes_through_choi(self):
        a = Kraus(X)
        result = a * np.complex128(1j)
        assert isinstance(result, Kraus)
        assert np.allclose(choi(result), choi(a) * 1j)

    def test_multiply_negative_int(self):
        a = Kraus(X)
        result = a * -3
        assert np.allclose(choi(result), choi(a) * -3)

    def test_multiply_float_that_is_whole_number(self):
        # 4.0 is a float -> real branch, sqrt used.
        result = Kraus(X) * 4.0
        assert np.allclose(result.data[0], 2.0 * X)


class TestMoreBranches:
    def test_data_is_internal_reference(self):
        kraus = Kraus(X)
        assert kraus.data is kraus._data[0]

    def test_generalized_equal_single_element_collapses(self):
        kraus = Kraus(([X], [X]))
        assert kraus._data[1] is None

    def test_generalized_is_cp_false(self):
        assert Kraus(([X], [Z])).is_cp() is False

    def test_compose_generalized_front_is_general(self):
        result = Kraus(([X], [Z])).compose(I2, front=True)
        assert isinstance(result.data, tuple)

    def test_evolve_statevector(self):
        result = Kraus(X)._evolve(Statevector([1, 0]))
        assert np.allclose(result.probabilities(), [0.0, 1.0])

    def test_evolve_two_qubit_state(self):
        qc = QuantumCircuit(2)
        qc.x(0)
        kraus = Kraus(qc)
        result = kraus._evolve(Statevector([1, 0, 0, 0]))
        # X on qubit 0 (the least-significant index bit) maps |00> -> |01>.
        assert np.allclose(result.probabilities(), [0.0, 1.0, 0.0, 0.0])

    def test_power_zero_is_identity_channel(self):
        result = Kraus(X) ** 0
        assert np.allclose(choi(result), choi(Kraus(I2)))

    def test_power_negative_inverse(self):
        # X**-1 is the inverse unitary, which equals X up to a global phase
        # (the Kraus machinery yields -X, i.e. the same channel).
        result = Kraus(X) ** -1
        assert np.allclose(result.to_operator().data @ result.to_operator().data, I2)
        assert same_channel(result, Kraus(X))

    def test_compose_qargs_kwarg_matches_full(self):
        # qargs branch routes through SuperOp; identity composition on both
        # qubits should equal the channel itself.
        kraus = Kraus(H)
        result = kraus.compose(Kraus(I2), qargs=None)
        assert np.allclose(result.data[0], H)

    def test_input_dims_override_permuted(self):
        kraus = Kraus(I4, input_dims=(2, 2), output_dims=(2, 2))
        assert kraus.input_dims() == (2, 2)
        assert kraus.output_dims() == (2, 2)

    def test_two_qubit_cnot_is_cptp(self):
        qc = QuantumCircuit(2)
        qc.cx(0, 1)
        kraus = Kraus(qc)
        assert kraus.is_cptp()
        assert kraus.is_unitary()

    def test_tensor_generalized_left_only(self):
        a = Kraus(([X], [Z]))
        b = Kraus([I2])
        result = a.tensor(b)
        assert isinstance(result.data, tuple)

    def test_compose_both_generalized(self):
        a = Kraus(([X], [Z]))
        b = Kraus(([Y], [I2]))
        result = a.compose(b)
        assert isinstance(result.data, tuple)
        assert len(result.data[0]) == 1
        assert len(result.data[1]) == 1

    def test_sub_with_operator(self):
        a = Kraus(X)
        result = a - Operator(Z)
        assert isinstance(result, Kraus)
        assert np.allclose(choi(result), choi(a) - choi(Operator(Z)))

    def test_transpose_of_generalized_swaps_dims(self):
        a = [np.array([[1, 2], [3, 4]], dtype=complex)]
        b = [np.array([[5, 6], [7, 8]], dtype=complex)]
        kraus = Kraus((a, b))
        trans = kraus.transpose()
        assert trans.input_dims() == kraus.output_dims()
        assert trans.output_dims() == kraus.input_dims()

    def test_identity_channel_from_operator(self):
        kraus = Kraus(Operator(I2))
        assert kraus.is_cptp()
        assert kraus.is_tp()
        assert kraus.is_cp()
        assert kraus.is_unitary()

    def test_num_qubits_none_for_qudit(self):
        assert Kraus(np.eye(5, dtype=complex)).num_qubits is None


# ---------------------------------------------------------------------------
# Final refinement pass: additional edge cases and strong invariants
# ---------------------------------------------------------------------------
class TestExtraEdgeCases:
    def test_multiply_bool_uses_real_branch(self):
        # bool is a Number subclass and >= 0, so it takes the direct (sqrt)
        # branch: True -> sqrt(1.0) = 1.0.
        result = Kraus(X) * True
        assert np.allclose(result.data[0], X)

    def test_multiply_bool_false_zeroes_operators(self):
        result = Kraus(X) * False
        assert np.allclose(result.data[0], np.zeros((2, 2)))

    def test_is_tp_returns_numpy_bool(self):
        value = Kraus(X).is_tp()
        assert isinstance(value, np.bool_)
        assert value

    def test_settings_roundtrip_reconstructs_channel(self):
        kraus = Kraus([np.sqrt(0.5) * X, np.sqrt(0.5) * I2])
        rebuilt = Kraus(**kraus.settings)
        assert same_channel(rebuilt, kraus)

    def test_from_kraus_instance(self):
        # QuantumChannel init transform accepts another Kraus channel.
        src = Kraus(X)
        clone = Kraus(src)
        assert np.allclose(clone.data[0], X)
        assert clone == src
        assert clone is not src

    def test_to_operator_raises_for_non_unitary_channel(self):
        channel = Kraus([np.sqrt(0.5) * X, np.sqrt(0.5) * I2])
        with pytest.raises(QiskitError):
            channel.to_operator()

    def test_compose_mismatched_dims_raises(self):
        with pytest.raises(QiskitError):
            Kraus(np.eye(2, dtype=complex)).compose(Kraus(np.eye(3, dtype=complex)))

    def test_generalized_choi_roundtrip_preserves_map(self):
        g = Kraus(([np.sqrt(0.5) * X], [np.sqrt(0.3) * Z]))
        assert g.is_cptp() is False
        roundtrip = Kraus(Choi(g))
        assert isinstance(roundtrip.data, tuple)
        assert same_channel(roundtrip, g)

    def test_expand_dims_are_two_subsystems(self):
        result = Kraus(X).expand(Kraus(Z))
        assert result.input_dims() == (2, 2)
        assert result.output_dims() == (2, 2)
        assert result.num_qubits == 2

    def test_tensor_dims_are_two_subsystems(self):
        result = Kraus(X).tensor(Kraus(Z))
        assert result.input_dims() == (2, 2)
        assert result.output_dims() == (2, 2)

    def test_power_three_unitarity(self):
        assert np.allclose((Kraus(X) ** 3).to_operator().data, X)

    def test_tensor_generalized_left_only_uses_left_as_right(self):
        # Left side generalized (right set None), right side standard.  The
        # right Kraus of the product uses the left set for the left operand.
        result = Kraus(([X], [Z])).tensor(Kraus(I2))
        assert isinstance(result.data, tuple)
        assert np.allclose(result.data[0][0], np.kron(X, I2))
        assert np.allclose(result.data[1][0], np.kron(Z, I2))

    def test_three_qubit_circuit(self):
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(1, 2)
        kraus = Kraus(qc)
        assert kraus.num_qubits == 3
        assert kraus.is_cptp()
        assert kraus.is_unitary()

    def test_adjoint_preserves_qutrit_dim(self):
        adj = Kraus(np.eye(3, dtype=complex)).adjoint()
        assert adj.input_dims() == (3,)
        assert adj.output_dims() == (3,)

    def test_is_cp_generalized_always_false(self):
        # is_cp delegates to is_cptp and a generalized map is never CP.
        g = Kraus(([X, I2], [Z, S]))
        assert g.is_cp() is False
        # is_tp returns a numpy bool; use truthiness rather than `is False`.
        assert not g.is_tp()
        assert g.is_cptp() is False
