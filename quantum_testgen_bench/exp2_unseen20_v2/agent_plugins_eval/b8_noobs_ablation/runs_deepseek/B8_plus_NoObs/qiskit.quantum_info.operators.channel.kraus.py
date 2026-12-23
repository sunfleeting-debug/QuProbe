# === Segment 0 ===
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

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.instruction import Instruction
from qiskit.circuit.library import XGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import DensityMatrix, Operator, Statevector
from qiskit.quantum_info.operators.channel import Choi, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

def _rand_complex_matrix(d, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _rand_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_density(d, seed):
    A = _rand_complex_matrix(d, seed)
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _channel_action(kraus_ops, rho):
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def _choi_from_kraus(kraus_ops, d):
    J = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = np.zeros((d, d), dtype=complex)
            Eij[i, j] = 1.0
            out = _channel_action(kraus_ops, Eij)
            J[i * d:(i + 1) * d, j * d:(j + 1) * d] = out
    return J

def _valid_kraus_pair(d, seed):
    U1 = _rand_unitary(d, seed)
    U2 = _rand_unitary(d, seed + 1)
    p = 0.37
    return [np.sqrt(p) * U1, np.sqrt(1.0 - p) * U2]

def test_qsc_noobs_r1_is_matrix_contract_s1_1():
    assert _is_matrix(np.eye(2)) is True
    assert _is_matrix(np.zeros((3, 4), dtype=complex)) is True
    assert _is_matrix(np.eye(2).tolist()) is True
    assert _is_matrix(np.array([1.0, 2.0, 3.0])) is False
    assert _is_matrix(np.zeros((2, 2, 2))) is False
    assert _is_matrix(5) is False

def test_qsc_noobs_r1_init_single_matrix_and_list_s1_2():
    d = 2
    K = _rand_complex_matrix(d, 7)
    ch = Kraus(K)
    assert len(ch.data) == 1
    np.testing.assert_allclose(ch.data[0], K, rtol=1e-12, atol=1e-12)
    K2 = _rand_complex_matrix(d, 8)
    ch2 = Kraus([K, K2])
    assert len(ch2.data) == 2
    np.testing.assert_allclose(ch2.data[0], K, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ch2.data[1], K2, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_init_tuple_left_right_s1_3():
    d = 2
    K1 = _rand_complex_matrix(d, 11)
    K2 = _rand_complex_matrix(d, 12)
    L1 = _rand_complex_matrix(d, 13)
    L2 = _rand_complex_matrix(d, 14)
    ch = Kraus(([K1, K2], [L1, L2]))
    data = ch.data
    assert isinstance(data, tuple)
    np.testing.assert_allclose(data[0][0], K1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(data[0][1], K2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(data[1][0], L1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(data[1][1], L2, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_init_tuple_right_none_s1_4():
    d = 2
    K1 = _rand_complex_matrix(d, 15)
    K2 = _rand_complex_matrix(d, 16)
    ch = Kraus(([K1, K2], None))
    data = ch.data
    assert not isinstance(data, tuple)
    assert len(data) == 2
    np.testing.assert_allclose(data[0], K1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(data[1], K2, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_init_tuple_equal_left_right_collapses_s1_5():
    d = 2
    K1 = _rand_complex_matrix(d, 17)
    K2 = _rand_complex_matrix(d, 18)
    ch = Kraus(([K1, K2], [K1.copy(), K2.copy()]))
    assert not isinstance(ch.data, tuple)
    assert len(ch.data) == 2

def test_qsc_noobs_r1_init_from_operator_and_circuit_s1_6():
    U = _rand_unitary(2, 21)
    ch = Kraus(Operator(U))
    rho = _rand_density(2, 22)
    out = _channel_action(ch.data, rho)
    np.testing.assert_allclose(out, U @ rho @ U.conj().T, rtol=1e-06, atol=1e-07)
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    qc.rx(0.37, 0)
    ch_c = Kraus(qc)
    U_c = Operator(qc).data
    out_c = _channel_action(ch_c.data, rho)
    np.testing.assert_allclose(out_c, U_c @ rho @ U_c.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_init_from_instruction_s1_7():
    inst = XGate()
    ch = Kraus(inst)
    rho = _rand_density(2, 23)
    out = _channel_action(ch.data, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(out, X @ rho @ X, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_init_from_choi_and_superop_s1_8():
    d = 2
    ks = _valid_kraus_pair(d, 31)
    choi = Choi(Kraus(ks))
    ch_from_choi = Kraus(choi)
    rho = _rand_density(d, 32)
    np.testing.assert_allclose(_channel_action(ch_from_choi.data, rho), _channel_action(ks, rho), rtol=1e-06, atol=1e-07)
    so = SuperOp(Kraus(ks))
    ch_from_so = Kraus(so)
    np.testing.assert_allclose(_channel_action(ch_from_so.data, rho), _channel_action(ks, rho), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_init_with_dims_s1_9():
    d = 2
    K = _rand_complex_matrix(d, 41)
    ch = Kraus(K, input_dims=(2,), output_dims=(2,))
    assert ch.input_dims() == (2,)
    assert ch.output_dims() == (2,)

def test_qsc_noobs_r1_is_cptp_true_and_false_s1_10():
    d = 2
    ks = _valid_kraus_pair(d, 51)
    ch = Kraus(ks)
    assert ch.is_cptp() is True
    ch_bad = Kraus([0.5 * k for k in ks])
    assert ch_bad.is_cptp() is False
    K1 = _rand_complex_matrix(d, 52)
    K2 = _rand_complex_matrix(d, 53)
    ch_lr = Kraus(([K1], [K2]))
    assert ch_lr.is_cptp() is False

def test_qsc_noobs_r1_is_cptp_atol_rtol_s1_11():
    d = 2
    ks = _valid_kraus_pair(d, 54)
    ks_pert = [ks[0] + 1e-09 * np.eye(d), ks[1]]
    ch = Kraus(ks_pert)
    assert ch.is_cptp(atol=1e-06, rtol=1e-06) is True
    assert ch.is_cptp(atol=1e-12, rtol=1e-12) is False

def test_qsc_noobs_r1_is_cptp_complex_phase_s1_12():
    d = 2
    U = _rand_unitary(d, 211)
    ch = Kraus(U)
    assert ch.is_cptp() is True
    ch_phased = Kraus(np.exp(1j * np.pi / 3) * U)
    assert ch_phased.is_cptp() is True

def test_qsc_noobs_r1_compose_with_qargs_s1_13():
    d = 2
    ks_a = _valid_kraus_pair(d, 101)
    ks_b = _valid_kraus_pair(d, 102)
    ch_a = Kraus(ks_a)
    ch_b = Kraus(ks_b)
    comp = ch_a.compose(ch_b, qargs=[0])
    choi_comp = Choi(comp)
    choi_ref = Choi(ch_a).compose(Choi(ch_b), qargs=[0])
    np.testing.assert_allclose(choi_comp.data, choi_ref.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_compose_with_identity_s1_14():
    d = 2
    ks = _valid_kraus_pair(d, 221)
    ch = Kraus(ks)
    ident = Kraus(np.eye(d, dtype=complex))
    comp = ch.compose(ident)
    rho = _rand_density(d, 222)
    np.testing.assert_allclose(_channel_action(comp.data, rho), _channel_action(ks, rho), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_compose_associativity_s1_15():
    d = 2
    ks_a = _valid_kraus_pair(d, 223)
    ks_b = _valid_kraus_pair(d, 224)
    ks_c = _valid_kraus_pair(d, 225)
    ch_a, ch_b, ch_c = (Kraus(ks_a), Kraus(ks_b), Kraus(ks_c))
    left = ch_a.compose(ch_b).compose(ch_c)
    right = ch_a.compose(ch_b.compose(ch_c))
    rho = _rand_density(d, 226)
    np.testing.assert_allclose(_channel_action(left.data, rho), _channel_action(right.data, rho), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_compose_qargs_left_right_s1_16():
    d = 2
    K1 = _rand_complex_matrix(d, 321)
    L1 = _rand_complex_matrix(d, 322)
    ch_lr = Kraus(([K1], [L1]))
    U = _rand_unitary(d, 323)
    comp = ch_lr.compose(Kraus(U), qargs=[0])
    choi_comp = Choi(comp)
    choi_ref = Choi(ch_lr).compose(Choi(Kraus(U)), qargs=[0])
    np.testing.assert_allclose(choi_comp.data, choi_ref.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_compose_qargs_left_right_front_s1_17():
    d = 2
    K1 = _rand_complex_matrix(d, 381)
    L1 = _rand_complex_matrix(d, 382)
    ch_lr = Kraus(([K1], [L1]))
    U = _rand_unitary(d, 383)
    comp = ch_lr.compose(Kraus(U), qargs=[0], front=True)
    choi_comp = Choi(comp)
    choi_ref = Choi(ch_lr).compose(Choi(Kraus(U)), qargs=[0], front=True)
    np.testing.assert_allclose(choi_comp.data, choi_ref.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_compose_qargs_left_right_non_kraus_s1_18():
    d = 2
    K1 = _rand_complex_matrix(d, 421)
    L1 = _rand_complex_matrix(d, 422)
    ch_lr = Kraus(([K1], [L1]))
    U = _rand_unitary(d, 423)
    comp = ch_lr.compose(Operator(U), qargs=[0])
    choi_comp = Choi(comp)
    choi_ref = Choi(ch_lr).compose(Choi(Operator(U)), qargs=[0])
    np.testing.assert_allclose(choi_comp.data, choi_ref.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_compose_qargs_left_right_non_kraus_front_s1_19():
    d = 2
    K1 = _rand_complex_matrix(d, 441)
    L1 = _rand_complex_matrix(d, 442)
    ch_lr = Kraus(([K1], [L1]))
    U = _rand_unitary(d, 443)
    comp = ch_lr.compose(Operator(U), qargs=[0], front=True)
    choi_comp = Choi(comp)
    choi_ref = Choi(ch_lr).compose(Choi(Operator(U)), qargs=[0], front=True)
    np.testing.assert_allclose(choi_comp.data, choi_ref.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_tensor_basic_s1_20():
    d = 2
    ks_a = _valid_kraus_pair(d, 111)
    ks_b = _valid_kraus_pair(d, 112)
    ch_a = Kraus(ks_a)
    ch_b = Kraus(ks_b)
    ten = ch_a.tensor(ch_b)
    rho_a = _rand_density(d, 113)
    rho_b = _rand_density(d, 114)
    rho_ab = np.kron(rho_a, rho_b)
    expected = np.kron(_channel_action(ks_a, rho_a), _channel_action(ks_b, rho_b))
    np.testing.assert_allclose(_channel_action(ten.data, rho_ab), expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_expand_basic_s1_21():
    d = 2
    ks_a = _valid_kraus_pair(d, 115)
    ks_b = _valid_kraus_pair(d, 116)
    ch_a = Kraus(ks_a)
    ch_b = Kraus(ks_b)
    exp = ch_a.expand(ch_b)
    rho_a = _rand_density(d, 117)
    rho_b = _rand_density(d, 118)
    rho_ab = np.kron(rho_a, rho_b)
    expected = np.kron(_channel_action(ks_b, rho_a), _channel_action(ks_a, rho_b))
    np.testing.assert_allclose(_channel_action(exp.data, rho_ab), expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_tensor_with_non_kraus_s1_22():
    d = 2
    ks_a = _valid_kraus_pair(d, 119)
    U = _rand_unitary(d, 120)
    ch_a = Kraus(ks_a)
    ten = ch_a.tensor(Operator(U))
    rho_a = _rand_density(d, 121)
    rho_b = _rand_density(d, 122)
    rho_ab = np.kron(rho_a, rho_b)
    expected = np.kron(_channel_action(ks_a, rho_a), U @ rho_b @ U.conj().T)
    np.testing.assert_allclose(_channel_action(ten.data, rho_ab), expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_expand_with_non_kraus_s1_23():
    d = 2
    ks = _valid_kraus_pair(d, 301)
    U = _rand_unitary(d, 302)
    ch = Kraus(ks)
    exp = ch.expand(Operator(U))
    rho_a = _rand_density(d, 303)
    rho_b = _rand_density(d, 304)
    rho_ab = np.kron(rho_a, rho_b)
    expected = np.kron(U @ rho_a @ U.conj().T, _channel_action(ks, rho_b))
    np.testing.assert_allclose(_channel_action(exp.data, rho_ab), expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_tensor_with_identity_s1_24():
    d = 2
    ks = _valid_kraus_pair(d, 231)
    ch = Kraus(ks)
    ident = Kraus(np.eye(d, dtype=complex))
    ten = ch.tensor(ident)
    rho_a = _rand_density(d, 232)
    rho_b = _rand_density(d, 233)
    rho_ab = np.kron(rho_a, rho_b)
    expected = np.kron(_channel_action(ks, rho_a), rho_b)
    np.testing.assert_allclose(_channel_action(ten.data, rho_ab), expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_add_and_sub_s1_25():
    d = 2
    ks_a = _valid_kraus_pair(d, 131)
    ks_b = _valid_kraus_pair(d, 132)
    ch_a = Kraus(ks_a)
    ch_b = Kraus(ks_b)
    added = ch_a + ch_b
    subbed = ch_a - ch_b
    choi_add_ref = Choi(ch_a)._add(Choi(ch_b))
    choi_sub_ref = Choi(ch_a)._add(-Choi(ch_b))
    np.testing.assert_allclose(Choi(added).data, choi_add_ref.data, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(subbed).data, choi_sub_ref.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_add_with_non_channel_s1_26():
    d = 2
    ks_a = _valid_kraus_pair(d, 133)
    U = _rand_unitary(d, 134)
    ch_a = Kraus(ks_a)
    added = ch_a + Operator(U)
    choi_ref = Choi(ch_a)._add(Choi(Operator(U)))
    np.testing.assert_allclose(Choi(added).data, choi_ref.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_sub_with_non_channel_s1_27():
    d = 2
    ks_a = _valid_kraus_pair(d, 135)
    U = _rand_unitary(d, 136)
    ch_a = Kraus(ks_a)
    subbed = ch_a - Operator(U)
    choi_ref = Choi(ch_a)._add(-Choi(Operator(U)))
    np.testing.assert_allclose(Choi(subbed).data, choi_ref.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_negative_real_s1_28():
    d = 2
    ks = _valid_kraus_pair(d, 142)
    ch = Kraus(ks)
    scaled = ch._multiply(-1.0)
    choi_ref = Choi(ch)._multiply(-1.0)
    np.testing.assert_allclose(Choi(scaled).data, choi_ref.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_complex_s1_29():
    d = 2
    ks = _valid_kraus_pair(d, 143)
    ch = Kraus(ks)
    scaled = ch._multiply(1j)
    choi_ref = Choi(ch)._multiply(1j)
    np.testing.assert_allclose(Choi(scaled).data, choi_ref.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_left_right_complex_s1_30():
    d = 2
    K1 = _rand_complex_matrix(d, 241)
    L1 = _rand_complex_matrix(d, 242)
    ch = Kraus(([K1], [L1]))
    scaled = ch._multiply(1j)
    choi_ref = Choi(ch)._multiply(1j)
    np.testing.assert_allclose(Choi(scaled).data, choi_ref.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_left_right_negative_s1_31():
    d = 2
    K1 = _rand_complex_matrix(d, 311)
    L1 = _rand_complex_matrix(d, 312)
    ch = Kraus(([K1], [L1]))
    scaled = ch._multiply(-2.0)
    choi_ref = Choi(ch)._multiply(-2.0)
    np.testing.assert_allclose(Choi(scaled).data, choi_ref.data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_multiply_invalid_s1_32():
    d = 2
    ks = _valid_kraus_pair(d, 146)
    ch = Kraus(ks)
    with pytest.raises(QiskitError):
        ch._multiply('not a number')
    with pytest.raises(QiskitError):
        ch._multiply(np.array([1.0, 2.0]))

def test_qsc_noobs_r1_evolve_density_matrix_s1_33():
    d = 2
    ks = _valid_kraus_pair(d, 151)
    ch = Kraus(ks)
    rho = _rand_density(d, 152)
    out = ch._evolve(DensityMatrix(rho))
    expected = _channel_action(ks, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_evolve_statevector_s1_34():
    d = 2
    ks = _valid_kraus_pair(d, 153)
    ch = Kraus(ks)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = ch._evolve(Statevector(psi))
    rho = np.outer(psi, psi.conj())
    expected = _channel_action(ks, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_evolve_operator_s1_35():
    d = 2
    ks = _valid_kraus_pair(d, 331)
    ch = Kraus(ks)
    U = _rand_unitary(d, 332)
    out = ch._evolve(Operator(U))
    expected = sum((K @ U @ K.conj().T for K in ks))
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_data_property_forms_s1_36():
    d = 2
    K1 = _rand_complex_matrix(d, 161)
    K2 = _rand_complex_matrix(d, 162)
    ch_list = Kraus([K1, K2])
    assert isinstance(ch_list.data, list)
    assert len(ch_list.data) == 2
    L1 = _rand_complex_matrix(d, 163)
    L2 = _rand_complex_matrix(d, 164)
    ch_lr = Kraus(([K1, K2], [L1, L2]))
    assert isinstance(ch_lr.data, tuple)
    assert len(ch_lr.data) == 2

def test_qsc_noobs_r1_choi_roundtrip_s1_37():
    d = 2
    ks = _valid_kraus_pair(d, 171)
    ch = Kraus(ks)
    choi = Choi(ch)
    J_ref = _choi_from_kraus(ks, d)
    np.testing.assert_allclose(choi.data, J_ref, rtol=1e-06, atol=1e-07)
    ch2 = Kraus(choi)
    rho = _rand_density(d, 172)
    np.testing.assert_allclose(_channel_action(ch2.data, rho), _channel_action(ks, rho), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_superop_roundtrip_s1_38():
    d = 2
    ks = _valid_kraus_pair(d, 173)
    ch = Kraus(ks)
    so = SuperOp(ch)
    ch2 = Kraus(so)
    rho = _rand_density(d, 174)
    np.testing.assert_allclose(_channel_action(ch2.data, rho), _channel_action(ks, rho), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_two_qubit_asymmetric_channel_s1_39():
    U = _rand_unitary(2, 181)
    K = np.kron(U, np.eye(2))
    ch = Kraus(K)
    rho = _rand_density(4, 182)
    out = _channel_action(ch.data, rho)
    np.testing.assert_allclose(out, K @ rho @ K.conj().T, rtol=1e-06, atol=1e-07)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    K_swapped = swap @ K @ swap
    assert np.max(np.abs(K - K_swapped)) > 0.001

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.instruction import Instruction
from qiskit.circuit.library import XGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import DensityMatrix, Operator, Statevector
from qiskit.quantum_info.operators.channel import Choi, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

def _rand_complex_matrix_s2(rng, d):
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _rand_unitary_s2(rng, d):
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _rand_density_s2(rng, d):
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _channel_action_s2(kraus_ops, rho):
    return sum((k @ rho @ k.conj().T for k in kraus_ops))

def test_qsc_noobs_r2_kraus_init_tuple_left_dimension_mismatch_s2_1():
    """Line 125: tuple input whose left Kraus list has mismatched shapes."""
    rng = np.random.default_rng(42)
    k0 = _rand_complex_matrix_s2(rng, 2)
    k1 = _rand_complex_matrix_s2(rng, 3)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus(([k0, k1], None))

def test_qsc_noobs_r2_kraus_init_tuple_valid_left_right_roundtrip_s2_2():
    """Valid (left, right) tuple input must preserve both lists and data access."""
    rng = np.random.default_rng(7)
    left = [_rand_complex_matrix_s2(rng, 2), _rand_complex_matrix_s2(rng, 2)]
    right = [_rand_complex_matrix_s2(rng, 2), _rand_complex_matrix_s2(rng, 2)]
    ch = Kraus((left, right))
    data_l, data_r = ch.data
    assert len(data_l) == 2 and len(data_r) == 2
    for a, b in zip(data_l, left):
        np.testing.assert_allclose(a, b, rtol=1e-06, atol=1e-07)
    for a, b in zip(data_r, right):
        np.testing.assert_allclose(a, b, rtol=1e-06, atol=1e-07)
    assert ch.is_cptp() is False

def test_qsc_noobs_r2_kraus_init_tuple_left_only_s2_3():
    """Tuple with (left, None) should behave like a plain list of Kraus ops."""
    rng = np.random.default_rng(11)
    left = [_rand_complex_matrix_s2(rng, 2), _rand_complex_matrix_s2(rng, 2)]
    ch = Kraus((left, None))
    assert isinstance(ch.data, list)
    assert len(ch.data) == 2
    for a, b in zip(ch.data, left):
        np.testing.assert_allclose(a, b, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_kraus_init_list_dimension_mismatch_s2_4():
    """List input with mismatched shapes must raise QiskitError."""
    rng = np.random.default_rng(13)
    k0 = _rand_complex_matrix_s2(rng, 2)
    k1 = _rand_complex_matrix_s2(rng, 3)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus([k0, k1])

def test_qsc_noobs_r2_kraus_init_single_matrix_s2_5():
    """A single 2D ndarray is treated as a one-element Kraus list."""
    rng = np.random.default_rng(17)
    u = _rand_unitary_s2(rng, 2)
    ch = Kraus(u)
    assert isinstance(ch.data, list) and len(ch.data) == 1
    np.testing.assert_allclose(ch.data[0], u, rtol=1e-06, atol=1e-07)
    assert ch.is_cptp() is True

def test_qsc_noobs_r2_kraus_init_equal_left_right_collapses_s2_6():
    """If left and right Kraus lists are allclose, data collapses to left-only."""
    rng = np.random.default_rng(19)
    left = [_rand_complex_matrix_s2(rng, 2), _rand_complex_matrix_s2(rng, 2)]
    right = [k.copy() for k in left]
    ch = Kraus((left, right))
    assert isinstance(ch.data, list)
    assert len(ch.data) == 2
    for a, b in zip(ch.data, left):
        np.testing.assert_allclose(a, b, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_kraus_choi_roundtrip_and_action_s2_7():
    """Kraus -> Choi -> Kraus roundtrip and channel action consistency."""
    rng = np.random.default_rng(23)
    u = _rand_unitary_s2(rng, 2)
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(0.7)]], dtype=complex)
    k1 = np.array([[0.0, np.sqrt(0.3)], [0.0, 0.0]], dtype=complex)
    ch = Kraus([k0, k1])
    assert ch.is_cptp() is True
    rho = _rand_density_s2(rng, 2)
    expected = _channel_action_s2([k0, k1], rho)
    dm = DensityMatrix(rho)
    out = ch._evolve(dm)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)
    choi = Choi(ch)
    ch2 = Kraus(choi)
    rho2 = _rand_density_s2(rng, 2)
    np.testing.assert_allclose(_channel_action_s2(ch2.data, rho2), _channel_action_s2([k0, k1], rho2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_kraus_add_sub_choi_consistency_s2_8():
    """__add__ and __sub__ must match Choi-level addition/subtraction."""
    rng = np.random.default_rng(43)
    a = Kraus([_rand_complex_matrix_s2(rng, 2)])
    b = Kraus([_rand_complex_matrix_s2(rng, 2)])
    added = a + b
    np.testing.assert_allclose(Choi(added).data, Choi(a).data + Choi(b).data, rtol=1e-06, atol=1e-07)
    subbed = a - b
    np.testing.assert_allclose(Choi(subbed).data, Choi(a).data - Choi(b).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_kraus_from_circuit_and_instruction_s2_9():
    """Kraus from QuantumCircuit and Instruction must match SuperOp conversion."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.rz(0.37, 0)
    qc.sx(0)
    ch = Kraus(qc)
    assert ch.is_cptp() is True
    rng = np.random.default_rng(47)
    rho = _rand_density_s2(rng, 2)
    out_k = ch._evolve(DensityMatrix(rho)).data
    out_s = SuperOp(qc)._evolve(DensityMatrix(rho)).data
    np.testing.assert_allclose(out_k, out_s, rtol=1e-06, atol=1e-07)
    inst = XGate()
    ch_inst = Kraus(inst)
    assert ch_inst.is_cptp() is True
    np.testing.assert_allclose(ch_inst._evolve(DensityMatrix(rho)).data, XGate().to_matrix() @ rho @ XGate().to_matrix().conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_kraus_is_cptp_false_for_non_tp_s2_10():
    """is_cptp must return False when Kraus ops are not trace-preserving."""
    rng = np.random.default_rng(53)
    k = _rand_complex_matrix_s2(rng, 2)
    ch = Kraus([k])
    assert ch.is_cptp() is False

def test_qsc_noobs_r2_is_matrix_helper_s2_11():
    """_is_matrix must distinguish 2D arrays from other shapes."""
    assert _is_matrix(np.eye(2)) is True
    assert _is_matrix(np.eye(2, dtype=complex)) is True
    assert _is_matrix(np.zeros((2, 2, 2))) is False
    assert _is_matrix(np.zeros(4)) is False
    assert _is_matrix([[1, 0], [0, 1]]) is True

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.instruction import Instruction
from qiskit.circuit.library import XGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import DensityMatrix, Operator, Statevector
from qiskit.quantum_info.operators.channel import Choi, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

def _rand_complex_matrix_s3(rng, d):
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _rand_unitary_s3(rng, d):
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _rand_density_s3(rng, d):
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _channel_action_s3(kraus_ops, rho):
    return sum((k @ rho @ k.conj().T for k in kraus_ops))

def test_qsc_noobs_r2_kraus_init_invalid_input_s3_1():
    """Invalid input type must raise QiskitError."""
    with pytest.raises(QiskitError):
        Kraus('not a valid input')

def test_qsc_noobs_r2_kraus_conjugate_transpose_adjoint_identities_s3_2():
    """conjugate/transpose/adjoint must match elementwise NumPy operations."""
    rng = np.random.default_rng(29)
    ks = [_rand_complex_matrix_s3(rng, 2), _rand_complex_matrix_s3(rng, 2)]
    ch = Kraus(ks)
    conj = ch.conjugate()
    np.testing.assert_allclose(Choi(conj).data, Choi(Kraus([np.conj(k) for k in ks])).data, rtol=1e-06, atol=1e-07)
    tr = ch.transpose()
    np.testing.assert_allclose(Choi(tr).data, Choi(Kraus([np.transpose(k) for k in ks])).data, rtol=1e-06, atol=1e-07)
    adj = ch.adjoint()
    np.testing.assert_allclose(Choi(adj).data, Choi(Kraus([np.conj(np.transpose(k)) for k in ks])).data, rtol=1e-06, atol=1e-07)
    adj2 = adj.adjoint()
    np.testing.assert_allclose(Choi(adj2).data, Choi(ch).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_kraus_tensor_expand_ordering_s3_3():
    """tensor and expand must match explicit Kronecker product ordering."""
    rng = np.random.default_rng(37)
    a_ops = [_rand_complex_matrix_s3(rng, 2)]
    b_ops = [_rand_complex_matrix_s3(rng, 2)]
    a = Kraus(a_ops)
    b = Kraus(b_ops)
    t = a.tensor(b)
    np.testing.assert_allclose(Choi(t).data, Choi(Kraus([np.kron(a_ops[0], b_ops[0])])).data, rtol=1e-06, atol=1e-07)
    e = a.expand(b)
    np.testing.assert_allclose(Choi(e).data, Choi(Kraus([np.kron(b_ops[0], a_ops[0])])).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_kraus_multiply_positive_and_negative_s3_4():
    """_multiply with positive scalar scales Kraus by sqrt; negative uses Choi path."""
    rng = np.random.default_rng(41)
    ks = [_rand_complex_matrix_s3(rng, 2), _rand_complex_matrix_s3(rng, 2)]
    ch = Kraus(ks)
    pos = ch._multiply(4.0)
    np.testing.assert_allclose(Choi(pos).data, Choi(Kraus([2.0 * k for k in ks])).data, rtol=1e-06, atol=1e-07)
    neg = ch._multiply(-1.0)
    np.testing.assert_allclose(Choi(neg).data, -Choi(ch).data, rtol=1e-06, atol=1e-07)
    with pytest.raises(QiskitError, match='other is not a number'):
        ch._multiply('not a number')
