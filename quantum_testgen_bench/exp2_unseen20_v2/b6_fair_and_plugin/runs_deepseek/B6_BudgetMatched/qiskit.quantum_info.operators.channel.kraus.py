"""Deterministic pytest suite for qiskit.quantum_info.operators.channel.kraus.

All symbols under test are imported from the real installed package
``qiskit.quantum_info.operators.channel.kraus`` (never from
``target_source_readonly``).
"""

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit.library import XGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Choi, DensityMatrix, Operator, Statevector, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

# ---------------------------------------------------------------------------
# Deterministic fixtures / constants
# ---------------------------------------------------------------------------
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
M = np.array([[1, 1j], [0, 1]], dtype=complex)  # non-Hermitian, complex

# amplitude damping with gamma = 0.3
AMP0 = np.array([[1, 0], [0, np.sqrt(0.7)]], dtype=complex)
AMP1 = np.array([[0, np.sqrt(0.3)], [0, 0]], dtype=complex)


def choi_data(channel):
    return np.asarray(Choi(channel).data)


# ---------------------------------------------------------------------------
# _is_matrix helper
# ---------------------------------------------------------------------------
class TestIsMatrix:
    def test_2d_ndarray(self):
        assert _is_matrix(np.eye(2)) is True

    def test_2d_list(self):
        assert _is_matrix([[1, 2], [3, 4]]) is True

    def test_1d_list(self):
        assert _is_matrix([1, 2, 3]) is False

    def test_1d_ndarray(self):
        assert _is_matrix(np.array([1.0, 2.0, 3.0])) is False

    def test_3d_ndarray(self):
        assert _is_matrix(np.zeros((2, 2, 2))) is False

    def test_scalar_like(self):
        assert _is_matrix(5) is False


# ---------------------------------------------------------------------------
# Construction / __init__
# ---------------------------------------------------------------------------
class TestInit:
    def test_single_matrix(self):
        k = Kraus(X)
        assert isinstance(k, Kraus)
        assert k._data[1] is None
        data = k.data
        assert isinstance(data, list) and len(data) == 1
        assert np.allclose(data[0], X)

    def test_single_matrix_list_is_standard(self):
        k = Kraus([X])
        assert k._data[1] is None
        assert np.allclose(k.data[0], X)

    def test_single_matrix_ndarray(self):
        k = Kraus(np.asarray(X))
        assert np.allclose(k.data[0], X)

    def test_list_of_kraus(self):
        k = Kraus([AMP0, AMP1])
        assert k._data[1] is None
        assert len(k.data) == 2
        assert np.allclose(k.data[0], AMP0)
        assert np.allclose(k.data[1], AMP1)

    def test_generalized_tuple_of_lists(self):
        k = Kraus(([X], [Z]))
        assert k._data[1] is not None
        assert isinstance(k.data, tuple)
        assert np.allclose(k.data[0][0], X)
        assert np.allclose(k.data[1][0], Z)

    def test_generalized_tuple_none_right(self):
        k = Kraus(([AMP0, AMP1], None))
        assert k._data[1] is None
        assert len(k.data) == 2

    def test_generalized_equal_sets_collapse_to_standard(self):
        # If both Kraus sets are allclose the channel is stored as standard.
        k = Kraus(([X], [X]))
        assert k._data[1] is None
        assert np.allclose(k.data[0], X)

    def test_from_quantum_circuit(self):
        k = Kraus(QuantumCircuit(2))
        assert choi_data(k).shape == (16, 16)
        assert np.allclose(choi_data(k), choi_data(Operator(np.eye(4))))
        assert k.is_cptp()

    def test_from_instruction(self):
        k = Kraus(XGate())
        assert np.allclose(choi_data(k), choi_data(Operator(X)))

    def test_from_operator(self):
        k = Kraus(Operator(X))
        assert np.allclose(choi_data(k), choi_data(Operator(X)))

    def test_from_choi(self):
        k = Kraus(Choi(Operator(X)))
        assert np.allclose(choi_data(k), choi_data(Operator(X)))

    def test_from_superop(self):
        k = Kraus(SuperOp(Operator(X)))
        assert np.allclose(choi_data(k), choi_data(Operator(X)))

    def test_explicit_dims(self):
        k = Kraus(np.eye(2), input_dims=(2,), output_dims=(2,))
        assert k.input_dims() == (2,)
        assert k.output_dims() == (2,)

    def test_non_qubit_dimension_auto(self):
        k = Kraus(np.eye(3))
        assert k.input_dims() == (3,)
        assert k.output_dims() == (3,)
        assert np.allclose(k.data[0], np.eye(3))

    def test_invalid_empty_list(self):
        with pytest.raises(QiskitError):
            Kraus([])

    def test_invalid_empty_generalized(self):
        with pytest.raises(QiskitError):
            Kraus(([], [np.eye(2)]))

    def test_invalid_string(self):
        with pytest.raises(QiskitError):
            Kraus("not a channel")

    def test_invalid_number(self):
        with pytest.raises(QiskitError):
            Kraus(1.5)

    def test_mismatched_kraus_shapes_list(self):
        with pytest.raises(QiskitError):
            Kraus([np.eye(2), np.eye(3)])

    def test_generalized_ragged_is_not_treated_as_matrix(self):
        # Equal-shape generalized sets must not be mistaken for a single matrix.
        assert _is_matrix(([np.eye(2)], [np.eye(2)])) is False


# ---------------------------------------------------------------------------
# data property / is_cptp
# ---------------------------------------------------------------------------
class TestProperties:
    def test_data_returns_internal_list(self):
        k = Kraus([AMP0, AMP1])
        assert k.data is k._data[0]

    def test_is_cptp_unitary(self):
        assert Kraus(X).is_cptp() is True

    def test_is_cptp_amplitude_damping(self):
        assert Kraus([AMP0, AMP1]).is_cptp() is True

    def test_is_cptp_generalized_false(self):
        assert Kraus(([X], [Z])).is_cptp() is False

    def test_is_cptp_non_trace_preserving(self):
        assert Kraus([1.1 * I2]).is_cptp() is False

    def test_is_cptp_atol_tolerance(self):
        k = Kraus([1.1 * I2])
        assert k.is_cptp(atol=0.5) is True
        assert k.is_cptp(atol=1e-12) is False

    def test_is_cptp_rtol_argument(self):
        assert Kraus(X).is_cptp(rtol=1e-6) is True


# ---------------------------------------------------------------------------
# conjugate / transpose / adjoint
# ---------------------------------------------------------------------------
class TestBaseOperatorMethods:
    def test_conjugate_values(self):
        k = Kraus(M)
        out = k.conjugate()
        assert isinstance(out, Kraus)
        assert np.allclose(out.data[0], np.conj(M))
        assert out._op_shape == k._op_shape

    def test_conjugate_does_not_mutate_original(self):
        k = Kraus(M)
        k.conjugate()
        assert np.allclose(k.data[0], M)

    def test_transpose_values(self):
        k = Kraus(M)
        out = k.transpose()
        assert np.allclose(out.data[0], M.T)

    def test_transpose_op_shape(self):
        k = Kraus(np.eye(4))
        assert k.transpose()._op_shape == k._op_shape.transpose()

    def test_adjoint_values(self):
        k = Kraus(M)
        out = k.adjoint()
        assert np.allclose(out.data[0], np.conj(M.T))

    def test_adjoint_involution(self):
        k = Kraus(M)
        assert np.allclose(k.adjoint().adjoint().data[0], M)

    def test_transpose_involution(self):
        k = Kraus([M, X])
        assert np.allclose(k.transpose().transpose().data[1], X)

    def test_generalized_conjugate_both_sets(self):
        k = Kraus(([M], [X]))
        out = k.conjugate()
        assert np.allclose(out.data[0][0], np.conj(M))
        assert np.allclose(out.data[1][0], np.conj(X))

    def test_generalized_transpose_both_sets(self):
        k = Kraus(([M], [X]))
        out = k.transpose()
        assert np.allclose(out.data[0][0], M.T)
        assert np.allclose(out.data[1][0], X.T)

    def test_generalized_adjoint_both_sets(self):
        k = Kraus(([M], [X]))
        out = k.adjoint()
        assert np.allclose(out.data[0][0], np.conj(M.T))
        assert np.allclose(out.data[1][0], np.conj(X.T))


# ---------------------------------------------------------------------------
# compose
# ---------------------------------------------------------------------------
class TestCompose:
    def test_compose_back_ordering(self):
        # front=False -> kab = other @ self
        out = Kraus(X).compose(Kraus(Z))
        assert isinstance(out, Kraus)
        assert np.allclose(out.data[0], Z @ X)

    def test_compose_front_ordering(self):
        out = Kraus(X).compose(Kraus(Z), front=True)
        assert np.allclose(out.data[0], X @ Z)

    def test_compose_with_identity_left(self):
        out = Kraus(X).compose(Kraus(I2))
        assert np.allclose(out.data[0], X)

    def test_compose_non_kraus_input(self):
        # front=False -> kab = other @ self; a bare matrix becomes a Kraus op.
        out = Kraus(X).compose(Z)
        assert np.allclose(out.data[0], Z @ X)

    def test_compose_dims(self):
        out = Kraus(X).compose(Kraus(Z))
        assert out.input_dims() == (2,)
        assert out.output_dims() == (2,)

    def test_compose_multi_kraus_count_and_value(self):
        out = Kraus([AMP0, AMP1]).compose(Kraus(X))
        # 2 left ops x 1 right op = 2 combined ops
        assert len(out.data) == 2
        assert np.allclose(out.data[0], X @ AMP0)
        assert np.allclose(out.data[1], X @ AMP1)

    def test_compose_qargs_matches_superop(self):
        a = Kraus(np.eye(4))
        b = Kraus(X)
        out = a.compose(b, qargs=[0])
        assert isinstance(out, Kraus)
        expected = choi_data(SuperOp(a).compose(SuperOp(b), qargs=[0]))
        assert np.allclose(choi_data(out), expected)

    def test_compose_generalized_channels(self):
        a = Kraus(([X], [Z]))
        b = Kraus(([Z], [X]))
        out = a.compose(b)
        assert isinstance(out, Kraus)
        expected = choi_data(Choi(a).compose(Choi(b)))
        assert np.allclose(choi_data(out), expected)

    def test_compose_mixed_general_and_standard(self):
        a = Kraus(([X], [Z]))
        out = a.compose(Kraus(X))
        expected = choi_data(Choi(a).compose(Choi(Kraus(X))))
        assert np.allclose(choi_data(out), expected)

    def test_compose_cptp_preserved(self):
        out = Kraus([AMP0, AMP1]).compose(Kraus(H))
        assert out.is_cptp()


# ---------------------------------------------------------------------------
# tensor / expand
# ---------------------------------------------------------------------------
class TestTensor:
    def test_tensor_values(self):
        out = Kraus(X).tensor(Kraus(Z))
        assert np.allclose(out.data[0], np.kron(X, Z))

    def test_expand_values(self):
        out = Kraus(X).expand(Kraus(Z))
        assert np.allclose(out.data[0], np.kron(Z, X))

    def test_tensor_dims(self):
        out = Kraus(X).tensor(Kraus(Z))
        assert out.input_dims() == (2, 2)
        assert out.output_dims() == (2, 2)

    def test_tensor_non_kraus_input(self):
        out = Kraus(X).tensor(Z)
        assert np.allclose(out.data[0], np.kron(X, Z))

    def test_tensor_multi_kraus_count(self):
        out = Kraus([AMP0, AMP1]).tensor(Kraus([AMP0, AMP1]))
        assert len(out.data) == 4
        assert out.is_cptp()

    def test_generalized_tensor_right_set(self):
        a = Kraus(([X], [Z]))
        b = Kraus(I2)
        out = a.tensor(b)
        assert out.data[1] is not None
        assert np.allclose(out.data[0][0], np.kron(X, I2))
        assert np.allclose(out.data[1][0], np.kron(Z, I2))

    def test_generalized_tensor_left_set(self):
        a = Kraus(I2)
        b = Kraus(([X], [Z]))
        out = a.tensor(b)
        assert out.data[1] is not None
        assert np.allclose(out.data[0][0], np.kron(I2, X))
        assert np.allclose(out.data[1][0], np.kron(I2, Z))

    def test_generalized_tensor_both_sets(self):
        a = Kraus(([X], [Z]))
        b = Kraus(([Z], [X]))
        out = a.tensor(b)
        assert np.allclose(out.data[0][0], np.kron(X, Z))
        assert np.allclose(out.data[1][0], np.kron(Z, X))


# ---------------------------------------------------------------------------
# arithmetic
# ---------------------------------------------------------------------------
class TestArithmetic:
    def test_add_kraus(self):
        out = Kraus(X) + Kraus(X)
        assert isinstance(out, Kraus)
        assert np.allclose(choi_data(out), choi_data(Kraus(X)) + choi_data(Kraus(X)))

    def test_add_non_channel(self):
        out = Kraus(X) + Operator(Z)
        expected = choi_data(Kraus(X)) + choi_data(Operator(Z))
        assert np.allclose(choi_data(out), expected)

    def test_sub_kraus(self):
        out = Kraus(X) - Kraus(Z)
        expected = choi_data(Kraus(X)) - choi_data(Kraus(Z))
        assert np.allclose(choi_data(out), expected)

    def test_sub_non_channel(self):
        out = Kraus(X) - Operator(Z)
        expected = choi_data(Kraus(X)) - choi_data(Operator(Z))
        assert np.allclose(choi_data(out), expected)

    def test_multiply_real_positive(self):
        out = Kraus(X)._multiply(4)
        assert isinstance(out, Kraus)
        assert np.allclose(out.data[0], 2 * X)
        assert np.allclose(choi_data(out), 4 * choi_data(Kraus(X)))

    def test_multiply_real_negative_uses_choi(self):
        out = Kraus(X)._multiply(-1)
        assert np.allclose(choi_data(out), -choi_data(Kraus(X)))

    def test_multiply_complex_uses_choi(self):
        out = Kraus(X)._multiply(1j)
        assert np.allclose(choi_data(out), 1j * choi_data(Kraus(X)))

    def test_multiply_generalized_real(self):
        out = Kraus(([X], [Z]))._multiply(2)
        assert out.data[1] is not None
        assert np.allclose(out.data[0][0], np.sqrt(2) * X)
        assert np.allclose(out.data[1][0], np.sqrt(2) * Z)

    def test_multiply_non_number_raises(self):
        with pytest.raises(QiskitError):
            Kraus(X)._multiply("not a number")

    def test_multiply_does_not_mutate(self):
        k = Kraus(X)
        k._multiply(3)
        assert np.allclose(k.data[0], X)


# ---------------------------------------------------------------------------
# _evolve
# ---------------------------------------------------------------------------
class TestEvolve:
    def test_evolve_statevector_unitary(self):
        # Channels evolve states to density matrices.
        out = Kraus(X)._evolve(Statevector([1, 0]))
        assert isinstance(out, DensityMatrix)
        assert np.allclose(out.data, [[0, 0], [0, 1]])
        assert out.dims() == (2,)

    def test_evolve_density_matrix_unitary(self):
        out = Kraus(X)._evolve(DensityMatrix([[1, 0], [0, 0]]))
        assert np.allclose(out.data, [[0, 0], [0, 1]])

    def test_evolve_amplitude_damping(self):
        out = Kraus([AMP0, AMP1])._evolve(DensityMatrix([[0, 0], [0, 1]]))
        assert np.allclose(out.data, [[0.3, 0], [0, 0.7]])

    def test_evolve_matches_density_matrix_from_statevector(self):
        out = Kraus(H)._evolve(Statevector([1, 1]) / np.sqrt(2))
        assert np.allclose(out.data, [[1, 0], [0, 0]])

    def test_evolve_qargs(self):
        state = Statevector.from_label("00")
        expected = DensityMatrix(state.evolve(Operator(X), qargs=[0]))
        out = Kraus(X)._evolve(state, qargs=[0])
        assert np.allclose(out.data, expected.data)


# ---------------------------------------------------------------------------
# Refinement pass: deeper branches, conversions, numeric edge cases
# ---------------------------------------------------------------------------
class TestRefinements:
    def test_compose_standard_self_general_other(self):
        # self standard, other general, front=False -> ka_r set, kb_r None
        a = Kraus(X)
        b = Kraus(([Z], [X]))
        out = a.compose(b)
        expected = choi_data(Choi(a).compose(Choi(b)))
        assert np.allclose(choi_data(out), expected)

    def test_compose_qargs_front_matches_superop(self):
        a = Kraus(np.eye(4))
        b = Kraus(X)
        out = a.compose(b, qargs=[1], front=True)
        expected = choi_data(SuperOp(a).compose(SuperOp(b), qargs=[1], front=True))
        assert np.allclose(choi_data(out), expected)

    def test_compose_of_general_channels_stays_general(self):
        out = Kraus(([X], [Z])).compose(Kraus(([Z], [X])))
        assert out.data[1] is not None
        assert out.is_cptp() is False

    def test_copy_construction_from_kraus(self):
        k = Kraus([AMP0, AMP1])
        copy_k = Kraus(k)
        assert np.allclose(choi_data(copy_k), choi_data(k))

    def test_construction_from_general_superop(self):
        general = Kraus(([X], [Z]))
        k = Kraus(SuperOp(general))
        assert np.allclose(choi_data(k), choi_data(general))

    def test_construction_from_general_choi(self):
        general = Kraus(([X], [Z]))
        k = Kraus(Choi(general))
        assert np.allclose(choi_data(k), choi_data(general))

    def test_multiply_numpy_scalar(self):
        out = Kraus(X)._multiply(np.float64(4))
        assert np.allclose(out.data[0], 2 * X)

    def test_multiply_zero_collapses_scale(self):
        out = Kraus(X)._multiply(0)
        assert np.allclose(choi_data(out), np.zeros((4, 4)))

    def test_generalized_adjoint_still_general(self):
        out = Kraus(([M], [X])).adjoint()
        assert out.data[1] is not None
        assert out.is_cptp() is False

    def test_non_qubit_tensor_dims(self):
        out = Kraus(np.eye(3)).tensor(Kraus(I2))
        assert sorted(out.input_dims()) == [2, 3]
        assert sorted(out.output_dims()) == [2, 3]

    def test_1d_ndarray_invalid(self):
        with pytest.raises(QiskitError):
            Kraus(np.array([1.0, 2.0, 3.0]))

    def test_adjoint_of_damping_is_cp_but_not_tp(self):
        # sum_i A_i^dagger A_i != I, so the adjoint is not trace preserving.
        out = Kraus([AMP0, AMP1]).adjoint()
        assert out.is_cptp() is False

