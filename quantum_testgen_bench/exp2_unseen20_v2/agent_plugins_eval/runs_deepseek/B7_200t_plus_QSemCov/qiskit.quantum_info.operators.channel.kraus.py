# === Segment 0 ===
"""Comprehensive tests for qiskit.quantum_info.operators.channel.kraus."""

import numpy as np
import pytest

from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import (
    Choi,
    DensityMatrix,
    Operator,
    Pauli,
    Statevector,
    SuperOp,
)
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

I2 = np.eye(2, dtype=complex)
X2 = np.array([[0, 1], [1, 0]], dtype=complex)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z2 = np.diag([1, -1]).astype(complex)
H2 = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def depolarizing_kraus(p=0.1):
    """Single-qubit depolarizing channel Kraus operators."""
    return Kraus([np.sqrt(1 - 3 * p / 4) * I2,
                  np.sqrt(p / 4) * X2,
                  np.sqrt(p / 4) * Y2,
                  np.sqrt(p / 4) * Z2])


def amp_damp_kraus(gamma=0.25):
    """Amplitude damping Kraus operators."""
    return Kraus([
        np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex),
        np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex),
    ])


def assert_superop_close(a, b, atol=1e-10):
    np.testing.assert_allclose(SuperOp(a).data, SuperOp(b).data, atol=atol)


# ---------------------------------------------------------------------------
# Constructor / initialization
# ---------------------------------------------------------------------------

class TestKrausInit:
    def test_single_matrix_ndarray(self):
        k = Kraus(I2)
        assert isinstance(k, Kraus)
        assert k.dim == (2, 2)
        assert k.input_dims() == (2,)
        assert k.output_dims() == (2,)
        assert isinstance(k.data, list)
        assert len(k.data) == 1
        np.testing.assert_allclose(k.data[0], I2)
        assert k.is_cptp()

    def test_single_matrix_as_nested_list(self):
        k = Kraus([[1, 0], [0, 1]])
        assert k.dim == (2, 2)
        np.testing.assert_allclose(k.data[0], I2)

    def test_list_of_kraus_operators(self):
        k = amp_damp_kraus(0.3)
        assert len(k.data) == 2
        assert k.dim == (2, 2)
        assert all(op.shape == (2, 2) for op in k.data)
        assert k.is_cptp()

    def test_three_dimensional_ndarray_is_rejected(self):
        with pytest.raises(QiskitError, match="Invalid input for Kraus channel"):
            Kraus(np.array([I2, X2]))

    def test_tuple_of_two_matrices_treated_as_single_2d_matrix(self):
        # A tuple of two 1-D arrays has shape (2, 2), so _is_matrix is True and
        # it is interpreted as one 2x2 Kraus operator (source semantics).
        k = Kraus((np.array([1, 0]), np.array([0, 1])))
        assert len(k.data) == 1
        np.testing.assert_allclose(k.data[0], I2)

    def test_tuple_pair_with_none_right(self):
        k = Kraus(([I2, X2], None))
        assert isinstance(k.data, list)
        assert len(k.data) == 2
        np.testing.assert_allclose(k.data[0], I2)
        np.testing.assert_allclose(k.data[1], X2)
        # Sum of A^dag A = 2 I, so not trace preserving
        assert not k.is_cptp()

    def test_generalized_kraus_pair(self):
        k = Kraus(([I2], [X2]))
        assert isinstance(k.data, tuple)
        assert len(k.data) == 2
        np.testing.assert_allclose(k.data[0][0], I2)
        np.testing.assert_allclose(k.data[1][0], X2)
        assert not k.is_cptp()

    def test_generalized_pair_equal_collapses_to_standard(self):
        k = Kraus(([I2], [I2]))
        assert isinstance(k.data, list)
        assert not isinstance(k.data, tuple)
        assert k.is_cptp()

    def test_generalized_pair_allclose_collapses_to_standard(self):
        k = Kraus(([I2], [I2 + 1e-13 * np.eye(2)]))
        assert isinstance(k.data, list)
        assert k.is_cptp()

    def test_generalized_pair_different_does_not_collapse(self):
        k = Kraus(([I2], [I2 + 1e-3 * I2]))
        assert isinstance(k.data, tuple)

    def test_generalized_left_none_equivalent(self):
        # data[1] is None in generalized tuple branch
        k = Kraus(([np.sqrt(0.5) * I2], None))
        assert isinstance(k.data, list)
        assert not k.is_cptp()

    def test_generalized_tuple_with_array_left(self):
        k = Kraus((np.array([I2, X2]), None))
        assert len(k.data) == 2

    def test_non_square_single_kraus(self):
        m = np.array([[1, 0, 0], [0, 1, 0]], dtype=complex)  # shape (2, 3)
        k = Kraus(m)
        # dims convention: dim = (input_dims, output_dims); rows = output
        assert k.dim == (3, 2)
        assert k.output_dims() == (2,)
        assert k.input_dims() == (3,)
        assert not k.is_cptp()

    def test_automatic_qubit_dims(self):
        k = Kraus(np.eye(4))
        assert k.dim == (4, 4)
        assert k.input_dims() == (2, 2)
        assert k.output_dims() == (2, 2)

    def test_automatic_dims_three_qubits(self):
        k = Kraus(np.eye(8))
        assert k.input_dims() == (2, 2, 2)
        assert k.output_dims() == (2, 2, 2)

    def test_explicit_dims_single_subsystem(self):
        k = Kraus(np.eye(4), input_dims=(4,), output_dims=(4,))
        assert k.input_dims() == (4,)
        assert k.output_dims() == (4,)

    def test_explicit_dims_multisubsystem(self):
        k = Kraus(np.eye(4), input_dims=(2, 2), output_dims=(2, 2))
        assert k.input_dims() == (2, 2)
        assert k.output_dims() == (2, 2)

    def test_explicit_dims_only_input(self):
        k = Kraus(np.eye(4), input_dims=(2, 2))
        assert k.input_dims() == (2, 2)
        assert k.output_dims() == (2, 2)

    def test_explicit_dims_only_output(self):
        m = np.array([[1, 0, 0], [0, 1, 0]], dtype=complex)  # 2x3 -> out 2, in 3
        k = Kraus(m, output_dims=(2,))
        assert k.output_dims() == (2,)
        assert k.input_dims() == (3,)

    def test_init_from_quantum_circuit(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        qc.s(0)
        k = Kraus(qc)
        assert k.dim == (2, 2)
        assert k.is_cptp()
        assert_superop_close(k, SuperOp(qc))

    def test_init_from_instruction(self):
        qc = QuantumCircuit(2)
        qc.cx(0, 1)
        instr = qc.to_instruction()
        k = Kraus(instr)
        assert k.dim == (4, 4)
        assert k.is_cptp()
        assert_superop_close(k, SuperOp(instr))

    def test_init_from_operator(self):
        k = Kraus(Operator(X2))
        assert k.dim == (2, 2)
        assert k.is_cptp()
        assert_superop_close(k, SuperOp(Operator(X2)))

    def test_init_from_pauli(self):
        k = Kraus(Pauli("X"))
        assert k.dim == (2, 2)
        assert k.is_cptp()
        np.testing.assert_allclose(k.to_operator().data, X2)

    def test_init_from_superop_round_trip(self):
        dep = depolarizing_kraus(0.2)
        k = Kraus(SuperOp(dep))
        assert k.is_cptp()
        assert_superop_close(k, dep)

    def test_init_from_choi_round_trip(self):
        dep = depolarizing_kraus(0.15)
        k = Kraus(Choi(dep))
        assert k.is_cptp()
        assert_superop_close(k, dep)

    def test_init_from_kraus_copy(self):
        dep = depolarizing_kraus(0.1)
        k = Kraus(dep)
        assert len(k.data) == len(dep.data)
        assert_superop_close(k, dep)

    def test_init_empty_list_raises(self):
        with pytest.raises(QiskitError, match="Invalid input for Kraus channel"):
            Kraus([])

    def test_init_empty_ndarray_raises(self):
        with pytest.raises(QiskitError, match="Invalid input for Kraus channel"):
            Kraus(np.array([]))

    def test_init_empty_tuple_of_empty_lists(self):
        # A 2x0 nested sequence has ndim == 2, so _is_matrix treats it as a
        # single (2, 0) Kraus matrix rather than raising.
        k = Kraus(([], []))
        assert k.dim == (0, 2)
        assert len(k.data) == 1
        assert k.data[0].shape == (2, 0)

    def test_init_ragged_kraus_list_shape_mismatch_raises(self):
        with pytest.raises(QiskitError, match="Kraus operators are different dimensions"):
            Kraus([I2, np.eye(3)])

    def test_init_generalized_right_dim_mismatch_raises(self):
        with pytest.raises(QiskitError, match="Kraus operators are different dimensions"):
            Kraus(([I2], (Z2, np.eye(3))))

    def test_init_generalized_right_dim_mismatch_list_raises(self):
        # List on the right triggers numpy ragged-array conversion instead
        with pytest.raises((QiskitError, ValueError)):
            Kraus(([I2], [np.eye(3)]))

    def test_init_generalized_right_second_op_mismatch_raises(self):
        # Mixed shape lists inside a tuple cause numpy ragged-array ValueError
        with pytest.raises((QiskitError, ValueError)):
            Kraus(([I2, I2], (Z2, np.eye(3))))

    def test_init_generalized_left_second_op_mismatch_raises(self):
        with pytest.raises((QiskitError, ValueError)):
            Kraus(([I2, np.eye(3)], [I2, I2]))

    @pytest.mark.parametrize("bad", [None, 1, 3.5, "abc", {"a": 1}, 1 + 2j])
    def test_init_invalid_non_array_input_raises(self, bad):
        with pytest.raises(QiskitError):
            Kraus(bad)

    def test_init_ragged_generalized_left_inhomogeneous_raises(self):
        with pytest.raises((QiskitError, ValueError)):
            Kraus(([I2, np.eye(3)], [I2, I2]))

    def test_init_generalized_right_ragged_sequence_raises(self):
        with pytest.raises((QiskitError, ValueError)):
            Kraus(([I2], [X2, np.array([1, 2])]))


class TestIsMatrixHelper:
    def test_2d_ndarray(self):
        assert _is_matrix(np.eye(2)) is True

    def test_1d_ndarray(self):
        assert _is_matrix(np.array([1, 2, 3])) is False

    def test_list_of_matrices_is_not_matrix(self):
        assert _is_matrix([I2, X2]) is False

    def test_tuple_of_matrices_is_not_matrix(self):
        assert _is_matrix((I2, X2)) is False

    def test_single_nested_list_is_matrix(self):
        assert _is_matrix([[1, 0], [0, 1]]) is True

    def test_flat_list_is_not_matrix(self):
        assert _is_matrix([1, 2, 3]) is False


# ---------------------------------------------------------------------------
# data property
# ---------------------------------------------------------------------------

class TestDataProperty:
    def test_standard_kraus_returns_list(self):
        k = amp_damp_kraus()
        d = k.data
        assert isinstance(d, list)
        assert len(d) == 2

    def test_generalized_kraus_returns_tuple(self):
        k = Kraus(([I2, X2], [X2, I2]))
        d = k.data
        assert isinstance(d, tuple)
        assert len(d) == 2
        assert len(d[0]) == 2
        assert len(d[1]) == 2

    def test_single_matrix_gives_one_element_list(self):
        d = Kraus(X2).data
        assert isinstance(d, list)
        assert len(d) == 1
        assert d[0].shape == (2, 2)


# ---------------------------------------------------------------------------
# is_cptp
# ---------------------------------------------------------------------------

class TestIsCPTP:
    def test_unitary_is_cptp(self):
        assert Kraus(H2).is_cptp()
        assert Kraus(X2).is_cptp()

    def test_depolarizing_is_cptp(self):
        assert depolarizing_kraus(0.3).is_cptp()

    def test_amplitude_damping_is_cptp(self):
        assert amp_damp_kraus(0.4).is_cptp()

    def test_scaled_kraus_not_cptp(self):
        k = Kraus([np.sqrt(0.5) * I2])
        assert not k.is_cptp()

    def test_non_square_kraus_not_cptp(self):
        m = np.array([[1, 0, 0], [0, 1, 0]], dtype=complex)
        assert not Kraus(m).is_cptp()

    def test_generalized_kraus_never_cptp(self):
        assert not Kraus(([I2], [X2])).is_cptp()

    def test_cptp_with_atol_override(self):
        k = Kraus([np.sqrt(0.5) * I2])
        assert not k.is_cptp()
        assert k.is_cptp(atol=0.6, rtol=0.6)

    def test_cptp_with_rtol_on_slightly_scaled(self):
        k = Kraus([1.0001 * I2])
        assert not k.is_cptp()
        assert k.is_cptp(rtol=1e-3, atol=1e-3)

    def test_non_trace_preserving_but_cp(self):
        # Single Kraus with A^\dagger A = 0.5 I -> CP, not TP
        k = Kraus([np.sqrt(0.5) * I2])
        assert k.is_cp()
        assert not k.is_tp()

    def test_trace_increasing_map_not_cptp(self):
        k = Kraus([np.sqrt(2.0) * I2])
        assert not k.is_cptp()


# ---------------------------------------------------------------------------
# conjugate / transpose / adjoint
# ---------------------------------------------------------------------------

class TestConjugateTransposeAdjoint:
    def test_conjugate_values(self):
        k = Kraus([1j * I2, np.array([[0, 1], [1, 0]], dtype=complex)])
        c = k.conjugate()
        assert isinstance(c, Kraus)
        np.testing.assert_allclose(c.data[0], -1j * I2)
        np.testing.assert_allclose(c.data[1], X2)

    def test_conjugate_does_not_mutate_original(self):
        k = Kraus([1j * I2])
        _ = k.conjugate()
        np.testing.assert_allclose(k.data[0], 1j * I2)

    def test_conjugate_generalized(self):
        k = Kraus(([1j * I2], [2j * X2]))
        c = k.conjugate()
        assert isinstance(c.data, tuple)
        np.testing.assert_allclose(c.data[0][0], -1j * I2)
        np.testing.assert_allclose(c.data[1][0], -2j * X2)

    def test_transpose_values(self):
        a = np.array([[1, 2], [3, 4]], dtype=complex)
        k = Kraus(a)
        t = k.transpose()
        np.testing.assert_allclose(t.data[0], a.T)
        assert t.dim == (2, 2)

    def test_transpose_does_not_mutate_original(self):
        a = np.array([[1, 2], [3, 4]], dtype=complex)
        k = Kraus(a)
        _ = k.transpose()
        np.testing.assert_allclose(k.data[0], a)

    def test_transpose_generalized(self):
        a = np.array([[1, 2], [3, 4]], dtype=complex)
        b = np.array([[0, 1], [1, 0]], dtype=complex)
        k = Kraus(([a], [b]))
        t = k.transpose()
        assert isinstance(t.data, tuple)
        np.testing.assert_allclose(t.data[0][0], a.T)
        np.testing.assert_allclose(t.data[1][0], b.T)

    def test_transpose_swaps_dims_for_non_square(self):
        m = np.array([[1, 2], [3, 4], [5, 6]], dtype=complex)  # 3x2 -> dim (2, 3)
        k = Kraus(m)
        assert k.dim == (2, 3)
        t = k.transpose()
        assert t.dim == (3, 2)
        assert t.data[0].shape == (2, 3)
        np.testing.assert_allclose(t.data[0], m.T)

    def test_adjoint_values(self):
        a = np.array([[1, 2j], [3, 4]], dtype=complex)
        k = Kraus(a)
        adj = k.adjoint()
        np.testing.assert_allclose(adj.data[0], a.conj().T)

    def test_adjoint_generalized(self):
        a = np.array([[1, 2j], [3, 4]], dtype=complex)
        b = np.array([[0, 1j], [1, 0]], dtype=complex)
        k = Kraus(([a], [b]))
        adj = k.adjoint()
        assert isinstance(adj.data, tuple)
        np.testing.assert_allclose(adj.data[0][0], a.conj().T)
        np.testing.assert_allclose(adj.data[1][0], b.conj().T)

    def test_adjoint_swaps_dims_for_non_square(self):
        m = np.array([[1, 2], [3, 4], [5, 6]], dtype=complex)  # 3x2 -> dim (2, 3)
        k = Kraus(m)
        assert k.dim == (2, 3)
        adj = k.adjoint()
        assert adj.dim == (3, 2)
        assert adj.data[0].shape == (2, 3)
        np.testing.assert_allclose(adj.data[0], m.conj().T)

    def test_adjoint_is_cptp_for_unitary(self):
        k = Kraus(H2)
        assert k.adjoint().is_cptp()
        assert_superop_close(k.adjoint(), SuperOp(Kraus(H2)).adjoint())


# ---------------------------------------------------------------------------
# compose
# ---------------------------------------------------------------------------

class TestCompose:
    def test_compose_unitary_after_depolarizing(self):
        dep = depolarizing_kraus(0.1)
        u = Kraus(X2)
        c = dep.compose(u)
        assert isinstance(c, Kraus)
        assert_superop_close(c, SuperOp(dep).compose(SuperOp(Kraus(X2))))

    def test_compose_with_numpy_input(self):
        dep = depolarizing_kraus(0.1)
        c = dep.compose(X2)
        assert isinstance(c, Kraus)
        assert_superop_close(c, SuperOp(dep).compose(SuperOp(Kraus(X2))))

    def test_compose_front(self):
        dep = depolarizing_kraus(0.1)
        u = Kraus(X2)
        c = dep.compose(u, front=True)
        assert isinstance(c, Kraus)
        assert_superop_close(c, SuperOp(dep).compose(SuperOp(Kraus(X2)), front=True))

    def test_compose_with_operator(self):
        dep = depolarizing_kraus(0.1)
        c = dep.compose(Operator(X2))
        assert_superop_close(c, SuperOp(dep).compose(SuperOp(Operator(X2))))

    def test_compose_is_cptp(self):
        c = amp_damp_kraus().compose(Kraus(H2))
        assert c.is_cptp()

    def test_compose_generalized_channels(self):
        kg = Kraus(([I2], [Z2]))
        # Compose with a distinct generalized channel so left and right remain
        # unequal (composing kg with itself yields equal products and collapses)
        other = Kraus(([I2], [X2]))
        res = kg.compose(other)
        assert isinstance(res.data, tuple)
        assert len(res.data[0]) == 1
        assert len(res.data[1]) == 1
        # compose(other) applies other first: products are other_L @ self_L
        np.testing.assert_allclose(res.data[0][0], I2)
        np.testing.assert_allclose(res.data[1][0], X2 @ Z2)

    def test_compose_generalized_self_collapses_to_standard(self):
        kg = Kraus(([I2], [Z2]))
        res = kg.compose(kg)
        # Left product I, right product Z^2 = I -> allclose -> standard list
        assert isinstance(res.data, list)
        np.testing.assert_allclose(res.data[0], I2)

    def test_compose_generalized_with_standard(self):
        kg = Kraus(([I2], [X2]))
        ks = Kraus([I2, Z2])
        res = kg.compose(ks)
        assert isinstance(res.data, tuple)
        # left: 1 * 2 = 2 pairs; right uses ka_r (1) x kb_l (2) = 2
        assert len(res.data[0]) == 2
        assert len(res.data[1]) == 2

    def test_compose_standard_with_generalized(self):
        kg = Kraus(([I2], [X2]))
        ks = Kraus([I2, Z2])
        res = ks.compose(kg)
        assert isinstance(res.data, tuple)
        # right: ka_r is None -> uses ka_l (2) x kb_r (1) = 2
        assert len(res.data[0]) == 2
        assert len(res.data[1]) == 2

    def test_compose_generalized_both_sides(self):
        k1 = Kraus(([I2, Z2], [X2, Y2]))
        k2 = Kraus(([H2], [H2]))
        res = k1.compose(k2)
        assert isinstance(res.data, tuple)
        assert len(res.data[0]) == 2
        assert len(res.data[1]) == 2

    def test_compose_with_qargs_matches_superop(self):
        k = Kraus(Z2).tensor(Kraus(X2))
        other = Kraus(H2)
        c = k.compose(other, qargs=[0])
        ref = SuperOp(k).compose(SuperOp(other), qargs=[0])
        np.testing.assert_allclose(SuperOp(c).data, ref.data)

    def test_compose_with_qargs_front_matches_superop(self):
        k = Kraus(Z2).tensor(Kraus(X2))
        other = Kraus(H2)
        c = k.compose(other, qargs=[0], front=True)
        ref = SuperOp(k).compose(SuperOp(other), qargs=[0], front=True)
        np.testing.assert_allclose(SuperOp(c).data, ref.data)

    def test_compose_2q_kraus_with_1q_operator_qargs(self):
        k = amp_damp_kraus().tensor(Kraus(X2))
        c = k.compose(Operator(Z2), qargs=[1])
        assert isinstance(c, Kraus)
        ref = SuperOp(k).compose(SuperOp(Operator(Z2)), qargs=[1])
        np.testing.assert_allclose(SuperOp(c).data, ref.data)

    def test_compose_preserves_dims(self):
        k = Kraus(Z2).tensor(Kraus(X2))
        c = k.compose(Kraus(H2), qargs=[0])
        assert c.input_dims() == (2, 2)
        assert c.output_dims() == (2, 2)

    def test_compose_dimension_mismatch_raises(self):
        k = Kraus(X2)
        with pytest.raises(QiskitError):
            k.compose(Kraus(np.eye(4)))

    def test_compose_identity_neutral(self):
        dep = depolarizing_kraus(0.2)
        identity = Kraus(I2)
        assert_superop_close(dep.compose(identity), dep)
        assert_superop_close(identity.compose(dep), dep)


# ---------------------------------------------------------------------------
# tensor / expand
# ---------------------------------------------------------------------------

class TestTensorExpand:
    def test_tensor_two_channels(self):
        dep = depolarizing_kraus(0.1)
        u = Kraus(X2)
        t = dep.tensor(u)
        assert t.dim == (4, 4)
        assert t.input_dims() == (2, 2)
        assert t.output_dims() == (2, 2)
        assert_superop_close(t, SuperOp(dep).tensor(SuperOp(Kraus(X2))))

    def test_tensor_with_numpy_input(self):
        k = Kraus(X2).tensor(Z2)
        assert k.dim == (4, 4)
        assert_superop_close(k, SuperOp(Kraus(X2)).tensor(SuperOp(Kraus(Z2))))

    def test_tensor_with_operator(self):
        k = Kraus(X2)
        t = k.tensor(Operator(Z2))
        assert t.dim == (4, 4)
        assert_superop_close(t, SuperOp(Kraus(X2)).tensor(SuperOp(Operator(Z2))))

    def test_expand_order_reversed(self):
        a = Kraus(X2)
        b = Kraus(Z2)
        e = a.expand(b)
        t = b.tensor(a)
        assert_superop_close(e, t)
        np.testing.assert_allclose(SuperOp(e).data, SuperOp(Kraus(X2)).expand(SuperOp(Kraus(Z2))).data)

    def test_expand_with_numpy_input(self):
        e = Kraus(X2).expand(Z2)
        assert e.dim == (4, 4)
        assert_superop_close(e, SuperOp(Kraus(X2)).expand(SuperOp(Kraus(Z2))))

    def test_expand_with_operator(self):
        e = Kraus(X2).expand(Operator(Z2))
        assert_superop_close(e, SuperOp(Kraus(X2)).expand(SuperOp(Operator(Z2))))

    def test_tensor_operator_counts(self):
        dep = depolarizing_kraus(0.1)  # 4 ops
        t = dep.tensor(Kraus([I2, X2]))  # 2 ops
        assert len(t.data) == 8

    def test_tensor_is_cptp(self):
        t = amp_damp_kraus().tensor(Kraus(H2))
        assert t.is_cptp()

    def test_tensor_generalized_and_standard(self):
        kg = Kraus(([I2], [X2]))
        ks = Kraus(H2)
        t = kg.tensor(ks)
        assert isinstance(t.data, tuple)
        # right uses expanded ka_r (ka_l): 1 * 1
        assert len(t.data[0]) == 1
        assert len(t.data[1]) == 1

    def test_tensor_standard_and_generalized(self):
        kg = Kraus(([I2], [X2]))
        ks = Kraus(H2)
        t = ks.tensor(kg)
        assert isinstance(t.data, tuple)
        assert len(t.data[0]) == 1
        assert len(t.data[1]) == 1

    def test_tensor_two_generalized(self):
        k1 = Kraus(([I2, Z2], [X2, Y2]))
        k2 = Kraus(([H2], [H2]))
        t = k1.tensor(k2)
        assert isinstance(t.data, tuple)
        assert len(t.data[0]) == 2
        assert len(t.data[1]) == 2

    def test_expand_generalized(self):
        kg = Kraus(([I2], [X2]))
        ks = Kraus(H2)
        e = kg.expand(ks)
        assert isinstance(e.data, tuple)

    def test_tensor_with_non_qubit_dimension(self):
        t = Kraus(X2).tensor(np.eye(3))
        assert t.dim == (6, 6)
        assert t.input_dims() == (3, 2)
        assert t.output_dims() == (3, 2)

    def test_tensor_invalid_input_raises(self):
        with pytest.raises(QiskitError):
            Kraus(X2).tensor("bad")


# ---------------------------------------------------------------------------
# arithmetic: add / sub / multiply
# ---------------------------------------------------------------------------

class TestArithmetic:
    def test_add_two_kraus(self):
        k = depolarizing_kraus(0.1)
        res = k + k
        assert isinstance(res, Kraus)
        assert res.dim == k.dim
        ref = Kraus(Choi(k)._add(k))
        np.testing.assert_allclose(SuperOp(res).data, SuperOp(ref).data)

    def test_add_with_operator(self):
        k = Kraus(X2)
        res = k + Operator(Z2)
        assert isinstance(res, Kraus)
        ref = Kraus(Choi(k)._add(Choi(Operator(Z2))))
        np.testing.assert_allclose(SuperOp(res).data, SuperOp(ref).data)

    def test_add_with_numpy_matrix(self):
        k = Kraus(X2)
        res = k + np.eye(4)  # 4x4 interpreted as single-qubit Choi matrix
        assert isinstance(res, Kraus)
        assert res.dim == (2, 2)
        assert_superop_close(res, Kraus(Choi(k)._add(Choi(np.eye(4)))))

    def test_add_different_dimensions_raises(self):
        with pytest.raises(QiskitError):
            Kraus(X2) + Kraus(np.eye(4))

    def test_sub_two_kraus(self):
        k = depolarizing_kraus(0.1)
        res = k - k
        np.testing.assert_allclose(SuperOp(res).data, np.zeros((4, 4)))

    def test_sub_with_operator(self):
        k = Kraus(X2)
        res = k - Operator(X2)
        np.testing.assert_allclose(SuperOp(res).data, np.zeros((4, 4)))

    def test_sub_with_numpy_matrix(self):
        k = Kraus(X2)
        res = k - np.eye(4)
        assert isinstance(res, Kraus)
        assert res.dim == (2, 2)
        ref = Kraus(Choi(k)._add(-Choi(np.eye(4))))
        np.testing.assert_allclose(SuperOp(res).data, SuperOp(ref).data)

    def test_sub_different_dimensions_raises(self):
        with pytest.raises(QiskitError):
            Kraus(X2) - Kraus(np.eye(4))

    def test_multiply_positive_real_scales_kraus_ops(self):
        k = Kraus([I2, X2])
        res = k * 4
        assert isinstance(res, Kraus)
        np.testing.assert_allclose(res.data[0], 2 * I2)
        np.testing.assert_allclose(res.data[1], 2 * X2)
        assert_superop_close(res, Kraus([2 * I2, 2 * X2]))

    def test_multiply_positive_float(self):
        k = Kraus([I2])
        res = k * 0.25
        np.testing.assert_allclose(res.data[0], 0.5 * I2)

    def test_multiply_zero_operator_gives_zero(self):
        k = depolarizing_kraus(0.1)
        res = k * 0
        assert isinstance(res, Kraus)
        np.testing.assert_allclose(SuperOp(res).data, np.zeros((4, 4)))

    def test_multiply_numpy_scalar(self):
        res = Kraus(X2) * np.float64(9.0)
        np.testing.assert_allclose(res.data[0], 3 * X2)

    def test_multiply_complex_number(self):
        k = Kraus([I2, X2])
        res = k * (1 + 2j)
        assert isinstance(res, Kraus)
        assert isinstance(res.data, tuple)
        expected = Choi(k)._multiply(1 + 2j)
        np.testing.assert_allclose(SuperOp(res).data, SuperOp(Kraus(expected)).data,
                                   atol=1e-8)

    def test_multiply_negative_number(self):
        k = Kraus([I2])
        res = k * (-4)
        assert isinstance(res, Kraus)
        assert isinstance(res.data, tuple)
        assert not res.is_cptp()

    def test_negation_matches_multiply_minus_one(self):
        k = depolarizing_kraus(0.1)
        np.testing.assert_allclose(SuperOp(-k).data,
                                   SuperOp(k * -1).data, atol=1e-8)

    def test_multiply_generalized_real(self):
        k = Kraus(([I2], [2 * I2]))
        res = k * 9
        assert isinstance(res.data, tuple)
        np.testing.assert_allclose(res.data[0][0], 3 * I2)
        np.testing.assert_allclose(res.data[1][0], 6 * I2)

    def test_multiply_generalized_negative(self):
        k = Kraus(([I2], [2 * I2]))
        res = k * -1
        assert isinstance(res.data, tuple)

    @pytest.mark.parametrize("bad", ["a", None, [1, 2], np.eye(2), Operator(X2)])
    def test_multiply_non_number_raises(self, bad):
        with pytest.raises(QiskitError, match="other is not a number"):
            _ = Kraus(X2) * bad

    def test_multiply_does_not_mutate_original(self):
        k = Kraus([I2])
        _ = k * 9
        np.testing.assert_allclose(k.data[0], I2)

    def test_add_does_not_mutate_original(self):
        k = depolarizing_kraus(0.1)
        original = [op.copy() for op in k.data]
        _ = k + k
        for op, orig in zip(k.data, original):
            np.testing.assert_allclose(op, orig)


# ---------------------------------------------------------------------------
# _evolve
# ---------------------------------------------------------------------------

class TestEvolve:
    def test_evolve_density_matrix(self):
        k = amp_damp_kraus(0.25)
        dm = DensityMatrix.from_label("0")
        out = k._evolve(dm)
        assert isinstance(out, DensityMatrix)
        expected = np.array([[1.0, 0.0], [0.0, 0.0]])
        np.testing.assert_allclose(out.data, expected, atol=1e-12)

    def test_evolve_statevector_returns_density_matrix(self):
        k = depolarizing_kraus(0.2)
        out = k._evolve(Statevector.from_label("0"))
        assert isinstance(out, DensityMatrix)
        expected = Kraus(Choi(k))._evolve(DensityMatrix.from_label("0"))
        np.testing.assert_allclose(out.data, expected.data, atol=1e-10)

    def test_evolve_matches_superop(self):
        k = depolarizing_kraus(0.1)
        dm = DensityMatrix(np.array([[0.7, 0.2], [0.2, 0.3]], dtype=complex))
        out = k._evolve(dm)
        ref = SuperOp(k)._evolve(dm)
        np.testing.assert_allclose(out.data, ref.data, atol=1e-10)

    def test_evolve_with_qargs(self):
        k = amp_damp_kraus(0.3)
        dm = DensityMatrix.from_label("10")
        out = k._evolve(dm, [1])
        ref = SuperOp(k)._evolve(dm, [1])
        np.testing.assert_allclose(out.data, ref.data, atol=1e-10)
        assert out.dims() == (2, 2)

    def test_evolve_two_qubit_channel_on_three_qubit_state(self):
        k = amp_damp_kraus(0.2).tensor(Kraus(X2))
        dm = DensityMatrix.from_label("000")
        out = k._evolve(dm, [0, 2])
        ref = SuperOp(k)._evolve(dm, [0, 2])
        np.testing.assert_allclose(out.data, ref.data, atol=1e-10)
        assert out.dims() == (2, 2, 2)

    def test_evolve_preserves_trace_for_density_matrix(self):
        k = depolarizing_kraus(0.15)
        dm = DensityMatrix.from_label("+")
        out = k._evolve(dm)
        assert np.isclose(np.trace(out.data), 1.0)

    def test_evolve_invalid_qargs_raises(self):
        k = Kraus(X2)
        dm = DensityMatrix.from_label("00")
        with pytest.raises(QiskitError):
            k._evolve(dm, [0, 1])


# ---------------------------------------------------------------------------
# Inherited channel / operator behavior
# ---------------------------------------------------------------------------

class TestInheritedBehavior:
    def test_is_cp_and_tp_unitary(self):
        k = Kraus(H2)
        assert k.is_cp()
        assert k.is_tp()
        assert k.is_cptp()
        assert k.is_unitary()

    def test_noisy_channel_not_unitary(self):
        k = depolarizing_kraus(0.1)
        assert k.is_cp()
        assert k.is_tp()
        assert not k.is_unitary()

    def test_to_operator_for_unitary_channel(self):
        op = Kraus(H2).to_operator()
        assert isinstance(op, Operator)
        np.testing.assert_allclose(op.data, H2)

    def test_to_operator_for_nonunitary_raises(self):
        with pytest.raises(QiskitError):
            depolarizing_kraus(0.1).to_operator()

    def test_power_matches_superop_power(self):
        k = Kraus(H2)
        p = k.power(3)
        assert isinstance(p, Kraus)
        assert_superop_close(p, SuperOp(k).power(3))

    def test_dot_matches_superop_dot(self):
        k1 = Kraus(H2)
        k2 = Kraus(X2)
        d = k1.dot(k2)
        assert isinstance(d, Kraus)
        assert_superop_close(d, SuperOp(k1).dot(SuperOp(k2)))

    def test_copy_is_independent(self):
        k = depolarizing_kraus(0.1)
        c = k.copy()
        assert isinstance(c, Kraus)
        assert c is not k
        assert_superop_close(c, k)

    def test_equality_with_same_data(self):
        k = depolarizing_kraus(0.1)
        assert k == Kraus(k.data)

    def test_repr_contains_class_name(self):
        assert "Kraus" in repr(Kraus(X2))

    def test_num_qubits(self):
        assert Kraus(X2).num_qubits == 1
        assert Kraus(np.eye(4)).num_qubits == 2


# ---------------------------------------------------------------------------
# Additional branch / invariant refinements
# ---------------------------------------------------------------------------

class TestAdditionalCoverage:
    def test_conjugate_returns_new_object(self):
        k = Kraus([I2])
        c = k.conjugate()
        assert c is not k
        assert c.data[0] is not k.data[0]

    def test_transpose_returns_new_object(self):
        k = Kraus([I2])
        t = k.transpose()
        assert t is not k
        assert t.data[0] is not k.data[0]

    def test_adjoint_returns_new_object(self):
        k = Kraus([I2])
        a = k.adjoint()
        assert a is not k
        assert a.data[0] is not k.data[0]

    def test_tensor_kron_values(self):
        t = Kraus(X2).tensor(Kraus(Z2))
        np.testing.assert_allclose(t.data[0], np.kron(X2, Z2))

    def test_expand_kron_values(self):
        e = Kraus(X2).expand(Kraus(Z2))
        np.testing.assert_allclose(e.data[0], np.kron(Z2, X2))

    def test_generalized_tensor_values(self):
        kg = Kraus(([I2], [Z2]))
        ks = Kraus([I2, X2])
        t = kg.tensor(ks)
        # left: kron(kg_l, ks_l); right expands ka_r=ka_l since kb_r None
        ops_l = t.data[0]
        ops_r = t.data[1]
        assert len(ops_l) == 2
        assert len(ops_r) == 2
        np.testing.assert_allclose(ops_l[0], np.kron(I2, I2))
        np.testing.assert_allclose(ops_l[1], np.kron(I2, X2))
        np.testing.assert_allclose(ops_r[0], np.kron(Z2, I2))
        np.testing.assert_allclose(ops_r[1], np.kron(Z2, X2))

    def test_standard_tensor_generalized_values(self):
        kg = Kraus(([I2], [Z2]))
        ks = Kraus([I2, X2])
        t = ks.tensor(kg)
        # left: kron(ks_l, kg_l); right expands kb_r=kb_l since ka_r None
        assert len(t.data[0]) == 2
        assert len(t.data[1]) == 2
        np.testing.assert_allclose(t.data[0][0], np.kron(I2, I2))
        np.testing.assert_allclose(t.data[0][1], np.kron(X2, I2))
        np.testing.assert_allclose(t.data[1][0], np.kron(I2, Z2))
        np.testing.assert_allclose(t.data[1][1], np.kron(X2, Z2))

    def test_generalized_copy_and_equality(self):
        k = Kraus(([I2, X2], [Z2, Y2]))
        c = k.copy()
        assert isinstance(c.data, tuple)
        assert c == k

    def test_generalized_data_tuple_shapes(self):
        k = Kraus(([I2, X2], [Z2, Y2]))
        left, right = k.data
        assert len(left) == 2 and len(right) == 2
        for a, b in zip(left, right):
            assert a.shape == (2, 2)
            assert b.shape == (2, 2)

    def test_generalized_evolve_uses_superop(self):
        k = Kraus(([I2], [Z2]))
        dm = DensityMatrix.from_label("0")
        out = k._evolve(dm)
        ref = SuperOp(k)._evolve(dm)
        np.testing.assert_allclose(out.data, ref.data, atol=1e-10)

    def test_circuit_with_reset_init(self):
        qc = QuantumCircuit(1)
        qc.x(0)
        qc.reset(0)
        k = Kraus(qc)
        assert k.is_cptp()
        assert_superop_close(k, SuperOp(qc))

    def test_two_qubit_circuit_init(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        k = Kraus(qc)
        assert k.dim == (4, 4)
        assert k.input_dims() == (2, 2)
        assert k.is_cptp()
        assert_superop_close(k, SuperOp(qc))

    def test_add_non_channel_invalid_shape_raises(self):
        with pytest.raises(QiskitError):
            Kraus(X2) + np.eye(3)

    def test_sub_non_channel_invalid_shape_raises(self):
        with pytest.raises(QiskitError):
            Kraus(X2) - np.eye(3)

    def test_multiply_bool_number(self):
        # bool is a Number subclass; True == 1 scales Kraus ops by 1
        res = Kraus(X2) * True
        np.testing.assert_allclose(res.data[0], X2)

    def test_rmul_scalar(self):
        res = 4 * Kraus(X2)
        assert isinstance(res, Kraus)
        np.testing.assert_allclose(res.data[0], 2 * X2)

    def test_compose_generalized_with_qargs_matches_superop(self):
        k = Kraus(Z2).tensor(Kraus(X2))
        other = Kraus(([I2], [H2]))
        c = k.compose(other, qargs=[0])
        ref = SuperOp(k).compose(SuperOp(other), qargs=[0])
        np.testing.assert_allclose(SuperOp(c).data, ref.data, atol=1e-10)

    def test_is_cptp_returns_bool(self):
        result = amp_damp_kraus().is_cptp()
        assert result is True or result is False
        assert isinstance(result, (bool, np.bool_))

    def test_identity_channel_is_unitary(self):
        k = Kraus(I2)
        assert k.is_unitary()
        assert k.is_cptp()

    def test_power_identity(self):
        dep = depolarizing_kraus(0.1)
        p = dep.power(1)
        assert_superop_close(p, dep)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Choi, DensityMatrix, Operator, Pauli, Statevector, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

def _rand_complex_matrix(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _rand_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_density(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _channel_action(kraus_ops, rho):
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def _choi_from_kraus(kraus_ops):
    """Build Choi matrix from Kraus operators (first-principles)."""
    d = kraus_ops[0].shape[0]
    choi = np.zeros((d * d, d * d), dtype=complex)
    for K in kraus_ops:
        vec = K.reshape(-1, order='F')
        choi += np.outer(vec, vec.conj())
    return choi

def test_qsc_r1_init_single_matrix_and_list_s1_1():
    U = _rand_unitary(2, seed=7)
    k1 = Kraus(U)
    assert k1._data[1] is None
    np.testing.assert_allclose(k1._data[0][0], U, rtol=1e-12, atol=1e-12)
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(0.7)]], dtype=complex)
    K1 = np.array([[0.0, np.sqrt(0.3)], [0.0, 0.0]], dtype=complex)
    k2 = Kraus([K0, K1])
    assert len(k2._data[0]) == 2
    assert k2._data[1] is None
    np.testing.assert_allclose(k2._data[0][0], K0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(k2._data[0][1], K1, rtol=1e-12, atol=1e-12)
    assert k2.is_cptp()

def test_qsc_r1_init_tuple_left_right_and_equal_collapse_s1_2():
    A = _rand_complex_matrix(2, seed=11)
    B = _rand_complex_matrix(2, seed=12)
    k = Kraus(([A], [B]))
    assert k._data[1] is not None
    np.testing.assert_allclose(k._data[0][0], A, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(k._data[1][0], B, rtol=1e-12, atol=1e-12)
    k_eq = Kraus(([A], [A]))
    assert k_eq._data[1] is None
    np.testing.assert_allclose(k_eq._data[0][0], A, rtol=1e-12, atol=1e-12)
    k_none = Kraus(([A], None))
    assert k_none._data[1] is None

def test_qsc_r1_is_matrix_helper_s1_3():
    assert _is_matrix(np.eye(2))
    assert _is_matrix([[1, 0], [0, 1]])
    assert not _is_matrix([1, 2, 3])
    assert not _is_matrix(np.zeros((2, 2, 2)))

def test_qsc_r1_is_cptp_variants_s1_4():
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(0.6)]], dtype=complex)
    K1 = np.array([[0.0, np.sqrt(0.4)], [0.0, 0.0]], dtype=complex)
    assert Kraus([K0, K1]).is_cptp()
    assert not Kraus([0.5 * K0, 0.5 * K1]).is_cptp()
    A = _rand_complex_matrix(2, seed=21)
    B = _rand_complex_matrix(2, seed=22)
    assert not Kraus(([A], [B])).is_cptp()

def test_qsc_r1_evolve_density_matrix_s1_5():
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(0.7)]], dtype=complex)
    K1 = np.array([[0.0, np.sqrt(0.3)], [0.0, 0.0]], dtype=complex)
    kraus = Kraus([K0, K1])
    rho = _rand_density(2, seed=31)
    dm = DensityMatrix(rho)
    out = kraus._evolve(dm)
    expected = _channel_action([K0, K1], rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolve_statevector_s1_6():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    K0 = np.sqrt(0.8) * np.eye(2, dtype=complex)
    K1 = np.sqrt(0.2 / 3) * np.array([[0, 1], [1, 0]], dtype=complex)
    K2 = np.sqrt(0.2 / 3) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    K3 = np.sqrt(0.2 / 3) * np.array([[1, 0], [0, -1]], dtype=complex)
    kraus = Kraus([K0, K1, K2, K3])
    sv = Statevector(psi)
    out = kraus._evolve(sv)
    rho = np.outer(psi, psi.conj())
    expected = _channel_action([K0, K1, K2, K3], rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_add_sub_channels_s1_7():
    U = _rand_unitary(2, seed=101)
    V = _rand_unitary(2, seed=102)
    kU = Kraus(U)
    kV = Kraus(V)
    added = kU + kV
    choi_expected = Choi(kU).data + Choi(kV).data
    np.testing.assert_allclose(Choi(added).data, choi_expected, rtol=1e-06, atol=1e-07)
    subbed = kU - kV
    choi_expected_sub = Choi(kU).data - Choi(kV).data
    np.testing.assert_allclose(Choi(subbed).data, choi_expected_sub, rtol=1e-06, atol=1e-07)

def test_qsc_r1_data_property_s1_8():
    A = _rand_complex_matrix(2, seed=131)
    B = _rand_complex_matrix(2, seed=132)
    k_single = Kraus([A])
    assert isinstance(k_single.data, list)
    np.testing.assert_allclose(k_single.data[0], A, rtol=1e-12, atol=1e-12)
    k_pair = Kraus(([A], [B]))
    assert isinstance(k_pair.data, tuple)
    np.testing.assert_allclose(k_pair.data[0][0], A, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(k_pair.data[1][0], B, rtol=1e-12, atol=1e-12)

def test_qsc_r1_init_from_circuit_and_operator_s1_9():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    qc.t(0)
    k = Kraus(qc)
    U = Operator(qc).data
    rho = _rand_density(2, seed=141)
    out = k._evolve(DensityMatrix(rho))
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)
    k_op = Kraus(Operator(U))
    out2 = k_op._evolve(DensityMatrix(rho))
    np.testing.assert_allclose(out2.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_init_from_choi_and_superop_s1_10():
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(0.7)]], dtype=complex)
    K1 = np.array([[0.0, np.sqrt(0.3)], [0.0, 0.0]], dtype=complex)
    kraus = Kraus([K0, K1])
    choi = Choi(kraus)
    superop = SuperOp(kraus)
    k_from_choi = Kraus(choi)
    k_from_superop = Kraus(superop)
    rho = _rand_density(2, seed=151)
    expected = _channel_action([K0, K1], rho)
    np.testing.assert_allclose(k_from_choi._evolve(DensityMatrix(rho)).data, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(k_from_superop._evolve(DensityMatrix(rho)).data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_choi_consistency_s1_11():
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(0.7)]], dtype=complex)
    K1 = np.array([[0.0, np.sqrt(0.3)], [0.0, 0.0]], dtype=complex)
    kraus = Kraus([K0, K1])
    choi = Choi(kraus).data
    expected = _choi_from_kraus([K0, K1])
    np.testing.assert_allclose(choi, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_two_qubit_asymmetric_channel_s1_12():
    U = np.eye(4, dtype=complex)
    U[2, 2] = 0.0
    U[2, 3] = np.exp(1j * 0.37)
    U[3, 2] = np.exp(1j * 0.73)
    U[3, 3] = 0.0
    assert np.allclose(U @ U.conj().T, np.eye(4))
    kraus = Kraus(U)
    rho = _rand_density(4, seed=161)
    out = kraus._evolve(DensityMatrix(rho))
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    assert not np.allclose(U, swap @ U @ swap)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Choi, DensityMatrix, Operator, Pauli, Statevector, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

def _generic_complex_matrix(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _generic_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _mixed_rho(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _channel_action_s2(kraus_ops, rho):
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def test_qsc_r2_init_tuple_left_dimension_mismatch_raises_s2_1():
    """L125: tuple input with mismatched left Kraus operator shapes raises."""
    k0 = _generic_complex_matrix(2, seed=31)
    k1 = _generic_complex_matrix(3, seed=33)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus(([k0, k1], None))

def test_qsc_r2_init_tuple_left_mismatch_with_right_present_raises_s2_2():
    """L125: mismatch in left list raises even when right list is provided."""
    k0 = _generic_complex_matrix(2, seed=35)
    k1 = _generic_complex_matrix(2, seed=37)
    k_bad = _generic_complex_matrix(3, seed=39)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus(([k0, k_bad], [k1]))

def test_qsc_r2_init_tuple_right_dimension_mismatch_raises_s2_3():
    """L134: tuple input with mismatched right Kraus operator shapes raises."""
    k0 = _generic_complex_matrix(2, seed=41)
    k1 = _generic_complex_matrix(2, seed=43)
    k_bad = _generic_complex_matrix(3, seed=45)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus(([k0], [k1, k_bad]))

def test_qsc_r2_init_list_dimension_mismatch_raises_s2_4():
    """L112: list input with mismatched Kraus operator shapes raises."""
    k0 = _generic_complex_matrix(2, seed=47)
    k_bad = _generic_complex_matrix(3, seed=49)
    with pytest.raises(QiskitError, match='different dimensions'):
        Kraus([k0, k_bad])

def test_qsc_r2_init_invalid_input_raises_s2_5():
    """L138: invalid input type raises QiskitError."""
    with pytest.raises(QiskitError, match='Invalid input'):
        Kraus('not a valid kraus input')

def test_qsc_r2_init_tuple_equal_left_right_collapses_to_none_s2_6():
    """L158-160: when left and right Kraus lists are equal, right collapses to None."""
    k0 = _generic_complex_matrix(2, seed=51)
    k1 = _generic_complex_matrix(2, seed=53)
    chan = Kraus(([k0, k1], [k0.copy(), k1.copy()]))
    assert chan._data[1] is None
    assert isinstance(chan.data, list)
    np.testing.assert_allclose(chan.data[0], k0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(chan.data[1], k1, rtol=1e-06, atol=1e-07)

def test_qsc_r2_init_tuple_distinct_left_right_preserved_s2_7():
    """L163: distinct left/right Kraus lists are preserved as a tuple."""
    kl = _generic_complex_matrix(2, seed=55)
    kr = _generic_complex_matrix(2, seed=57)
    chan = Kraus(([kl], [kr]))
    assert chan._data[1] is not None
    assert isinstance(chan.data, tuple)
    np.testing.assert_allclose(chan.data[0][0], kl, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(chan.data[1][0], kr, rtol=1e-06, atol=1e-07)

def test_qsc_r2_is_cptp_true_and_false_s2_8():
    """is_cptp: valid CPTP channel True; non-trace-preserving False."""
    U = _generic_unitary(2, seed=61)
    chan_ok = Kraus([U])
    assert chan_ok.is_cptp()
    chan_bad = Kraus([0.5 * U])
    assert not chan_bad.is_cptp()
    kl = _generic_complex_matrix(2, seed=63)
    kr = _generic_complex_matrix(2, seed=65)
    chan_two_sided = Kraus(([kl], [kr]))
    assert not chan_two_sided.is_cptp()

def test_qsc_r2_evolve_matches_explicit_kraus_action_s2_9():
    """_evolve on a mixed state matches explicit sum K rho K^dagger."""
    rng = np.random.default_rng(67)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    U = _generic_unitary(2, seed=69)
    chan = Kraus([U])
    dm = DensityMatrix(rho)
    out = chan._evolve(dm)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multiply_negative_scalar_uses_choi_s2_10():
    """_multiply with negative scalar routes through Choi and preserves sign."""
    U = _generic_unitary(2, seed=81)
    chan = Kraus([U])
    scaled = chan._multiply(-1.0)
    np.testing.assert_allclose(Choi(scaled).data, Choi(chan)._multiply(-1.0).data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_multiply_non_number_raises_s2_11():
    """_multiply with non-number raises QiskitError."""
    U = _generic_unitary(2, seed=83)
    chan = Kraus([U])
    with pytest.raises(QiskitError, match='other is not a number'):
        chan._multiply('not a number')

def test_qsc_r2_add_and_sub_channels_s2_12():
    """__add__/__sub__ produce channels whose Choi matches Choi arithmetic."""
    U1 = _generic_unitary(2, seed=85)
    U2 = _generic_unitary(2, seed=87)
    c1 = Kraus([U1])
    c2 = Kraus([U2])
    added = c1 + c2
    np.testing.assert_allclose(Choi(added).data, Choi(c1).data + Choi(c2).data, rtol=1e-06, atol=1e-07)
    subbed = c1 - c2
    np.testing.assert_allclose(Choi(subbed).data, Choi(c1).data - Choi(c2).data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_is_matrix_helper_s2_13():
    """_is_matrix distinguishes 2D arrays from nested lists/tuples."""
    assert _is_matrix(np.eye(2))
    assert _is_matrix([[1, 0], [0, 1]])
    assert not _is_matrix([np.eye(2), np.eye(2)])
    assert not _is_matrix((np.eye(2), np.eye(2)))

def test_qsc_r2_choi_roundtrip_consistency_s2_14():
    """Kraus -> Choi -> Kraus preserves channel action on a mixed state."""
    U = _generic_unitary(2, seed=93)
    chan = Kraus([U])
    choi = Choi(chan)
    back = Kraus(choi)
    rho = _mixed_rho(2, seed=95)
    out1 = _channel_action_s2(chan.data, rho)
    out2 = _channel_action_s2(back.data, rho)
    np.testing.assert_allclose(out1, out2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_superop_roundtrip_consistency_s2_15():
    """Kraus -> SuperOp -> Kraus preserves channel action on a mixed state."""
    U = _generic_unitary(2, seed=97)
    chan = Kraus([U])
    so = SuperOp(chan)
    back = Kraus(so)
    rho = _mixed_rho(2, seed=99)
    out1 = _channel_action_s2(chan.data, rho)
    out2 = _channel_action_s2(back.data, rho)
    np.testing.assert_allclose(out1, out2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_compose_with_qargs_uses_superop_s2_16():
    """compose with qargs routes through SuperOp and matches explicit action."""
    U1 = _generic_unitary(2, seed=101)
    U2 = _generic_unitary(2, seed=103)
    c1 = Kraus([U1])
    c2 = Kraus([U2])
    composed = c1.compose(c2, qargs=[0])
    expected = SuperOp(c1).compose(SuperOp(c2), qargs=[0])
    np.testing.assert_allclose(Choi(composed).data, Choi(expected).data, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Choi, DensityMatrix, Operator, Pauli, Statevector, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

def _generic_complex_matrix_s3(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _generic_unitary_s3(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _mixed_rho_s3(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _channel_action_s3(kraus_ops, rho):
    return sum((K @ rho @ K.conj().T for K in kraus_ops))

def _choi_of_kraus_list(kraus_ops, d):
    """Build the Choi matrix of a channel given by a list of Kraus operators."""
    choi = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            eij = np.zeros((d, d), dtype=complex)
            eij[i, j] = 1.0
            out = _channel_action_s3(kraus_ops, eij)
            choi += np.kron(eij, out)
    return choi

def test_qsc_r2_evolve_on_statevector_superposition_s3_1():
    """_evolve on a complex superposition statevector matches explicit action."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    U = _generic_unitary_s3(2, seed=105)
    chan = Kraus([U])
    sv = Statevector(psi)
    out = chan._evolve(sv)
    expected = U @ psi
    out_arr = np.asarray(out.data if hasattr(out, 'data') else out)
    if out_arr.shape == (2,):
        out_arr = np.outer(out_arr, np.conj(out_arr))
    expected_proj = np.outer(expected, np.conj(expected))
    np.testing.assert_allclose(out_arr, expected_proj, rtol=1e-06, atol=1e-07)

def test_qsc_r2_tensor_and_expand_kron_order_s3_2():
    """tensor/expand: Kraus tensor matches explicit Kronecker product."""
    U1 = _generic_unitary_s3(2, seed=75)
    U2 = _generic_unitary_s3(2, seed=77)
    c1 = Kraus([U1])
    c2 = Kraus([U2])
    t = c1.tensor(c2)
    np.testing.assert_allclose(Choi(t).data, Choi(Kraus([np.kron(U1, U2)])).data, rtol=1e-06, atol=1e-07)
    e = c1.expand(c2)
    np.testing.assert_allclose(Choi(e).data, Choi(Kraus([np.kron(U2, U1)])).data, rtol=1e-06, atol=1e-07)
