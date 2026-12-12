from __future__ import annotations

# === Segment 0 ===
"""Comprehensive, deterministic pytest suite for
``qiskit.quantum_info.operators.channel.kraus``.

The tests exercise construction paths, the ``data`` property, ``is_cptp``,
the BaseOperator methods (conjugate/transpose/adjoint), channel composition
and tensor products, arithmetic operations and the module level helper
``_is_matrix``.  All randomness is seeded so the suite is deterministic.
"""


import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit.instruction import Instruction
from qiskit.circuit.library import HGate, XGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import DensityMatrix, Operator, Statevector
from qiskit.quantum_info.operators.channel import Choi, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

# ---------------------------------------------------------------------------
# Test fixtures / helpers
# ---------------------------------------------------------------------------

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)

# Amplitude damping Kraus operators for gamma = 0.3
GAMMA = 0.3
A0 = np.array([[1, 0], [0, np.sqrt(1 - GAMMA)]], dtype=complex)
A1 = np.array([[0, np.sqrt(GAMMA)], [0, 0]], dtype=complex)

# A generalized (non-CPTP) Kraus pair
GA = np.array([[1, 0], [0, 0]], dtype=complex)
GB = np.array([[0, 0], [0, 1]], dtype=complex)


def choi_of(channel):
    """Return the Choi matrix of ``channel`` as a numpy array."""
    return np.asarray(Choi(channel))


def assert_choi_close(channel, expected, atol=1e-8):
    assert np.allclose(choi_of(channel), expected, atol=atol)


def reference_compose(self_kraus, other_kraus, front=False):
    """Reference generalized Kraus composition used to validate ``compose``."""
    if front:
        ka_l, ka_r = self_kraus._data
        kb_l, kb_r = other_kraus._data
    else:
        ka_l, ka_r = other_kraus._data
        kb_l, kb_r = self_kraus._data

    kab_l = [np.dot(a, b) for a in ka_l for b in kb_l]
    if ka_r is None and kb_r is None:
        kab_r = None
    elif ka_r is None:
        kab_r = [np.dot(a, b) for a in ka_l for b in kb_r]
    elif kb_r is None:
        kab_r = [np.dot(a, b) for a in ka_r for b in kb_l]
    else:
        kab_r = [np.dot(a, b) for a in ka_r for b in kb_r]
    return kab_l, kab_r


def reference_tensor(a, b):
    """Reference generalized Kraus tensor product used to validate ``tensor``."""
    ka_l, ka_r = a._data
    kb_l, kb_r = b._data
    kab_l = [np.kron(ka, kb) for ka in ka_l for kb in kb_l]
    if ka_r is None and kb_r is None:
        kab_r = None
    else:
        if ka_r is None:
            ka_r = ka_l
        if kb_r is None:
            kb_r = kb_l
        kab_r = [np.kron(ka, kb) for ka in ka_r for kb in kb_r]
    return kab_l, kab_r


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestInit:
    def test_single_matrix_ndarray(self):
        kraus = Kraus(X)
        assert isinstance(kraus.data, list)
        assert len(kraus.data) == 1
        assert np.allclose(kraus.data[0], X)
        assert kraus.input_dims() == (2,)
        assert kraus.output_dims() == (2,)
        assert kraus.is_cptp()

    def test_single_matrix_nested_list(self):
        kraus = Kraus([[0, 1], [1, 0]])
        assert len(kraus.data) == 1
        assert np.allclose(kraus.data[0], X)
        assert kraus.is_cptp()

    def test_list_of_one_matrix(self):
        kraus = Kraus([X])
        assert len(kraus.data) == 1
        assert np.allclose(kraus.data[0], X)
        assert kraus.is_cptp()

    def test_list_of_multiple_matrices(self):
        kraus = Kraus([A0, A1])
        assert len(kraus.data) == 2
        assert np.allclose(kraus.data[0], A0)
        assert np.allclose(kraus.data[1], A1)
        assert kraus.is_cptp()

    def test_list_elements_cast_to_complex(self):
        kraus = Kraus([[[1, 0], [0, 1]], [[0, 1], [1, 0]]])
        assert kraus.data[0].dtype == complex
        assert kraus.data[1].dtype == complex

    def test_generalized_tuple(self):
        kraus = Kraus(([GA], [GB]))
        assert isinstance(kraus.data, tuple)
        assert len(kraus.data) == 2
        assert np.allclose(kraus.data[0][0], GA)
        assert np.allclose(kraus.data[1][0], GB)
        assert not kraus.is_cptp()

    def test_tuple_with_none_right(self):
        kraus = Kraus(([X / np.sqrt(2), Z / np.sqrt(2)], None))
        assert isinstance(kraus.data, list)
        assert len(kraus.data) == 2
        assert kraus.is_cptp()

    def test_tuple_with_un_normalized_none_right(self):
        kraus = Kraus(([X, Z], None))
        assert isinstance(kraus.data, list)
        assert len(kraus.data) == 2
        assert not kraus.is_cptp()

    def test_tuple_equal_sides_collapses_to_standard(self):
        kraus = Kraus(([X], [X]))
        assert isinstance(kraus.data, list)
        assert len(kraus.data) == 1
        assert kraus.is_cptp()

    def test_tuple_allclose_sides_collapses_to_standard(self):
        # ``np.allclose`` (not exact equality) triggers the collapse.
        kraus = Kraus(([X], [X + 1e-12]))
        assert isinstance(kraus.data, list)
        assert kraus.is_cptp()

    def test_single_4x4_matrix_is_two_qubit(self):
        kraus = Kraus(np.eye(4, dtype=complex))
        assert kraus.input_dims() == (2, 2)
        assert kraus.output_dims() == (2, 2)
        assert kraus.dim == (4, 4)
        assert kraus.num_qubits == 2

    def test_qutrit_matrix_gets_single_subsystem(self):
        kraus = Kraus([np.eye(3, dtype=complex)])
        assert kraus.input_dims() == (3,)
        assert kraus.output_dims() == (3,)
        assert kraus.dim == (3, 3)
        assert kraus.is_cptp()

    def test_non_square_matrix_dimensions(self):
        matrix = np.arange(6, dtype=complex).reshape(2, 3)
        kraus = Kraus([matrix])
        # input dim comes from the columns, output dim from the rows
        assert kraus.input_dims() == (3,)
        assert kraus.output_dims() == (2,)
        assert kraus.dim == (3, 2)

    def test_explicit_dimensions(self):
        kraus = Kraus([np.eye(4, dtype=complex)], input_dims=(2, 2), output_dims=(2, 2))
        assert kraus.input_dims() == (2, 2)
        assert kraus.output_dims() == (2, 2)
        assert kraus.is_cptp()

    def test_explicit_dimensions_mismatch_raises(self):
        with pytest.raises(QiskitError):
            Kraus([np.eye(2, dtype=complex)], input_dims=(3,))

    def test_init_from_quantum_circuit(self):
        circuit = QuantumCircuit(1)
        circuit.x(0)
        kraus = Kraus(circuit)
        assert isinstance(kraus, Kraus)
        assert kraus.input_dims() == (2,)
        assert kraus.output_dims() == (2,)
        assert kraus.is_cptp()

    def test_init_from_instruction(self):
        kraus = Kraus(XGate())
        assert isinstance(kraus, Kraus)
        assert kraus.is_cptp()
        assert_choi_close(kraus, choi_of(Kraus(Operator(XGate()))))

    def test_init_from_base_instruction(self):
        definition = QuantumCircuit(1)
        definition.x(0)
        instruction = Instruction("custom", 1, 0, [])
        instruction.definition = definition
        kraus = Kraus(instruction)
        assert isinstance(kraus, Kraus)
        assert kraus.is_cptp()

    def test_init_from_operator(self):
        kraus = Kraus(Operator(X))
        assert len(kraus.data) == 1
        assert np.allclose(kraus.data[0], X)
        assert kraus.is_cptp()

    def test_init_from_choi(self):
        reference = Kraus([A0, A1])
        kraus = Kraus(Choi(reference))
        assert kraus.is_cptp()
        assert_choi_close(kraus, choi_of(reference))

    def test_init_from_superop(self):
        reference = Kraus([X])
        kraus = Kraus(SuperOp(reference))
        assert kraus.is_cptp()
        assert_choi_close(kraus, choi_of(reference))

    def test_init_from_kraus(self):
        reference = Kraus([A0, A1])
        kraus = Kraus(reference)
        assert_choi_close(kraus, choi_of(reference))
        assert kraus.is_cptp()

    def test_init_from_generalized_kraus_roundtrip(self):
        reference = Kraus(([GA], [GB]))
        kraus = Kraus(Choi(reference))
        assert isinstance(kraus.data, tuple)
        assert_choi_close(kraus, choi_of(reference))

    @pytest.mark.parametrize("bad", [[], (), ([], None)])
    def test_empty_inputs_raise(self, bad):
        with pytest.raises(QiskitError):
            Kraus(bad)

    @pytest.mark.parametrize("bad", [None, 0.5, "not-a-channel", object()])
    def test_invalid_scalar_and_object_inputs_raise(self, bad):
        with pytest.raises(QiskitError):
            Kraus(bad)

    def test_three_dimensional_ndarray_raises(self):
        with pytest.raises(QiskitError):
            Kraus(np.array([X, Z]))

    def test_mismatched_list_dimensions_raise(self):
        with pytest.raises(QiskitError, match="different dimensions"):
            Kraus([I2, np.eye(3, dtype=complex)])

    def test_mismatched_tuple_right_dimensions_raise(self):
        with pytest.raises((QiskitError, ValueError)):
            Kraus(([I2], [np.eye(3, dtype=complex)]))

    def test_copy_is_a_new_channel_object(self):
        original = Kraus([X])
        copied = Kraus(original)
        assert copied is not original
        assert np.allclose(copied.data[0], original.data[0])
        # Operations on the copy must not change the original.
        copied.conjugate()
        assert np.allclose(original.data[0], X)


# ---------------------------------------------------------------------------
# The ``data`` property
# ---------------------------------------------------------------------------


class TestDataProperty:
    def test_standard_returns_list(self):
        assert isinstance(Kraus([X]).data, list)

    def test_generalized_returns_tuple(self):
        data = Kraus(([GA], [GB])).data
        assert isinstance(data, tuple)
        assert len(data) == 2

    def test_standard_list_contains_all_operators(self):
        data = Kraus([A0, A1]).data
        assert len(data) == 2
        assert np.allclose(data[0], A0)
        assert np.allclose(data[1], A1)

    def test_returns_internal_data(self):
        kraus = Kraus([X])
        assert kraus.data is kraus._data[0]


# ---------------------------------------------------------------------------
# is_cptp
# ---------------------------------------------------------------------------


class TestIsCptp:
    @pytest.mark.parametrize("unitary", [X, Y, Z, H, I2])
    def test_unitary_channels_are_cptp(self, unitary):
        assert Kraus([unitary]).is_cptp()

    def test_amplitude_damping_is_cptp(self):
        assert Kraus([A0, A1]).is_cptp()

    def test_non_trace_preserving_is_not_cptp(self):
        assert not Kraus([np.diag([1, 0]).astype(complex)]).is_cptp()

    def test_zero_channel_is_not_cptp(self):
        assert not Kraus([np.zeros((2, 2), dtype=complex)]).is_cptp()

    def test_generalized_channel_is_never_cptp(self):
        # Even a generalized channel whose two sides are equal-ish is reported
        # False whenever an explicit right-hand set is stored.
        kraus = Kraus(([X], [X / 2]))
        assert kraus.data[1] is not None
        assert not kraus.is_cptp()

    def test_tolerance_parameters(self):
        kraus = Kraus([X * (1 - 1e-3)])
        assert not kraus.is_cptp()
        assert kraus.is_cptp(atol=1e-1, rtol=1e-1)

    def test_explicit_atol_only(self):
        kraus = Kraus([X * 0.999])
        assert not kraus.is_cptp()
        assert kraus.is_cptp(atol=1e-2)

    def test_is_cp_and_is_tp_consistency(self):
        kraus = Kraus([A0, A1])
        assert kraus.is_cp()
        assert kraus.is_tp()
        assert kraus.is_cptp()

    def test_non_cp_channel(self):
        assert not Kraus(([GA], [GB])).is_cp()


# ---------------------------------------------------------------------------
# BaseOperator methods: conjugate / transpose / adjoint
# ---------------------------------------------------------------------------


class TestConjugateTransposeAdjoint:
    def test_conjugate_values(self):
        matrix = np.array([[1, 2j], [0, 1]], dtype=complex)
        result = Kraus([matrix]).conjugate()
        assert np.allclose(result.data[0], np.conj(matrix))
        assert np.allclose(result.data[0], [[1, -2j], [0, 1]])

    def test_conjugate_returns_new_object(self):
        kraus = Kraus([X])
        result = kraus.conjugate()
        assert result is not kraus
        assert np.allclose(kraus.data[0], X)

    def test_conjugate_generalized_handles_both_sides(self):
        result = Kraus(([GA * 1j], [GB * 1j])).conjugate()
        assert isinstance(result.data, tuple)
        assert np.allclose(result.data[0][0], np.conj(GA * 1j))
        assert np.allclose(result.data[1][0], np.conj(GB * 1j))

    def test_transpose_values(self):
        matrix = np.array([[1, 2j], [0, 1]], dtype=complex)
        result = Kraus([matrix]).transpose()
        assert np.allclose(result.data[0], [[1, 0], [2j, 1]])

    def test_transpose_swaps_dimensions(self):
        matrix = np.arange(6, dtype=complex).reshape(2, 3)
        kraus = Kraus([matrix])
        result = kraus.transpose()
        assert result.output_dims() == kraus.input_dims()
        assert result.input_dims() == kraus.output_dims()
        assert np.allclose(result.data[0], matrix.T)

    def test_transpose_generalized_handles_both_sides(self):
        result = Kraus(([GA], [GB])).transpose()
        assert isinstance(result.data, tuple)
        assert np.allclose(result.data[0][0], GA.T)
        assert np.allclose(result.data[1][0], GB.T)

    def test_adjoint_values(self):
        matrix = np.array([[1, 2j], [0, 1]], dtype=complex)
        result = Kraus([matrix]).adjoint()
        assert np.allclose(result.data[0], np.conj(matrix).T)
        assert np.allclose(result.data[0], [[1, 0], [-2j, 1]])

    def test_adjoint_swaps_dimensions(self):
        matrix = np.arange(6, dtype=complex).reshape(2, 3)
        kraus = Kraus([matrix])
        result = kraus.adjoint()
        assert result.output_dims() == kraus.input_dims()
        assert result.input_dims() == kraus.output_dims()

    def test_adjoint_is_involution(self):
        kraus = Kraus([A0, A1])
        twice = kraus.adjoint().adjoint()
        for left, right in zip(twice.data, kraus.data):
            assert np.allclose(left, right)

    def test_adjoint_generalized_handles_both_sides(self):
        result = Kraus(([GA], [GB])).adjoint()
        assert np.allclose(result.data[0][0], np.conj(GA).T)
        assert np.allclose(result.data[1][0], np.conj(GB).T)

    def test_operations_do_not_mutate_original(self):
        kraus = Kraus([A0, A1])
        kraus.conjugate()
        kraus.transpose()
        kraus.adjoint()
        assert np.allclose(kraus.data[0], A0)
        assert np.allclose(kraus.data[1], A1)


# ---------------------------------------------------------------------------
# compose
# ---------------------------------------------------------------------------


class TestCompose:
    def test_compose_values(self):
        # kraus.compose(other) -> other followed by kraus (matrix product ka @ kb)
        result = Kraus([X]).compose(Kraus([Z]))
        assert isinstance(result, Kraus)
        assert np.allclose(result.data[0], Z @ X)

    def test_compose_matches_choi_composition(self):
        a = Kraus([A0, A1])
        b = Kraus([X])
        result = a.compose(b)
        expected = Choi(a).compose(Choi(b))
        assert_choi_close(result, np.asarray(expected))

    def test_compose_with_non_kraus(self):
        result = Kraus([X]).compose(Operator(Z))
        assert isinstance(result, Kraus)
        assert np.allclose(result.data[0], Z @ X)

    def test_compose_front(self):
        result = Kraus([X]).compose(Kraus([Z]), front=True)
        assert np.allclose(result.data[0], X @ Z)

    def test_compose_shapes(self):
        a = Kraus([np.eye(4, dtype=complex)])
        b = Kraus([np.eye(4, dtype=complex)])
        result = a.compose(b)
        assert result.input_dims() == (2, 2)
        assert result.output_dims() == (2, 2)
        assert len(result.data) == 1

    def test_compose_single_element_amplitude_damping(self):
        # composing with a single-operator unitary keeps one Kraus operator
        result = Kraus([A0, A1]).compose(Kraus([X]))
        assert len(result.data) == 2

    @pytest.mark.parametrize("front", [False, True])
    @pytest.mark.parametrize(
        "self_data,other_data",
        [
            (([X], None), ([Z], None)),
            (([X], None), ([GA], [GB])),
            (([GA], [GB]), ([X], None)),
            (([GA], [GB]), ([GA], [GB])),
        ],
    )
    def test_compose_generalized_branches(self, self_data, other_data, front):
        self_kraus = Kraus(self_data)
        other_kraus = Kraus(other_data)
        result = self_kraus.compose(other_kraus, front=front)
        exp_l, exp_r = reference_compose(self_kraus, other_kraus, front=front)
        if exp_r is None:
            assert isinstance(result.data, list)
            actual_l, actual_r = result.data, None
        else:
            assert isinstance(result.data, tuple)
            actual_l, actual_r = result.data
        assert len(actual_l) == len(exp_l)
        for got, want in zip(actual_l, exp_l):
            assert np.allclose(got, want)
        if exp_r is None:
            assert actual_r is None
        else:
            assert len(actual_r) == len(exp_r)
            for got, want in zip(actual_r, exp_r):
                assert np.allclose(got, want)

    def test_compose_qargs_matches_superop(self):
        a = Kraus([np.eye(4, dtype=complex)])
        b = Kraus([X])
        result = a.compose(b, qargs=[0])
        assert isinstance(result, Kraus)
        expected = SuperOp(a).compose(b, qargs=[0])
        assert np.allclose(np.asarray(SuperOp(result)), np.asarray(expected))

    def test_compose_qargs_from_other_attribute(self):
        # ``other`` without a ``qargs`` attribute exercises the getattr default.
        result = Kraus([X]).compose(Kraus([Z]))
        assert isinstance(result, Kraus)
        assert np.allclose(result.data[0], Z @ X)


# ---------------------------------------------------------------------------
# tensor / expand
# ---------------------------------------------------------------------------


class TestTensorExpand:
    def test_tensor_values(self):
        result = Kraus([X]).tensor(Kraus([Z]))
        assert isinstance(result, Kraus)
        assert np.allclose(result.data[0], np.kron(X, Z))

    def test_tensor_dimensions(self):
        result = Kraus([X]).tensor(Kraus([Z]))
        assert result.input_dims() == (2, 2)
        assert result.output_dims() == (2, 2)

    def test_expand_order(self):
        result = Kraus([X]).expand(Kraus([Z]))
        assert np.allclose(result.data[0], np.kron(Z, X))
        assert result.input_dims() == (2, 2)

    def test_expand_reverses_tensor(self):
        a = Kraus([X])
        b = Kraus([Z])
        assert np.allclose(a.expand(b).data[0], b.tensor(a).data[0])

    def test_tensor_with_non_kraus(self):
        result = Kraus([X]).tensor(Operator(Z))
        assert isinstance(result, Kraus)
        assert np.allclose(result.data[0], np.kron(X, Z))

    def test_tensor_matches_superop(self):
        a = Kraus([A0, A1])
        b = Kraus([X])
        result = a.tensor(b)
        assert np.allclose(np.asarray(SuperOp(result)), np.asarray(SuperOp(a).tensor(SuperOp(b))))

    @pytest.mark.parametrize(
        "a_data,b_data",
        [
            (([X], None), ([Z], None)),
            (([X], None), ([GA], [GB])),
            (([GA], [GB]), ([X], None)),
            (([GA], [GB]), ([GA], [GB])),
        ],
    )
    def test_tensor_generalized_branches(self, a_data, b_data):
        a = Kraus(a_data)
        b = Kraus(b_data)
        result = a.tensor(b)
        exp_l, exp_r = reference_tensor(a, b)
        if exp_r is None:
            assert isinstance(result.data, list)
            actual_l, actual_r = result.data, None
        else:
            assert isinstance(result.data, tuple)
            actual_l, actual_r = result.data
        for got, want in zip(actual_l, exp_l):
            assert np.allclose(got, want)
        if exp_r is None:
            assert actual_r is None
        else:
            for got, want in zip(actual_r, exp_r):
                assert np.allclose(got, want)

    def test_expand_generalized(self):
        a = Kraus(([GA], [GB]))
        b = Kraus([X])
        result = a.expand(b)
        assert isinstance(result.data, tuple)
        _, exp_r = reference_tensor(b, a)
        for got, want in zip(result.data[1], exp_r):
            assert np.allclose(got, want)


# ---------------------------------------------------------------------------
# arithmetic
# ---------------------------------------------------------------------------


class TestArithmetic:
    def test_add_matches_choi(self):
        a = Kraus([X])
        b = Kraus([Z])
        result = a + b
        assert isinstance(result, Kraus)
        assert_choi_close(result, choi_of(a) + choi_of(b))

    def test_sub_matches_choi(self):
        a = Kraus([X])
        b = Kraus([Z])
        result = a - b
        assert isinstance(result, Kraus)
        assert_choi_close(result, choi_of(a) - choi_of(b))

    def test_add_with_operator(self):
        result = Kraus([X]) + Operator(Z)
        expected = Kraus([X]) + Kraus(Operator(Z))
        assert_choi_close(result, choi_of(expected))

    def test_sub_with_operator(self):
        result = Kraus([X]) - Operator(Z)
        expected = Kraus([X]) - Kraus(Operator(Z))
        assert_choi_close(result, choi_of(expected))

    def test_add_with_raw_matrix_raises_shape_error(self):
        # A raw 2x2 matrix is interpreted as a Choi matrix and has a
        # different OpShape than the 1-qubit Kraus channel.
        with pytest.raises(QiskitError):
            Kraus([X]) + X

    def test_multiply_positive_real_scales_operators(self):
        result = Kraus([X]) * 4
        assert isinstance(result.data, list)
        assert np.allclose(result.data[0], 2 * X)

    def test_multiply_by_one_is_unchanged(self):
        result = Kraus([A0, A1]) * 1
        assert np.allclose(result.data[0], A0)
        assert np.allclose(result.data[1], A1)

    def test_multiply_zero(self):
        result = Kraus([X]) * 0
        assert np.allclose(result.data[0], np.zeros((2, 2), dtype=complex))

    def test_multiply_negative_matches_choi(self):
        a = Kraus([X])
        result = a * -1
        assert isinstance(result, Kraus)
        assert_choi_close(result, -1 * choi_of(a))

    def test_multiply_complex_matches_choi(self):
        a = Kraus([X])
        result = a * 1j
        assert isinstance(result, Kraus)
        assert_choi_close(result, 1j * choi_of(a))

    def test_multiply_generalized_positive_real(self):
        result = Kraus(([GA], [GB])) * 4
        assert isinstance(result.data, tuple)
        assert np.allclose(result.data[0][0], 2 * GA)
        assert np.allclose(result.data[1][0], 2 * GB)

    def test_multiply_generalized_complex_matches_choi(self):
        a = Kraus(([GA], [GB]))
        result = a * 1j
        assert_choi_close(result, 1j * choi_of(a))

    @pytest.mark.parametrize("bad", ["1", None, [1], object()])
    def test_multiply_non_number_raises(self, bad):
        with pytest.raises(QiskitError, match="other is not a number"):
            Kraus([X]) * bad

    def test_multiply_returns_new_object(self):
        a = Kraus([X])
        result = a * 3
        assert result is not a
        assert np.allclose(a.data[0], X)


# ---------------------------------------------------------------------------
# evolution, conversion, misc BaseOperator behaviour
# ---------------------------------------------------------------------------


class TestEvolutionAndConversion:
    def test_evolve_density_matrix(self):
        kraus = Kraus([X])
        state = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
        result = kraus._evolve(state)
        assert np.allclose(result.data, [[0, 0], [0, 1]])

    def test_evolve_statevector_matches_density_matrix(self):
        kraus = Kraus([H])
        state = Statevector([1, 0])
        result = kraus._evolve(state)
        # |+><+| for H|0>
        expected = DensityMatrix(np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
        assert np.allclose(result.data, expected.data)

    def test_evolve_amplitude_damping(self):
        kraus = Kraus([A0, A1])
        state = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
        result = kraus._evolve(state)
        expected = np.array([[GAMMA, 0], [0, 1 - GAMMA]], dtype=complex)
        assert np.allclose(result.data, expected)

    def test_to_operator_unitary(self):
        result = Kraus([X]).to_operator()
        assert np.allclose(np.asarray(result), X)

    def test_unitary_channel_is_unitary(self):
        assert Kraus([H]).is_unitary()
        assert not Kraus([A0, A1]).is_unitary()

    def test_channel_representation_roundtrip(self):
        reference = Kraus([A0, A1])
        assert_choi_close(Kraus(Choi(reference)), choi_of(reference))
        assert_choi_close(Kraus(SuperOp(reference)), choi_of(reference))

    def test_random_unitary_channel_is_cptp(self):
        rng = np.random.default_rng(1234)
        matrix = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        unitary, _ = np.linalg.qr(matrix)
        kraus = Kraus([unitary])
        assert kraus.is_cptp()
        assert kraus.is_unitary()


# ---------------------------------------------------------------------------
# module level helper ``_is_matrix``
# ---------------------------------------------------------------------------


class TestIsMatrix:
    @pytest.mark.parametrize(
        "data,expected",
        [
            (X, True),
            ([[1, 0], [0, 1]], True),
            (np.eye(3), True),
            (np.array([X, X]), False),
            ([X, X], False),
            ([1, 2], False),
            (5, False),
            ("abc", False),
            (np.zeros((2, 2, 2)), False),
        ],
    )
    def test_is_matrix(self, data, expected):
        assert _is_matrix(data) is expected

    def test_is_matrix_does_not_mutate(self):
        data = np.eye(2)
        _is_matrix(data)
        assert np.allclose(data, np.eye(2))


# ---------------------------------------------------------------------------
# Refinement pass: extra edge cases and stronger invariants
# ---------------------------------------------------------------------------


class TestInitRefinements:
    def test_invalid_input_error_message(self):
        with pytest.raises(QiskitError, match="Invalid input for Kraus channel"):
            Kraus([])

    def test_integer_matrices_cast_to_complex(self):
        kraus = Kraus([[[1, 0], [0, 1]]])
        assert kraus.data[0].dtype == complex

    def test_explicit_inverse_dimensions(self):
        kraus = Kraus([np.eye(4, dtype=complex)], input_dims=(2, 2), output_dims=(4,))
        assert kraus.input_dims() == (2, 2)
        assert kraus.output_dims() == (4,)

    def test_generalized_with_multiple_operators(self):
        kraus = Kraus(([GA, X], [GB, Z]))
        assert isinstance(kraus.data, tuple)
        assert len(kraus.data[0]) == 2
        assert len(kraus.data[1]) == 2
        assert not kraus.is_cptp()

    def test_num_qubits_is_none_for_qutrit(self):
        assert Kraus([np.eye(3, dtype=complex)]).num_qubits is None

    def test_dimensions_mismatch_right_qubits(self):
        with pytest.raises(QiskitError):
            Kraus([np.eye(2, dtype=complex)], input_dims=(2, 2))


class TestGeneralizedShortCircuit:
    def test_generalized_is_cptp_false_regardless_of_tolerance(self):
        kraus = Kraus(([GA], [GB]))
        assert not kraus.is_cptp(atol=1e9, rtol=1e9)


class TestAdjointRefinements:
    def test_adjoint_matches_unitary_adjoint(self):
        matrix = np.array([[0, 1j], [1, 0]], dtype=complex)  # unitary
        result = Kraus([matrix]).adjoint()
        assert np.allclose(result.data[0], np.conj(matrix).T)
        assert np.allclose(np.asarray(result.to_operator()), np.conj(matrix).T)

    def test_transpose_generalized_keeps_dimensions(self):
        result = Kraus(([GA], [GB])).transpose()
        assert result.input_dims() == (2,)
        assert result.output_dims() == (2,)

    def test_adjoint_of_amplitude_damping_is_not_cptp(self):
        # The adjoint map is CP but not trace preserving in this case.
        result = Kraus([A0, A1]).adjoint()
        assert not result.is_cptp()


class TestComposeRefinements:
    @pytest.mark.parametrize("front", [False, True])
    def test_compose_qargs_with_front_matches_superop(self, front):
        a = Kraus([np.eye(4, dtype=complex)])
        b = Kraus([X])
        result = a.compose(b, qargs=[0], front=front)
        expected = SuperOp(a).compose(b, qargs=[0], front=front)
        assert np.allclose(np.asarray(SuperOp(result)), np.asarray(expected))

    def test_compose_non_kraus_with_qargs(self):
        a = Kraus([np.eye(4, dtype=complex)])
        result = a.compose(Operator(X), qargs=[0])
        expected = SuperOp(a).compose(Operator(X), qargs=[0])
        assert np.allclose(np.asarray(SuperOp(result)), np.asarray(expected))

    def test_compose_identity_is_neutral(self):
        a = Kraus([A0, A1])
        identity = Kraus([I2])
        assert_choi_close(a.compose(identity), choi_of(a))
        assert_choi_close(identity.compose(a), choi_of(a))


class TestTensorRefinements:
    def test_tensor_of_three_channels(self):
        result = Kraus([X]).tensor(Kraus([Z])).tensor(Kraus([H]))
        assert result.input_dims() == (2, 2, 2)
        assert np.allclose(result.data[0], np.kron(np.kron(X, Z), H))

    def test_expand_of_three_channels(self):
        result = Kraus([X]).expand(Kraus([Z])).expand(Kraus([H]))
        assert np.allclose(result.data[0], np.kron(H, np.kron(Z, X)))

    def test_tensor_amplitude_damping_operator_count(self):
        result = Kraus([A0, A1]).tensor(Kraus([A0, A1]))
        assert len(result.data) == 4
        assert result.is_cptp()


class TestArithmeticRefinements:
    def test_multiply_numpy_float_scalar(self):
        result = Kraus([X]) * np.float64(4)
        assert np.allclose(result.data[0], 2 * X)

    def test_multiply_numpy_complex_scalar_matches_choi(self):
        a = Kraus([X])
        assert_choi_close(a * np.complex128(1j), 1j * choi_of(a))

    def test_add_amplitude_damping_matches_choi(self):
        a = Kraus([A0, A1])
        b = Kraus([X])
        assert_choi_close(a + b, choi_of(a) + choi_of(b))
        assert_choi_close(a - b, choi_of(a) - choi_of(b))

    def test_subtract_self_gives_zero_channel(self):
        a = Kraus([A0, A1])
        result = a - a
        assert np.allclose(choi_of(result), np.zeros_like(choi_of(a)))


class TestEvolutionRefinements:
    def test_evolve_returns_density_matrix(self):
        result = Kraus([H])._evolve(Statevector([0, 1]))
        assert isinstance(result, DensityMatrix)
        assert np.allclose(result.data, [[0.5, -0.5], [-0.5, 0.5]])

    def test_to_operator_non_unitary_raises(self):
        with pytest.raises(QiskitError):
            Kraus([A0, A1]).to_operator()

    def test_generalized_unitary_is_unitary(self):
        matrix = np.array([[0, 1j], [1, 0]], dtype=complex)
        assert Kraus(([matrix], [matrix])).is_unitary()

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel import Choi, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix
from qiskit.quantum_info.operators.channel.transformations import _to_kraus
from qiskit.quantum_info import Operator, DensityMatrix, Statevector
from qiskit.exceptions import QiskitError

def _generic_complex_kraus(seed=42, d=2, n=2):
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(n):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ks.append(A)
    return ks

def _channel_action(ks, rho):
    out = np.zeros_like(rho, dtype=complex)
    for k in ks:
        out = out + k @ rho @ k.conj().T
    return out

def test_qsc_r1_init_matrix_and_list_s1_1():
    """Kraus init from single matrix and from list of matrices."""
    rng = np.random.default_rng(21)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    chan = Kraus(A)
    assert len(chan.data) == 1
    np.testing.assert_allclose(chan.data[0], A, rtol=1e-12, atol=1e-12)
    ks = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(3)]
    chan2 = Kraus(ks)
    assert len(chan2.data) == 3
    for a, b in zip(chan2.data, ks):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)

def test_qsc_r1_init_dimension_mismatch_raises_s1_2():
    """Kraus init with mismatched operator shapes must raise QiskitError."""
    A = np.eye(2, dtype=complex)
    B = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError):
        Kraus([A, B])

def test_qsc_r1_init_invalid_raises_s1_3():
    """Kraus init with invalid input must raise QiskitError."""
    with pytest.raises(QiskitError):
        Kraus([])

def test_qsc_r1_is_cptp_true_and_false_s1_4():
    """is_cptp must be True for a unitary channel and False for non-CPTP."""
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    chan = Kraus([U])
    assert chan.is_cptp()
    rng = np.random.default_rng(31)
    kl = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    kr = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan2 = Kraus((kl, kr))
    assert not chan2.is_cptp()

def test_qsc_r1_compose_with_qargs_s1_5():
    """compose with qargs must route through SuperOp and match channel action."""
    rng = np.random.default_rng(81)
    ka = [rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)) for _ in range(2)]
    kb = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    A = Kraus(ka, input_dims=(2, 2), output_dims=(2, 2))
    B = Kraus(kb)
    comp = A.compose(B, qargs=[0])
    ref = Kraus(SuperOp(A).compose(B, qargs=[0]))
    np.testing.assert_allclose(Choi(comp).data, Choi(ref).data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_add_and_sub_s1_6():
    """__add__ and __sub__ must match Choi-based arithmetic."""
    rng = np.random.default_rng(101)
    ka = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    kb = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    A = Kraus(ka)
    B = Kraus(kb)
    s = A + B
    ref_s = Kraus(Choi(A)._add(Choi(B)))
    np.testing.assert_allclose(Choi(s).data, Choi(ref_s).data, rtol=1e-08, atol=1e-10)
    d = A - B
    ref_d = Kraus(Choi(A)._add(-Choi(B)))
    np.testing.assert_allclose(Choi(d).data, Choi(ref_d).data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_multiply_negative_scalar_s1_7():
    """_multiply with negative scalar must route through Choi."""
    rng = np.random.default_rng(121)
    ks = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus(ks)
    scaled = chan._multiply(-1.0)
    ref = Kraus(Choi(chan)._multiply(-1.0))
    np.testing.assert_allclose(Choi(scaled).data, Choi(ref).data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_multiply_complex_scalar_s1_8():
    """_multiply with complex scalar must route through Choi."""
    rng = np.random.default_rng(131)
    ks = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus(ks)
    z = 0.5 + 0.5j
    scaled = chan._multiply(z)
    ref = Kraus(Choi(chan)._multiply(z))
    np.testing.assert_allclose(Choi(scaled).data, Choi(ref).data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_multiply_non_number_raises_s1_9():
    """_multiply with non-number must raise QiskitError."""
    chan = Kraus([np.eye(2, dtype=complex)])
    with pytest.raises(QiskitError):
        chan._multiply('not a number')

def test_qsc_r1_evolve_density_matrix_s1_10():
    """_evolve must match explicit Kraus action on a density matrix."""
    rng = np.random.default_rng(141)
    ks = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus(ks)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    dm = DensityMatrix(rho)
    out = chan._evolve(dm)
    expected = _channel_action(ks, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-08, atol=1e-10)

def test_qsc_r1_evolve_statevector_s1_11():
    """_evolve on a Statevector must match Kraus action on the projector."""
    rng = np.random.default_rng(151)
    ks = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus(ks)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    sv = Statevector(psi)
    out = chan._evolve(sv)
    rho = np.outer(psi, psi.conj())
    expected = _channel_action(ks, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-08, atol=1e-10)

def test_qsc_r1_init_from_choi_roundtrip_s1_12():
    """Kraus(Choi(chan)) must reproduce the channel action."""
    rng = np.random.default_rng(161)
    ks = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus(ks)
    choi = Choi(chan)
    chan2 = Kraus(choi)
    np.testing.assert_allclose(Choi(chan2).data, choi.data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_init_from_superop_roundtrip_s1_13():
    """Kraus(SuperOp(chan)) must reproduce the channel action."""
    rng = np.random.default_rng(171)
    ks = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus(ks)
    so = SuperOp(chan)
    chan2 = Kraus(so)
    np.testing.assert_allclose(Choi(chan2).data, Choi(chan).data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_init_from_operator_s1_14():
    """Kraus(Operator(U)) must produce a unitary channel."""
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    op = Operator(U)
    chan = Kraus(op)
    assert chan.is_cptp()
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    out = chan._evolve(DensityMatrix(rho))
    np.testing.assert_allclose(out.data, np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-10, atol=1e-12)

def test_qsc_r1_is_matrix_helper_s1_15():
    """_is_matrix must correctly identify 2D arrays."""
    assert _is_matrix(np.eye(2))
    assert _is_matrix([[1, 0], [0, 1]])
    assert not _is_matrix(np.eye(2).reshape(4))
    assert not _is_matrix([1, 2, 3])

def test_qsc_r1_data_property_cptp_s1_16():
    """data property returns list for CPTP channel."""
    ks = [np.eye(2, dtype=complex)]
    chan = Kraus(ks)
    data = chan.data
    assert isinstance(data, list)
    assert len(data) == 1
    np.testing.assert_allclose(data[0], np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r1_data_property_non_cptp_s1_17():
    """data property returns tuple for non-CPTP channel."""
    rng = np.random.default_rng(181)
    kl = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    kr = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus((kl, kr))
    data = chan.data
    assert isinstance(data, tuple)
    assert len(data) == 2

def test_qsc_r1_adjoint_involution_s1_18():
    """adjoint(adjoint(chan)) must return the original channel action."""
    rng = np.random.default_rng(211)
    ks = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus(ks)
    adj2 = chan.adjoint().adjoint()
    np.testing.assert_allclose(Choi(adj2).data, Choi(chan).data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_transpose_involution_s1_19():
    """transpose(transpose(chan)) must return the original channel action."""
    rng = np.random.default_rng(221)
    ks = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus(ks)
    tr2 = chan.transpose().transpose()
    np.testing.assert_allclose(Choi(tr2).data, Choi(chan).data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_conjugate_involution_s1_20():
    """conjugate(conjugate(chan)) must return the original channel action."""
    rng = np.random.default_rng(231)
    ks = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus(ks)
    c2 = chan.conjugate().conjugate()
    np.testing.assert_allclose(Choi(c2).data, Choi(chan).data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_adjoint_equals_conj_transpose_s1_21():
    """adjoint() must equal conjugate().transpose() for CPTP channels."""
    rng = np.random.default_rng(241)
    ks = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus(ks)
    adj = chan.adjoint()
    ct = chan.conjugate().transpose()
    np.testing.assert_allclose(Choi(adj).data, Choi(ct).data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_init_tuple_with_none_right_s1_22():
    """Kraus init with (left, None) tuple."""
    rng = np.random.default_rng(251)
    kl = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus((kl, None))
    assert chan._data[1] is None
    for a, b in zip(chan.data, kl):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)

def test_qsc_r1_init_list_dimension_mismatch_raises_s1_23():
    """Kraus init with mismatched list operators must raise QiskitError."""
    A = np.eye(2, dtype=complex)
    B = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError):
        Kraus([A, B])

def test_qsc_r1_evolve_with_qargs_s1_24():
    """_evolve with qargs on a 2-qubit channel."""
    rng = np.random.default_rng(261)
    ks = [np.eye(4, dtype=complex)]
    chan = Kraus(ks, input_dims=(2, 2), output_dims=(2, 2))
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    dm = DensityMatrix(rho, dims=(2, 2))
    out = chan._evolve(dm)
    np.testing.assert_allclose(out.data, rho, rtol=1e-08, atol=1e-10)

def test_qsc_r1_compose_identity_s1_25():
    """compose with identity channel must preserve the channel action."""
    rng = np.random.default_rng(271)
    ks = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus(ks)
    ident = Kraus([np.eye(2, dtype=complex)])
    comp = chan.compose(ident)
    np.testing.assert_allclose(Choi(comp).data, Choi(chan).data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_multiply_zero_s1_26():
    """_multiply by 0 must produce zero channel."""
    rng = np.random.default_rng(291)
    ks = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus(ks)
    scaled = chan._multiply(0.0)
    for k in scaled.data:
        np.testing.assert_allclose(k, np.zeros((2, 2), dtype=complex), rtol=1e-12, atol=1e-12)

def test_qsc_r1_multiply_one_s1_27():
    """_multiply by 1 must preserve the channel."""
    rng = np.random.default_rng(301)
    ks = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus(ks)
    scaled = chan._multiply(1.0)
    np.testing.assert_allclose(Choi(scaled).data, Choi(chan).data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_evolve_2qubit_channel_s1_28():
    """_evolve on a 2-qubit channel with a complex 2-qubit state."""
    rng = np.random.default_rng(341)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    chan = Kraus([U], input_dims=(2, 2), output_dims=(2, 2))
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0
    rho = np.outer(psi, psi.conj())
    out = chan._evolve(DensityMatrix(rho, dims=(2, 2)))
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-08, atol=1e-10)

def test_qsc_r1_init_from_quantum_circuit_s1_29():
    """Kraus from a QuantumCircuit must produce a unitary channel."""
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    chan = Kraus(qc)
    assert chan.is_cptp()
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    out = chan._evolve(DensityMatrix(rho))
    U = Operator(qc).data
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-08, atol=1e-10)

def test_qsc_r1_init_from_instruction_s1_30():
    """Kraus from an Instruction must produce a unitary channel."""
    from qiskit.circuit.library import HGate
    inst = HGate()
    chan = Kraus(inst)
    assert chan.is_cptp()
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    out = chan._evolve(DensityMatrix(rho))
    expected = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    np.testing.assert_allclose(out.data, expected, rtol=1e-08, atol=1e-10)

def test_qsc_r1_compose_with_non_kraus_s1_31():
    """compose with a non-Kraus input must convert via Kraus(other)."""
    rng = np.random.default_rng(351)
    ks = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus(ks)
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    comp = chan.compose(U)
    ref = chan.compose(Kraus(U))
    np.testing.assert_allclose(Choi(comp).data, Choi(ref).data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_tensor_with_non_kraus_s1_32():
    """tensor with a non-Kraus input must convert via Kraus(other)."""
    rng = np.random.default_rng(361)
    ks = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus(ks)
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    t = chan.tensor(U)
    ref = chan.tensor(Kraus(U))
    np.testing.assert_allclose(Choi(t).data, Choi(ref).data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_expand_with_non_kraus_s1_33():
    """expand with a non-Kraus input must convert via Kraus(other)."""
    rng = np.random.default_rng(371)
    ks = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus(ks)
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    ex = chan.expand(U)
    ref = chan.expand(Kraus(U))
    np.testing.assert_allclose(Choi(ex).data, Choi(ref).data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_is_cptp_with_tolerance_s1_34():
    """is_cptp with explicit atol/rtol."""
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    chan = Kraus([U])
    assert chan.is_cptp(atol=1e-10, rtol=1e-10)

def test_qsc_r1_evolve_returns_density_matrix_s1_35():
    """_evolve must return a DensityMatrix object."""
    ks = [np.eye(2, dtype=complex)]
    chan = Kraus(ks)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    out = chan._evolve(DensityMatrix(rho))
    assert isinstance(out, DensityMatrix)
    np.testing.assert_allclose(out.data, rho, rtol=1e-10, atol=1e-12)

def test_qsc_r1_init_from_choi_non_cptp_s1_36():
    """Kraus from a non-CPTP Choi must preserve the channel action."""
    rng = np.random.default_rng(431)
    kl = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    kr = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    chan = Kraus((kl, kr))
    choi = Choi(chan)
    chan2 = Kraus(choi)
    np.testing.assert_allclose(Choi(chan2).data, choi.data, rtol=1e-08, atol=1e-10)

def test_qsc_r1_tensor_ordering_s1_37():
    """tensor ordering: A.tensor(B) applies A on first subsystem, B on second."""
    rng = np.random.default_rng(461)
    ka = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    kb = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    A = Kraus(ka)
    B = Kraus(kb)
    t = A.tensor(B)
    rho = np.zeros((4, 4), dtype=complex)
    rho[0, 0] = 1.0
    out = t._evolve(DensityMatrix(rho, dims=(2, 2)))
    expected = np.zeros_like(rho)
    for a in ka:
        for b in kb:
            k = np.kron(a, b)
            expected = expected + k @ rho @ k.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-08, atol=1e-10)

def test_qsc_r1_expand_ordering_s1_38():
    """expand ordering: A.expand(B) applies B on first subsystem, A on second."""
    rng = np.random.default_rng(471)
    ka = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    kb = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    A = Kraus(ka)
    B = Kraus(kb)
    ex = A.expand(B)
    rho = np.zeros((4, 4), dtype=complex)
    rho[0, 0] = 1.0
    out = ex._evolve(DensityMatrix(rho, dims=(2, 2)))
    expected = np.zeros_like(rho)
    for a in ka:
        for b in kb:
            k = np.kron(b, a)
            expected = expected + k @ rho @ k.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-08, atol=1e-10)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel import Choi, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix
from qiskit.quantum_info.operators.channel.transformations import _to_kraus
from qiskit.quantum_info import Operator, DensityMatrix, Statevector
from qiskit.exceptions import QiskitError

def _generic_complex_kraus_s2(seed=42, d=2, n=2):
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(n):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ks.append(A)
    return ks

def _channel_action_s2(ks, rho):
    out = np.zeros_like(rho, dtype=complex)
    for k in ks:
        out = out + k @ rho @ k.conj().T
    return out

def test_qsc_r1_tensor_and_expand_s2_1():
    """tensor() and expand() must produce Kronecker products of Kraus ops (Choi-invariant)."""
    rng = np.random.default_rng(91)
    ka = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    kb = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(2)]
    A = Kraus(ka)
    B = Kraus(kb)
    t = A.tensor(B)
    expected = [np.kron(a, b) for a in ka for b in kb]
    assert len(t.data) == len(expected)
    np.testing.assert_allclose(Choi(t).data, Choi(Kraus(expected)).data, rtol=1e-08, atol=1e-10)
    ex = A.expand(B)
    expected_ex = [np.kron(b, a) for a in ka for b in kb]
    np.testing.assert_allclose(Choi(ex).data, Choi(Kraus(expected_ex)).data, rtol=1e-08, atol=1e-10)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.quantum_info import DensityMatrix, Operator, Statevector
from qiskit.quantum_info.operators.channel import Choi, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix
from qiskit.exceptions import QiskitError

def _generic_kraus_pair(seed=42, d=2, n=2):
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(n):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ks.append(A)
    return ks

def _channel_action_s3(ks, rho):
    out = np.zeros_like(rho, dtype=complex)
    for k in ks:
        out = out + k @ rho @ k.conj().T
    return out

def test_qsc_r2_init_tuple_left_dim_mismatch_raises_s3_1():
    """L125: tuple form with mismatched left Kraus shapes must raise QiskitError."""
    a = np.eye(2, dtype=complex)
    b = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError):
        Kraus(([a, b], None))

def test_qsc_r2_init_tuple_right_dim_mismatch_raises_s3_2():
    """L134: tuple form with mismatched right Kraus shapes must raise QiskitError."""
    a = np.eye(2, dtype=complex)
    b = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError):
        Kraus(([a], [a, b]))

def test_qsc_r2_init_list_dim_mismatch_raises_s3_3():
    """List form with mismatched Kraus shapes must raise QiskitError."""
    a = np.eye(2, dtype=complex)
    b = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError):
        Kraus([a, b])

def test_qsc_r2_init_invalid_input_raises_s3_4():
    """Invalid input type must raise QiskitError."""
    with pytest.raises(QiskitError):
        Kraus('not a valid input')

def test_qsc_r2_transpose_matches_choi_transpose_s3_5():
    """Kraus.transpose must agree with Choi.transpose on channel action."""
    rng = np.random.default_rng(29)
    d = 2
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    chan = Kraus(kl)
    tr = chan.transpose()
    choi_tr = Choi(chan).transpose()
    np.testing.assert_allclose(Choi(tr).data, choi_tr.data, rtol=1e-07, atol=1e-09)

def test_qsc_r2_adjoint_matches_choi_adjoint_s3_6():
    """Kraus.adjoint must agree with Choi.adjoint."""
    rng = np.random.default_rng(31)
    d = 2
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    chan = Kraus(kl)
    adj = chan.adjoint()
    choi_adj = Choi(chan).adjoint()
    np.testing.assert_allclose(Choi(adj).data, choi_adj.data, rtol=1e-07, atol=1e-09)

def test_qsc_r2_conjugate_matches_choi_conjugate_s3_7():
    """Kraus.conjugate must agree with Choi.conjugate."""
    rng = np.random.default_rng(37)
    d = 2
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    chan = Kraus(kl)
    cj = chan.conjugate()
    choi_cj = Choi(chan).conjugate()
    np.testing.assert_allclose(Choi(cj).data, choi_cj.data, rtol=1e-07, atol=1e-09)

def test_qsc_r2_evolve_matches_explicit_kraus_action_s3_8():
    """_evolve must equal explicit sum K rho K^dagger on a complex mixed state."""
    rng = np.random.default_rng(41)
    d = 2
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    chan = Kraus(kl)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    dm = DensityMatrix(rho)
    out = chan._evolve(dm)
    expected = _channel_action_s3(kl, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-07, atol=1e-09)

def test_qsc_r2_compose_matches_choi_compose_s3_9():
    """Kraus.compose must agree with Choi.compose on channel action."""
    rng = np.random.default_rng(43)
    d = 2
    ka = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    kb = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    A = Kraus(ka)
    B = Kraus(kb)
    comp = A.compose(B)
    choi_comp = Choi(A).compose(Choi(B))
    np.testing.assert_allclose(Choi(comp).data, choi_comp.data, rtol=1e-07, atol=1e-09)

def test_qsc_r2_tensor_matches_choi_tensor_s3_10():
    """Kraus.tensor must agree with Choi.tensor."""
    rng = np.random.default_rng(47)
    d = 2
    ka = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    kb = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    A = Kraus(ka)
    B = Kraus(kb)
    t = A.tensor(B)
    choi_t = Choi(A).tensor(Choi(B))
    np.testing.assert_allclose(Choi(t).data, choi_t.data, rtol=1e-07, atol=1e-09)

def test_qsc_r2_expand_matches_choi_expand_s3_11():
    """Kraus.expand must agree with Choi.expand."""
    rng = np.random.default_rng(53)
    d = 2
    ka = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    kb = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    A = Kraus(ka)
    B = Kraus(kb)
    e = A.expand(B)
    choi_e = Choi(A).expand(Choi(B))
    np.testing.assert_allclose(Choi(e).data, choi_e.data, rtol=1e-07, atol=1e-09)

def test_qsc_r2_multiply_negative_scalar_uses_choi_s3_12():
    """_multiply by negative scalar must route through Choi and match Choi multiply."""
    rng = np.random.default_rng(61)
    d = 2
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    chan = Kraus(kl)
    scaled = chan._multiply(-2.0)
    choi_scaled = Choi(chan)._multiply(-2.0)
    np.testing.assert_allclose(Choi(scaled).data, choi_scaled.data, rtol=1e-07, atol=1e-09)

def test_qsc_r2_multiply_non_number_raises_s3_13():
    """_multiply with non-number must raise QiskitError."""
    chan = Kraus([np.eye(2, dtype=complex)])
    with pytest.raises(QiskitError):
        chan._multiply('not a number')

def test_qsc_r2_add_matches_choi_add_s3_14():
    """_add must agree with Choi._add."""
    rng = np.random.default_rng(67)
    d = 2
    ka = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    kb = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    A = Kraus(ka)
    B = Kraus(kb)
    added = A._add(B)
    choi_added = Choi(A)._add(Choi(B))
    np.testing.assert_allclose(Choi(added).data, choi_added.data, rtol=1e-07, atol=1e-09)

def test_qsc_r2_add_shape_mismatch_raises_s3_15():
    """_add with mismatched total left dimension must raise QiskitError."""
    A = Kraus([np.eye(2, dtype=complex)])
    B = Kraus([np.eye(4, dtype=complex)])
    with pytest.raises(QiskitError):
        A._add(B)

def test_qsc_r2_is_cptp_true_for_unitary_s3_16():
    """is_cptp must be True for a unitary channel."""
    rng = np.random.default_rng(71)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    chan = Kraus([U])
    assert chan.is_cptp() is True

def test_qsc_r2_is_cptp_false_for_non_tp_s3_17():
    """is_cptp must be False for a non-trace-preserving channel."""
    rng = np.random.default_rng(73)
    d = 2
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    chan = Kraus(kl)
    assert chan.is_cptp() is False

def test_qsc_r2_is_cptp_false_for_right_kraus_s3_18():
    """is_cptp must be False when right Kraus data is present."""
    d = 2
    kl = [np.eye(d, dtype=complex)]
    kr = [np.eye(d, dtype=complex) * 0.5]
    chan = Kraus((kl, kr))
    assert chan._data[1] is not None
    assert chan.is_cptp() is False

def test_qsc_r2_is_matrix_ndim_s3_19():
    """_is_matrix must return True for 2D arrays and False for higher-dim."""
    assert _is_matrix(np.eye(2)) is True
    assert _is_matrix(np.zeros((2, 2, 2))) is False
    assert _is_matrix([[1, 0], [0, 1]]) is True

def test_qsc_r2_data_property_returns_list_when_no_right_s3_20():
    """data property returns list of Kraus matrices when right is None."""
    kl = [np.eye(2, dtype=complex)]
    chan = Kraus(kl)
    data = chan.data
    assert isinstance(data, list)
    np.testing.assert_allclose(data[0], kl[0], rtol=1e-09, atol=1e-12)

def test_qsc_r2_data_property_returns_tuple_when_right_present_s3_21():
    """data property returns (left, right) tuple when right is present."""
    d = 2
    kl = [np.eye(d, dtype=complex)]
    kr = [np.eye(d, dtype=complex) * 0.5]
    chan = Kraus((kl, kr))
    data = chan.data
    assert isinstance(data, tuple)
    assert len(data) == 2
    np.testing.assert_allclose(data[0][0], kl[0], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(data[1][0], kr[0], rtol=1e-09, atol=1e-12)

def test_qsc_r2_evolve_on_superposition_state_s3_22():
    """Channel action on |+> must match explicit Kraus sum."""
    d = 2
    kl = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    chan = Kraus(kl)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())
    dm = DensityMatrix(rho)
    out = chan._evolve(dm)
    expected = _channel_action_s3(kl, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-07, atol=1e-09)

def test_qsc_r2_evolve_on_plus_i_state_s3_23():
    """Channel action on |+i> must match explicit Kraus sum."""
    d = 2
    kl = [np.array([[1, 0], [0, 0]], dtype=complex), np.array([[0, 0], [0, 1]], dtype=complex)]
    chan = Kraus(kl)
    plus_i = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus_i, plus_i.conj())
    dm = DensityMatrix(rho)
    out = chan._evolve(dm)
    expected = _channel_action_s3(kl, rho)
    np.testing.assert_allclose(out.data, expected, rtol=1e-07, atol=1e-09)

def test_qsc_r2_compose_front_flag_s3_24():
    """compose with front=True must match Choi.compose with front=True."""
    rng = np.random.default_rng(79)
    d = 2
    ka = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    kb = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    A = Kraus(ka)
    B = Kraus(kb)
    comp = A.compose(B, front=True)
    choi_comp = Choi(A).compose(Choi(B), front=True)
    np.testing.assert_allclose(Choi(comp).data, choi_comp.data, rtol=1e-07, atol=1e-09)

def test_qsc_r2_tensor_with_non_kraus_input_s3_25():
    """tensor with a raw matrix must convert via Kraus(other)."""
    d = 2
    A = Kraus([np.eye(d, dtype=complex)])
    B_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    t = A.tensor(B_mat)
    choi_t = Choi(A).tensor(Choi(Kraus([B_mat])))
    np.testing.assert_allclose(Choi(t).data, choi_t.data, rtol=1e-07, atol=1e-09)

def test_qsc_r2_expand_with_non_kraus_input_s3_26():
    """expand with a raw matrix must convert via Kraus(other)."""
    d = 2
    A = Kraus([np.eye(d, dtype=complex)])
    B_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    e = A.expand(B_mat)
    choi_e = Choi(A).expand(Choi(Kraus([B_mat])))
    np.testing.assert_allclose(Choi(e).data, choi_e.data, rtol=1e-07, atol=1e-09)

def test_qsc_r2_init_from_operator_s3_27():
    """Kraus from an Operator must produce a valid channel."""
    rng = np.random.default_rng(83)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    op = Operator(U)
    chan = Kraus(op)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    dm = DensityMatrix(rho)
    out = chan._evolve(dm)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-07, atol=1e-09)

def test_qsc_r2_init_from_choi_s3_28():
    """Kraus from a Choi must round-trip through Choi representation."""
    rng = np.random.default_rng(89)
    d = 2
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    chan = Kraus(kl)
    choi = Choi(chan)
    chan2 = Kraus(choi)
    np.testing.assert_allclose(Choi(chan2).data, choi.data, rtol=1e-07, atol=1e-09)

def test_qsc_r2_init_from_superop_s3_29():
    """Kraus from a SuperOp must round-trip through Choi representation."""
    rng = np.random.default_rng(97)
    d = 2
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    chan = Kraus(kl)
    sop = SuperOp(chan)
    chan2 = Kraus(sop)
    np.testing.assert_allclose(Choi(chan2).data, Choi(chan).data, rtol=1e-07, atol=1e-09)

def test_qsc_r2_init_from_circuit_s3_30():
    """Kraus from a QuantumCircuit must produce a valid channel."""
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    chan = Kraus(qc)
    U = Operator(qc).data
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    dm = DensityMatrix(rho)
    out = chan._evolve(dm)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-07, atol=1e-09)

def test_qsc_r2_init_from_instruction_s3_31():
    """Kraus from an Instruction must produce a valid channel."""
    from qiskit.circuit.library import HGate
    inst = HGate()
    chan = Kraus(inst)
    U = Operator(inst).data
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    dm = DensityMatrix(rho)
    out = chan._evolve(dm)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(out.data, expected, rtol=1e-07, atol=1e-09)

def test_qsc_r2_init_single_matrix_s3_32():
    """Kraus from a single 2D matrix must produce a single-Kraus channel."""
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    chan = Kraus(U)
    assert len(chan._data[0]) == 1
    np.testing.assert_allclose(chan._data[0][0], U, rtol=1e-09, atol=1e-12)

def test_qsc_r2_init_tuple_with_none_right_s3_33():
    """Kraus from (left, None) tuple must store right as None."""
    d = 2
    kl = [np.eye(d, dtype=complex)]
    chan = Kraus((kl, None))
    assert chan._data[1] is None

def test_qsc_r2_init_tuple_with_equal_left_right_collapses_s3_34():
    """When left and right Kraus are allclose, right must be collapsed to None."""
    d = 2
    kl = [np.eye(d, dtype=complex)]
    kr = [np.eye(d, dtype=complex)]
    chan = Kraus((kl, kr))
    assert chan._data[1] is None

def test_qsc_r2_init_tuple_with_distinct_left_right_keeps_both_s3_35():
    """When left and right Kraus differ, both must be stored."""
    d = 2
    kl = [np.eye(d, dtype=complex)]
    kr = [np.eye(d, dtype=complex) * 0.5]
    chan = Kraus((kl, kr))
    assert chan._data[1] is not None
    np.testing.assert_allclose(chan._data[1][0], kr[0], rtol=1e-09, atol=1e-12)

def test_qsc_r2_evolve_with_qargs_s3_36():
    """_evolve with qargs must match SuperOp._evolve with qargs."""
    rng = np.random.default_rng(101)
    d = 2
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    chan = Kraus(kl)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    dm = DensityMatrix(rho)
    out = chan._evolve(dm, qargs=[0])
    expected = SuperOp(chan)._evolve(dm, qargs=[0])
    np.testing.assert_allclose(out.data, expected.data, rtol=1e-07, atol=1e-09)

def test_qsc_r2_compose_with_qargs_s3_37():
    """compose with qargs must route through SuperOp and match."""
    rng = np.random.default_rng(103)
    d = 2
    ka = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    kb = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(2)]
    A = Kraus(ka)
    B = Kraus(kb)
    comp = A.compose(B, qargs=[0])
    choi_comp = Choi(A).compose(Choi(B), qargs=[0])
    np.testing.assert_allclose(Choi(comp).data, choi_comp.data, rtol=1e-07, atol=1e-09)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.quantum_info import DensityMatrix, Operator, Statevector
from qiskit.quantum_info.operators.channel import Choi, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix
from qiskit.exceptions import QiskitError

def _generic_kraus_pair_s4(seed=42, d=2, n=2):
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(n):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ks.append(A)
    return ks

def _channel_action_s4(ks, rho):
    out = np.zeros_like(rho, dtype=complex)
    for k in ks:
        out = out + k @ rho @ k.conj().T
    return out

def test_qsc_r2_transpose_right_kraus_nontrivial_s4_1():
    """L212: transpose of right Kraus must be a genuine transpose, not identity.

    Use a non-symmetric complex right-Kraus operator so np.transpose is
    distinguishable from identity.  Assert via Choi (channel-level invariant)
    rather than raw Kraus matrices.
    """
    rng = np.random.default_rng(7)
    d = 2
    kl = [np.eye(d, dtype=complex)]
    kr = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))]
    assert not np.allclose(kr[0], kr[0].T)
    assert np.max(np.abs(kr[0].imag)) > 0.001
    chan = Kraus((kl, kr))
    assert chan._data[1] is not None
    tr = chan.transpose()
    choi_orig = Choi(chan).data
    choi_tr = Choi(tr).data
    d_in = 2
    d_out = 2
    reshaped = choi_orig.reshape(d_out, d_in, d_out, d_in)
    expected_choi = np.transpose(reshaped, (1, 0, 3, 2)).reshape(d_out * d_in, d_out * d_in)
    np.testing.assert_allclose(choi_tr, expected_choi, rtol=1e-07, atol=1e-09)
    identity_choi = Choi(Kraus([np.eye(d, dtype=complex)])).data
    assert not np.allclose(choi_tr, identity_choi, rtol=1e-06, atol=1e-08)

def test_qsc_r2_conjugate_nontrivial_s4_2():
    """conjugate must apply elementwise conj on generic complex Kraus.

    Assert via Choi (channel-level invariant) rather than raw Kraus matrices.
    """
    rng = np.random.default_rng(17)
    d = 2
    kl = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))]
    assert np.max(np.abs(kl[0].imag)) > 0.001
    chan = Kraus(kl)
    cj = chan.conjugate()
    choi_orig = Choi(chan).data
    choi_cj = Choi(cj).data
    np.testing.assert_allclose(choi_cj, choi_orig.conj(), rtol=1e-07, atol=1e-09)
    assert not np.allclose(choi_cj, choi_orig, rtol=1e-06, atol=1e-08)
