"""Comprehensive, deterministic pytest suite for
``qiskit.quantum_info.states.densitymatrix``.

All symbols under test are imported from the *real installed* Qiskit package
(``qiskit.quantum_info.states.densitymatrix``); nothing is imported from the
read-only reference file.
"""

from __future__ import annotations

import contextlib
import io
import sys
import types

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info import (
    Choi,
    Kraus,
    Operator,
    Pauli,
    ScalarOp,
    SparsePauliOp,
    Statevector,
    SuperOp,
)

# Tolerances used by ``__eq__``/``is_valid`` (loose) vs. numeric checks (tight).
CLOSE = dict(rtol=1e-8, atol=1e-10)


def rho_from_label(label: str) -> DensityMatrix:
    """Reference ``|label><label|`` built independently from ``Statevector``."""
    sv = Statevector.from_label(label).data
    return DensityMatrix(np.outer(sv, np.conj(sv)))


# --------------------------------------------------------------------------- #
# Provenance / class identity
# --------------------------------------------------------------------------- #
def test_symbol_comes_from_real_installed_module():
    assert DensityMatrix.__module__ == "qiskit.quantum_info.states.densitymatrix"


def test_class_hierarchy():
    from qiskit.quantum_info.states.quantum_state import QuantumState
    from qiskit.quantum_info.operators.mixins.tolerances import TolerancesMixin

    assert issubclass(DensityMatrix, QuantumState)
    assert issubclass(DensityMatrix, TolerancesMixin)


# --------------------------------------------------------------------------- #
# __init__ branches
# --------------------------------------------------------------------------- #
def test_init_from_numpy_matrix():
    mat = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    rho = DensityMatrix(mat)
    assert rho.data.dtype == complex
    np.testing.assert_allclose(rho.data, mat, **CLOSE)
    assert rho.dims() == (2,)


def test_init_from_python_list():
    rho = DensityMatrix([[1, 0], [0, 0]])
    np.testing.assert_allclose(rho.data, np.diag([1, 0]), **CLOSE)
    assert rho.trace() == pytest.approx(1.0)


def test_init_from_statevector_vector_builds_projector():
    vec = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    rho = DensityMatrix(vec)
    expected = np.outer(vec, np.conj(vec))
    np.testing.assert_allclose(rho.data, expected, **CLOSE)
    assert rho.purity() == pytest.approx(1.0)


def test_init_from_column_vector_is_reshaped_to_vector():
    # A column vector (N, 1) is reshaped to the length-N vector form, i.e. it is
    # stored as-is (not projected); the source performs ``reshape(shape[0])``.
    col = np.array([[0], [1]], dtype=complex)
    rho = DensityMatrix(col)
    assert rho.data.shape == (2,)
    np.testing.assert_allclose(rho.data, [0, 1], **CLOSE)


def test_init_from_quantumcircuit():
    qc = QuantumCircuit(2)
    qc.x(0)
    rho = DensityMatrix(qc)
    assert rho.dims() == (2, 2)
    # |01> for qiskit little-endian ordering (q0 = 1)
    np.testing.assert_allclose(rho.probabilities(), [0, 1, 0, 0], **CLOSE)


def test_init_from_instruction():
    qc = QuantumCircuit(1)
    qc.x(0)
    inst = qc.to_instruction()
    rho = DensityMatrix(inst)
    np.testing.assert_allclose(rho.data, np.diag([0, 1]), **CLOSE)


def test_init_from_object_with_to_operator():
    # Operator exposes ``to_operator``; it must take priority.
    op = Operator([[1, 0], [0, -1]])
    rho = DensityMatrix(op)
    np.testing.assert_allclose(rho.data, np.diag([1, -1]), **CLOSE)
    assert rho.dims() == (2,)


def test_init_from_object_with_to_matrix_only():
    class OnlyMatrix:
        def to_matrix(self):
            return np.array([[1, 0], [0, 0]], dtype=complex)

    rho = DensityMatrix(OnlyMatrix())
    np.testing.assert_allclose(rho.data, np.diag([1, 0]), **CLOSE)


def test_init_dims_int():
    rho = DensityMatrix(np.eye(3) / 3, dims=3)
    assert rho.dims() == (3,)


def test_init_dims_tuple():
    rho = DensityMatrix(np.eye(6) / 6, dims=(2, 3))
    assert rho.dims() == (2, 3)


def test_init_dims_list():
    rho = DensityMatrix(np.eye(6) / 6, dims=[3, 2])
    assert rho.dims() == (3, 2)


def test_init_bad_type_raises():
    with pytest.raises(QiskitError, match="Invalid input data format"):
        DensityMatrix(42)


def test_init_non_square_raises():
    with pytest.raises(QiskitError, match="not a square matrix"):
        DensityMatrix(np.zeros((2, 4)))

    with pytest.raises(QiskitError, match="not a square matrix"):
        DensityMatrix(np.zeros((2, 2, 2)))


# --------------------------------------------------------------------------- #
# dunder / properties
# --------------------------------------------------------------------------- #
def test_data_property_returns_underlying_array():
    rho = DensityMatrix.from_label("0")
    assert rho.data is rho.data
    assert isinstance(rho.data, np.ndarray)


def test_array_dunder():
    rho = DensityMatrix.from_label("+")
    out = np.asarray(rho)
    np.testing.assert_allclose(out, rho.data, **CLOSE)
    out32 = np.array(rho, dtype=np.complex64)
    assert out32.dtype == np.complex64
    np.testing.assert_allclose(out32, rho.data, **CLOSE)


def test_repr_contains_class_name_and_dims():
    text = repr(DensityMatrix.from_label("0"))
    assert text.startswith("DensityMatrix(")
    assert "dims=(2,)" in text


def test_eq_true_false_and_other_type():
    a = DensityMatrix.from_label("0")
    assert a == DensityMatrix.from_label("0")
    assert not (a == DensityMatrix.from_label("1"))
    # Non-DensityMatrix comparison must be False, not raise.
    assert (a == 5) is False


def test_eq_respects_subsystem_structure():
    data = np.eye(4) / 4
    assert DensityMatrix(data, dims=(2, 2)) != DensityMatrix(data, dims=(4,))


def test_settings_property():
    rho = DensityMatrix.from_label("+-")
    settings = rho.settings
    assert set(settings.keys()) == {"data", "dims"}
    assert settings["dims"] == (2, 2)
    np.testing.assert_allclose(settings["data"], rho.data, **CLOSE)


# --------------------------------------------------------------------------- #
# scalar / structural helpers
# --------------------------------------------------------------------------- #
def test_trace():
    assert DensityMatrix.from_label("0").trace() == pytest.approx(1.0)
    assert DensityMatrix(np.diag([0.25, 0.75])).trace() == pytest.approx(1.0)


def test_purity_pure_mixed_and_unnormalized():
    assert DensityMatrix.from_label("+").purity() == pytest.approx(1.0)
    # For an un-normalized vector the projector has diagonal |2|**2 = 4, so
    # purity = Tr[rho**2] = 4**2 = 16 = (trace)**2.
    rho = DensityMatrix(np.array([2.0, 0.0]))
    assert rho.purity() == pytest.approx(16.0)
    assert rho.purity() == pytest.approx(rho.trace() ** 2)


def test_purity_maximally_mixed():
    assert DensityMatrix(np.eye(2) / 2).purity() == pytest.approx(0.5)
    assert DensityMatrix(np.eye(4) / 4).purity() == pytest.approx(0.25)


def test_conjugate():
    rho = DensityMatrix.from_label("r")
    conj = rho.conjugate()
    np.testing.assert_allclose(conj.data, np.conj(rho.data), **CLOSE)
    assert conj.dims() == rho.dims()
    # The conjugate of |r> is |l>.
    assert conj == DensityMatrix.from_label("l")


def test_to_operator_roundtrip():
    rho = DensityMatrix.from_label("+-")
    op = rho.to_operator()
    assert isinstance(op, Operator)
    assert op.output_dims() == rho.dims()
    np.testing.assert_allclose(op.data, rho.data, **CLOSE)
    np.testing.assert_allclose(DensityMatrix(op).data, rho.data, **CLOSE)


# --------------------------------------------------------------------------- #
# is_valid
# --------------------------------------------------------------------------- #
def test_is_valid_true_for_valid_states():
    assert DensityMatrix.from_label("0").is_valid()
    assert DensityMatrix(np.eye(2) / 2).is_valid()


def test_is_valid_false_for_bad_trace():
    assert not DensityMatrix(np.eye(2)).is_valid()


def test_is_valid_false_for_non_hermitian():
    assert not DensityMatrix([[0.5, 0.5], [0.0, 0.5]]).is_valid()


def test_is_valid_false_for_non_psd():
    assert not DensityMatrix(np.diag([1.5, -0.5])).is_valid()


def test_is_valid_accepts_explicit_tolerances():
    rho = DensityMatrix.from_label("0")
    assert rho.is_valid(atol=1e-9, rtol=1e-9)


# --------------------------------------------------------------------------- #
# tensor / expand
# --------------------------------------------------------------------------- #
def test_tensor_order_and_dims():
    a = DensityMatrix.from_label("0")
    b = DensityMatrix.from_label("1")
    out = a.tensor(b)
    np.testing.assert_allclose(out.data, np.kron(a.data, b.data), **CLOSE)
    assert out.dims() == (2, 2)
    assert out.trace() == pytest.approx(1.0)


def test_expand_reverses_tensor_order():
    a = DensityMatrix.from_label("0")
    b = DensityMatrix.from_label("1")
    out = a.expand(b)
    np.testing.assert_allclose(out.data, np.kron(b.data, a.data), **CLOSE)
    assert out.dims() == (2, 2)


def test_tensor_and_expand_accept_raw_data():
    a = DensityMatrix.from_label("0")
    t = a.tensor([[0, 0], [0, 1]])
    assert t.dims() == (2, 2)
    np.testing.assert_allclose(t.data, np.kron(a.data, np.diag([0, 1])), **CLOSE)


def test_tensor_with_invalid_other_raises():
    a = DensityMatrix.from_label("0")
    with pytest.raises(QiskitError):
        a.tensor("not-a-state")


def test_tensor_mixed_dimensions_propagate():
    qubit = DensityMatrix.from_label("0")
    qutrit = DensityMatrix(np.eye(3) / 3, dims=3)
    assert qubit.tensor(qutrit).dims() == (3, 2)
    assert qubit.expand(qutrit).dims() == (2, 3)


# --------------------------------------------------------------------------- #
# linear algebra operators (_,+,-,*,/)
# --------------------------------------------------------------------------- #
def test_add_states():
    a = DensityMatrix.from_label("0")
    b = DensityMatrix.from_label("1")
    out = a + b
    np.testing.assert_allclose(out.data, a.data + b.data, **CLOSE)
    assert out.trace() == pytest.approx(2.0)


def test_sub_states():
    a = DensityMatrix.from_label("0")
    out = a - a
    np.testing.assert_allclose(out.data, np.zeros((2, 2)), **CLOSE)


def test_add_incompatible_dims_raises():
    a = DensityMatrix.from_label("0")
    with pytest.raises(QiskitError):
        a + DensityMatrix.from_label("01")


def test_multiply_by_scalar():
    a = DensityMatrix.from_label("0")
    out = a * 3
    np.testing.assert_allclose(out.data, 3 * a.data, **CLOSE)
    # Original untouched (copy semantics).
    assert a.trace() == pytest.approx(1.0)


def test_multiply_complex_scalar():
    a = DensityMatrix.from_label("0")
    out = a * 1j
    np.testing.assert_allclose(out.data, 1j * a.data, **CLOSE)


def test_multiply_by_non_number_raises():
    a = DensityMatrix.from_label("0")
    with pytest.raises(QiskitError, match="other is not a number"):
        _ = a * "x"
    with pytest.raises(QiskitError, match="other is not a number"):
        _ = a * np.array([1, 2])


def test_divide_by_scalar():
    a = DensityMatrix.from_label("0")
    assert (a / 4).trace() == pytest.approx(0.25)


# --------------------------------------------------------------------------- #
# evolve
# --------------------------------------------------------------------------- #
def test_evolve_by_operator():
    rho = DensityMatrix.from_label("0")
    out = rho.evolve(Operator([[0, 1], [1, 0]]))
    np.testing.assert_allclose(out.data, np.diag([0, 1]), **CLOSE)


def test_evolve_by_raw_matrix():
    rho = DensityMatrix.from_label("0")
    out = rho.evolve(np.array([[0, 1], [1, 0]]))
    np.testing.assert_allclose(out.data, np.diag([0, 1]), **CLOSE)


def test_evolve_by_circuit_and_instruction():
    rho = DensityMatrix.from_label("0")
    qc = QuantumCircuit(1)
    qc.x(0)
    np.testing.assert_allclose(rho.evolve(qc).data, np.diag([0, 1]), **CLOSE)
    np.testing.assert_allclose(
        rho.evolve(qc.to_instruction()).data, np.diag([0, 1]), **CLOSE
    )


def test_evolve_with_qargs():
    rho = DensityMatrix.from_label("00")
    x = Operator([[0, 1], [1, 0]])
    probs0 = rho.evolve(x, qargs=[0]).probabilities()
    probs1 = rho.evolve(x, qargs=[1]).probabilities()
    np.testing.assert_allclose(probs0, [0, 1, 0, 0], **CLOSE)
    np.testing.assert_allclose(probs1, [0, 0, 1, 0], **CLOSE)


def test_evolve_takes_qargs_attribute_from_other():
    class OpWithQargs(Operator):
        # An Operator carrying an explicit ``qargs`` attribute.
        def __init__(self, data, qargs=None):
            super().__init__(data)
            self._qargs_override = qargs

        @property
        def qargs(self):
            return self._qargs_override

    rho = DensityMatrix.from_label("00")
    op = OpWithQargs([[0, 1], [1, 0]], qargs=[1])
    # ``evolve`` must pick up the qargs carried by the operator itself.
    probs = rho.evolve(op).probabilities()
    np.testing.assert_allclose(probs, [0, 0, 1, 0], **CLOSE)


def test_evolve_by_quantum_channel():
    # Amplitude damping with gamma = 0.2.
    kraus = Kraus(
        [
            np.array([[1.0, 0.0], [0.0, np.sqrt(0.8)]]),
            np.array([[0.0, np.sqrt(0.2)], [0.0, 0.0]]),
        ]
    )
    out = DensityMatrix.from_label("1").evolve(kraus)
    np.testing.assert_allclose(np.diag(out.data), [0.2, 0.8], **CLOSE)


def test_evolve_by_object_with_to_quantumchannel():
    class ChannelStub:
        def __init__(self, chan):
            self._chan = chan

        def to_quantumchannel(self):
            return self._chan

    qc = QuantumCircuit(1)
    qc.x(0)
    chan = SuperOp(qc)
    out = DensityMatrix.from_label("0").evolve(ChannelStub(chan))
    np.testing.assert_allclose(out.data, np.diag([0, 1]), **CLOSE)


def test_evolve_by_choi_channel_matches_superop():
    qc = QuantumCircuit(1)
    qc.x(0)
    rho = DensityMatrix.from_label("0")
    np.testing.assert_allclose(
        rho.evolve(Choi(qc)).data, np.diag([0, 1]), **CLOSE
    )


# --------------------------------------------------------------------------- #
# reverse_qargs
# --------------------------------------------------------------------------- #
def test_reverse_qargs_probabilities_and_dims():
    rho = DensityMatrix.from_label("01")
    rev = rho.reverse_qargs()
    assert rev.dims() == rho.dims()
    np.testing.assert_allclose(rho.probabilities(), [0, 1, 0, 0], **CLOSE)
    np.testing.assert_allclose(rev.probabilities(), [0, 0, 1, 0], **CLOSE)


def test_reverse_qargs_is_an_involution():
    rho = rho_from_label("+-")
    assert rho.reverse_qargs().reverse_qargs() == rho


def test_reverse_qargs_three_qubits():
    rho = DensityMatrix.from_label("001")
    assert rho.reverse_qargs() == DensityMatrix.from_label("100")


def test_reverse_qargs_matches_manual_kron():
    a = DensityMatrix.from_label("0")
    b = DensityMatrix.from_label("+")
    product = a.tensor(b)
    np.testing.assert_allclose(
        product.reverse_qargs().data, b.tensor(a).data, **CLOSE
    )


# --------------------------------------------------------------------------- #
# expectation_value
# --------------------------------------------------------------------------- #
def test_expectation_value_pauli_z_and_i():
    rho = DensityMatrix.from_label("0")
    assert rho.expectation_value(Pauli("Z")) == pytest.approx(1.0)
    assert rho.expectation_value(Pauli("I")) == pytest.approx(1.0)


def test_expectation_value_pauli_x_only_branch():
    assert DensityMatrix.from_label("+").expectation_value(Pauli("X")) == pytest.approx(1.0)
    assert DensityMatrix.from_label("0").expectation_value(Pauli("X")) == pytest.approx(0.0)


def test_expectation_value_pauli_y_phase_branch():
    assert DensityMatrix.from_label("r").expectation_value(Pauli("Y")) == pytest.approx(1.0)
    assert DensityMatrix.from_label("l").expectation_value(Pauli("Y")) == pytest.approx(-1.0)


def test_expectation_value_two_qubit_pauli():
    rho = DensityMatrix.from_label("00")
    assert rho.expectation_value(Pauli("ZZ")) == pytest.approx(1.0)
    assert rho.expectation_value(Pauli("XI")) == pytest.approx(0.0)


def test_expectation_value_with_qargs():
    rho = DensityMatrix.from_label("+0")
    assert rho.expectation_value(Pauli("Z"), qargs=[0]) == pytest.approx(1.0)
    assert rho.expectation_value(Pauli("Z"), qargs=[1]) == pytest.approx(0.0)


def test_expectation_value_sparse_pauli_op():
    rho = DensityMatrix.from_label("00")
    op = SparsePauliOp(["ZZ", "XX"], coeffs=[1.0, 0.5])
    # <00|ZZ|00> = 1, <00|XX|00> = 0  -> 1
    assert rho.expectation_value(op) == pytest.approx(1.0)


def test_expectation_value_operator_and_raw_matrix():
    rho = DensityMatrix.from_label("0")
    z = Operator(Pauli("Z"))
    assert rho.expectation_value(z) == pytest.approx(1.0)
    assert rho.expectation_value(np.array([[1, 0], [0, -1]])) == pytest.approx(1.0)


def test_expectation_value_returns_number():
    val = DensityMatrix.from_label("0").expectation_value(Pauli("Z"))
    assert np.isclose(val, 1.0)


# --------------------------------------------------------------------------- #
# probabilities
# --------------------------------------------------------------------------- #
def test_probabilities_full_and_subsystems():
    rho = DensityMatrix.from_label("+0")
    np.testing.assert_allclose(rho.probabilities(), [0.5, 0.0, 0.5, 0.0], **CLOSE)
    np.testing.assert_allclose(rho.probabilities([0]), [1.0, 0.0], **CLOSE)
    np.testing.assert_allclose(rho.probabilities([1]), [0.5, 0.5], **CLOSE)


def test_probabilities_permutation():
    rho = DensityMatrix.from_label("+0")
    swapped = rho.probabilities([1, 0])
    np.testing.assert_allclose(swapped, [0.5, 0.5, 0.0, 0.0], **CLOSE)


def test_probabilities_decimals_rounding():
    rho = DensityMatrix([[1.0 / 3.0, 0], [0, 2.0 / 3.0]])
    np.testing.assert_allclose(rho.probabilities(decimals=2), [0.33, 0.67], **CLOSE)


def test_probabilities_are_non_negative_and_normalized():
    rho = DensityMatrix(np.eye(4) / 4)
    probs = rho.probabilities()
    assert np.all(probs >= 0)
    assert probs.sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# reset
# --------------------------------------------------------------------------- #
def test_reset_all_subsystems():
    rho = DensityMatrix.from_label("11")
    out = rho.reset()
    expected = np.zeros((4, 4), dtype=complex)
    expected[0, 0] = 1.0
    np.testing.assert_allclose(out.data, expected, **CLOSE)


def test_reset_single_subsystem():
    rho = DensityMatrix.from_label("11")
    out = rho.reset([0])
    # qubit-0 is reset to |0>, qubit-1 remains |1> -> |10> basis index 2
    np.testing.assert_allclose(out.probabilities(), [0, 0, 1, 0], **CLOSE)


def test_reset_preserves_dims():
    rho = DensityMatrix.from_label("110")
    assert rho.reset([1]).dims() == (2, 2, 2)


# --------------------------------------------------------------------------- #
# class methods / constructors
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("label", ["0", "1", "+", "-", "r", "l"])
def test_from_label_single_qubit_matches_statevector(label):
    assert DensityMatrix.from_label(label) == rho_from_label(label)


def test_from_label_multi_qubit_matches_statevector():
    assert DensityMatrix.from_label("+-") == rho_from_label("+-")
    assert DensityMatrix.from_label("+-").dims() == (2, 2)


def test_from_label_invalid_raises():
    with pytest.raises(QiskitError):
        DensityMatrix.from_label("2")


def test_from_int_qubit_basis_state():
    rho = DensityMatrix.from_int(1, 2)
    np.testing.assert_allclose(rho.data, np.diag([0, 1]), **CLOSE)
    assert rho.dims() == (2,)


def test_from_int_multi_subsystem():
    rho = DensityMatrix.from_int(2, (2, 2))
    assert rho.dims() == (2, 2)
    np.testing.assert_allclose(rho.probabilities(), [0, 0, 1, 0], **CLOSE)


def test_from_int_list_dims():
    rho = DensityMatrix.from_int(0, [3, 2])
    assert rho.dims() == (3, 2)
    assert rho.trace() == pytest.approx(1.0)


def test_from_instruction_circuit():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    rho = DensityMatrix.from_instruction(qc)
    assert rho.num_qubits == 2
    assert rho.trace() == pytest.approx(1.0)
    # Bell state probabilities.
    np.testing.assert_allclose(rho.probabilities(), [0.5, 0, 0, 0.5], **CLOSE)


def test_from_instruction_handles_barrier_and_reset():
    qc = QuantumCircuit(1)
    qc.x(0)
    qc.barrier()
    assert DensityMatrix.from_instruction(qc).probabilities() == pytest.approx([0, 1])

    qc2 = QuantumCircuit(1)
    qc2.x(0)
    qc2.reset(0)
    np.testing.assert_allclose(
        DensityMatrix.from_instruction(qc2).probabilities(), [1, 0], **CLOSE
    )


def test_from_instruction_with_classical_bits_raises():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    inst = qc.to_instruction()
    with pytest.raises(QiskitError, match="classical bits"):
        DensityMatrix(inst)


def test_from_instruction_without_definition_raises():
    inst = Instruction("foo", 1, 0, [])
    with pytest.raises(QiskitError, match="Cannot apply Instruction"):
        DensityMatrix.from_instruction(inst)


def test_from_instruction_with_non_circuit_definition_raises():
    inst = Instruction("foo2", 1, 0, [])
    inst.definition = "not a circuit"
    with pytest.raises(QiskitError, match="expected QuantumCircuit"):
        DensityMatrix.from_instruction(inst)


# --------------------------------------------------------------------------- #
# to_dict
# --------------------------------------------------------------------------- #
def test_to_dict_two_qubit_keys_and_values():
    rho = DensityMatrix.from_label("+0")
    d = rho.to_dict()
    assert set(d.keys()) == {"00|00", "10|00", "00|10", "10|10"}
    for value in d.values():
        assert np.isclose(value, 0.5)


def test_to_dict_decimals():
    rho = DensityMatrix([[1.0 / 3.0, 0], [0, 2.0 / 3.0]])
    d = rho.to_dict(decimals=2)
    assert np.isclose(d["0|0"], 0.33)
    assert np.isclose(d["1|1"], 0.67)


def test_to_dict_qutrit_keys():
    mat = np.zeros((9, 9), dtype=complex)
    mat[0, 0] = 0.25
    mat[4, 4] = 0.25
    mat[8, 8] = 0.5
    d = DensityMatrix(mat, dims=(3, 3)).to_dict()
    assert set(d.keys()) == {"00|00", "11|11", "22|22"}
    assert np.isclose(d["22|22"], 0.5)


# --------------------------------------------------------------------------- #
# to_statevector
# --------------------------------------------------------------------------- #
def test_to_statevector_pure_state():
    rho = DensityMatrix.from_label("+")
    sv = rho.to_statevector()
    assert isinstance(sv, Statevector)
    np.testing.assert_allclose(np.abs(sv.data), [1 / np.sqrt(2)] * 2, **CLOSE)


def test_to_statevector_mixed_state_raises():
    with pytest.raises(QiskitError, match="not a pure state"):
        DensityMatrix(np.eye(2) / 2).to_statevector()


def test_to_statevector_non_hermitian_raises():
    with pytest.raises(QiskitError, match="non-hermitian"):
        DensityMatrix([[0, 1], [0, 0]]).to_statevector()


def test_to_statevector_accepts_tolerance_args():
    rho = DensityMatrix.from_label("0")
    sv = rho.to_statevector(atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(np.abs(sv.data), [1, 0], **CLOSE)


def test_to_statevector_roundtrip_bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    rho = DensityMatrix.from_instruction(qc)
    sv = rho.to_statevector()
    np.testing.assert_allclose(np.outer(sv.data, np.conj(sv.data)), rho.data, **CLOSE)


# --------------------------------------------------------------------------- #
# partial_transpose
# --------------------------------------------------------------------------- #
def test_partial_transpose_of_bell_has_negative_eigenvalue():
    bell = DensityMatrix(np.array([1, 0, 0, 1]) / np.sqrt(2))
    pt = bell.partial_transpose([0])
    assert isinstance(pt, DensityMatrix)
    assert pt.dims() == bell.dims()
    assert pt.trace() == pytest.approx(1.0)
    evals = np.linalg.eigvalsh(pt.data)
    assert evals.min() == pytest.approx(-0.5)


def test_partial_transpose_of_product_state_is_invariant():
    rho = rho_from_label("01")
    pt = rho.partial_transpose([0])
    np.testing.assert_allclose(pt.data, rho.data, **CLOSE)


def test_partial_transpose_is_involution():
    rho = rho_from_label("+-")
    twice = rho.partial_transpose([0]).partial_transpose([0])
    np.testing.assert_allclose(twice.data, rho.data, **CLOSE)


def test_partial_transpose_on_single_transposed_subsystem():
    bell = DensityMatrix(np.array([1, 0, 0, 1]) / np.sqrt(2))
    pt0 = bell.partial_transpose([0]).data
    pt1 = bell.partial_transpose([1]).data
    np.testing.assert_allclose(pt0, pt1, **CLOSE)


# --------------------------------------------------------------------------- #
# draw / display
# --------------------------------------------------------------------------- #
def test_draw_repr_returns_string():
    out = DensityMatrix.from_label("0").draw("repr")
    assert isinstance(out, str)
    assert "1" in out


def test_draw_text_returns_textmatrix():
    out = DensityMatrix.from_label("0").draw("text")
    assert type(out).__name__ == "TextMatrix"


def test_draw_latex_source_returns_string():
    out = DensityMatrix.from_label("0").draw("latex_source")
    assert isinstance(out, str)


def test_draw_invalid_output_raises():
    with pytest.raises(ValueError):
        DensityMatrix.from_label("0").draw("not-a-real-output")


def test_ipython_display_prints_string(monkeypatch):
    rho = DensityMatrix.from_label("0")
    monkeypatch.setattr(DensityMatrix, "draw", lambda self, *a, **k: "PRINTED")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rho._ipython_display_()
    assert buf.getvalue().strip() == "PRINTED"


def test_ipython_display_delegates_non_string(monkeypatch):
    calls = []
    fake_pkg = types.ModuleType("IPython")
    fake_display_mod = types.ModuleType("IPython.display")
    fake_display_mod.display = lambda obj: calls.append(obj)
    fake_pkg.display = fake_display_mod
    monkeypatch.setitem(sys.modules, "IPython", fake_pkg)
    monkeypatch.setitem(sys.modules, "IPython.display", fake_display_mod)

    rho = DensityMatrix.from_label("0")
    marker = object()
    monkeypatch.setattr(DensityMatrix, "draw", lambda self, *a, **k: marker)
    rho._ipython_display_()
    assert calls == [marker]


# --------------------------------------------------------------------------- #
# Refinement pass: extra edge cases and stronger invariants
# --------------------------------------------------------------------------- #
def test_init_from_statevector_object():
    for label in ("0", "+", "01"):
        rho = DensityMatrix(Statevector.from_label(label))
        assert rho == rho_from_label(label)


def test_init_from_operator_preserves_nontrivial_dims():
    op = Operator(np.eye(3) / 3, input_dims=3, output_dims=3)
    assert DensityMatrix(op).dims() == (3,)


def test_evolve_returns_new_object_and_keeps_original():
    rho = DensityMatrix.from_label("0")
    out = rho.evolve(Operator([[0, 1], [1, 0]]))
    assert out is not rho
    np.testing.assert_allclose(rho.data, np.diag([1, 0]), **CLOSE)


def test_reset_all_subsystems_returns_copy():
    rho = DensityMatrix.from_label("11")
    out = rho.reset()
    assert out is not rho
    assert rho == DensityMatrix.from_label("11")


def test_multiply_returns_densitymatrix_type():
    out = DensityMatrix.from_label("0") * 2
    assert isinstance(out, DensityMatrix)


def test_conjugate_returns_new_object():
    rho = DensityMatrix.from_label("r")
    conj = rho.conjugate()
    assert conj is not rho
    assert rho == DensityMatrix.from_label("r")


def test_eq_within_tolerance():
    a = DensityMatrix(np.diag([1.0, 0.0]))
    b = DensityMatrix(np.diag([1.0 + 1e-9, 0.0]))
    # Default tolerances: atol=1e-8, rtol=1e-5.
    assert a == b


def test_probabilities_qargs_three_qubits_permutation():
    rho = DensityMatrix.from_label("100")
    # |100> -> basis index 4 (q2 = 1).
    np.testing.assert_allclose(rho.probabilities(), [0, 0, 0, 0, 1, 0, 0, 0], **CLOSE)
    permuted = rho.probabilities([2, 1, 0])
    assert permuted.sum() == pytest.approx(1.0)
    # Reversing the subsystem order moves the occupied basis state 4 -> 1.
    assert permuted.argmax() == 1


def test_probabilities_clips_roundoff_above_one():
    # A (non-physical) matrix with a diagonal slightly above 1 must be clipped.
    rho = DensityMatrix(np.diag([1.0 + 1e-7, -1e-7]))
    probs = rho.probabilities()
    assert probs[0] == pytest.approx(1.0, abs=0)
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)


def test_expectation_value_sparse_pauli_with_weights():
    rho = DensityMatrix.from_label("+0")
    op = SparsePauliOp(["ZZ", "IZ"], coeffs=[1.0, 2.0])
    # <ZZ> = 0, <IZ> = 1  ->  2
    assert rho.expectation_value(op) == pytest.approx(2.0)


def test_expectation_value_sparse_pauli_with_qargs():
    rho = DensityMatrix.from_label("+0")
    op = SparsePauliOp(["ZZ", "IZ"], coeffs=[1.0, 2.0])
    # Independent reference through the dense Operator path.
    expected = rho.expectation_value(Operator(op))
    assert rho.expectation_value(op, qargs=[0, 1]) == pytest.approx(expected)
    assert rho.expectation_value(op, qargs=[0, 1]) == pytest.approx(2.0)


def test_expectation_value_pauli_with_qargs_three_qubits():
    rho = DensityMatrix.from_label("000")
    qc_rho = rho_from_label("000")
    assert rho.expectation_value(Pauli("ZZ"), qargs=[0, 2]) == pytest.approx(
        qc_rho.expectation_value(Pauli("ZZ"), qargs=[0, 2])
    )


def test_evolve_two_qubit_gate_on_subspace():
    three = DensityMatrix.from_label("000")
    gate = QuantumCircuit(2)
    gate.x(0)
    out = three.evolve(gate, qargs=[1, 2])
    # q0 stays 0, q1 = 1, q2 = 0 -> basis index 2
    np.testing.assert_allclose(
        out.probabilities(), [0, 0, 1, 0, 0, 0, 0, 0], **CLOSE
    )


def test_evolve_qargs_count_mismatch_raises():
    three = DensityMatrix.from_label("000")
    with pytest.raises(QiskitError):
        three.evolve(Operator([[0, 1], [1, 0]]), qargs=[0, 1])


def test_evolve_circuit_with_reset():
    rho = DensityMatrix.from_label("1")
    qc = QuantumCircuit(1)
    qc.x(0)
    qc.reset(0)
    np.testing.assert_allclose(rho.evolve(qc).probabilities(), [1, 0], **CLOSE)


def test_from_instruction_uses_circuit_decomposition():
    # A custom instruction with no gate matrix but a circuit definition.
    inst = Instruction("mygate", 1, 0, [])
    definition = QuantumCircuit(1)
    definition.x(0)
    inst.definition = definition
    out = DensityMatrix.from_instruction(inst)
    np.testing.assert_allclose(out.probabilities(), [0, 1], **CLOSE)


def test_to_dict_large_subsystem_uses_delimiters():
    mat = np.zeros((20, 20), dtype=complex)
    mat[0, 0] = 0.5
    mat[-1, -1] = 0.5
    d = DensityMatrix(mat, dims=(2, 10)).to_dict()
    assert set(d.keys()) == {"00|00", "91|91"}
    assert np.isclose(d["00|00"], 0.5)
    assert np.isclose(d["91|91"], 0.5)


def test_reverse_qargs_mixed_dims():
    rho = DensityMatrix(np.eye(6) / 6, dims=(2, 3))
    rev = rho.reverse_qargs()
    assert rev.dims() == (3, 2)
    assert rev.trace() == pytest.approx(1.0)
    assert rev.reverse_qargs().dims() == (2, 3)


def test_partial_transpose_empty_qargs_is_identity():
    bell = DensityMatrix(np.array([1, 0, 0, 1]) / np.sqrt(2))
    np.testing.assert_allclose(bell.partial_transpose([]).data, bell.data, **CLOSE)


def test_partial_transpose_of_ghz_preserves_trace_and_dims():
    ghz = DensityMatrix(np.array([1, 0, 0, 0, 0, 0, 0, 1], dtype=complex) / np.sqrt(2))
    pt = ghz.partial_transpose([0, 1])
    assert pt.dims() == (2, 2, 2)
    assert pt.trace() == pytest.approx(1.0)
    # PPT is still Hermitian but not PSD for the GHZ state.
    assert np.allclose(pt.data, pt.data.conj().T, **CLOSE)


def test_tensor_then_expand_roundtrip():
    a = DensityMatrix.from_label("0")
    b = DensityMatrix.from_label("+")
    # (a tensor b) expanded by identity-ish recovers product structure.
    product = a.tensor(b)
    assert product.dims() == (2, 2)
    assert product.reverse_qargs() == b.tensor(a)


def test_from_label_long_label():
    rho = DensityMatrix.from_label("r0l")
    assert rho.dims() == (2, 2, 2)
    assert rho.trace() == pytest.approx(1.0)
    assert rho.purity() == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Refinement pass 3: invariants and public API surface
# --------------------------------------------------------------------------- #
def test_top_level_export_identity():
    import qiskit.quantum_info as qi

    assert qi.DensityMatrix is DensityMatrix


def test_num_qubits_and_dim_for_qutrit():
    assert DensityMatrix.from_label("0").num_qubits == 1
    assert DensityMatrix.from_label("01").num_qubits == 2
    qutrit = DensityMatrix(np.eye(3) / 3, dims=3)
    assert qutrit.num_qubits is None
    assert qutrit.dim == 3


def test_qutrit_is_valid_and_to_operator():
    qutrit = DensityMatrix(np.eye(3) / 3, dims=3)
    assert qutrit.is_valid()
    assert qutrit.to_operator().output_dims() == (3,)
    assert qutrit.purity() == pytest.approx(1.0 / 3.0)


def test_unitary_evolution_preserves_trace_and_purity():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    rho = DensityMatrix(np.eye(4) / 4)
    out = rho.evolve(qc)
    assert out.trace() == pytest.approx(1.0)
    assert out.purity() == pytest.approx(1.0 / 4.0)


def test_evolve_by_unitary_preserves_purity_of_pure_state():
    rho = DensityMatrix.from_label("0")
    qc = QuantumCircuit(1)
    qc.h(0)
    out = rho.evolve(qc)
    assert out.purity() == pytest.approx(1.0)
    out2 = out.evolve(Operator(Pauli("Y")))
    assert out2.purity() == pytest.approx(1.0)


def test_array_dunder_copy_semantics():
    rho = DensityMatrix.from_label("0")
    # Values are always exposed correctly.
    np.testing.assert_allclose(np.asarray(rho), rho.data, **CLOSE)
    # An explicit copy must be independent of the underlying state.
    arr = np.array(rho, copy=True)
    arr[0, 0] = 123.0
    assert rho.data[0, 0] == pytest.approx(1.0)
    # copy=None is copy-if-needed, so it must never mutate the values it reports.
    np.testing.assert_allclose(np.array(rho, copy=None), rho.data, **CLOSE)


def test_settings_dims_match_dims_method():
    rho = DensityMatrix(np.eye(6) / 6, dims=(2, 3))
    assert rho.settings["dims"] == rho.dims()


def test_probabilities_decimals_zero():
    rho = DensityMatrix(np.diag([0.4, 0.6]))
    np.testing.assert_allclose(rho.probabilities(decimals=0), [0.0, 1.0], **CLOSE)


def test_tensor_total_dimension():
    qubit = DensityMatrix.from_label("0")
    qutrit = DensityMatrix(np.eye(3) / 3, dims=3)
    assert qubit.tensor(qutrit).data.shape == (6, 6)


def test_repeated_construction_is_deterministic():
    rho = DensityMatrix.from_label("+-")
    assert rho == DensityMatrix.from_label("+-")
    assert sorted(rho.to_dict().keys()) == sorted(
        DensityMatrix.from_label("+-").to_dict().keys()
    )


def test_partial_transpose_does_not_mutate_input():
    bell = DensityMatrix(np.array([1, 0, 0, 1]) / np.sqrt(2))
    before = bell.data.copy()
    bell.partial_transpose([0])
    assert np.array_equal(bell.data, before)
