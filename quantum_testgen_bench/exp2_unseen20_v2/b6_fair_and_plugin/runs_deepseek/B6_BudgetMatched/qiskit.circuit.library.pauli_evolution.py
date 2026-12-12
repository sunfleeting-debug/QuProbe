"""Deterministic pytest suite for qiskit.circuit.library.pauli_evolution.

All symbols are imported from the real installed package (never from
``target_source_readonly``).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg

from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.circuit.library import pauli_evolution as pe
from qiskit.quantum_info import Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def dense_expm(op, time):
    """Reference dense matrix exponential e^{-i t H}."""
    return scipy.linalg.expm(-1j * time * np.asarray(op.to_matrix(), dtype=complex))


SO_ZZ_XI = SparseObservable.from_sparse_pauli_op(SparsePauliOp(["XZ", "ZI"], coeffs=[0.5, 1.0]))


# --------------------------------------------------------------------------- #
# construction / attributes
# --------------------------------------------------------------------------- #


def test_construct_from_sparse_pauli_op_defaults():
    op = SparsePauliOp("Z", coeffs=[0.7])
    gate = PauliEvolutionGate(op)

    assert gate.name == "PauliEvolution"
    assert gate.num_qubits == 1
    assert gate.params == [1.0]
    assert gate.time == 1.0
    assert isinstance(gate.time, float)
    assert gate.label == "exp(-it Z)"
    assert gate.operator is op
    assert isinstance(gate.synthesis, LieTrotter)


def test_construct_from_pauli():
    gate = PauliEvolutionGate(Pauli("X"))
    assert gate.num_qubits == 1
    assert isinstance(gate.operator, SparsePauliOp)
    assert gate.operator == SparsePauliOp("X")
    assert gate.label == "exp(-it X)"


def test_construct_from_sparse_observable():
    gate = PauliEvolutionGate(SparseObservable("X"))
    assert gate.num_qubits == 1
    assert isinstance(gate.operator, SparseObservable)
    assert gate.label == "exp(-it X0)"


def test_construct_multiqubit_num_qubits_and_label():
    gate = PauliEvolutionGate(SparsePauliOp(["XZ", "ZI"], coeffs=[0.5, 1.0]), time=0.3)
    assert gate.num_qubits == 2
    assert gate.time == 0.3
    assert gate.label == "exp(-it (XZ + ZI))"


def test_construct_with_explicit_label_and_time():
    label = "my evolution"
    gate = PauliEvolutionGate(SparsePauliOp("X"), time=2, label=label)
    assert gate.label == label
    # integer times are normalized to float by validate_parameter
    assert gate.time == 2.0
    assert isinstance(gate.time, float)


def test_construct_from_list_uses_sum_num_qubits_and_label():
    gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")])
    assert isinstance(gate.operator, list)
    assert gate.num_qubits == 1
    assert gate.label == "exp(-it [X, Z])"


def test_construct_from_list_of_sparse_observables_label():
    second = SparseObservable.from_sparse_pauli_op(SparsePauliOp("ZI"))
    gate = PauliEvolutionGate([SO_ZZ_XI, second])
    assert gate.num_qubits == 2
    assert gate.label.startswith("exp(-it [")
    assert "(Z0 X1 + Z1)" in gate.label
    assert gate.label.endswith("]")


def test_construct_empty_list_raises():
    with pytest.raises(ValueError, match="cannot be an empty list"):
        PauliEvolutionGate([])


def test_construct_list_with_mismatched_qubits_raises():
    with pytest.raises(ValueError, match="same number of qubits"):
        PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("XZ")])


def test_custom_synthesis_is_stored():
    synth = LieTrotter(reps=3)
    gate = PauliEvolutionGate(SparsePauliOp("X"), synthesis=synth)
    assert gate.synthesis is synth


def test_time_setter():
    gate = PauliEvolutionGate(SparsePauliOp("X"), time=1.0)
    gate.time = 4.25
    assert gate.time == 4.25
    assert gate.params == [4.25]


def test_time_setter_with_parameter():
    theta = Parameter("theta")
    gate = PauliEvolutionGate(SparsePauliOp("X"))
    gate.time = theta
    assert gate.time is theta
    assert gate.is_parameterized()


# --------------------------------------------------------------------------- #
# validate_parameter
# --------------------------------------------------------------------------- #


def test_validate_parameter_converts_int_to_float():
    gate = PauliEvolutionGate(SparsePauliOp("X"))
    result = gate.validate_parameter(3)
    assert result == 3.0
    assert isinstance(result, float)


def test_validate_parameter_accepts_parameter_expression():
    theta = Parameter("theta")
    gate = PauliEvolutionGate(SparsePauliOp("X"))
    assert gate.validate_parameter(theta) is theta


def test_validate_parameter_rejects_invalid_type():
    gate = PauliEvolutionGate(SparsePauliOp("X"))
    with pytest.raises(CircuitError):
        gate.validate_parameter("not-a-number")


# --------------------------------------------------------------------------- #
# to_matrix
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "op,time",
    [
        (SparsePauliOp("X"), 0.4),
        (SparsePauliOp("Z", coeffs=[-0.3]), 1.2),
        (SparsePauliOp(["ZZ", "XI"], coeffs=[0.5, -0.25]), 0.7),
        (SparsePauliOp("I"), 1.1),
    ],
)
def test_to_matrix_matches_dense_exponential(op, time):
    gate = PauliEvolutionGate(op, time=time)
    matrix = gate.to_matrix()
    assert isinstance(matrix, np.ndarray)
    assert matrix.shape == (2**gate.num_qubits, 2**gate.num_qubits)
    np.testing.assert_allclose(matrix, dense_expm(op, time), atol=1e-10)
    # unitarity invariant
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[0]), atol=1e-10)


def test_to_matrix_from_pauli_and_sparse_observable_agree():
    expected = dense_expm(SparsePauliOp("X"), 0.9)
    np.testing.assert_allclose(PauliEvolutionGate(Pauli("X"), time=0.9).to_matrix(), expected, atol=1e-10)
    np.testing.assert_allclose(
        PauliEvolutionGate(SparseObservable("X"), time=0.9).to_matrix(), expected, atol=1e-10
    )


def test_to_matrix_of_list_sums_operators():
    ops = [SparsePauliOp(["ZZ", "XI"], coeffs=[1.0, 0.5]), SparsePauliOp("YY", coeffs=[0.2])]
    total = sum(ops[1:], start=ops[0])
    gate = PauliEvolutionGate(ops, time=0.6)
    np.testing.assert_allclose(gate.to_matrix(), dense_expm(total, 0.6), atol=1e-10)


def test_to_matrix_of_sparse_observable_sum():
    gate = PauliEvolutionGate(SO_ZZ_XI, time=0.8)
    expected = dense_expm(SparsePauliOp(["XZ", "ZI"], coeffs=[0.5, 1.0]), 0.8)
    np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-10)


def test_to_matrix_with_non_numeric_parameter_raises():
    theta = Parameter("theta")
    gate = PauliEvolutionGate(SparsePauliOp("X"), time=theta)
    with pytest.raises(ValueError, match="non-numeric parameter"):
        gate.to_matrix()


# --------------------------------------------------------------------------- #
# inverse / power / repeat
# --------------------------------------------------------------------------- #


def test_inverse_negates_time_and_keeps_synthesis():
    op = SparsePauliOp(["ZZ", "XI"], coeffs=[0.5, -0.25])
    synth = LieTrotter(reps=2)
    gate = PauliEvolutionGate(op, time=0.75, synthesis=synth)
    inv = gate.inverse()

    assert isinstance(inv, PauliEvolutionGate)
    assert inv.time == -0.75
    assert inv.synthesis is synth
    np.testing.assert_allclose(inv.to_matrix(), gate.to_matrix().conj().T, atol=1e-10)


def test_inverse_is_involutive_and_accepts_annotated():
    gate = PauliEvolutionGate(SparsePauliOp("Z"), time=0.4)
    double = gate.inverse(annotated=True).inverse()
    assert isinstance(double, PauliEvolutionGate)
    assert double.time == pytest.approx(gate.time)
    np.testing.assert_allclose(double.to_matrix(), gate.to_matrix(), atol=1e-10)


def test_power_scales_time():
    op = SparsePauliOp("X")
    synth = LieTrotter(reps=2)
    gate = PauliEvolutionGate(op, time=0.3, synthesis=synth)
    squared = gate.power(2.0)
    assert isinstance(squared, PauliEvolutionGate)
    assert squared.time == pytest.approx(0.6)
    assert squared.synthesis is synth
    np.testing.assert_allclose(squared.to_matrix(), dense_expm(op, 0.6), atol=1e-10)


def test_power_fractional_and_annotated():
    gate = PauliEvolutionGate(SparsePauliOp("Z"), time=0.8)
    half = gate.power(0.5, annotated=True)
    assert half.time == pytest.approx(0.4)
    np.testing.assert_allclose(
        half.to_matrix() @ half.to_matrix(), gate.to_matrix(), atol=1e-10
    )


def test_return_repeat_matches_power():
    gate = PauliEvolutionGate(SparsePauliOp("Y"), time=0.5)
    repeated = gate._return_repeat(3.0)
    assert isinstance(repeated, PauliEvolutionGate)
    assert repeated.time == pytest.approx(1.5)


# --------------------------------------------------------------------------- #
# control
# --------------------------------------------------------------------------- #


P0 = np.array([[1, 0], [0, 0]], dtype=complex)
P1 = np.array([[0, 0], [0, 1]], dtype=complex)


def test_control_default_state():
    gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.5)
    controlled = gate.control(2)

    assert isinstance(controlled, PauliEvolutionGate)
    assert controlled.num_qubits == 3
    # label is recomputed from the extended operator by default
    assert controlled.label.startswith("exp(-it")

    # controls are qubits 0 and 1; the target (qubit 2) is the leftmost factor
    # and the evolution acts only when both controls are |1>.
    target = gate.to_matrix()
    expected = np.kron(target, np.kron(P1, P1))
    np.testing.assert_allclose(controlled.to_matrix(), expected, atol=1e-10)
    # only the control-|11> sector (indices 3 and 7) is populated
    matrix = controlled.to_matrix()
    np.testing.assert_allclose(matrix[:3, :3], np.zeros((3, 3)), atol=1e-10)
    np.testing.assert_allclose(matrix[4:7, 4:7], np.zeros((3, 3)), atol=1e-10)


def test_control_open_state_zero():
    gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.6)
    controlled = gate.control(1, ctrl_state=0)
    assert controlled.num_qubits == 2

    # with ctrl_state |0>, the evolution is applied in the control-|0> sector
    target = gate.to_matrix()
    expected = np.kron(target, P0)
    np.testing.assert_allclose(controlled.to_matrix(), expected, atol=1e-10)


def test_control_int_state_matches_bitstring():
    gate = PauliEvolutionGate(SparsePauliOp("Z"), time=0.2)
    from_int = gate.control(2, ctrl_state=1)
    from_str = gate.control(2, ctrl_state="01")
    assert from_int.num_qubits == 3
    np.testing.assert_allclose(
        from_int.to_matrix(), from_str.to_matrix(), atol=1e-12
    )
    # int 3 == "11" -> both controls active
    np.testing.assert_allclose(
        gate.control(2, ctrl_state=3).to_matrix(),
        np.kron(gate.to_matrix(), np.kron(P1, P1)),
        atol=1e-10,
    )


def test_control_string_state_and_label():
    gate = PauliEvolutionGate(SparsePauliOp("Z"), time=0.2)
    controlled = gate.control(2, label="ctrl-evo", ctrl_state="10")
    assert controlled.label == "ctrl-evo"
    assert controlled.num_qubits == 3
    # string "10" and integer 2 describe the same control state
    np.testing.assert_allclose(
        controlled.to_matrix(), gate.control(2, ctrl_state=2).to_matrix(), atol=1e-12
    )


def test_control_annotated_flag_is_ignored():
    gate = PauliEvolutionGate(SparsePauliOp("Z"))
    assert isinstance(gate.control(1, annotated=True), PauliEvolutionGate)
    assert isinstance(gate.control(1, annotated=False), PauliEvolutionGate)


def test_control_bad_ctrl_state_length_raises():
    gate = PauliEvolutionGate(SparsePauliOp("Z"))
    with pytest.raises(ValueError, match="must match"):
        gate.control(2, ctrl_state="1")


def test_control_of_list_operator():
    gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.3)
    controlled = gate.control(1)
    assert isinstance(controlled.operator, list)
    assert all(isinstance(op, SparseObservable) for op in controlled.operator)
    assert controlled.num_qubits == 2


# --------------------------------------------------------------------------- #
# _extract_sparse_observable
# --------------------------------------------------------------------------- #


def test_extract_sparse_observable_scalar_sparse_pauli_op():
    op = SparsePauliOp(["XZ", "ZI"], coeffs=[0.5, 1.0])
    gate = PauliEvolutionGate(op)
    extracted = gate._extract_sparse_observable()
    assert isinstance(extracted, SparseObservable)
    assert extracted == SparseObservable.from_sparse_pauli_op(op)


def test_extract_sparse_observable_scalar_sparse_observable_is_identity():
    op = SparseObservable("Z")
    gate = PauliEvolutionGate(op)
    assert gate._extract_sparse_observable() == op


def test_extract_sparse_observable_from_list_sums_terms():
    ops = [SparsePauliOp("X"), SparsePauliOp("Z")]
    gate = PauliEvolutionGate(ops)
    extracted = gate._extract_sparse_observable()
    expected = SparseObservable.from_sparse_pauli_op(sum(ops[1:], start=ops[0]))
    assert extracted == expected


# --------------------------------------------------------------------------- #
# _to_sparse_op / _to_sparse_observable
# --------------------------------------------------------------------------- #


def test_to_sparse_op_converts_pauli():
    result = pe._to_sparse_op(Pauli("Y"))
    assert isinstance(result, SparsePauliOp)
    assert result == SparsePauliOp("Y")


@pytest.mark.parametrize("op", [SparsePauliOp("X"), SparseObservable("X")])
def test_to_sparse_op_passes_through_sparse_types(op):
    assert pe._to_sparse_op(op) is op


@pytest.mark.parametrize("bad", ["X", 3, None, np.eye(2)])
def test_to_sparse_op_rejects_unsupported_types(bad):
    with pytest.raises(ValueError, match="Unsupported operator type"):
        pe._to_sparse_op(bad)


def test_to_sparse_op_rejects_complex_coefficients():
    op = SparsePauliOp("X", coeffs=[1j])
    with pytest.raises(ValueError, match="complex coefficients"):
        pe._to_sparse_op(op)


def test_to_sparse_op_accepts_real_valued_complex_dtype():
    op = SparsePauliOp("X", coeffs=np.array([1.0 + 0.0j]))
    assert pe._to_sparse_op(op) is op


def test_to_sparse_op_rejects_parameter_expression_coefficients():
    theta = Parameter("theta")
    op = SparsePauliOp("X", coeffs=[theta])
    with pytest.raises(ValueError, match="ParameterExpression"):
        pe._to_sparse_op(op)


def test_to_sparse_op_rejects_complex_sparse_observable():
    op = SparseObservable.from_sparse_pauli_op(SparsePauliOp("X", coeffs=[2j]))
    with pytest.raises(ValueError, match="complex coefficients"):
        pe._to_sparse_op(op)


def test_to_sparse_observable_converts_and_passes_through():
    spo = SparsePauliOp(["XZ", "ZI"], coeffs=[0.5, 1.0])
    converted = pe._to_sparse_observable(spo)
    assert isinstance(converted, SparseObservable)
    assert converted == SO_ZZ_XI

    so = SparseObservable("Z")
    assert pe._to_sparse_observable(so) is so


# --------------------------------------------------------------------------- #
# label helpers
# --------------------------------------------------------------------------- #


def test_sparse_term_label_exact():
    assert pe._sparse_term_label(SO_ZZ_XI[0]) == "Z0 X1"
    assert pe._sparse_term_label(SO_ZZ_XI[1]) == "Z1"
    assert pe._sparse_term_label(SparseObservable("X")[0]) == "X0"


def test_operator_label_sparse_pauli_op_single_and_sum():
    assert pe._operator_label(SparsePauliOp("X")) == "X"
    assert pe._operator_label(SparsePauliOp(["X", "Z"])) == "(X + Z)"


def test_operator_label_sparse_observable_single_and_sum():
    assert pe._operator_label(SparseObservable("X")) == "X0"
    assert pe._operator_label(SO_ZZ_XI) == "(Z0 X1 + Z1)"


def test_get_default_label_scalar_and_list():
    assert pe._get_default_label(SparsePauliOp("X")) == "exp(-it X)"
    assert pe._get_default_label(SparseObservable("X")) == "exp(-it X0)"
    assert pe._get_default_label([SparsePauliOp("X"), SparsePauliOp("Z")]) == "exp(-it [X, Z])"


# --------------------------------------------------------------------------- #
# _merge_two_pauli_evolutions
# --------------------------------------------------------------------------- #


def test_merge_rejects_non_pauli_evolution_gates():
    from qiskit.circuit.library import XGate

    gate = PauliEvolutionGate(SparsePauliOp("X"))
    assert pe._merge_two_pauli_evolutions(gate, XGate()) is None
    assert pe._merge_two_pauli_evolutions("not-a-gate", gate) is None
    assert pe._merge_two_pauli_evolutions(gate, None) is None


def test_merge_sparse_pauli_op_equal_operators():
    op = SparsePauliOp(["XZ", "ZI"], coeffs=[0.5, 1.0])
    g1 = PauliEvolutionGate(op, time=0.2)
    g2 = PauliEvolutionGate(op, time=0.3)
    merged = pe._merge_two_pauli_evolutions(g1, g2)

    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(0.5)
    assert merged.operator == op


def test_merge_sparse_pauli_op_non_equivalent_returns_none():
    g1 = PauliEvolutionGate(SparsePauliOp("X"), time=0.2)
    g2 = PauliEvolutionGate(SparsePauliOp("Z"), time=0.3)
    assert pe._merge_two_pauli_evolutions(g1, g2) is None


def test_merge_sparse_observable_equal_operators():
    op = SparseObservable.from_sparse_pauli_op(SparsePauliOp(["XZ", "ZI"], coeffs=[0.5, 1.0]))
    g1 = PauliEvolutionGate(op, time=1.5)
    g2 = PauliEvolutionGate(op, time=-0.5)
    merged = pe._merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(1.0)


def test_merge_sparse_observable_non_equal_returns_none():
    g1 = PauliEvolutionGate(SparseObservable("X"))
    g2 = PauliEvolutionGate(SparseObservable("Z"))
    assert pe._merge_two_pauli_evolutions(g1, g2) is None


def test_merge_mixed_operator_representation_returns_none():
    g1 = PauliEvolutionGate(SparseObservable("X"))
    g2 = PauliEvolutionGate(SparsePauliOp("X"))
    # mixed representations compare with == which is False -> cannot merge
    assert pe._merge_two_pauli_evolutions(g1, g2) is None


# --------------------------------------------------------------------------- #
# _pauli_rotation_trace_and_dim
# --------------------------------------------------------------------------- #


def test_rotation_trace_rejects_non_gate_and_parameterized():
    assert pe._pauli_rotation_trace_and_dim("nope") is None
    theta = Parameter("theta")
    gate = PauliEvolutionGate(SparsePauliOp("Z"), time=theta)
    assert pe._pauli_rotation_trace_and_dim(gate) is None


def test_rotation_trace_single_sparse_pauli_op_term():
    gate = PauliEvolutionGate(SparsePauliOp("Z"), time=0.5)
    trace, dim = pe._pauli_rotation_trace_and_dim(gate)
    assert dim == 2
    assert trace == pytest.approx(np.cos(0.5))


def test_rotation_trace_counts_non_identity_qubits():
    gate = PauliEvolutionGate(SparsePauliOp("IZ"), time=0.25)
    trace, dim = pe._pauli_rotation_trace_and_dim(gate)
    assert dim == 2
    assert trace == pytest.approx(np.cos(0.25))


def test_rotation_trace_identity_term():
    gate = PauliEvolutionGate(SparsePauliOp("I"), time=0.3)
    trace, dim = pe._pauli_rotation_trace_and_dim(gate)
    assert dim == 1
    assert trace == pytest.approx(np.exp(-1j * 0.3))


def test_rotation_trace_sum_of_paulis_returns_none():
    gate = PauliEvolutionGate(SparsePauliOp(["X", "Z"]), time=0.3)
    assert pe._pauli_rotation_trace_and_dim(gate) is None


def test_rotation_trace_list_single_element_is_accepted():
    gate = PauliEvolutionGate([SparsePauliOp("X")], time=0.2)
    assert pe._pauli_rotation_trace_and_dim(gate) == pytest.approx((np.cos(0.2), 2))


def test_rotation_trace_list_multiple_elements_returns_none():
    gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.2)
    assert pe._pauli_rotation_trace_and_dim(gate) is None


def test_rotation_trace_sparse_observable_single_term():
    gate = PauliEvolutionGate(SparseObservable("Z"), time=0.4)
    trace, dim = pe._pauli_rotation_trace_and_dim(gate)
    assert dim == 2
    assert trace == pytest.approx(np.cos(0.4))


def test_rotation_trace_sparse_observable_with_projector_returns_none():
    gate = PauliEvolutionGate(SparseObservable("0"), time=0.4)
    assert pe._pauli_rotation_trace_and_dim(gate) is None


def test_rotation_trace_sparse_observable_multiterm_returns_none():
    gate = PauliEvolutionGate(SO_ZZ_XI, time=0.4)
    assert pe._pauli_rotation_trace_and_dim(gate) is None


# --------------------------------------------------------------------------- #
# synthesis / definition
# --------------------------------------------------------------------------- #


def test_definition_uses_synthesis():
    gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
    definition = gate.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == gate.num_qubits
    assert len(definition.data) > 0
    assert definition == LieTrotter().synthesize(gate)


def test_definition_respects_custom_synthesis():
    synth = LieTrotter(reps=2)
    gate = PauliEvolutionGate(SparsePauliOp(["ZZ", "XI"], coeffs=[0.5, -0.25]), synthesis=synth)
    assert gate.synthesis is synth
    assert gate.definition == synth.synthesize(gate)
