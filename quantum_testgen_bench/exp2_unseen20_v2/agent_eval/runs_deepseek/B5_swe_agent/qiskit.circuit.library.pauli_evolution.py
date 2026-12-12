"""Deterministic unit tests for qiskit.circuit.library.pauli_evolution."""

from __future__ import annotations

import numpy as np
import pytest
import scipy as sc

from qiskit.circuit import Parameter, ParameterExpression, QuantumCircuit
from qiskit.circuit.library.pauli_evolution import (
    PauliEvolutionGate,
    _get_default_label,
    _merge_two_pauli_evolutions,
    _operator_label,
    _pauli_rotation_trace_and_dim,
    _sparse_term_label,
    _to_sparse_observable,
    _to_sparse_op,
)
from qiskit.quantum_info import Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _dense_expm(operator, time):
    """Reference dense matrix exponential e^{-i t H}."""
    mat = operator.to_matrix(sparse=True)
    return sc.sparse.linalg.expm(-1j * time * mat).toarray()


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------
class TestConstruction:
    def test_basic_sparse_pauli_op(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.2)
        assert gate.name == "PauliEvolution"
        assert gate.num_qubits == 1
        assert gate.time == 0.2
        assert gate.params == [0.2]
        assert isinstance(gate.operator, SparsePauliOp)

    def test_default_time_is_one(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert gate.time == 1.0

    def test_pauli_input_is_converted(self):
        gate = PauliEvolutionGate(Pauli("Y"), time=0.1)
        assert isinstance(gate.operator, SparsePauliOp)
        assert gate.operator.paulis.to_labels() == ["Y"]

    def test_sparse_observable_input_preserved(self):
        obs = SparseObservable("XZ")
        gate = PauliEvolutionGate(obs, time=0.3)
        assert gate.operator is obs
        assert gate.num_qubits == 2

    def test_list_input(self):
        gate = PauliEvolutionGate([SparsePauliOp("XY"), SparsePauliOp("ZZ")], time=0.5)
        assert isinstance(gate.operator, list)
        assert len(gate.operator) == 2
        assert gate.num_qubits == 2

    def test_list_input_mixed_types(self):
        gate = PauliEvolutionGate([Pauli("X"), SparseObservable("Z")])
        assert isinstance(gate.operator, list)
        assert all(isinstance(op, (SparsePauliOp, SparseObservable)) for op in gate.operator)

    def test_custom_label(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), label="mylabel")
        assert gate.label == "mylabel"

    def test_default_synthesis_is_lie_trotter(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert isinstance(gate.synthesis, LieTrotter)

    def test_custom_synthesis(self):
        synth = LieTrotter(reps=2)
        gate = PauliEvolutionGate(SparsePauliOp("X"), synthesis=synth)
        assert gate.synthesis is synth

    def test_int_time_is_cast_to_float(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=2)
        assert isinstance(gate.time, float)
        assert gate.time == 2.0

    def test_parameterized_time(self):
        param = Parameter("t")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=param)
        assert gate.is_parameterized()
        assert gate.time is param

    def test_empty_list_raises(self):
        with pytest.raises(ValueError, match="cannot be an empty list"):
            PauliEvolutionGate([])

    def test_mismatched_qubit_counts_raises(self):
        with pytest.raises(ValueError, match="same number of qubits"):
            PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("XY")])

    def test_unsupported_operator_type_raises(self):
        with pytest.raises(ValueError, match="Unsupported operator type"):
            PauliEvolutionGate("X")

    def test_complex_coefficients_raise(self):
        with pytest.raises(ValueError, match="complex coefficients"):
            PauliEvolutionGate(SparsePauliOp("X", coeffs=[1j]))

    def test_parameter_expression_coefficients_raise(self):
        with pytest.raises(ValueError, match="ParameterExpression"):
            PauliEvolutionGate(SparsePauliOp("X", coeffs=[Parameter("a")]))

    def test_unsupported_type_in_list_raises(self):
        with pytest.raises(ValueError, match="Unsupported operator type"):
            PauliEvolutionGate([SparsePauliOp("X"), "Z"])


# ---------------------------------------------------------------------------
# time property
# ---------------------------------------------------------------------------
class TestTimeProperty:
    def test_time_getter(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.7)
        assert gate.time == 0.7

    def test_time_setter(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.7)
        gate.time = 1.5
        assert gate.time == 1.5
        assert gate.params == [1.5]

    def test_time_setter_with_parameter(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        param = Parameter("t")
        gate.time = param
        assert gate.time is param


# ---------------------------------------------------------------------------
# to_matrix
# ---------------------------------------------------------------------------
class TestToMatrix:
    def test_single_pauli_matches_reference(self):
        op = SparsePauliOp("X")
        gate = PauliEvolutionGate(op, time=0.2)
        np.testing.assert_allclose(gate.to_matrix(), _dense_expm(op, 0.2), atol=1e-12)

    def test_multi_qubit_matches_reference(self):
        op = SparsePauliOp(["XZ", "ZI"], coeffs=[0.5, -0.3])
        gate = PauliEvolutionGate(op, time=0.4)
        np.testing.assert_allclose(gate.to_matrix(), _dense_expm(op, 0.4), atol=1e-12)

    def test_list_operator_sums_terms(self):
        ops = [SparsePauliOp("XY"), SparsePauliOp("ZZ")]
        gate = PauliEvolutionGate(ops, time=0.3)
        total = ops[0] + ops[1]
        np.testing.assert_allclose(gate.to_matrix(), _dense_expm(total, 0.3), atol=1e-12)

    def test_sparse_observable_matches_reference(self):
        obs = SparseObservable("XZ")
        gate = PauliEvolutionGate(obs, time=0.25)
        ref = _dense_expm(SparsePauliOp.from_sparse_observable(obs), 0.25)
        np.testing.assert_allclose(gate.to_matrix(), ref, atol=1e-12)

    def test_matrix_is_unitary(self):
        op = SparsePauliOp(["XZ", "ZI"], coeffs=[0.5, -0.3])
        gate = PauliEvolutionGate(op, time=0.4)
        mat = gate.to_matrix()
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), atol=1e-12)

    def test_zero_time_is_identity(self):
        gate = PauliEvolutionGate(SparsePauliOp("XZ"), time=0.0)
        np.testing.assert_allclose(gate.to_matrix(), np.eye(4), atol=1e-12)

    def test_numeric_parameter_expression(self):
        param = Parameter("t")
        # a ParameterExpression that is fully numeric (no free parameters)
        numeric = (2 * param).bind({param: 0.3})
        assert isinstance(numeric, ParameterExpression)
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=numeric)
        np.testing.assert_allclose(
            gate.to_matrix(), _dense_expm(SparsePauliOp("X"), 0.6), atol=1e-12
        )

    def test_non_numeric_parameter_raises(self):
        param = Parameter("t")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=param)
        with pytest.raises(ValueError, match="non-numeric parameter"):
            gate.to_matrix()

    def test_list_of_sparse_observables(self):
        ops = [SparseObservable("XZ"), SparseObservable("ZI")]
        gate = PauliEvolutionGate(ops, time=0.3)
        total = SparsePauliOp.from_sparse_observable(ops[0]) + SparsePauliOp.from_sparse_observable(
            ops[1]
        )
        np.testing.assert_allclose(gate.to_matrix(), _dense_expm(total, 0.3), atol=1e-12)

    def test_matrix_shape_matches_num_qubits(self):
        gate = PauliEvolutionGate(SparsePauliOp("XYZ"), time=0.1)
        assert gate.to_matrix().shape == (8, 8)

    def test_negative_time_matches_reference(self):
        op = SparsePauliOp("XZ")
        gate = PauliEvolutionGate(op, time=-0.35)
        np.testing.assert_allclose(gate.to_matrix(), _dense_expm(op, -0.35), atol=1e-12)


# ---------------------------------------------------------------------------
# inverse / power / repeat
# ---------------------------------------------------------------------------
class TestInversePower:
    def test_inverse_flips_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.4)
        inv = gate.inverse()
        assert isinstance(inv, PauliEvolutionGate)
        assert inv.time == -0.4

    def test_inverse_preserves_synthesis(self):
        synth = LieTrotter(reps=3)
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.4, synthesis=synth)
        assert gate.inverse().synthesis is synth

    def test_inverse_matrix_is_adjoint(self):
        gate = PauliEvolutionGate(SparsePauliOp("XZ"), time=0.4)
        np.testing.assert_allclose(
            gate.inverse().to_matrix(), gate.to_matrix().conj().T, atol=1e-12
        )

    def test_power_scales_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.4)
        powered = gate.power(2.5)
        assert isinstance(powered, PauliEvolutionGate)
        assert powered.time == pytest.approx(1.0)

    def test_power_preserves_synthesis(self):
        synth = LieTrotter(reps=3)
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.4, synthesis=synth)
        assert gate.power(2).synthesis is synth

    def test_power_matrix_matches(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.4)
        powered = gate.power(2.0)
        np.testing.assert_allclose(
            powered.to_matrix(), _dense_expm(SparsePauliOp("X"), 0.8), atol=1e-12
        )

    def test_return_repeat_equals_power(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.4)
        assert gate._return_repeat(3).time == pytest.approx(gate.power(3).time)

    def test_inverse_annotated_flag_ignored(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.4)
        assert gate.inverse(annotated=True).time == -0.4

    def test_power_annotated_flag_ignored(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.4)
        assert gate.power(2, annotated=True).time == pytest.approx(0.8)

    def test_power_zero_is_identity(self):
        gate = PauliEvolutionGate(SparsePauliOp("XZ"), time=0.4)
        np.testing.assert_allclose(gate.power(0).to_matrix(), np.eye(4), atol=1e-12)

    def test_inverse_twice_restores_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.4)
        assert gate.inverse().inverse().time == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# control
# ---------------------------------------------------------------------------
class TestControl:
    def test_default_control_state(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"), time=0.2)
        ctrl = gate.control(2)
        assert isinstance(ctrl, PauliEvolutionGate)
        assert ctrl.num_qubits == 3
        assert isinstance(ctrl.operator, SparseObservable)

    def test_control_state_int(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"), time=0.2)
        ctrl = gate.control(2, ctrl_state=1)
        assert ctrl.num_qubits == 3

    def test_control_state_string(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"), time=0.2)
        ctrl = gate.control(2, ctrl_state="01")
        assert ctrl.num_qubits == 3

    def test_control_state_length_mismatch_raises(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"), time=0.2)
        with pytest.raises(ValueError, match="must match"):
            gate.control(2, ctrl_state="0")

    def test_control_preserves_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"), time=0.2)
        assert gate.control(1).time == 0.2

    def test_control_preserves_synthesis(self):
        synth = LieTrotter(reps=2)
        gate = PauliEvolutionGate(SparsePauliOp("Z"), time=0.2, synthesis=synth)
        assert gate.control(1).synthesis is synth

    def test_control_list_operator(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")])
        ctrl = gate.control(1)
        assert isinstance(ctrl.operator, list)
        assert len(ctrl.operator) == 2
        assert all(isinstance(op, SparseObservable) for op in ctrl.operator)

    def test_control_custom_label(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"), time=0.2)
        ctrl = gate.control(1, label="ctrl")
        assert ctrl.label == "ctrl"

    def test_control_state_zero(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        ctrl = gate.control(1, ctrl_state=0)
        # control operator should be the |0> projector
        assert "0_0" in str(ctrl.operator)

    def test_control_sparse_observable_operator(self):
        gate = PauliEvolutionGate(SparseObservable("X"), time=0.3)
        ctrl = gate.control(1)
        assert isinstance(ctrl.operator, SparseObservable)
        assert ctrl.num_qubits == 2

    def test_control_pauli_operator(self):
        gate = PauliEvolutionGate(Pauli("X"), time=0.3)
        ctrl = gate.control(1)
        assert isinstance(ctrl.operator, SparseObservable)
        assert ctrl.num_qubits == 2

    def test_control_annotated_flag_ignored(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        ctrl = gate.control(1, annotated=True)
        assert isinstance(ctrl, PauliEvolutionGate)

    def test_control_matrix_is_block_diagonal(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        ctrl = gate.control(1)
        mat = ctrl.to_matrix()
        # The control qubit is qubit 0 (least significant bit in little-endian
        # ordering). When it is |0> the evolution is the identity, when it is
        # |1> the original evolution is applied.
        idx0 = [0, 2]  # control = 0
        idx1 = [1, 3]  # control = 1
        np.testing.assert_allclose(mat[np.ix_(idx0, idx0)], np.eye(2), atol=1e-12)
        np.testing.assert_allclose(mat[np.ix_(idx1, idx1)], gate.to_matrix(), atol=1e-12)
        np.testing.assert_allclose(mat[np.ix_(idx0, idx1)], np.zeros((2, 2)), atol=1e-12)
        np.testing.assert_allclose(mat[np.ix_(idx1, idx0)], np.zeros((2, 2)), atol=1e-12)


# ---------------------------------------------------------------------------
# _define
# ---------------------------------------------------------------------------
class TestDefine:
    def test_define_uses_synthesis(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.1)
        gate._define()
        assert gate.definition is not None
        assert gate.definition.num_qubits == 1

    def test_define_in_circuit(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.1)
        circuit = QuantumCircuit(1)
        circuit.append(gate, [0])
        decomposed = circuit.decompose()
        assert decomposed.size() > 0


# ---------------------------------------------------------------------------
# validate_parameter
# ---------------------------------------------------------------------------
class TestValidateParameter:
    def test_int_becomes_float(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert isinstance(gate.validate_parameter(3), float)
        assert gate.validate_parameter(3) == 3.0

    def test_float_passthrough(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert gate.validate_parameter(1.5) == 1.5

    def test_parameter_expression_passthrough(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        param = Parameter("t")
        assert gate.validate_parameter(param) is param


# ---------------------------------------------------------------------------
# _extract_sparse_observable
# ---------------------------------------------------------------------------
class TestExtractSparseObservable:
    def test_single_operator(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        obs = gate._extract_sparse_observable()
        assert isinstance(obs, SparseObservable)

    def test_list_operator_sums(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")])
        obs = gate._extract_sparse_observable()
        assert isinstance(obs, SparseObservable)
        expected = SparseObservable.from_sparse_pauli_op(SparsePauliOp("X") + SparsePauliOp("Z"))
        assert obs == expected

    def test_sparse_observable_passthrough(self):
        obs = SparseObservable("XZ")
        gate = PauliEvolutionGate(obs)
        assert gate._extract_sparse_observable() == obs


# ---------------------------------------------------------------------------
# module-level helpers
# ---------------------------------------------------------------------------
class TestToSparseOp:
    def test_pauli(self):
        result = _to_sparse_op(Pauli("X"))
        assert isinstance(result, SparsePauliOp)

    def test_sparse_pauli_op(self):
        op = SparsePauliOp("X")
        assert _to_sparse_op(op) is op

    def test_sparse_observable(self):
        obs = SparseObservable("X")
        assert _to_sparse_op(obs) is obs

    def test_unsupported(self):
        with pytest.raises(ValueError, match="Unsupported operator type"):
            _to_sparse_op(123)

    def test_complex_coeffs(self):
        with pytest.raises(ValueError, match="complex coefficients"):
            _to_sparse_op(SparsePauliOp("X", coeffs=[2j]))

    def test_parameter_expression_coeffs(self):
        with pytest.raises(ValueError, match="ParameterExpression"):
            _to_sparse_op(SparsePauliOp("X", coeffs=[Parameter("a")]))


class TestToSparseObservable:
    def test_from_sparse_pauli_op(self):
        result = _to_sparse_observable(SparsePauliOp("X"))
        assert isinstance(result, SparseObservable)

    def test_passthrough(self):
        obs = SparseObservable("X")
        assert _to_sparse_observable(obs) is obs


class TestLabels:
    def test_operator_label_single_sparse_pauli_op(self):
        assert _operator_label(SparsePauliOp("X")) == "X"

    def test_operator_label_multi_sparse_pauli_op(self):
        assert _operator_label(SparsePauliOp("X") + SparsePauliOp("Z")) == "(X + Z)"

    def test_operator_label_single_sparse_observable(self):
        assert _operator_label(SparseObservable("XZ")) == "Z0 X1"

    def test_operator_label_multi_sparse_observable(self):
        label = _operator_label(SparseObservable("XZ") + SparseObservable("ZI"))
        assert label.startswith("(") and label.endswith(")")

    def test_sparse_term_label(self):
        obs = SparseObservable("XZ")
        assert _sparse_term_label(obs[0]) == "Z0 X1"

    def test_get_default_label_single(self):
        assert _get_default_label(SparsePauliOp("X")) == "exp(-it X)"

    def test_get_default_label_list(self):
        label = _get_default_label([SparsePauliOp("X"), SparsePauliOp("Z")])
        assert label == "exp(-it [X, Z])"

    def test_default_label_used_in_gate(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert gate.label == "exp(-it X)"

    def test_default_label_multi_term_sparse_pauli_op(self):
        gate = PauliEvolutionGate(SparsePauliOp("X") + SparsePauliOp("Z"))
        assert gate.label == "exp(-it (X + Z))"

    def test_default_label_sparse_observable(self):
        gate = PauliEvolutionGate(SparseObservable("XZ"))
        assert gate.label == "exp(-it Z0 X1)"

    def test_default_label_list_of_observables(self):
        gate = PauliEvolutionGate([SparseObservable("XZ"), SparseObservable("ZI")])
        assert gate.label == "exp(-it [Z0 X1, Z1])"

    def test_sparse_term_label_with_indices(self):
        obs = SparseObservable("XZY")
        assert _sparse_term_label(obs[0]) == "Y0 Z1 X2"


class TestMergeTwoPauliEvolutions:
    def test_merge_sparse_pauli_op(self):
        g1 = PauliEvolutionGate(SparsePauliOp("X"), time=0.1)
        g2 = PauliEvolutionGate(SparsePauliOp("X"), time=0.2)
        merged = _merge_two_pauli_evolutions(g1, g2)
        assert isinstance(merged, PauliEvolutionGate)
        assert merged.time == pytest.approx(0.3)

    def test_merge_sparse_observable(self):
        g1 = PauliEvolutionGate(SparseObservable("X"), time=0.1)
        g2 = PauliEvolutionGate(SparseObservable("X"), time=0.2)
        merged = _merge_two_pauli_evolutions(g1, g2)
        assert merged is not None
        assert merged.time == pytest.approx(0.3)

    def test_no_merge_different_operators(self):
        g1 = PauliEvolutionGate(SparsePauliOp("X"), time=0.1)
        g2 = PauliEvolutionGate(SparsePauliOp("Z"), time=0.2)
        assert _merge_two_pauli_evolutions(g1, g2) is None

    def test_no_merge_non_gate(self):
        g1 = PauliEvolutionGate(SparsePauliOp("X"), time=0.1)
        assert _merge_two_pauli_evolutions(g1, "not a gate") is None
        assert _merge_two_pauli_evolutions("not a gate", g1) is None

    def test_no_merge_mixed_operator_types(self):
        g1 = PauliEvolutionGate(SparsePauliOp("X"), time=0.1)
        g2 = PauliEvolutionGate(SparseObservable("X"), time=0.2)
        assert _merge_two_pauli_evolutions(g1, g2) is None

    def test_merge_list_operators(self):
        g1 = PauliEvolutionGate([SparsePauliOp("X")], time=0.1)
        g2 = PauliEvolutionGate([SparsePauliOp("X")], time=0.2)
        merged = _merge_two_pauli_evolutions(g1, g2)
        assert isinstance(merged, PauliEvolutionGate)
        assert merged.time == pytest.approx(0.3)

    def test_merge_sparse_observable_canonical(self):
        g1 = PauliEvolutionGate(SparseObservable("X") + SparseObservable("X"), time=0.1)
        g2 = PauliEvolutionGate(SparseObservable("X") * 2, time=0.2)
        merged = _merge_two_pauli_evolutions(g1, g2)
        assert merged is not None
        assert merged.time == pytest.approx(0.3)

    def test_merge_equivalent_sparse_pauli_op(self):
        g1 = PauliEvolutionGate(SparsePauliOp("X") + SparsePauliOp("Z"), time=0.1)
        g2 = PauliEvolutionGate(SparsePauliOp("Z") + SparsePauliOp("X"), time=0.2)
        merged = _merge_two_pauli_evolutions(g1, g2)
        assert merged is not None
        assert merged.time == pytest.approx(0.3)


class TestPauliRotationTraceAndDim:
    def test_non_gate_returns_none(self):
        assert _pauli_rotation_trace_and_dim("x") is None

    def test_parameterized_returns_none(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=Parameter("t"))
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_single_pauli(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.1)
        result = _pauli_rotation_trace_and_dim(gate)
        assert result is not None
        trace, dim = result
        assert dim == 2
        assert trace == pytest.approx(np.cos(0.1))

    def test_identity_pauli(self):
        gate = PauliEvolutionGate(SparsePauliOp("II"), time=0.1)
        result = _pauli_rotation_trace_and_dim(gate)
        assert result is not None
        trace, dim = result
        assert dim == 1
        assert trace == pytest.approx(np.exp(-1j * 0.1))

    def test_multi_qubit_pauli(self):
        gate = PauliEvolutionGate(SparsePauliOp("XZ"), time=0.1)
        result = _pauli_rotation_trace_and_dim(gate)
        assert result is not None
        trace, dim = result
        assert dim == 4
        assert trace == pytest.approx(np.cos(0.1))

    def test_sum_of_paulis_returns_none(self):
        gate = PauliEvolutionGate(SparsePauliOp("X") + SparsePauliOp("Z"))
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_list_single_element(self):
        gate = PauliEvolutionGate([SparsePauliOp("X")], time=0.1)
        result = _pauli_rotation_trace_and_dim(gate)
        assert result is not None
        assert result[1] == 2

    def test_list_multiple_elements_returns_none(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")])
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_sparse_observable_single_term(self):
        gate = PauliEvolutionGate(SparseObservable("XZ"), time=0.1)
        result = _pauli_rotation_trace_and_dim(gate)
        assert result is not None
        assert result[1] == 4

    def test_sparse_observable_projector_returns_none(self):
        gate = PauliEvolutionGate(SparseObservable("0"))
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_sparse_observable_multi_term_returns_none(self):
        gate = PauliEvolutionGate(SparseObservable("XZ") + SparseObservable("ZI"))
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_sparse_observable_with_coefficient(self):
        gate = PauliEvolutionGate(SparseObservable("XZ") * 0.5, time=0.2)
        result = _pauli_rotation_trace_and_dim(gate)
        assert result is not None
        trace, dim = result
        assert dim == 4
        assert trace == pytest.approx(np.cos(0.5 * 0.2))

    def test_sparse_observable_plus_projector_returns_none(self):
        gate = PauliEvolutionGate(SparseObservable("+"))
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_sparse_observable_left_projector_returns_none(self):
        gate = PauliEvolutionGate(SparseObservable("l"))
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_trace_matches_actual_matrix_trace(self):
        gate = PauliEvolutionGate(SparsePauliOp("XZ"), time=0.1)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        mat = gate.to_matrix()
        assert trace == pytest.approx(np.trace(mat) / dim)


# ---------------------------------------------------------------------------
# integration
# ---------------------------------------------------------------------------
class TestIntegration:
    def test_gate_in_circuit(self):
        op = SparsePauliOp(["ZZ", "XI"], coeffs=[1.0, -0.1])
        gate = PauliEvolutionGate(op, time=0.2)
        circuit = QuantumCircuit(2)
        circuit.append(gate, range(2))
        assert circuit.size() == 1
        assert circuit.data[0].operation is gate

    def test_operator_roundtrip(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.2)
        assert gate.operator == SparsePauliOp("X")

    def test_equality(self):
        g1 = PauliEvolutionGate(SparsePauliOp("X"), time=0.2)
        g2 = PauliEvolutionGate(SparsePauliOp("X"), time=0.2)
        assert g1 == g2

    def test_inequality_different_time(self):
        g1 = PauliEvolutionGate(SparsePauliOp("X"), time=0.2)
        g2 = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        assert g1 != g2
