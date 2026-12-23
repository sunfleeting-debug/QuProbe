from __future__ import annotations

# === Segment 0 ===
"""Unit tests for qiskit.circuit.library.pauli_evolution."""


import copy

import numpy as np
import pytest
from scipy.linalg import expm

from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.circuit.library.pauli_evolution import (
    _get_default_label,
    _merge_two_pauli_evolutions,
    _operator_label,
    _pauli_rotation_trace_and_dim,
    _sparse_term_label,
    _to_sparse_observable,
    _to_sparse_op,
)
from qiskit.quantum_info import Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, SuzukiTrotter

pytestmark = pytest.mark.filterwarnings("ignore::scipy.sparse.SparseEfficiencyWarning")

X_MAT = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
Z_MAT = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_from_pauli(self):
        gate = PauliEvolutionGate(Pauli("X"))
        assert gate.name == "PauliEvolution"
        assert gate.num_qubits == 1
        assert gate.params == [1.0]
        assert gate.time == 1.0
        assert gate.label == "exp(-it X)"
        # Pauli inputs are converted to SparsePauliOp
        assert isinstance(gate.operator, SparsePauliOp)

    def test_from_sparse_pauli_op(self):
        op = SparsePauliOp("ZZ") - 0.1 * SparsePauliOp("XI")
        gate = PauliEvolutionGate(op, time=0.2)
        assert gate.num_qubits == 2
        assert gate.time == 0.2
        assert gate.label == "exp(-it (ZZ + XI))"
        assert gate.operator is op

    def test_from_sparse_observable(self):
        op = SparseObservable("X")
        gate = PauliEvolutionGate(op, time=0.2)
        assert gate.num_qubits == 1
        assert gate.label == "exp(-it X0)"
        assert gate.operator is op

    def test_from_list_of_operators(self):
        ops = [SparsePauliOp("XY"), SparsePauliOp("ZZ")]
        gate = PauliEvolutionGate(ops, time=0.5)
        assert gate.num_qubits == 2
        assert gate.label == "exp(-it [XY, ZZ])"
        assert isinstance(gate.operator, list)
        assert len(gate.operator) == 2

    def test_from_list_of_paulis(self):
        gate = PauliEvolutionGate([Pauli("X"), Pauli("Z")])
        assert gate.num_qubits == 1
        assert gate.label == "exp(-it [X, Z])"
        assert all(isinstance(op, SparsePauliOp) for op in gate.operator)

    def test_from_list_of_sparse_observables(self):
        gate = PauliEvolutionGate([SparseObservable("X"), SparseObservable("Z")])
        assert gate.num_qubits == 1
        assert gate.label == "exp(-it [X0, Z0])"

    def test_custom_label(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), label="my label")
        assert gate.label == "my label"

    def test_default_synthesis_is_lie_trotter(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert isinstance(gate.synthesis, LieTrotter)

    def test_custom_synthesis(self):
        synthesis = SuzukiTrotter(order=2, reps=3)
        gate = PauliEvolutionGate(SparsePauliOp("X"), synthesis=synthesis)
        assert gate.synthesis is synthesis

    def test_int_time_is_converted_to_float(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=2)
        assert isinstance(gate.time, float)
        assert gate.time == 2.0

    def test_parameterized_time(self):
        theta = Parameter("theta")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=theta)
        assert gate.is_parameterized()
        assert gate.time is theta
        assert gate.params == [theta]

    def test_empty_list_raises(self):
        with pytest.raises(ValueError, match="cannot be an empty list"):
            PauliEvolutionGate([])

    def test_mismatched_num_qubits_in_list_raises(self):
        with pytest.raises(ValueError, match="same number of qubits"):
            PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("ZZ")])

    @pytest.mark.parametrize("bad", ["X", 1, None, np.eye(2)])
    def test_unsupported_operator_type_raises(self, bad):
        with pytest.raises(ValueError, match="Unsupported operator type"):
            PauliEvolutionGate(bad)

    def test_complex_coefficients_raise(self):
        with pytest.raises(ValueError, match="complex coefficients"):
            PauliEvolutionGate(SparsePauliOp("X", coeffs=[1j]))

    def test_complex_coefficients_in_sparse_observable_raise(self):
        with pytest.raises(ValueError, match="complex coefficients"):
            PauliEvolutionGate(SparseObservable("X") * 1j)

    def test_parameter_expression_coefficients_raise(self):
        theta = Parameter("theta")
        with pytest.raises(ValueError, match="ParameterExpression"):
            PauliEvolutionGate(SparsePauliOp("X", coeffs=[theta]))

    def test_negative_pauli_phase_is_supported(self):
        gate = PauliEvolutionGate(Pauli("-X"))
        assert np.isclose(gate.operator.coeffs[0].real, -1.0)
        assert gate.label == "exp(-it X)"

    def test_real_valued_complex_coefficients_are_allowed(self):
        gate = PauliEvolutionGate(SparsePauliOp("X", coeffs=[1 + 0j]))
        assert gate.num_qubits == 1

    def test_equality_and_copy(self):
        gate1 = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        gate2 = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        gate3 = PauliEvolutionGate(SparsePauliOp("X"), time=0.4)
        assert gate1 == gate2
        assert gate1 != gate3
        assert copy.deepcopy(gate1) == gate1


# ---------------------------------------------------------------------------
# time property
# ---------------------------------------------------------------------------


class TestTimeProperty:
    def test_getter(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.25)
        assert gate.time == 0.25

    def test_setter(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.25)
        gate.time = 1.5
        assert gate.time == 1.5
        assert gate.params == [1.5]

    def test_setter_with_parameter(self):
        theta = Parameter("theta")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.25)
        gate.time = theta
        assert gate.time is theta
        assert gate.is_parameterized()

    def test_setter_int_is_validated(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.25)
        gate.time = 3
        assert gate.time == 3.0
        assert isinstance(gate.time, float)

    def test_setter_invalid_type_raises(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.25)
        with pytest.raises(CircuitError):
            gate.time = "not a number"


# ---------------------------------------------------------------------------
# to_matrix
# ---------------------------------------------------------------------------


class TestToMatrix:
    def test_single_pauli(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        np.testing.assert_allclose(gate.to_matrix(), expm(-1j * 0.3 * X_MAT), atol=1e-12)

    def test_multi_term_operator(self):
        op = SparsePauliOp("ZZ") - 0.1 * SparsePauliOp("XI")
        gate = PauliEvolutionGate(op, time=0.2)
        expected = expm(-1j * 0.2 * op.to_matrix())
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-12)

    def test_sparse_observable(self):
        gate = PauliEvolutionGate(SparseObservable("X"), time=0.3)
        np.testing.assert_allclose(gate.to_matrix(), expm(-1j * 0.3 * X_MAT), atol=1e-12)

    def test_list_of_operators_sums_terms(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.3)
        expected = expm(-1j * 0.3 * (X_MAT + Z_MAT))
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-12)

    def test_list_of_sparse_observables(self):
        gate = PauliEvolutionGate([SparseObservable("X"), SparseObservable("Z")], time=0.3)
        expected = expm(-1j * 0.3 * (X_MAT + Z_MAT))
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-12)

    def test_zero_time_is_identity(self):
        gate = PauliEvolutionGate(SparsePauliOp("X") + SparsePauliOp("Z"), time=0.0)
        np.testing.assert_allclose(gate.to_matrix(), np.eye(2), atol=1e-12)

    def test_numeric_parameter_expression(self):
        theta = Parameter("theta")
        bound = theta.bind({theta: 0.3})
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=bound)
        np.testing.assert_allclose(gate.to_matrix(), expm(-1j * 0.3 * X_MAT), atol=1e-12)

    def test_non_numeric_parameter_raises(self):
        theta = Parameter("theta")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=theta)
        with pytest.raises(ValueError, match="Cannot compute matrix with non-numeric parameter"):
            gate.to_matrix()

    def test_non_numeric_expression_raises(self):
        theta = Parameter("theta")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=1 + theta)
        with pytest.raises(ValueError, match="Cannot compute matrix with non-numeric parameter"):
            gate.to_matrix()

    def test_projector_observable(self):
        gate = PauliEvolutionGate(SparseObservable("0"), time=0.3)
        expected = np.diag([np.exp(-1j * 0.3), 1.0])
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-12)

    def test_result_is_dense_ndarray(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        matrix = gate.to_matrix()
        assert isinstance(matrix, np.ndarray)
        assert matrix.shape == (2, 2)

    def test_matrix_is_unitary(self):
        op = SparsePauliOp(["ZZ", "XI", "IY"], coeffs=[1.0, -0.1, 0.3])
        gate = PauliEvolutionGate(op, time=0.4)
        matrix = gate.to_matrix()
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(4), atol=1e-12)

    def test_zero_coefficient_operator_is_identity(self):
        gate = PauliEvolutionGate(SparsePauliOp("X", coeffs=[0.0]), time=0.7)
        np.testing.assert_allclose(gate.to_matrix(), np.eye(2), atol=1e-12)


# ---------------------------------------------------------------------------
# inverse / power / _return_repeat
# ---------------------------------------------------------------------------


class TestInversePowerRepeat:
    def test_inverse_flips_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        inverse = gate.inverse()
        assert isinstance(inverse, PauliEvolutionGate)
        assert inverse.time == -0.3
        assert inverse.operator is gate.operator

    def test_inverse_preserves_synthesis(self):
        synthesis = SuzukiTrotter(order=2)
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3, synthesis=synthesis)
        assert gate.inverse().synthesis is synthesis

    def test_inverse_matrix_is_adjoint(self):
        gate = PauliEvolutionGate(SparsePauliOp("ZZ") + SparsePauliOp("XI"), time=0.3)
        np.testing.assert_allclose(
            gate.inverse().to_matrix(), gate.to_matrix().conj().T, atol=1e-12
        )

    def test_double_inverse_restores_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        assert gate.inverse().inverse().time == pytest.approx(0.3)

    def test_inverse_annotated_flag_ignored(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        inverse = gate.inverse(annotated=True)
        assert isinstance(inverse, PauliEvolutionGate)
        assert inverse.time == -0.3

    def test_inverse_parameterized(self):
        theta = Parameter("theta")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=theta)
        assert gate.inverse().time == -theta

    def test_power_scales_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        powered = gate.power(2.5)
        assert isinstance(powered, PauliEvolutionGate)
        assert powered.time == pytest.approx(0.75)
        assert powered.operator is gate.operator

    def test_power_preserves_synthesis(self):
        synthesis = SuzukiTrotter(order=2)
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3, synthesis=synthesis)
        assert gate.power(2).synthesis is synthesis

    def test_power_zero_is_identity(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        np.testing.assert_allclose(gate.power(0).to_matrix(), np.eye(2), atol=1e-12)

    def test_power_matrix_matches_repeated_application(self):
        gate = PauliEvolutionGate(SparsePauliOp("X") + 0.5 * SparsePauliOp("Z"), time=0.3)
        matrix = gate.to_matrix()
        np.testing.assert_allclose(gate.power(2).to_matrix(), matrix @ matrix, atol=1e-12)

    def test_power_annotated_flag_ignored(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        powered = gate.power(2, annotated=True)
        assert isinstance(powered, PauliEvolutionGate)
        assert powered.time == pytest.approx(0.6)

    def test_power_parameterized(self):
        theta = Parameter("theta")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=theta)
        assert gate.power(2).time == 2 * theta

    def test_return_repeat_matches_power(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        repeated = gate._return_repeat(3)
        assert isinstance(repeated, PauliEvolutionGate)
        assert repeated.time == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# control
# ---------------------------------------------------------------------------


class TestControl:
    def test_default_control(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control()
        assert isinstance(controlled, PauliEvolutionGate)
        assert controlled.num_qubits == 2
        assert controlled.time == pytest.approx(0.3)

    def test_default_control_matrix(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control()
        expected = np.eye(4, dtype=complex)
        idx = [1, 3]
        expected[np.ix_(idx, idx)] = expm(-1j * 0.3 * X_MAT)
        np.testing.assert_allclose(controlled.to_matrix(), expected, atol=1e-12)

    def test_open_control_int(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control(1, ctrl_state=0)
        expected = np.eye(4, dtype=complex)
        idx = [0, 2]
        expected[np.ix_(idx, idx)] = expm(-1j * 0.3 * X_MAT)
        np.testing.assert_allclose(controlled.to_matrix(), expected, atol=1e-12)

    def test_ctrl_state_string(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control(2, ctrl_state="01")
        assert controlled.num_qubits == 3
        expected = np.eye(8, dtype=complex)
        idx = [1, 5]
        expected[np.ix_(idx, idx)] = expm(-1j * 0.3 * X_MAT)
        np.testing.assert_allclose(controlled.to_matrix(), expected, atol=1e-12)

    def test_ctrl_state_int_and_string_agree(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        from_int = gate.control(2, ctrl_state=1)
        from_str = gate.control(2, ctrl_state="01")
        assert from_int.operator == from_str.operator

    def test_ctrl_state_wrong_length_raises(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        with pytest.raises(ValueError, match="Length of ctrl_state"):
            gate.control(2, ctrl_state="1")

    def test_ctrl_state_empty_string_raises(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        with pytest.raises(ValueError, match="Length of ctrl_state"):
            gate.control(1, ctrl_state="")

    def test_num_ctrl_qubits_zero(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control(0)
        assert controlled.num_qubits == 1
        np.testing.assert_allclose(controlled.to_matrix(), gate.to_matrix(), atol=1e-12)

    def test_operator_becomes_sparse_observable(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control()
        assert isinstance(controlled.operator, SparseObservable)

    def test_control_of_sparse_observable(self):
        gate = PauliEvolutionGate(SparseObservable("X"), time=0.3)
        controlled = gate.control()
        assert isinstance(controlled.operator, SparseObservable)
        assert controlled.num_qubits == 2

    def test_control_of_list_of_operators(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.3)
        controlled = gate.control()
        assert isinstance(controlled.operator, list)
        assert len(controlled.operator) == 2
        assert all(isinstance(op, SparseObservable) for op in controlled.operator)
        assert controlled.num_qubits == 2

    def test_control_of_list_of_sparse_observables(self):
        gate = PauliEvolutionGate([SparseObservable("X"), SparseObservable("Z")], time=0.3)
        controlled = gate.control(1, ctrl_state=0)
        assert isinstance(controlled.operator, list)
        assert controlled.num_qubits == 2

    def test_control_label(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control(label="custom control")
        assert controlled.label == "custom control"

    def test_control_default_label(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control()
        assert controlled.label == "exp(-it 10 X1)"

    def test_control_preserves_synthesis(self):
        synthesis = SuzukiTrotter(order=2)
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3, synthesis=synthesis)
        assert gate.control().synthesis is synthesis

    def test_control_annotated_flag_ignored(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control(annotated=True)
        assert isinstance(controlled, PauliEvolutionGate)

    def test_control_parameterized_time(self):
        theta = Parameter("theta")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=theta)
        controlled = gate.control()
        assert controlled.time is theta
        assert controlled.is_parameterized()

    def test_control_of_pauli_input(self):
        gate = PauliEvolutionGate(Pauli("X"), time=0.3)
        controlled = gate.control()
        assert isinstance(controlled.operator, SparseObservable)
        assert controlled.num_qubits == 2


# ---------------------------------------------------------------------------
# definition / synthesis
# ---------------------------------------------------------------------------


class TestDefinition:
    def test_default_definition_is_trotter_circuit(self):
        op = SparsePauliOp("ZZ") + SparsePauliOp("XI")
        gate = PauliEvolutionGate(op, time=0.2)
        definition = gate.definition
        assert isinstance(definition, QuantumCircuit)
        assert definition.num_qubits == 2
        assert definition.count_ops() == {"rzz": 1, "rx": 1}

    def test_custom_synthesis_reps(self):
        op = SparsePauliOp("ZZ") + SparsePauliOp("XI")
        gate = PauliEvolutionGate(op, time=0.2, synthesis=LieTrotter(reps=2))
        assert gate.definition.count_ops() == {"rzz": 2, "rx": 2}

    def test_definition_is_cached(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.2)
        assert gate.definition is gate.definition

    def test_definition_with_parameterized_time(self):
        theta = Parameter("theta")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=theta)
        definition = gate.definition
        assert isinstance(definition, QuantumCircuit)
        assert definition.num_qubits == 1

    def test_append_to_circuit(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        circuit = QuantumCircuit(1)
        circuit.append(gate, [0])
        assert circuit.data[0].operation == gate
        assert circuit.decompose().count_ops() == {"rx": 1}


# ---------------------------------------------------------------------------
# validate_parameter
# ---------------------------------------------------------------------------


class TestValidateParameter:
    def test_int_is_converted_to_float(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        value = gate.validate_parameter(3)
        assert isinstance(value, float)
        assert value == 3.0

    def test_float_is_returned(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert gate.validate_parameter(2.5) == 2.5

    def test_parameter_expression_is_returned(self):
        theta = Parameter("theta")
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert gate.validate_parameter(theta) is theta

    @pytest.mark.parametrize("bad", ["abc", None, [1.0]])
    def test_invalid_parameter_raises(self, bad):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        with pytest.raises(CircuitError):
            gate.validate_parameter(bad)


# ---------------------------------------------------------------------------
# _extract_sparse_observable
# ---------------------------------------------------------------------------


class TestExtractSparseObservable:
    def test_from_sparse_pauli_op(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        extracted = gate._extract_sparse_observable()
        assert isinstance(extracted, SparseObservable)
        assert extracted == SparseObservable("X")

    def test_from_sparse_observable(self):
        op = SparseObservable("X")
        gate = PauliEvolutionGate(op, time=0.3)
        assert gate._extract_sparse_observable() == op

    def test_from_list_sums_operators(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.3)
        extracted = gate._extract_sparse_observable()
        assert extracted == SparseObservable("X") + SparseObservable("Z")

    def test_from_list_of_sparse_observables(self):
        gate = PauliEvolutionGate([SparseObservable("X"), SparseObservable("Z")], time=0.3)
        extracted = gate._extract_sparse_observable()
        assert extracted == SparseObservable("X") + SparseObservable("Z")

    def test_from_list_of_paulis(self):
        gate = PauliEvolutionGate([Pauli("X"), Pauli("Y")], time=0.3)
        extracted = gate._extract_sparse_observable()
        assert extracted == SparseObservable("X") + SparseObservable("Y")


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


class TestToSparseOp:
    def test_pauli_converted_to_sparse_pauli_op(self):
        result = _to_sparse_op(Pauli("X"))
        assert isinstance(result, SparsePauliOp)
        assert result.paulis.to_labels() == ["X"]

    def test_sparse_pauli_op_preserved(self):
        op = SparsePauliOp("X")
        assert _to_sparse_op(op) is op

    def test_sparse_observable_preserved(self):
        op = SparseObservable("X")
        assert _to_sparse_op(op) is op

    def test_unsupported_type_raises(self):
        with pytest.raises(ValueError, match="Unsupported operator type"):
            _to_sparse_op(42)

    def test_complex_coefficients_raise(self):
        with pytest.raises(ValueError, match="complex coefficients"):
            _to_sparse_op(SparsePauliOp("X", coeffs=[2j]))

    def test_parameter_coefficients_raise(self):
        theta = Parameter("theta")
        with pytest.raises(ValueError, match="ParameterExpression"):
            _to_sparse_op(SparsePauliOp("X", coeffs=[theta]))

    def test_real_complex_typed_coefficients_allowed(self):
        result = _to_sparse_op(SparsePauliOp("X", coeffs=[1 + 0j]))
        assert result.num_qubits == 1


class TestToSparseObservable:
    def test_sparse_pauli_op_converted(self):
        result = _to_sparse_observable(SparsePauliOp("X"))
        assert isinstance(result, SparseObservable)
        assert result == SparseObservable("X")

    def test_sparse_observable_preserved(self):
        op = SparseObservable("X")
        assert _to_sparse_observable(op) is op


class TestLabels:
    def test_operator_label_single_sparse_pauli_op(self):
        assert _operator_label(SparsePauliOp("X")) == "X"

    def test_operator_label_multi_sparse_pauli_op(self):
        assert _operator_label(SparsePauliOp(["X", "Z"])) == "(X + Z)"

    def test_operator_label_single_sparse_observable(self):
        assert _operator_label(SparseObservable("X")) == "X0"

    def test_operator_label_multi_sparse_observable(self):
        op = SparseObservable("XZ") + SparseObservable("YI")
        assert _operator_label(op) == "(Z0 X1 + Y1)"

    def test_sparse_term_label(self):
        term = SparseObservable("XZ")[0]
        assert _sparse_term_label(term) == "Z0 X1"

    def test_sparse_term_label_projector(self):
        term = SparseObservable("0")[0]
        assert _sparse_term_label(term) == "00"

    def test_sparse_term_label_identity(self):
        term = SparseObservable("I")[0]
        assert _sparse_term_label(term) == ""

    def test_get_default_label_single(self):
        assert _get_default_label(SparsePauliOp("X")) == "exp(-it X)"

    def test_get_default_label_list(self):
        label = _get_default_label([SparsePauliOp("X"), SparsePauliOp("Z")])
        assert label == "exp(-it [X, Z])"

    def test_get_default_label_list_of_observables(self):
        label = _get_default_label([SparseObservable("X")])
        assert label == "exp(-it [X0])"

    def test_get_default_label_multi_term(self):
        op = SparsePauliOp("ZZ") - 0.1 * SparsePauliOp("XI")
        assert _get_default_label(op) == "exp(-it (ZZ + XI))"


class TestMergeTwoPauliEvolutions:
    def test_non_gate_arguments_return_none(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        assert _merge_two_pauli_evolutions(gate, "not a gate") is None
        assert _merge_two_pauli_evolutions("not a gate", gate) is None
        assert _merge_two_pauli_evolutions(1, 2) is None

    def test_merge_sparse_pauli_op_gates(self):
        gate1 = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        gate2 = PauliEvolutionGate(SparsePauliOp("X"), time=0.4)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert isinstance(merged, PauliEvolutionGate)
        assert merged.time == pytest.approx(0.7)
        assert merged.operator == gate1.operator

    def test_merge_sparse_pauli_op_reordered_terms(self):
        gate1 = PauliEvolutionGate(SparsePauliOp(["X", "Z"]), time=0.3)
        gate2 = PauliEvolutionGate(SparsePauliOp(["Z", "X"]), time=0.4)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert merged is not None
        assert merged.time == pytest.approx(0.7)

    def test_merge_sparse_observable_gates(self):
        gate1 = PauliEvolutionGate(SparseObservable("X"), time=0.3)
        gate2 = PauliEvolutionGate(SparseObservable("X"), time=0.4)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert isinstance(merged, PauliEvolutionGate)
        assert merged.time == pytest.approx(0.7)

    def test_merge_sparse_observable_simplified_equivalence(self):
        gate1 = PauliEvolutionGate(SparseObservable("X") + SparseObservable("X"), time=0.3)
        gate2 = PauliEvolutionGate(SparseObservable("X") * 2, time=0.4)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert merged is not None
        assert merged.time == pytest.approx(0.7)

    def test_different_operators_do_not_merge(self):
        gate1 = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        gate2 = PauliEvolutionGate(SparsePauliOp("Z"), time=0.4)
        assert _merge_two_pauli_evolutions(gate1, gate2) is None

    def test_different_observables_do_not_merge(self):
        gate1 = PauliEvolutionGate(SparseObservable("X"), time=0.3)
        gate2 = PauliEvolutionGate(SparseObservable("Z"), time=0.4)
        assert _merge_two_pauli_evolutions(gate1, gate2) is None

    def test_mixed_operator_types_do_not_merge(self):
        gate1 = PauliEvolutionGate(SparseObservable("X"), time=0.3)
        gate2 = PauliEvolutionGate(SparsePauliOp("X"), time=0.4)
        assert _merge_two_pauli_evolutions(gate1, gate2) is None

    def test_merge_list_operators(self):
        gate1 = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.3)
        gate2 = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.4)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert merged is not None
        assert merged.time == pytest.approx(0.7)

    def test_list_and_non_list_do_not_merge(self):
        gate1 = PauliEvolutionGate([SparsePauliOp("X")], time=0.3)
        gate2 = PauliEvolutionGate(SparsePauliOp("X"), time=0.4)
        assert _merge_two_pauli_evolutions(gate1, gate2) is None

    def test_merge_uses_default_synthesis(self):
        synthesis = SuzukiTrotter(order=2)
        gate1 = PauliEvolutionGate(SparsePauliOp("X"), time=0.3, synthesis=synthesis)
        gate2 = PauliEvolutionGate(SparsePauliOp("X"), time=0.4, synthesis=synthesis)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert isinstance(merged.synthesis, LieTrotter)


class TestPauliRotationTraceAndDim:
    def test_non_gate_returns_none(self):
        assert _pauli_rotation_trace_and_dim("not a gate") is None
        assert _pauli_rotation_trace_and_dim(None) is None

    def test_parameterized_gate_returns_none(self):
        theta = Parameter("theta")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=theta)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_single_pauli_sparse_pauli_op(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace == pytest.approx(np.cos(0.5))

    def test_multi_qubit_pauli(self):
        gate = PauliEvolutionGate(SparsePauliOp("ZZ"), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 4
        assert trace == pytest.approx(np.cos(0.5))

    def test_identity_sparse_pauli_op(self):
        gate = PauliEvolutionGate(SparsePauliOp("II"), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 1
        assert trace == pytest.approx(np.exp(-1j * 0.5))

    def test_pauli_with_identities(self):
        gate = PauliEvolutionGate(SparsePauliOp("IX"), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace == pytest.approx(np.cos(0.5))

    def test_coefficient_scales_angle(self):
        gate = PauliEvolutionGate(SparsePauliOp("X", coeffs=[2.0]), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace == pytest.approx(np.cos(1.0))

    def test_zero_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.0)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace == pytest.approx(1.0)

    def test_sum_of_paulis_returns_none(self):
        gate = PauliEvolutionGate(SparsePauliOp(["X", "Z"]), time=0.5)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_list_with_single_operator(self):
        gate = PauliEvolutionGate([SparsePauliOp("X")], time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace == pytest.approx(np.cos(0.5))

    def test_list_with_multiple_operators_returns_none(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.5)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_single_sparse_observable(self):
        gate = PauliEvolutionGate(SparseObservable("X"), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace == pytest.approx(np.cos(0.5))

    def test_multi_qubit_sparse_observable(self):
        gate = PauliEvolutionGate(SparseObservable("ZZ"), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 4
        assert trace == pytest.approx(np.cos(0.5))

    def test_sparse_observable_coefficient_scales_angle(self):
        gate = PauliEvolutionGate(SparseObservable("X") * 2, time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace == pytest.approx(np.cos(1.0))

    def test_multi_term_sparse_observable_returns_none(self):
        gate = PauliEvolutionGate(SparseObservable("XZ") + SparseObservable("YI"), time=0.5)
        assert _pauli_rotation_trace_and_dim(gate) is None

    @pytest.mark.parametrize("label", ["0", "1", "+", "-", "l", "r"])
    def test_sparse_observable_projectors_return_none(self, label):
        gate = PauliEvolutionGate(SparseObservable(label), time=0.5)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_identity_sparse_observable(self):
        gate = PauliEvolutionGate(SparseObservable("I"), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 1
        assert trace == pytest.approx(np.exp(-1j * 0.5))

    def test_consistent_with_matrix_trace(self):
        gate = PauliEvolutionGate(SparsePauliOp("ZZ"), time=0.7)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        matrix = gate.to_matrix()
        assert matrix.shape == (dim, dim)
        np.testing.assert_allclose(np.trace(matrix) / dim, trace, atol=1e-12)

    def test_consistent_with_matrix_trace_identity(self):
        gate = PauliEvolutionGate(SparsePauliOp("II"), time=0.7)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        # The identity operator acts on a single (effective) dimension.
        assert dim == 1
        matrix = gate.to_matrix()
        assert matrix.shape == (4, 4)
        np.testing.assert_allclose(np.trace(matrix) / matrix.shape[0], trace, atol=1e-12)


# ---------------------------------------------------------------------------
# Additional edge cases
# ---------------------------------------------------------------------------


class TestProjectorObservables:
    @pytest.mark.parametrize("name", ["0", "1", "+", "-", "l", "r"])
    def test_projector_evolution_is_unitary(self, name):
        gate = PauliEvolutionGate(SparseObservable(name), time=0.3)
        matrix = gate.to_matrix()
        assert matrix.shape == (2, 2)
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(2), atol=1e-12)

    def test_zero_projector(self):
        gate = PauliEvolutionGate(SparseObservable("0"), time=0.3)
        np.testing.assert_allclose(
            gate.to_matrix(), np.diag([np.exp(-1j * 0.3), 1.0]), atol=1e-12
        )

    def test_one_projector(self):
        gate = PauliEvolutionGate(SparseObservable("1"), time=0.3)
        np.testing.assert_allclose(
            gate.to_matrix(), np.diag([1.0, np.exp(-1j * 0.3)]), atol=1e-12
        )

    def test_plus_projector(self):
        plus = np.array([[1.0, 1.0], [1.0, 1.0]]) / 2
        gate = PauliEvolutionGate(SparseObservable("+"), time=0.3)
        np.testing.assert_allclose(gate.to_matrix(), expm(-1j * 0.3 * plus), atol=1e-12)

    def test_minus_projector(self):
        minus = np.array([[1.0, -1.0], [-1.0, 1.0]]) / 2
        gate = PauliEvolutionGate(SparseObservable("-"), time=0.3)
        np.testing.assert_allclose(gate.to_matrix(), expm(-1j * 0.3 * minus), atol=1e-12)

    def test_projector_label(self):
        assert PauliEvolutionGate(SparseObservable("0")).label == "exp(-it 00)"
        assert PauliEvolutionGate(SparseObservable("+")).label == "exp(-it +0)"
        assert PauliEvolutionGate(SparseObservable("l")).label == "exp(-it l0)"

    def test_multi_qubit_projector_label(self):
        gate = PauliEvolutionGate(SparseObservable("Xl"))
        assert gate.label == "exp(-it l0 X1)"
        assert gate.num_qubits == 2

    def test_multi_term_observable_with_projector(self):
        op = SparseObservable("X") + SparseObservable("0")
        gate = PauliEvolutionGate(op, time=0.3)
        assert gate.label == "exp(-it (X0 + 00))"
        assert gate.num_qubits == 1
        matrix = gate.to_matrix()
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(2), atol=1e-12)

    def test_projector_definition(self):
        gate = PauliEvolutionGate(SparseObservable("0"), time=0.2)
        definition = gate.definition
        assert isinstance(definition, QuantumCircuit)
        assert definition.num_qubits == 1


class TestZeroQubitAndZeroTermOperators:
    def test_zero_qubit_observable(self):
        gate = PauliEvolutionGate(SparseObservable(""), time=0.5)
        assert gate.num_qubits == 0
        assert gate.label == "exp(-it )"
        # The zero-qubit observable maps to a 1x1 zero matrix, so the evolution
        # is the (trivial) identity.
        np.testing.assert_allclose(gate.to_matrix(), np.array([[1.0 + 0j]]))

    def test_zero_qubit_observable_trace_and_dim(self):
        gate = PauliEvolutionGate(SparseObservable(""), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 1
        assert trace == pytest.approx(np.exp(-1j * 0.5))

    def test_zero_term_observable(self):
        op = SparseObservable("X") * 0
        gate = PauliEvolutionGate(op, time=0.3)
        assert gate.num_qubits == 1
        assert gate.label == "exp(-it ())"
        np.testing.assert_allclose(gate.to_matrix(), np.eye(2), atol=1e-12)

    def test_zero_term_observable_trace_and_dim_returns_none(self):
        op = SparseObservable("X") * 0
        gate = PauliEvolutionGate(op, time=0.3)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_zero_term_observable_labels(self):
        op = SparseObservable("X") * 0
        assert _operator_label(op) == "()"
        assert _get_default_label(op) == "exp(-it ())"

    def test_zero_coefficient_sparse_pauli_op_trace_and_dim(self):
        gate = PauliEvolutionGate(SparsePauliOp("X", coeffs=[0.0]), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace == pytest.approx(1.0)


class TestAdditionalControlCases:
    def test_two_controls_open_state_zero(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control(2, ctrl_state=0)
        assert controlled.num_qubits == 3
        expected = np.eye(8, dtype=complex)
        expected[np.ix_([0, 4], [0, 4])] = expm(-1j * 0.3 * X_MAT)
        np.testing.assert_allclose(controlled.to_matrix(), expected, atol=1e-12)

    def test_ctrl_state_int_larger_than_num_ctrl_qubits(self):
        # ``bin(2)[2:].zfill(1)`` yields "10", i.e. two control qubits are added.
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control(1, ctrl_state=2)
        assert controlled.num_qubits == 3

    def test_negative_num_ctrl_qubits(self):
        # ``"1" * -1`` is the empty string, so no control qubit is added.
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control(-1)
        assert controlled.num_qubits == 1
        np.testing.assert_allclose(controlled.to_matrix(), gate.to_matrix(), atol=1e-12)

    def test_control_of_multi_term_operator_matrix(self):
        op = SparsePauliOp("ZZ") + SparsePauliOp("XI")
        gate = PauliEvolutionGate(op, time=0.2)
        controlled = gate.control()
        assert controlled.num_qubits == 3
        # The control projector is placed on the least-significant qubit, so the
        # controlled evolution acts on the odd computational basis states.
        expected = np.eye(8, dtype=complex)
        expected[np.ix_([1, 3, 5, 7], [1, 3, 5, 7])] = gate.to_matrix()
        np.testing.assert_allclose(controlled.to_matrix(), expected, atol=1e-12)

    def test_control_of_list_operator_matrix(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.3)
        controlled = gate.control()
        expected = np.eye(4, dtype=complex)
        expected[np.ix_([1, 3], [1, 3])] = gate.to_matrix()
        np.testing.assert_allclose(controlled.to_matrix(), expected, atol=1e-12)


class TestAdditionalMatrixCases:
    def test_negative_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=-0.3)
        np.testing.assert_allclose(gate.to_matrix(), expm(1j * 0.3 * X_MAT), atol=1e-12)

    def test_identity_operator(self):
        gate = PauliEvolutionGate(SparsePauliOp("I"), time=0.5)
        np.testing.assert_allclose(
            gate.to_matrix(), np.exp(-1j * 0.5) * np.eye(2), atol=1e-12
        )

    def test_pauli_rotation_relation(self):
        # exp(-i t X) == R_X(2t)
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.4)
        rx = QuantumCircuit(1)
        rx.rx(0.8, 0)
        np.testing.assert_allclose(
            gate.to_matrix(), rx.data[0].operation.to_matrix(), atol=1e-12
        )

    def test_list_of_three_operators(self):
        ops = [SparsePauliOp("X"), SparsePauliOp("Y"), SparsePauliOp("Z")]
        gate = PauliEvolutionGate(ops, time=0.2)
        expected = expm(-1j * 0.2 * (X_MAT + np.array([[0, -1j], [1j, 0]]) + Z_MAT))
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-12)


class TestParameterHandling:
    def test_assign_parameters_in_circuit(self):
        theta = Parameter("theta")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=theta)
        circuit = QuantumCircuit(1)
        circuit.append(gate, [0])
        bound = circuit.assign_parameters({theta: 0.4})
        bound_gate = bound.data[0].operation
        assert bound_gate.time == pytest.approx(0.4)
        assert isinstance(bound_gate.time, float)
        np.testing.assert_allclose(
            bound_gate.to_matrix(), expm(-1j * 0.4 * X_MAT), atol=1e-12
        )

    def test_time_setter_with_expression(self):
        theta = Parameter("theta")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        gate.time = 2 * theta
        assert gate.is_parameterized()
        assert gate.time == 2 * theta

    def test_power_with_parameter_and_float_exponent(self):
        theta = Parameter("theta")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=theta)
        assert gate.power(0.5).time == 0.5 * theta

    def test_parameterized_definition_keeps_parameter(self):
        theta = Parameter("theta")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=theta)
        definition = gate.definition
        assert definition.num_parameters == 1

    def test_parameterized_gate_trace_and_dim_none(self):
        theta = Parameter("theta")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=2 * theta)
        assert _pauli_rotation_trace_and_dim(gate) is None


class TestAdditionalMergeCases:
    def test_merge_parameterized_times(self):
        theta = Parameter("theta")
        gate1 = PauliEvolutionGate(SparsePauliOp("X"), time=theta)
        gate2 = PauliEvolutionGate(SparsePauliOp("X"), time=0.4)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert merged is not None
        assert merged.is_parameterized()
        assert merged.time == 0.4 + theta

    def test_merge_opposite_sign_sparse_pauli_op(self):
        gate1 = PauliEvolutionGate(SparsePauliOp("X", coeffs=[1.0]), time=0.3)
        gate2 = PauliEvolutionGate(SparsePauliOp("X", coeffs=[-1.0]), time=0.4)
        assert _merge_two_pauli_evolutions(gate1, gate2) is None

    def test_merge_opposite_sign_sparse_observable(self):
        gate1 = PauliEvolutionGate(SparseObservable("X"), time=0.3)
        gate2 = PauliEvolutionGate(SparseObservable("X") * -1, time=0.4)
        assert _merge_two_pauli_evolutions(gate1, gate2) is None

    def test_merge_different_list_operators(self):
        gate1 = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.3)
        gate2 = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Y")], time=0.4)
        assert _merge_two_pauli_evolutions(gate1, gate2) is None

    def test_merge_list_of_observables_vs_list_of_sparse_pauli_ops(self):
        gate1 = PauliEvolutionGate([SparseObservable("X")], time=0.3)
        gate2 = PauliEvolutionGate([SparsePauliOp("X")], time=0.4)
        assert _merge_two_pauli_evolutions(gate1, gate2) is None

    def test_merge_zero_term_observables(self):
        op = SparseObservable("X") * 0
        gate1 = PauliEvolutionGate(op, time=0.3)
        gate2 = PauliEvolutionGate(op, time=0.4)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert merged is not None
        assert merged.time == pytest.approx(0.7)

    def test_merge_complex_typed_real_coefficients(self):
        gate1 = PauliEvolutionGate(SparseObservable("X") * (1 + 0j), time=0.3)
        gate2 = PauliEvolutionGate(SparseObservable("X") * (1 + 0j), time=0.4)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert merged is not None
        assert merged.time == pytest.approx(0.7)

    def test_merge_result_is_unitary_equivalent(self):
        gate1 = PauliEvolutionGate(SparsePauliOp("X") + SparsePauliOp("Z"), time=0.3)
        gate2 = PauliEvolutionGate(SparsePauliOp("X") + SparsePauliOp("Z"), time=0.4)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        np.testing.assert_allclose(
            merged.to_matrix(), gate1.to_matrix() @ gate2.to_matrix(), atol=1e-12
        )


class TestAdditionalTraceAndDimCases:
    def test_list_with_single_projector_observable(self):
        gate = PauliEvolutionGate([SparseObservable("0")], time=0.5)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_multi_qubit_observable_with_projector(self):
        gate = PauliEvolutionGate(SparseObservable("Xl"), time=0.5)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_negative_coefficient(self):
        gate = PauliEvolutionGate(SparsePauliOp("X", coeffs=[-2.0]), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace == pytest.approx(np.cos(-1.0))

    def test_complex_typed_real_coefficient_observable(self):
        gate = PauliEvolutionGate(SparseObservable("X") * (2 + 0j), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace == pytest.approx(np.cos(1.0))

    def test_three_qubit_pauli(self):
        gate = PauliEvolutionGate(SparsePauliOp("XYZ"), time=0.4)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 8
        assert trace == pytest.approx(np.cos(0.4))
        np.testing.assert_allclose(
            np.trace(gate.to_matrix()) / 8, trace, atol=1e-12
        )

    def test_list_with_single_sparse_observable(self):
        gate = PauliEvolutionGate([SparseObservable("X")], time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace == pytest.approx(np.cos(0.5))


class TestAdditionalLabelCases:
    def test_sparse_term_label_multi_qubit_projector(self):
        term = SparseObservable("l0")[0]
        assert _sparse_term_label(term) == "00 l1"

    def test_operator_label_with_identity_term(self):
        op = SparseObservable("X") + SparseObservable("I")
        assert _operator_label(op) == "(X0 + )"

    def test_mixed_list_label(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparseObservable("Z")], time=0.3)
        assert gate.label == "exp(-it [X, Z0])"

    def test_labels_are_regenerated_for_derived_gates(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3, label="custom")
        assert gate.inverse().label == "exp(-it X)"
        assert gate.power(2).label == "exp(-it X)"
        assert gate.control().label == "exp(-it 10 X1)"

    def test_negative_pauli_phase_label_omits_coefficient(self):
        gate = PauliEvolutionGate(Pauli("-Z"), time=0.3)
        assert gate.label == "exp(-it Z)"


class TestAdditionalToSparseOpCases:
    def test_complex_coefficient_in_second_term_raises(self):
        op = SparseObservable("X") + SparseObservable("Z") * 1j
        with pytest.raises(ValueError, match="complex coefficients"):
            _to_sparse_op(op)

    def test_negative_pauli_phase(self):
        result = _to_sparse_op(Pauli("-X"))
        assert np.isclose(result.coeffs[0].real, -1.0)

    def test_imaginary_pauli_phase_raises(self):
        with pytest.raises(ValueError, match="complex coefficients"):
            _to_sparse_op(Pauli("iX"))


class TestAdditionalDefinitionCases:
    def test_definition_for_list_operator(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.2)
        assert gate.definition.count_ops() == {"rx": 1, "rz": 1}

    def test_definition_for_sparse_observable(self):
        gate = PauliEvolutionGate(SparseObservable("X"), time=0.2)
        assert gate.definition.count_ops() == {"rx": 1}

    def test_definition_for_sparse_observable_sum(self):
        gate = PauliEvolutionGate(SparseObservable("ZZ") + SparseObservable("XI"), time=0.2)
        assert gate.definition.count_ops() == {"rzz": 1, "rx": 1}

    def test_definition_uses_synthesis_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        rx = gate.definition.data[0].operation
        assert rx.params[0] == pytest.approx(0.6)

    def test_return_repeat_preserves_synthesis(self):
        synthesis = SuzukiTrotter(order=2)
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3, synthesis=synthesis)
        assert gate._return_repeat(3).synthesis is synthesis


class TestZeroQubitSparsePauliOp:
    def test_zero_qubit_sparse_pauli_op(self):
        gate = PauliEvolutionGate(SparsePauliOp(""), time=0.5)
        assert gate.num_qubits == 0
        assert gate.label == "exp(-it )"
        np.testing.assert_allclose(gate.to_matrix(), np.array([[1.0 + 0j]]))

    def test_zero_qubit_sparse_pauli_op_labels(self):
        assert _operator_label(SparsePauliOp("")) == ""
        assert _get_default_label(SparsePauliOp("")) == "exp(-it )"

    def test_zero_qubit_sparse_pauli_op_trace_and_dim(self):
        gate = PauliEvolutionGate(SparsePauliOp(""), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 1
        assert trace == pytest.approx(np.exp(-1j * 0.5))

    def test_zero_qubit_pauli(self):
        gate = PauliEvolutionGate(Pauli(""), time=0.5)
        assert gate.num_qubits == 0
        assert gate.label == "exp(-it )"
        np.testing.assert_allclose(gate.to_matrix(), np.array([[1.0 + 0j]]))

    def test_control_of_zero_qubit_operator(self):
        gate = PauliEvolutionGate(SparsePauliOp(""), time=0.5)
        controlled = gate.control()
        assert controlled.num_qubits == 1
        assert isinstance(controlled.operator, SparseObservable)


class TestMoreControlEdgeCases:
    def test_invalid_ctrl_state_character_raises(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        with pytest.raises(ValueError, match="labels must only contain letters"):
            gate.control(1, ctrl_state="a")

    def test_negative_ctrl_state_int_raises(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        # bin(-1)[2:] == "b1", which is not a valid SparseObservable label
        with pytest.raises(ValueError):
            gate.control(1, ctrl_state=-1)

    def test_ctrl_state_plus_sign_is_accepted(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control(1, ctrl_state="+")
        assert controlled.num_qubits == 2
        assert isinstance(controlled.operator, SparseObservable)

    def test_control_of_single_element_list(self):
        gate = PauliEvolutionGate([SparsePauliOp("X")], time=0.3)
        controlled = gate.control()
        assert isinstance(controlled.operator, list)
        assert len(controlled.operator) == 1
        assert controlled.num_qubits == 2
        assert controlled.label == "exp(-it [10 X1])"

    def test_control_of_negative_pauli(self):
        gate = PauliEvolutionGate(Pauli("-X"), time=0.3)
        controlled = gate.control()
        assert controlled.num_qubits == 2
        # The negative coefficient is preserved in the extended observable
        assert np.isclose(controlled.operator.coeffs[0].real, -1.0)

    def test_control_of_complex_typed_real_observable(self):
        gate = PauliEvolutionGate(SparseObservable("X") * (1 + 0j), time=0.3)
        controlled = gate.control()
        assert controlled.num_qubits == 2
        assert isinstance(controlled.operator, SparseObservable)


class TestMoreMergeEdgeCases:
    def test_reordered_list_operators_do_not_merge(self):
        # Python list equality is order sensitive, so reordered lists do not merge.
        gate1 = PauliEvolutionGate([SparseObservable("X"), SparseObservable("Z")], time=0.3)
        gate2 = PauliEvolutionGate([SparseObservable("Z"), SparseObservable("X")], time=0.4)
        assert _merge_two_pauli_evolutions(gate1, gate2) is None

    def test_merge_single_element_lists(self):
        gate1 = PauliEvolutionGate([SparsePauliOp("X")], time=0.3)
        gate2 = PauliEvolutionGate([SparsePauliOp("X")], time=0.4)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert merged is not None
        assert merged.time == pytest.approx(0.7)

    def test_merge_returns_new_gate(self):
        gate1 = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        gate2 = PauliEvolutionGate(SparsePauliOp("X"), time=0.4)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert merged is not gate1
        assert merged is not gate2
        # original gates are unchanged
        assert gate1.time == pytest.approx(0.3)
        assert gate2.time == pytest.approx(0.4)


class TestMoreTraceAndDimEdgeCases:
    def test_list_with_single_identity_sparse_pauli_op(self):
        gate = PauliEvolutionGate([SparsePauliOp("I")], time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 1
        assert trace == pytest.approx(np.exp(-1j * 0.5))

    def test_identity_plus_pauli_returns_none(self):
        gate = PauliEvolutionGate(SparsePauliOp(["I", "X"]), time=0.5)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_identity_plus_pauli_observable_returns_none(self):
        gate = PauliEvolutionGate(SparseObservable("I") + SparseObservable("X"), time=0.5)
        assert _pauli_rotation_trace_and_dim(gate) is None


class TestMoreGateInterfaceCases:
    def test_copy_method(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        copied = gate.copy()
        assert copied == gate
        assert copied.time == pytest.approx(0.3)

    def test_params_updated_by_inverse_and_power(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        assert gate.inverse().params == [-0.3]
        assert gate.power(2).params == [0.6]

    def test_num_clbits_is_zero(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        assert gate.num_clbits == 0

    def test_default_time_is_one(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert gate.time == 1.0

    def test_list_with_mixed_pauli_and_sparse_pauli_op(self):
        gate = PauliEvolutionGate([Pauli("X"), SparsePauliOp("Z")], time=0.3)
        assert gate.num_qubits == 1
        assert gate.label == "exp(-it [X, Z])"
        assert all(isinstance(op, SparsePauliOp) for op in gate.operator)

    def test_list_with_mismatched_pauli_and_sparse_pauli_op_raises(self):
        with pytest.raises(ValueError, match="same number of qubits"):
            PauliEvolutionGate([Pauli("X"), SparsePauliOp("ZZ")])

# === Segment 1 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.circuit.library.pauli_evolution import _get_default_label, _merge_two_pauli_evolutions, _operator_label, _pauli_rotation_trace_and_dim, _sparse_term_label, _to_sparse_observable, _to_sparse_op
from qiskit.quantum_info import Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, SuzukiTrotter

def _dense(op) -> np.ndarray:
    """Dense matrix of a Pauli / SparsePauliOp / SparseObservable."""
    if isinstance(op, Pauli):
        return op.to_matrix()
    if isinstance(op, SparsePauliOp):
        return op.to_matrix()
    if isinstance(op, SparseObservable):
        return SparsePauliOp.from_sparse_observable(op).to_matrix()
    raise TypeError(type(op))

def _ref_evolution(op, time: float) -> np.ndarray:
    """First-principles reference exp(-i t H)."""
    return expm(-1j * time * _dense(op))

def test_qsc_r1_inverse_flips_time_and_matrix_is_adjoint_s1_1():
    """inverse() must flip the sign of time and produce the exact adjoint matrix."""
    op = SparsePauliOp.from_list([('XZ', 0.7), ('IY', -0.3), ('ZZ', 0.5)])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    inv = gate.inverse()
    assert inv.time == pytest.approx(-t)
    assert gate.time == pytest.approx(t)
    u = gate.to_matrix()
    u_inv = inv.to_matrix()
    np.testing.assert_allclose(u_inv, u.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u_inv, _ref_evolution(op, -t), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(inv.inverse().to_matrix(), u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_power_scales_time_and_matrix_s1_2():
    """power(exponent) must scale time and produce exp(-i (t*e) H)."""
    op = SparsePauliOp.from_list([('XY', 0.4), ('ZI', 0.9)])
    t = 0.73
    gate = PauliEvolutionGate(op, time=t)
    for exponent in (2.0, 0.5, -1.5):
        powered = gate.power(exponent)
        assert powered.time == pytest.approx(t * exponent)
        np.testing.assert_allclose(powered.to_matrix(), _ref_evolution(op, t * exponent), rtol=1e-06, atol=1e-07)
    rep = gate._return_repeat(3.0)
    assert rep.time == pytest.approx(3.0 * t)
    np.testing.assert_allclose(rep.to_matrix(), _ref_evolution(op, 3.0 * t), rtol=1e-06, atol=1e-07)

def test_qsc_r1_control_invalid_ctrl_state_length_raises_s1_3():
    op = SparsePauliOp.from_list([('X', 1.0)])
    gate = PauliEvolutionGate(op, time=0.5)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_qsc_r1_fractional_time_produces_complex_phase_s1_4():
    """Fractional time must yield a genuinely complex matrix with nonzero imaginary part."""
    op = SparsePauliOp.from_list([('Z', 1.0)])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    u = gate.to_matrix()
    expected = np.diag([np.exp(-1j * t), np.exp(1j * t)])
    np.testing.assert_allclose(u, expected, rtol=1e-06, atol=1e-07)
    assert abs(u[0, 0].imag) > 0.001
    assert abs(u[1, 1].imag) > 0.001
    np.testing.assert_allclose(u[0, 0].real, np.cos(t), rtol=1e-06, atol=1e-07)

def test_qsc_r1_time_setter_updates_params_and_matrix_s1_5():
    op = SparsePauliOp.from_list([('Y', 0.8)])
    gate = PauliEvolutionGate(op, time=0.1)
    gate.time = 0.73
    assert gate.params[0] == pytest.approx(0.73)
    np.testing.assert_allclose(gate.to_matrix(), _ref_evolution(op, 0.73), rtol=1e-06, atol=1e-07)

def test_qsc_r1_validate_parameter_int_to_float_s1_6():
    op = SparsePauliOp.from_list([('X', 1.0)])
    gate = PauliEvolutionGate(op, time=2)
    assert isinstance(gate.time, float)
    assert gate.time == 2.0

def test_qsc_r1_pauli_operator_type_s1_7():
    """Pauli input is accepted and produces the exact rotation matrix."""
    p = Pauli('XY')
    t = 0.37
    gate = PauliEvolutionGate(p, time=t)
    np.testing.assert_allclose(gate.to_matrix(), _ref_evolution(p, t), rtol=1e-06, atol=1e-07)

def test_qsc_r1_sparse_observable_operator_s1_8():
    """SparseObservable input is accepted and matches the SparsePauliOp reference."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XZ', 0.5), ('IY', -0.25)]))
    t = 0.41
    gate = PauliEvolutionGate(so, time=t)
    ref = _ref_evolution(SparsePauliOp.from_list([('XZ', 0.5), ('IY', -0.25)]), t)
    np.testing.assert_allclose(gate.to_matrix(), ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_list_operator_sum_s1_9():
    """A list of operators is summed before exponentiation."""
    ops = [SparsePauliOp.from_list([('X', 0.5)]), SparsePauliOp.from_list([('Z', 0.25)])]
    t = 0.37
    gate = PauliEvolutionGate(ops, time=t)
    total = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    np.testing.assert_allclose(gate.to_matrix(), _ref_evolution(total, t), rtol=1e-06, atol=1e-07)

def test_qsc_r1_empty_list_raises_s1_10():
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([], time=1.0)

def test_qsc_r1_mismatched_qubit_list_raises_s1_11():
    ops = [SparsePauliOp.from_list([('X', 0.5)]), SparsePauliOp.from_list([('XZ', 0.25)])]
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate(ops, time=1.0)

def test_qsc_r1_unsupported_operator_type_raises_s1_12():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        PauliEvolutionGate('not-an-operator', time=1.0)

def test_qsc_r1_complex_coefficients_rejected_s1_13():
    op = SparsePauliOp.from_list([('X', 0.5 + 0.25j)])
    with pytest.raises(ValueError, match='complex coefficients'):
        PauliEvolutionGate(op, time=1.0)

def test_qsc_r1_parameter_expression_coefficients_rejected_s1_14():
    theta = Parameter('theta')
    op = SparsePauliOp.from_list([('X', theta)])
    with pytest.raises(ValueError, match='ParameterExpression'):
        PauliEvolutionGate(op, time=1.0)

def test_qsc_r1_extract_sparse_observable_single_and_list_s1_15():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    gate = PauliEvolutionGate(op, time=0.3)
    so = gate._extract_sparse_observable()
    assert isinstance(so, SparseObservable)
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(so).to_matrix(), op.to_matrix(), rtol=1e-06, atol=1e-07)
    ops = [SparsePauliOp.from_list([('X', 0.5)]), SparsePauliOp.from_list([('Z', 0.25)])]
    gate_list = PauliEvolutionGate(ops, time=0.3)
    so_list = gate_list._extract_sparse_observable()
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(so_list).to_matrix(), op.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_default_labels_single_and_multi_s1_16():
    single = SparsePauliOp.from_list([('XZ', 0.5)])
    gate = PauliEvolutionGate(single, time=0.3)
    assert gate.label == 'exp(-it XZ)'
    multi = SparsePauliOp.from_list([('XZ', 0.5), ('IY', 0.25)])
    gate_multi = PauliEvolutionGate(multi, time=0.3)
    assert gate_multi.label == 'exp(-it (XZ + IY))'
    ops = [SparsePauliOp.from_list([('X', 0.5)]), SparsePauliOp.from_list([('Z', 0.25)])]
    gate_list = PauliEvolutionGate(ops, time=0.3)
    assert gate_list.label == 'exp(-it [X, Z])'

def test_qsc_r1_get_default_label_list_and_single_s1_17():
    op = SparsePauliOp.from_list([('X', 0.5)])
    assert _get_default_label(op) == 'exp(-it X)'
    assert _get_default_label([op, SparsePauliOp.from_list([('Z', 0.25)])]) == 'exp(-it [X, Z])'

def test_qsc_r1_merge_two_pauli_evolutions_spo_s1_18():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    g1 = PauliEvolutionGate(op, time=0.3)
    g2 = PauliEvolutionGate(op, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(0.7)
    np.testing.assert_allclose(merged.to_matrix(), _ref_evolution(op, 0.7), rtol=1e-06, atol=1e-07)

def test_qsc_r1_merge_two_pauli_evolutions_non_matching_returns_none_s1_19():
    g1 = PauliEvolutionGate(SparsePauliOp.from_list([('X', 0.5)]), time=0.3)
    g2 = PauliEvolutionGate(SparsePauliOp.from_list([('Z', 0.5)]), time=0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r1_merge_two_pauli_evolutions_non_gate_returns_none_s1_20():
    g1 = PauliEvolutionGate(SparsePauliOp.from_list([('X', 0.5)]), time=0.3)
    assert _merge_two_pauli_evolutions(g1, 'not-a-gate') is None
    assert _merge_two_pauli_evolutions('not-a-gate', g1) is None

def test_qsc_r1_merge_two_pauli_evolutions_sparse_observable_s1_21():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('X', 0.5)]))
    g1 = PauliEvolutionGate(so, time=0.3)
    g2 = PauliEvolutionGate(so, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(0.7)

def test_qsc_r1_pauli_rotation_trace_and_dim_single_pauli_s1_22():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    gate = PauliEvolutionGate(op, time=0.37)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace, dim = result
    assert dim == 4
    np.testing.assert_allclose(trace, np.cos(0.5 * 0.37), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_rotation_trace_and_dim_identity_s1_23():
    op = SparsePauliOp.from_list([('II', 0.5)])
    gate = PauliEvolutionGate(op, time=0.37)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace, dim = result
    assert dim == 1
    np.testing.assert_allclose(trace, np.exp(-1j * 0.5 * 0.37), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_rotation_trace_and_dim_returns_none_cases_s1_24():
    assert _pauli_rotation_trace_and_dim('not-a-gate') is None
    theta = Parameter('theta')
    gate_param = PauliEvolutionGate(SparsePauliOp.from_list([('X', 0.5)]), time=theta)
    assert _pauli_rotation_trace_and_dim(gate_param) is None
    gate_multi = PauliEvolutionGate(SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)]), time=0.3)
    assert _pauli_rotation_trace_and_dim(gate_multi) is None
    ops = [SparsePauliOp.from_list([('X', 0.5)]), SparsePauliOp.from_list([('Z', 0.25)])]
    gate_list = PauliEvolutionGate(ops, time=0.3)
    assert _pauli_rotation_trace_and_dim(gate_list) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_list_single_operator_s1_25():
    ops = [SparsePauliOp.from_list([('X', 0.5)])]
    gate = PauliEvolutionGate(ops, time=0.37)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace, np.cos(0.5 * 0.37), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_rotation_trace_and_dim_sparse_observable_s1_26():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XZ', 0.5)]))
    gate = PauliEvolutionGate(so, time=0.37)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace, dim = result
    assert dim == 4
    np.testing.assert_allclose(trace, np.cos(0.5 * 0.37), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_rotation_trace_and_dim_sparse_observable_non_pauli_returns_none_s1_27():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('X', 0.5)]))
    so_plus = SparseObservable('+')
    gate = PauliEvolutionGate(so_plus, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_to_sparse_op_conversions_s1_28():
    p = Pauli('XZ')
    spo = _to_sparse_op(p)
    assert isinstance(spo, SparsePauliOp)
    np.testing.assert_allclose(spo.to_matrix(), p.to_matrix(), rtol=1e-06, atol=1e-07)
    spo_in = SparsePauliOp.from_list([('XZ', 0.5)])
    assert _to_sparse_op(spo_in) is spo_in
    so_in = SparseObservable.from_sparse_pauli_op(spo_in)
    assert _to_sparse_op(so_in) is so_in

def test_qsc_r1_to_sparse_observable_conversions_s1_29():
    spo = SparsePauliOp.from_list([('XZ', 0.5)])
    so = _to_sparse_observable(spo)
    assert isinstance(so, SparseObservable)
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(so).to_matrix(), spo.to_matrix(), rtol=1e-06, atol=1e-07)
    so_in = SparseObservable.from_sparse_pauli_op(spo)
    assert _to_sparse_observable(so_in) is so_in

def test_qsc_r1_definition_uses_synthesis_s1_30():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    gate = PauliEvolutionGate(op, time=0.37, synthesis=LieTrotter(reps=2))
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    assert gate.definition is not None
    assert gate.definition.num_qubits == 1

def test_qsc_r1_suzuki_trotter_synthesis_definition_s1_31():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    gate = PauliEvolutionGate(op, time=0.37, synthesis=SuzukiTrotter(order=2, reps=1))
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    assert gate.definition is not None
    assert gate.definition.num_qubits == 1

def test_qsc_r1_default_synthesis_is_lie_trotter_s1_32():
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, time=0.3)
    assert isinstance(gate.synthesis, LieTrotter)

def test_qsc_r1_gate_name_and_num_qubits_s1_33():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    gate = PauliEvolutionGate(op, time=0.3)
    assert gate.name == 'PauliEvolution'
    assert gate.num_qubits == 2
    assert gate.params == [0.3]

def test_qsc_r1_custom_label_preserved_s1_34():
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, time=0.3, label='my-evolution')
    assert gate.label == 'my-evolution'

def test_qsc_r1_evolution_matrix_is_unitary_and_adjoint_equivariant_s1_35():
    op = SparsePauliOp.from_list([('XY', 0.4), ('ZX', -0.3), ('IY', 0.2)])
    t = 0.73
    gate = PauliEvolutionGate(op, time=t)
    u = gate.to_matrix()
    np.testing.assert_allclose(u @ u.conj().T, np.eye(u.shape[0]), rtol=1e-06, atol=1e-07)
    u_neg = PauliEvolutionGate(op, time=-t).to_matrix()
    np.testing.assert_allclose(u_neg, u.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u_neg @ u, np.eye(u.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolution_matches_scipy_expm_for_general_complex_hamiltonian_s1_36():
    """Cross-path check: gate matrix vs scipy.linalg.expm on the dense Hamiltonian."""
    op = SparsePauliOp.from_list([('XZ', 0.7), ('IY', -0.3), ('ZZ', 0.5), ('XI', 0.2)])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    h = op.to_matrix()
    expected = expm(-1j * t * h)
    np.testing.assert_allclose(gate.to_matrix(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolution_commutes_with_hamiltonian_s1_37():
    """[H, U] == 0 for U = exp(-i t H)."""
    op = SparsePauliOp.from_list([('XY', 0.4), ('ZX', -0.3)])
    t = 0.41
    gate = PauliEvolutionGate(op, time=t)
    u = gate.to_matrix()
    h = op.to_matrix()
    np.testing.assert_allclose(h @ u, u @ h, rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolution_preserves_trace_and_determinant_s1_38():
    """det(exp(-i t H)) == exp(-i t Tr(H))."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    u = gate.to_matrix()
    h = op.to_matrix()
    np.testing.assert_allclose(np.linalg.det(u), np.exp(-1j * t * np.trace(h)), rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolution_identity_operator_global_phase_s1_39():
    """Identity operator yields a pure global phase exp(-i t c)."""
    c = 0.5
    op = SparsePauliOp.from_list([('II', c)])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    u = gate.to_matrix()
    expected = np.exp(-1j * t * c) * np.eye(4)
    np.testing.assert_allclose(u, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolution_odd_y_pauli_string_s1_40():
    """Odd number of Y factors (e.g. IY, XYX) must be handled correctly."""
    for label in ('IY', 'XYX'):
        op = SparsePauliOp.from_list([(label, 0.5)])
        t = 0.37
        gate = PauliEvolutionGate(op, time=t)
        np.testing.assert_allclose(gate.to_matrix(), _ref_evolution(op, t), rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolution_even_y_pauli_string_s1_41():
    op = SparsePauliOp.from_list([('YY', 0.5)])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    np.testing.assert_allclose(gate.to_matrix(), _ref_evolution(op, t), rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolution_qubit_asymmetric_operator_s1_42():
    """Asymmetric 2-qubit operator (XZ vs ZX) must not be conflated."""
    op_xz = SparsePauliOp.from_list([('XZ', 0.5)])
    op_zx = SparsePauliOp.from_list([('ZX', 0.5)])
    t = 0.37
    u_xz = PauliEvolutionGate(op_xz, time=t).to_matrix()
    u_zx = PauliEvolutionGate(op_zx, time=t).to_matrix()
    assert not np.allclose(u_xz, u_zx, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u_xz, _ref_evolution(op_xz, t), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u_zx, _ref_evolution(op_zx, t), rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolution_non_commuting_terms_s1_43():
    """Non-commuting terms: exact expm reference, not a naive product."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.5)])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    u = gate.to_matrix()
    expected = expm(-1j * t * op.to_matrix())
    np.testing.assert_allclose(u, expected, rtol=1e-06, atol=1e-07)
    naive = _ref_evolution(SparsePauliOp.from_list([('X', 0.5)]), t) @ _ref_evolution(SparsePauliOp.from_list([('Y', 0.5)]), t)
    assert not np.allclose(u, naive, rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolution_heisenberg_pauli_transfer_s1_44():
    """Heisenberg transfer: Tr(U^dagger P U Q)/d matches the reference."""
    op = SparsePauliOp.from_list([('XZ', 0.7), ('IY', -0.3)])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    u = gate.to_matrix()
    u_ref = _ref_evolution(op, t)
    d = u.shape[0]
    for p_label, q_label in (('XZ', 'XZ'), ('IY', 'IY'), ('ZZ', 'XI')):
        p = Pauli(p_label).to_matrix()
        q = Pauli(q_label).to_matrix()
        val = np.real(np.trace(u.conj().T @ p @ u @ q)) / d
        val_ref = np.real(np.trace(u_ref.conj().T @ p @ u_ref @ q)) / d
        np.testing.assert_allclose(val, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolution_global_phase_invariance_of_pauli_transfer_s1_45():
    """Pauli transfer is invariant under global phase of U."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    t = 0.37
    u = PauliEvolutionGate(op, time=t).to_matrix()
    phase = np.exp(1j * 0.73)
    u_phased = phase * u
    d = u.shape[0]
    p = Pauli('X').to_matrix()
    q = Pauli('Z').to_matrix()
    val = np.real(np.trace(u.conj().T @ p @ u @ q)) / d
    val_phased = np.real(np.trace(u_phased.conj().T @ p @ u_phased @ q)) / d
    np.testing.assert_allclose(val, val_phased, rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_append_and_operator_overlap_s1_46():
    """Appending the gate to a circuit yields a unitary with full overlap with the reference."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t, synthesis=LieTrotter(reps=1))
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    from qiskit.quantum_info import Operator
    u_circ = Operator(qc).data
    u_ref = _ref_evolution(op, t)
    np.testing.assert_allclose(u_circ @ u_circ.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    op_single = SparsePauliOp.from_list([('X', 0.5)])
    gate_single = PauliEvolutionGate(op_single, time=t, synthesis=LieTrotter(reps=1))
    qc_single = QuantumCircuit(1)
    qc_single.append(gate_single, [0])
    u_single = Operator(qc_single).data
    u_single_ref = _ref_evolution(op_single, t)
    overlap = abs(np.trace(u_single_ref.conj().T @ u_single)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_append_2q_gate_s1_47():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t, synthesis=LieTrotter(reps=1))
    qc = QuantumCircuit(2)
    qc.append(gate, [0, 1])
    from qiskit.quantum_info import Operator
    u_circ = Operator(qc).data
    u_ref = _ref_evolution(op, t)
    overlap = abs(np.trace(u_ref.conj().T @ u_circ)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_copy_preserves_matrix_s1_48():
    import copy
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    gate = PauliEvolutionGate(op, time=0.37)
    gate_copy = copy.deepcopy(gate)
    np.testing.assert_allclose(gate_copy.to_matrix(), gate.to_matrix(), rtol=1e-06, atol=1e-07)
    assert gate_copy.time == pytest.approx(gate.time)

def test_qsc_r1_inverse_preserves_synthesis_s1_49():
    op = SparsePauliOp.from_list([('X', 0.5)])
    synth = LieTrotter(reps=3)
    gate = PauliEvolutionGate(op, time=0.37, synthesis=synth)
    inv = gate.inverse()
    assert inv.synthesis is synth

def test_qsc_r1_power_preserves_synthesis_s1_50():
    op = SparsePauliOp.from_list([('X', 0.5)])
    synth = LieTrotter(reps=3)
    gate = PauliEvolutionGate(op, time=0.37, synthesis=synth)
    powered = gate.power(2.0)
    assert powered.synthesis is synth

def test_qsc_r1_control_preserves_synthesis_s1_51():
    op = SparsePauliOp.from_list([('X', 0.5)])
    synth = LieTrotter(reps=3)
    gate = PauliEvolutionGate(op, time=0.37, synthesis=synth)
    ctrl = gate.control(num_ctrl_qubits=1)
    assert ctrl.synthesis is synth

# === Segment 2 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.circuit.library.pauli_evolution import _get_default_label, _merge_two_pauli_evolutions, _operator_label, _pauli_rotation_trace_and_dim, _sparse_term_label, _to_sparse_observable, _to_sparse_op
from qiskit.quantum_info import Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, SuzukiTrotter

def _dense_s2(op) -> np.ndarray:
    """Dense matrix of a Pauli / SparsePauliOp / SparseObservable."""
    if isinstance(op, Pauli):
        return op.to_matrix()
    if isinstance(op, SparsePauliOp):
        return op.to_matrix()
    if isinstance(op, SparseObservable):
        return SparsePauliOp.from_sparse_observable(op).to_matrix()
    raise TypeError(type(op))

def _ref_evolution_s2(op, time: float) -> np.ndarray:
    """First-principles reference exp(-i t H)."""
    return expm(-1j * time * _dense_s2(op))

def _assert_equivalent_up_to_phase(u: np.ndarray, ref: np.ndarray) -> None:
    """Assert two unitaries agree up to a global phase (gauge-invariant)."""
    d = ref.shape[0]
    overlap = abs(np.trace(ref.conj().T @ u)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_parameter_expression_time_numeric_and_non_numeric_s2_1():
    """ParameterExpression time: numeric() works, unbound raises ValueError."""
    op = SparsePauliOp.from_list([('X', 0.5)])
    theta = Parameter('theta')
    gate = PauliEvolutionGate(op, time=theta)
    assert gate.is_parameterized()
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()
    bound_time = theta.bind({theta: 0.73})
    bound = PauliEvolutionGate(op, time=bound_time)
    np.testing.assert_allclose(bound.to_matrix(), _ref_evolution_s2(op, 0.73), rtol=1e-06, atol=1e-07)

def test_qsc_r1_sparse_term_label_s2_2():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XZ', 0.5)]))
    term = so[0]
    assert _sparse_term_label(term) == 'Z0 X1'

# === Segment 3 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.circuit.library.pauli_evolution import _get_default_label, _merge_two_pauli_evolutions, _operator_label, _pauli_rotation_trace_and_dim, _sparse_term_label, _to_sparse_observable, _to_sparse_op
from qiskit.quantum_info import Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, SuzukiTrotter

def _dense_s3(op) -> np.ndarray:
    """Dense matrix of a SparsePauliOp / SparseObservable / Pauli."""
    if isinstance(op, Pauli):
        return op.to_matrix()
    if isinstance(op, SparseObservable):
        return SparsePauliOp.from_sparse_observable(op).to_matrix()
    return op.to_matrix()

def _random_unitary(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def test_qsc_r2_to_sparse_op_pauli_and_sparse_pauli_op_s3_1():
    p = Pauli('XZ')
    out = _to_sparse_op(p)
    assert isinstance(out, SparsePauliOp)
    np.testing.assert_allclose(out.to_matrix(), p.to_matrix(), rtol=1e-12, atol=1e-12)
    spo = SparsePauliOp(['XZ', 'IY', 'ZZ'], coeffs=[0.7, -0.3, 0.25])
    out2 = _to_sparse_op(spo)
    assert out2 is spo
    np.testing.assert_allclose(out2.to_matrix(), spo.to_matrix(), rtol=1e-12, atol=1e-12)

def test_qsc_r2_to_sparse_op_sparse_observable_passthrough_s3_2():
    obs = SparseObservable('XZ') + 0.5 * SparseObservable('IY')
    out = _to_sparse_op(obs)
    assert out is obs
    np.testing.assert_allclose(_dense_s3(out), _dense_s3(obs), rtol=1e-12, atol=1e-12)

def test_qsc_r2_to_sparse_op_rejects_complex_coeffs_s3_3():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5 + 0.25j, 0.1])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(spo)
    obs = SparseObservable('X') * (0.3 - 0.2j)
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(obs)

def test_qsc_r2_to_sparse_op_rejects_parameter_expression_s3_4():
    theta = Parameter('theta')
    spo = SparsePauliOp(['X', 'Z'], coeffs=[theta, 0.5])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(spo)

def test_qsc_r2_to_sparse_op_rejects_unsupported_type_s3_5():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op(np.eye(2))

def test_qsc_r2_to_sparse_observable_conversion_exact_s3_6():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25])
    obs = _to_sparse_observable(spo)
    assert isinstance(obs, SparseObservable)
    np.testing.assert_allclose(_dense_s3(obs), spo.to_matrix(), rtol=1e-12, atol=1e-12)
    obs2 = SparseObservable('Y')
    assert _to_sparse_observable(obs2) is obs2

def test_qsc_r2_operator_label_sparse_pauli_op_single_and_multi_s3_7():
    single = SparsePauliOp(['XZ'], coeffs=[1.0])
    assert _operator_label(single) == 'XZ'
    multi = SparsePauliOp(['XZ', 'IY', 'ZZ'], coeffs=[0.7, -0.3, 0.25])
    assert _operator_label(multi) == '(XZ + IY + ZZ)'

def test_qsc_r2_get_default_label_single_and_list_s3_8():
    spo = SparsePauliOp(['XZ', 'IY', 'ZZ'], coeffs=[0.7, -0.3, 0.25])
    assert _get_default_label(spo) == 'exp(-it (XZ + IY + ZZ))'
    single = SparsePauliOp(['X'], coeffs=[1.0])
    assert _get_default_label(single) == 'exp(-it X)'
    lst = [SparsePauliOp(['X'], coeffs=[1.0]), SparsePauliOp(['Z'], coeffs=[1.0])]
    assert _get_default_label(lst) == 'exp(-it [X, Z])'

def test_qsc_r2_gate_init_defaults_and_time_property_s3_9():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.7, -0.3])
    gate = PauliEvolutionGate(spo, time=0.37)
    assert gate.num_qubits == 2
    assert gate.time == 0.37
    assert gate.label == 'exp(-it (XZ + IY))'
    assert isinstance(gate.synthesis, LieTrotter)
    gate.time = 1.25
    assert gate.time == 1.25
    assert gate.params == [1.25]

def test_qsc_r2_gate_init_empty_list_raises_s3_10():
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([])

def test_qsc_r2_gate_init_mismatched_qubit_counts_raises_s3_11():
    a = SparsePauliOp(['X'], coeffs=[1.0])
    b = SparsePauliOp(['XZ'], coeffs=[1.0])
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([a, b])

def test_qsc_r2_gate_init_list_operator_and_label_s3_12():
    a = SparsePauliOp(['X'], coeffs=[1.0])
    b = SparsePauliOp(['Z'], coeffs=[1.0])
    gate = PauliEvolutionGate([a, b], time=0.5)
    assert gate.num_qubits == 1
    assert gate.label == 'exp(-it [X, Z])'
    assert isinstance(gate.operator, list) and len(gate.operator) == 2

def test_qsc_r2_validate_parameter_int_to_float_and_expression_s3_13():
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]))
    assert gate.validate_parameter(3) == 3.0
    assert isinstance(gate.validate_parameter(3), float)
    assert gate.validate_parameter(0.37) == 0.37
    theta = Parameter('theta')
    assert gate.validate_parameter(theta) is theta

def test_qsc_r2_to_matrix_matches_expm_sparse_pauli_op_s3_14():
    spo = SparsePauliOp(['XZ', 'IY', 'ZZ'], coeffs=[0.7, -0.3, 0.25])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    mat = gate.to_matrix()
    ref = expm(-1j * t * spo.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_sparse_observable_and_list_s3_15():
    obs = SparseObservable('XZ') + 0.5 * SparseObservable('IY')
    t = 0.73
    gate = PauliEvolutionGate(obs, time=t)
    mat = gate.to_matrix()
    ref = expm(-1j * t * _dense_s3(obs))
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    a = SparsePauliOp(['X'], coeffs=[0.4])
    b = SparsePauliOp(['Z'], coeffs=[0.6])
    gate_list = PauliEvolutionGate([a, b], time=t)
    mat_list = gate_list.to_matrix()
    ref_list = expm(-1j * t * (a.to_matrix() + b.to_matrix()))
    np.testing.assert_allclose(mat_list, ref_list, rtol=1e-06, atol=1e-07)

def test_qsc_r2_inverse_roundtrip_and_matrix_s3_16():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.7, -0.3])
    gate = PauliEvolutionGate(spo, time=0.37)
    inv = gate.inverse()
    assert isinstance(inv, PauliEvolutionGate)
    assert inv.time == -0.37
    np.testing.assert_allclose(inv.to_matrix() @ gate.to_matrix(), np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(inv.to_matrix(), gate.to_matrix().conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_power_and_return_repeat_s3_17():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25])
    gate = PauliEvolutionGate(spo, time=0.37)
    p2 = gate.power(2)
    assert isinstance(p2, PauliEvolutionGate)
    assert p2.time == pytest.approx(0.74)
    np.testing.assert_allclose(p2.to_matrix(), gate.to_matrix() @ gate.to_matrix(), rtol=1e-06, atol=1e-07)
    rep = gate._return_repeat(3)
    assert isinstance(rep, PauliEvolutionGate)
    assert rep.time == pytest.approx(1.11)
    np.testing.assert_allclose(rep.to_matrix(), np.linalg.matrix_power(gate.to_matrix(), 3), rtol=1e-06, atol=1e-07)

def test_qsc_r2_extract_sparse_observable_single_and_list_s3_18():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25])
    gate = PauliEvolutionGate(spo, time=0.37)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)
    np.testing.assert_allclose(_dense_s3(obs), spo.to_matrix(), rtol=1e-12, atol=1e-12)
    a = SparsePauliOp(['X'], coeffs=[0.4])
    b = SparsePauliOp(['Z'], coeffs=[0.6])
    gate_list = PauliEvolutionGate([a, b], time=0.37)
    obs_list = gate_list._extract_sparse_observable()
    np.testing.assert_allclose(_dense_s3(obs_list), a.to_matrix() + b.to_matrix(), rtol=1e-12, atol=1e-12)

def test_qsc_r2_merge_two_pauli_evolutions_sparse_pauli_op_s3_19():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25])
    g1 = PauliEvolutionGate(spo, time=0.37)
    g2 = PauliEvolutionGate(spo, time=0.63)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(1.0)
    np.testing.assert_allclose(merged.to_matrix(), g1.to_matrix() @ g2.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_merge_two_pauli_evolutions_sparse_observable_s3_20():
    obs = SparseObservable('X') + 0.5 * SparseObservable('Z')
    g1 = PauliEvolutionGate(obs, time=0.37)
    g2 = PauliEvolutionGate(obs, time=0.63)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(1.0)

def test_qsc_r2_merge_two_pauli_evolutions_non_mergeable_and_non_gate_s3_21():
    g1 = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), time=0.37)
    g2 = PauliEvolutionGate(SparsePauliOp(['Z'], coeffs=[1.0]), time=0.37)
    assert _merge_two_pauli_evolutions(g1, g2) is None
    assert _merge_two_pauli_evolutions(g1, 'not a gate') is None
    assert _merge_two_pauli_evolutions('not a gate', g2) is None

def test_qsc_r2_merge_two_pauli_evolutions_mixed_operator_types_s3_22():
    g1 = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), time=0.37)
    g2 = PauliEvolutionGate(SparseObservable('X'), time=0.37)
    res = _merge_two_pauli_evolutions(g1, g2)
    assert res is None

def test_qsc_r2_pauli_rotation_trace_and_dim_single_pauli_s3_23():
    spo = SparsePauliOp(['XZ'], coeffs=[0.7])
    gate = PauliEvolutionGate(spo, time=0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_val, np.cos(0.7 * 0.37), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_identity_only_s3_24():
    spo = SparsePauliOp(['II'], coeffs=[0.7])
    gate = PauliEvolutionGate(spo, time=0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 1
    np.testing.assert_allclose(trace_val, np.exp(-1j * 0.7 * 0.37), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_sparse_observable_s3_25():
    obs = SparseObservable('XZ') * 0.7
    gate = PauliEvolutionGate(obs, time=0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_val, np.cos(0.7 * 0.37), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_returns_none_cases_s3_26():
    assert _pauli_rotation_trace_and_dim('not a gate') is None
    theta = Parameter('theta')
    gate_param = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), time=theta)
    assert _pauli_rotation_trace_and_dim(gate_param) is None
    multi = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25])
    gate_multi = PauliEvolutionGate(multi, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate_multi) is None
    a = SparsePauliOp(['X'], coeffs=[1.0])
    b = SparsePauliOp(['Z'], coeffs=[1.0])
    gate_list = PauliEvolutionGate([a, b], time=0.37)
    assert _pauli_rotation_trace_and_dim(gate_list) is None
    gate_list1 = PauliEvolutionGate([a], time=0.37)
    res = _pauli_rotation_trace_and_dim(gate_list1)
    assert res is not None
    trace_val, dim = res
    assert dim == 2
    np.testing.assert_allclose(trace_val, np.cos(0.37), rtol=1e-12, atol=1e-12)
    obs_proj = SparseObservable('0')
    gate_proj = PauliEvolutionGate(obs_proj, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate_proj) is None
    obs_multi = SparseObservable('X') + SparseObservable('Z')
    gate_obs_multi = PauliEvolutionGate(obs_multi, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate_obs_multi) is None

def test_qsc_r2_define_uses_synthesis_and_matches_matrix_s3_27():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.7, -0.3])
    gate = PauliEvolutionGate(spo, time=0.37, synthesis=LieTrotter(reps=2))
    qc = QuantumCircuit(2)
    qc.append(gate, [0, 1])
    _ = gate.definition
    assert gate.definition is not None
    assert gate.definition.num_qubits == 2
    from qiskit.quantum_info import Operator
    u_synth = Operator(gate.definition).data
    u_exact = gate.to_matrix()
    np.testing.assert_allclose(u_synth @ u_synth.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    overlap = abs(np.trace(u_exact.conj().T @ u_synth)) / 4
    assert overlap > 0.9

def test_qsc_r2_define_with_suzuki_trotter_s3_28():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.7, -0.3])
    gate = PauliEvolutionGate(spo, time=0.37, synthesis=SuzukiTrotter(order=2, reps=1))
    _ = gate.definition
    assert gate.definition is not None
    from qiskit.quantum_info import Operator
    u_synth = Operator(gate.definition).data
    np.testing.assert_allclose(u_synth @ u_synth.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_sparse_pauli_op_vs_sparse_observable_matrix_s3_29():
    spo = SparsePauliOp(['XZ', 'IY', 'ZZ'], coeffs=[0.7, -0.3, 0.25])
    obs = SparseObservable.from_sparse_pauli_op(spo)
    t = 0.37
    g1 = PauliEvolutionGate(spo, time=t)
    g2 = PauliEvolutionGate(obs, time=t)
    np.testing.assert_allclose(g1.to_matrix(), g2.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_pauli_vs_sparse_pauli_op_s3_30():
    p = Pauli('XY')
    spo = SparsePauliOp(p)
    t = 0.73
    g1 = PauliEvolutionGate(p, time=t)
    g2 = PauliEvolutionGate(spo, time=t)
    np.testing.assert_allclose(g1.to_matrix(), g2.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_inverse_adjoint_equivariance_s3_31():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.7, -0.3])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    inv = gate.inverse()
    np.testing.assert_allclose(inv.to_matrix(), gate.to_matrix().conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_power_additivity_s3_32():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25])
    t = 0.37
    g1 = PauliEvolutionGate(spo, time=t)
    g2 = PauliEvolutionGate(spo, time=2 * t)
    np.testing.assert_allclose(g1.power(2).to_matrix(), g2.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_merge_vs_sequential_s3_33():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25])
    g1 = PauliEvolutionGate(spo, time=0.37)
    g2 = PauliEvolutionGate(spo, time=0.63)
    merged = _merge_two_pauli_evolutions(g1, g2)
    np.testing.assert_allclose(merged.to_matrix(), g1.to_matrix() @ g2.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_trace_and_dim_vs_actual_matrix_trace_s3_34():
    spo = SparsePauliOp(['XZ'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    trace_val, dim = _pauli_rotation_trace_and_dim(gate)
    mat = gate.to_matrix()
    np.testing.assert_allclose(trace_val, np.trace(mat) / dim, rtol=1e-06, atol=1e-07)

def test_qsc_r2_non_commuting_terms_evolution_s3_35():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    mat = gate.to_matrix()
    ref = expm(-1j * t * spo.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    prod = expm(-1j * t * 0.5 * Pauli('X').to_matrix()) @ expm(-1j * t * 0.25 * Pauli('Z').to_matrix())
    assert not np.allclose(mat, prod, rtol=0.001, atol=0.001)

def test_qsc_r2_qubit_asymmetric_operator_s3_36():
    spo_xz = SparsePauliOp(['XZ'], coeffs=[0.7])
    spo_zx = SparsePauliOp(['ZX'], coeffs=[0.7])
    t = 0.37
    g_xz = PauliEvolutionGate(spo_xz, time=t)
    g_zx = PauliEvolutionGate(spo_zx, time=t)
    assert not np.allclose(g_xz.to_matrix(), g_zx.to_matrix(), rtol=0.001, atol=0.001)
    np.testing.assert_allclose(g_xz.to_matrix() @ g_xz.to_matrix().conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(g_zx.to_matrix() @ g_zx.to_matrix().conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_odd_y_pauli_string_evolution_s3_37():
    spo = SparsePauliOp(['IY'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    mat = gate.to_matrix()
    ref = expm(-1j * t * spo.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    trace_val, dim = _pauli_rotation_trace_and_dim(gate)
    assert dim == 2
    np.testing.assert_allclose(trace_val, np.cos(0.7 * 0.37), rtol=1e-12, atol=1e-12)

def test_qsc_r2_xyx_odd_y_pauli_string_s3_38():
    spo = SparsePauliOp(['XYX'], coeffs=[0.4])
    t = 0.73
    gate = PauliEvolutionGate(spo, time=t)
    mat = gate.to_matrix()
    ref = expm(-1j * t * spo.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    trace_val, dim = _pauli_rotation_trace_and_dim(gate)
    assert dim == 8
    np.testing.assert_allclose(trace_val, np.cos(0.4 * 0.73), rtol=1e-12, atol=1e-12)

def test_qsc_r2_boundary_zero_time_identity_s3_39():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.7, -0.3])
    gate = PauliEvolutionGate(spo, time=0.0)
    np.testing.assert_allclose(gate.to_matrix(), np.eye(4), rtol=1e-12, atol=1e-12)

def test_qsc_r2_boundary_negative_time_s3_40():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25])
    t = 0.37
    g_pos = PauliEvolutionGate(spo, time=t)
    g_neg = PauliEvolutionGate(spo, time=-t)
    np.testing.assert_allclose(g_neg.to_matrix(), g_pos.to_matrix().conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_boundary_zero_coefficient_operator_s3_41():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.0, 0.0])
    gate = PauliEvolutionGate(spo, time=0.37)
    np.testing.assert_allclose(gate.to_matrix(), np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_boundary_single_qubit_identity_operator_s3_42():
    spo = SparsePauliOp(['I'], coeffs=[0.7])
    gate = PauliEvolutionGate(spo, time=0.37)
    mat = gate.to_matrix()
    expected = np.exp(-1j * 0.7 * 0.37) * np.eye(2)
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_boundary_control_ctrl_state_length_mismatch_s3_43():
    spo = SparsePauliOp(['X'], coeffs=[0.5])
    gate = PauliEvolutionGate(spo, time=0.37)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=1, ctrl_state='11')

def test_qsc_r2_boundary_power_zero_and_negative_s3_44():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25])
    gate = PauliEvolutionGate(spo, time=0.37)
    p0 = gate.power(0)
    np.testing.assert_allclose(p0.to_matrix(), np.eye(2), rtol=1e-12, atol=1e-12)
    pneg = gate.power(-1)
    np.testing.assert_allclose(pneg.to_matrix(), gate.to_matrix().conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_boundary_inverse_preserves_synthesis_s3_45():
    synth = LieTrotter(reps=3)
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25])
    gate = PauliEvolutionGate(spo, time=0.37, synthesis=synth)
    inv = gate.inverse()
    assert inv.synthesis is synth

def test_qsc_r2_boundary_power_preserves_synthesis_s3_46():
    synth = LieTrotter(reps=3)
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25])
    gate = PauliEvolutionGate(spo, time=0.37, synthesis=synth)
    p = gate.power(2)
    assert p.synthesis is synth

def test_qsc_r2_boundary_control_preserves_synthesis_s3_47():
    synth = LieTrotter(reps=3)
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25])
    gate = PauliEvolutionGate(spo, time=0.37, synthesis=synth)
    c = gate.control()
    assert c.synthesis is synth

def test_qsc_r2_action_on_complex_phase_statevector_s3_48():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    u = gate.to_matrix()
    out = u @ psi
    ref = expm(-1j * t * spo.to_matrix()) @ psi
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.vdot(out, out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_action_on_complex_mixed_density_matrix_s3_49():
    rng = np.random.default_rng(42)
    d = 2
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = a @ a.conj().T / np.trace(a @ a.conj().T)
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    u = gate.to_matrix()
    out = u @ rho @ u.conj().T
    ref = expm(-1j * t * spo.to_matrix()) @ rho @ expm(1j * t * spo.to_matrix())
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_covariance_under_basis_change_s3_50():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    u = gate.to_matrix()
    v = _random_unitary(2, seed=7)
    h = spo.to_matrix()
    ref = expm(-1j * t * (v @ h @ v.conj().T))
    np.testing.assert_allclose(v @ u @ v.conj().T, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_rotation_trace_and_dim_sparse_observable_plus_minus_s3_51():
    obs = SparseObservable('+')
    gate = PauliEvolutionGate(obs, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None
    obs_minus = SparseObservable('-')
    gate_minus = PauliEvolutionGate(obs_minus, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate_minus) is None

def test_qsc_r2_pauli_rotation_trace_and_dim_sparse_observable_zero_one_s3_52():
    obs0 = SparseObservable('0')
    gate0 = PauliEvolutionGate(obs0, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate0) is None
    obs1 = SparseObservable('1')
    gate1 = PauliEvolutionGate(obs1, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate1) is None

def test_qsc_r2_merge_sparse_observable_simplify_equivalence_s3_53():
    obs1 = SparseObservable('X') + SparseObservable('X')
    obs2 = SparseObservable('X') * 2.0
    g1 = PauliEvolutionGate(obs1, time=0.37)
    g2 = PauliEvolutionGate(obs2, time=0.63)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(1.0)

def test_qsc_r2_to_sparse_op_sparse_observable_complex_coeffs_s3_54():
    obs = SparseObservable('X') * (0.5 + 0.3j)
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(obs)

# === Segment 4 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.circuit.library.pauli_evolution import _get_default_label, _merge_two_pauli_evolutions, _operator_label, _pauli_rotation_trace_and_dim, _sparse_term_label, _to_sparse_observable, _to_sparse_op
from qiskit.quantum_info import Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, SuzukiTrotter

def _dense_s4(op) -> np.ndarray:
    """Dense matrix of a SparsePauliOp / SparseObservable / Pauli."""
    if isinstance(op, Pauli):
        return op.to_matrix()
    if isinstance(op, SparseObservable):
        return SparsePauliOp.from_sparse_observable(op).to_matrix()
    return op.to_matrix()

def _random_unitary_s4(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _assert_hs_overlap(u: np.ndarray, ref: np.ndarray) -> None:
    """Gauge-invariant Hilbert-Schmidt overlap assertion for unitaries."""
    d = ref.shape[0]
    overlap = abs(np.trace(ref.conj().T @ u)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def _assert_controlled_block_diag(ctrl_mat: np.ndarray, u: np.ndarray, ctrl_state: int=1) -> None:
    """Assert ctrl_mat is block diag(I, U) (ctrl_state=1) or block diag(U, I) (ctrl_state=0)."""
    d = u.shape[0]
    eye = np.eye(d)
    zero = np.zeros((d, d))
    if ctrl_state == 1:
        expected = np.block([[eye, zero], [zero, u]])
    else:
        expected = np.block([[u, zero], [zero, eye]])
    np.testing.assert_allclose(ctrl_mat, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_operator_label_sparse_observable_single_and_multi_s4_1():
    single = SparseObservable('XZ')
    label = _operator_label(single)
    tokens = label.split()
    assert set(tokens) == {'X1', 'Z0'}
    assert len(tokens) == 2
    multi = SparseObservable('XZ') + SparseObservable('IY')
    multi_label = _operator_label(multi)
    assert multi_label.startswith('(') and multi_label.endswith(')')
    assert 'X1' in multi_label
    assert 'Z0' in multi_label
    assert 'Y0' in multi_label

def test_qsc_r2_sparse_term_label_exact_s4_2():
    obs = SparseObservable('XZ')
    term = obs[0]
    term_label = _sparse_term_label(term)
    tokens = term_label.split()
    assert set(tokens) == {'X1', 'Z0'}
    assert len(tokens) == 2
    obs2 = SparseObservable('IY')
    assert _sparse_term_label(obs2[0]) == 'Y0'

def test_qsc_r2_to_matrix_parameterized_numeric_and_non_numeric_s4_3():
    theta = Parameter('theta')
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), time=theta)
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    bound_qc = qc.assign_parameters({theta: 0.37})
    bound_gate = bound_qc.data[0].operation
    mat = bound_gate.to_matrix()
    ref = expm(-1j * 0.37 * Pauli('X').to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
