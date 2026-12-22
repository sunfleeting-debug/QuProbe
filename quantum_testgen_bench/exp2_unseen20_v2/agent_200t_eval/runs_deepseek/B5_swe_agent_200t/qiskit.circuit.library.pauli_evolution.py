"""Unit tests for qiskit.circuit.library.pauli_evolution."""

from __future__ import annotations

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
