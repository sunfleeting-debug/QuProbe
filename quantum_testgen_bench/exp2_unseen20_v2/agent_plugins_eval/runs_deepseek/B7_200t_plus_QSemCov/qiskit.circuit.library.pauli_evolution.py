# === Segment 0 ===
"""Tests for qiskit.circuit.library.pauli_evolution."""

import numpy as np
import pytest
from scipy.linalg import expm

from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.circuit.parameterexpression import ParameterExpression
import qiskit.circuit.library.pauli_evolution as pe
from qiskit.quantum_info import Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, SuzukiTrotter


def _dense(operator):
    """Dense matrix of a SparsePauliOp / SparseObservable / Pauli / list."""
    if isinstance(operator, list):
        operator = sum(operator[1:], start=operator[0])
    if isinstance(operator, SparseObservable):
        operator = SparsePauliOp.from_sparse_observable(operator)
    if isinstance(operator, Pauli):
        operator = SparsePauliOp(operator)
    return operator.to_matrix()


class TestConstruction:
    def test_default_time_is_one(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert gate.time == 1.0
        assert gate.params == [1.0]

    def test_basic_attributes(self):
        gate = PauliEvolutionGate(SparsePauliOp("XZ"), time=0.25)
        assert gate.name == "PauliEvolution"
        assert gate.num_qubits == 2
        assert gate.time == 0.25
        assert isinstance(gate.operator, SparsePauliOp)
        assert isinstance(gate.synthesis, LieTrotter)
        assert gate.label == "exp(-it XZ)"

    def test_integer_time_is_coerced_to_float(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=2)
        assert gate.time == 2.0
        assert isinstance(gate.time, float)

    @pytest.mark.parametrize("op_type", ["pauli", "sparse_pauli", "sparse_obs"])
    def test_accepted_single_operator_types(self, op_type):
        if op_type == "pauli":
            op = Pauli("Y")
        elif op_type == "sparse_pauli":
            op = SparsePauliOp("Y")
        else:
            op = SparseObservable("Y")
        gate = PauliEvolutionGate(op, time=0.3)
        assert gate.num_qubits == 1
        np.testing.assert_allclose(gate.to_matrix(), expm(-0.3j * np.array([[0, -1j], [1j, 0]])))

    def test_pauli_is_converted_to_sparse_pauli_op(self):
        gate = PauliEvolutionGate(Pauli("X"))
        assert isinstance(gate.operator, SparsePauliOp)

    def test_sparse_observable_kept_as_is(self):
        op = SparseObservable("X")
        gate = PauliEvolutionGate(op)
        assert gate.operator is op

    def test_list_operator(self):
        ops = [SparsePauliOp("X"), SparsePauliOp("Z")]
        gate = PauliEvolutionGate(ops, time=0.2)
        assert isinstance(gate.operator, list)
        assert gate.num_qubits == 1
        assert len(gate.operator) == 2

    def test_list_of_mixed_types_converted(self):
        ops = [Pauli("X"), SparseObservable("Z"), SparsePauliOp("Y")]
        gate = PauliEvolutionGate(ops)
        assert isinstance(gate.operator, list)
        assert isinstance(gate.operator[0], SparsePauliOp)
        assert isinstance(gate.operator[1], SparseObservable)
        assert isinstance(gate.operator[2], SparsePauliOp)

    def test_empty_list_raises(self):
        with pytest.raises(ValueError, match="empty list"):
            PauliEvolutionGate([])

    def test_list_mismatched_qubits_raises(self):
        with pytest.raises(ValueError, match="same number of qubits"):
            PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("XX")])

    @pytest.mark.parametrize("bad", ["X", 1, None, ["X"]])
    def test_unsupported_operator_type_raises(self, bad):
        with pytest.raises(ValueError, match="Unsupported operator type"):
            PauliEvolutionGate(bad)

    def test_complex_sparse_pauli_op_coefficients_raise(self):
        with pytest.raises(ValueError, match="complex coefficients"):
            PauliEvolutionGate(SparsePauliOp("X") * 1j)

    def test_complex_sparse_observable_coefficients_raise(self):
        op = SparseObservable("X")
        op.coeffs[0] = 1j
        with pytest.raises(ValueError, match="complex coefficients"):
            PauliEvolutionGate(op)

    def test_parameter_expression_coefficients_raise(self):
        op = SparsePauliOp("X", coeffs=[Parameter("a")])
        with pytest.raises(ValueError, match="ParameterExpression"):
            PauliEvolutionGate(op)

    def test_custom_synthesis(self):
        synth = SuzukiTrotter(order=2, reps=2)
        gate = PauliEvolutionGate(SparsePauliOp("X"), synthesis=synth)
        assert gate.synthesis is synth


    def test_empty_string_label_preserved(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), label="")
        assert gate.label == ""

    def test_complex_coefficient_in_list_raises(self):
        with pytest.raises(ValueError, match="complex coefficients"):
            PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("X") * 1j])

    def test_parameter_expression_in_list_raises(self):
        with pytest.raises(ValueError, match="ParameterExpression"):
            PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("X", [Parameter("a")])])

    def test_list_matrix_matches_summed_operator(self):
        time = 0.25
        ops = [SparseObservable("X"), SparseObservable("Z")]
        gate = PauliEvolutionGate(ops, time)
        expected = expm(-1j * time * _dense(SparsePauliOp("X") + SparsePauliOp("Z")))
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-12)

    def test_default_time_parameterized(self):
        t = Parameter("t")
        gate = PauliEvolutionGate(SparsePauliOp("X"), t)
        assert gate.time is t
        assert gate.is_parameterized()


class TestLabels:
    def test_single_sparse_pauli_label(self):
        assert PauliEvolutionGate(SparsePauliOp("X")).label == "exp(-it X)"

    def test_multi_sparse_pauli_label_ignores_coefficients(self):
        op = SparsePauliOp(["ZZ", "XI"], coeffs=[1.0, -0.1])
        assert PauliEvolutionGate(op).label == "exp(-it (ZZ + XI))"

    def test_single_sparse_observable_label(self):
        assert PauliEvolutionGate(SparseObservable("X")).label == "exp(-it X0)"

    def test_multi_qubit_sparse_observable_label(self):
        op = SparseObservable.from_sparse_pauli_op(SparsePauliOp("XZ"))
        # SparseObservable may reorder bits; check the format
        label = PauliEvolutionGate(op).label
        assert label.startswith("exp(-it ")
        assert label.endswith(")")
        assert "X" in label and "Z" in label

    def test_multi_term_sparse_observable_label(self):
        op = SparseObservable("X") + SparseObservable("Z")
        label = PauliEvolutionGate(op).label
        assert label.startswith("exp(-it (")
        assert "X0" in label and "Z0" in label and " + " in label

    def test_sparse_observable_with_projector_label(self):
        op = SparseObservable("+0")
        label = PauliEvolutionGate(op).label
        assert "exp(-it " in label
        assert "+1" in label

    def test_list_label(self):
        gate = PauliEvolutionGate([SparsePauliOp("ZZ"), SparsePauliOp("XX")])
        assert gate.label == "exp(-it [ZZ, XX])"

    def test_list_label_observables(self):
        gate = PauliEvolutionGate([SparseObservable("X"), SparseObservable("Z")])
        assert gate.label == "exp(-it [X0, Z0])"

    def test_custom_label(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), label="my-label")
        assert gate.label == "my-label"

    def test_operator_label_helper(self):
        assert pe._operator_label(SparsePauliOp("X")) == "X"
        assert pe._operator_label(SparsePauliOp(["X", "Z"])) == "(X + Z)"
        assert pe._operator_label(SparseObservable("X")) == "X0"

    def test_sparse_term_label_helper(self):
        assert pe._sparse_term_label(SparseObservable("X")[0]) == "X0"

    def test_get_default_label_helper(self):
        assert pe._get_default_label(SparsePauliOp("Y")) == "exp(-it Y)"
        assert pe._get_default_label(SparseObservable("Y")) == "exp(-it Y0)"


class TestTimeProperty:
    def test_time_setter(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.1)
        gate.time = 0.7
        assert gate.time == 0.7
        assert gate.params == [0.7]

    def test_time_setter_coerces_int(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        gate.time = 3
        assert gate.time == 3.0
        assert isinstance(gate.time, float)

    def test_time_setter_parameter(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        t = Parameter("t")
        gate.time = t
        assert gate.time is t
        assert gate.is_parameterized()


class TestToMatrix:
    def test_pauli_x_matches_expm(self):
        time = 0.4
        gate = PauliEvolutionGate(SparsePauliOp("X"), time)
        expected = expm(-1j * time * np.array([[0, 1], [1, 0]]))
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-12)

    def test_pauli_z_diagonal(self):
        time = 0.2
        gate = PauliEvolutionGate(Pauli("Z"), time)
        expected = np.diag([np.exp(-1j * time), np.exp(1j * time)])
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-12)

    def test_multi_term_sum(self):
        time = 0.35
        op = SparsePauliOp(["ZZ", "XI"], coeffs=[1.0, -0.5])
        gate = PauliEvolutionGate(op, time)
        expected = expm(-1j * time * op.to_matrix())
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-12)

    def test_sparse_observable_matrix(self):
        time = 0.3
        op = SparseObservable.from_sparse_pauli_op(SparsePauliOp(["XZ", "IY"], [1.0, 2.0]))
        gate = PauliEvolutionGate(op, time)
        expected = expm(-1j * time * _dense(op))
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-12)

    def test_list_operator_sums_terms(self):
        time = 0.2
        ops = [SparsePauliOp("Z"), SparsePauliOp("X")]
        gate = PauliEvolutionGate(ops, time)
        expected = expm(-1j * time * (SparsePauliOp("Z") + SparsePauliOp("X")).to_matrix())
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-12)

    def test_list_single_element(self):
        gate = PauliEvolutionGate([SparsePauliOp("X")], 0.3)
        np.testing.assert_allclose(gate.to_matrix(), PauliEvolutionGate(SparsePauliOp("X"), 0.3).to_matrix())

    def test_zero_time_gives_identity(self):
        gate = PauliEvolutionGate(SparsePauliOp(["X", "Z"]), 0.0)
        np.testing.assert_allclose(gate.to_matrix(), np.eye(2), atol=1e-12)

    def test_unitary_property(self):
        op = SparsePauliOp(["XX", "YY", "ZI"], coeffs=[0.5, -1.2, 0.3])
        mat = PauliEvolutionGate(op, 0.7).to_matrix()
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), atol=1e-12)

    def test_non_numeric_parameter_raises(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), Parameter("t"))
        with pytest.raises(ValueError, match="Cannot compute matrix with non-numeric parameter"):
            gate.to_matrix()

    def test_bound_parameter_expression_is_numeric(self):
        p = Parameter("p")
        bound = (p * 2).bind({p: 0.25})
        assert isinstance(bound, ParameterExpression)
        gate = PauliEvolutionGate(SparsePauliOp("X"), bound)
        expected = expm(-1j * 0.5 * np.array([[0, 1], [1, 0]]))
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-12)


class TestInverseAndPower:
    def test_inverse_negates_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        inv = gate.inverse()
        assert isinstance(inv, PauliEvolutionGate)
        assert inv.time == -0.3

    def test_inverse_matrix_is_inverse(self):
        gate = PauliEvolutionGate(SparsePauliOp(["XZ", "ZI"], [0.5, 0.2]), 0.4)
        product = gate.to_matrix() @ gate.inverse().to_matrix()
        np.testing.assert_allclose(product, np.eye(4), atol=1e-12)

    def test_inverse_preserves_synthesis(self):
        synth = SuzukiTrotter(reps=2)
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3, synthesis=synth)
        assert gate.inverse().synthesis is synth

    def test_inverse_preserves_list_operator(self):
        ops = [SparsePauliOp("X"), SparsePauliOp("Z")]
        inv = PauliEvolutionGate(ops, 0.3).inverse()
        assert isinstance(inv.operator, list)

    def test_inverse_annotated_argument_accepted(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        assert gate.inverse(annotated=True).time == -0.3

    def test_power_scales_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        powered = gate.power(2)
        assert isinstance(powered, PauliEvolutionGate)
        assert powered.time == pytest.approx(0.6)

    def test_power_matrix_matches_repeated(self):
        gate = PauliEvolutionGate(SparsePauliOp(["X", "Z"]), 0.2)
        mat = gate.to_matrix()
        np.testing.assert_allclose(gate.power(3).to_matrix(), mat @ mat @ mat, atol=1e-12)

    def test_power_zero_is_identity(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        np.testing.assert_allclose(gate.power(0).to_matrix(), np.eye(2), atol=1e-12)

    def test_power_negative(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        # power(-1) is equivalent to inverse, up to floating-point roundoff
        np.testing.assert_allclose(
            gate.power(-1).to_matrix(), gate.inverse().to_matrix(), atol=1e-12
        )

    def test_power_preserves_synthesis(self):
        synth = SuzukiTrotter(reps=2)
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3, synthesis=synth)
        assert gate.power(2).synthesis is synth

    def test_power_annotated_argument_accepted(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        powered = gate.power(2, annotated=True)
        assert isinstance(powered, PauliEvolutionGate)
        assert powered.time == pytest.approx(0.6)


    def test_inverse_of_parameterized_gate_negates_expression(self):
        t = Parameter("t")
        gate = PauliEvolutionGate(SparsePauliOp("X"), t)
        inv = gate.inverse()
        assert isinstance(inv.time, ParameterExpression)
        assert str(inv.time) == "-t"
        assert inv.is_parameterized()

    def test_power_of_parameterized_gate_scales_expression(self):
        t = Parameter("t")
        gate = PauliEvolutionGate(SparsePauliOp("X"), t)
        powered = gate.power(2)
        assert isinstance(powered.time, ParameterExpression)
        assert str(powered.time) == "2*t"

    def test_power_non_integer_exponent(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.4)
        powered = gate.power(0.5)
        assert powered.time == pytest.approx(0.2)
        np.testing.assert_allclose(
            powered.to_matrix(), PauliEvolutionGate(SparsePauliOp("X"), 0.2).to_matrix(), atol=1e-12
        )

    def test_return_repeat_equals_power(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        repeated = gate._return_repeat(2)
        assert isinstance(repeated, PauliEvolutionGate)
        assert repeated.time == pytest.approx(0.6)


class TestControl:
    def test_default_control_adds_one_qubit(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"), 0.3)
        ctrl = gate.control()
        assert isinstance(ctrl, PauliEvolutionGate)
        assert ctrl.num_qubits == 2
        assert ctrl.time == 0.3
        assert isinstance(ctrl.operator, SparseObservable)
        # Control projector "1" is prepended as an observable term on the new qubit
        assert ctrl.label == "exp(-it 10 Z1)"

    def test_default_control_matrix(self):
        time = 0.3
        op = SparsePauliOp(["ZZ", "XI"], [1.0, 0.5])
        controlled = PauliEvolutionGate(op, time).control()
        expected = expm(-1j * time * np.kron(op.to_matrix(), np.diag([0, 1])))
        np.testing.assert_allclose(controlled.to_matrix(), expected, atol=1e-12)

    def test_control_multiple_qubits(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"), 0.2)
        ctrl = gate.control(2)
        assert ctrl.num_qubits == 3

    def test_control_ctrl_state_int(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        ctrl = gate.control(2, ctrl_state=1)
        expected = expm(-1j * 0.3 * np.kron(np.array([[0, 1], [1, 0]]),
                                            np.diag([0, 1, 0, 0])))
        np.testing.assert_allclose(ctrl.to_matrix(), expected, atol=1e-12)

    def test_control_ctrl_state_string(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        ctrl_a = gate.control(2, ctrl_state="01")
        ctrl_b = gate.control(2, ctrl_state=1)
        np.testing.assert_allclose(ctrl_a.to_matrix(), ctrl_b.to_matrix(), atol=1e-12)

    def test_control_open_state_zero(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        ctrl = gate.control(ctrl_state=0)
        expected = expm(-1j * 0.3 * np.kron(np.array([[0, 1], [1, 0]]), np.diag([1, 0])))
        np.testing.assert_allclose(ctrl.to_matrix(), expected, atol=1e-12)

    def test_control_operator_extension(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"), 0.3)
        ctrl = gate.control()
        assert isinstance(ctrl.operator, SparseObservable)
        # Extended with |1><1| projector on the control qubit
        assert len(ctrl.operator) == 1
        assert "Z" in "".join(ctrl.operator[0].bit_labels())
        assert "1" in "".join(ctrl.operator[0].bit_labels())

    def test_control_of_sparse_observable(self):
        op = SparseObservable("X")
        ctrl = PauliEvolutionGate(op, 0.3).control()
        assert isinstance(ctrl.operator, SparseObservable)
        assert ctrl.num_qubits == 2

    def test_control_of_list(self):
        ops = [SparsePauliOp("X"), SparsePauliOp("Z")]
        ctrl = PauliEvolutionGate(ops, 0.2).control()
        assert isinstance(ctrl.operator, list)
        assert len(ctrl.operator) == 2
        assert ctrl.num_qubits == 2
        for term in ctrl.operator:
            assert isinstance(term, SparseObservable)

    def test_control_of_list_of_observables(self):
        ops = [SparseObservable("X"), SparseObservable("Z")]
        ctrl = PauliEvolutionGate(ops, 0.2).control()
        assert isinstance(ctrl.operator, list)
        assert all(isinstance(term, SparseObservable) for term in ctrl.operator)

    def test_control_preserves_synthesis(self):
        synth = SuzukiTrotter(reps=2)
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3, synthesis=synth)
        assert gate.control().synthesis is synth

    def test_control_custom_label(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        ctrl = gate.control(label="controlled-label")
        assert ctrl.label == "controlled-label"

    def test_control_annotated_is_ignored(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        ctrl = gate.control(annotated=True)
        assert isinstance(ctrl, PauliEvolutionGate)

    def test_control_ctrl_state_length_mismatch_raises(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        with pytest.raises(ValueError, match="Length of ctrl_state"):
            gate.control(2, ctrl_state="1")

    def test_control_ctrl_state_too_long_raises(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        with pytest.raises(ValueError, match="Length of ctrl_state"):
            gate.control(1, ctrl_state="01")

    def test_control_label_for_multiple_controls(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"), 0.3)
        ctrl = gate.control(2)
        assert ctrl.label == "exp(-it 10 11 Z2)"

    def test_control_label_for_open_control(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"), 0.3)
        ctrl = gate.control(ctrl_state=0)
        assert ctrl.label == "exp(-it 00 Z1)"

    def test_control_zero_ctrl_qubits(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"), 0.3)
        ctrl = gate.control(0)
        assert ctrl.num_qubits == 1
        assert ctrl.operator == SparseObservable("Z") or len(ctrl.operator) == 1


class TestValidateParameter:
    def test_int_converted_to_float(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 1)
        assert gate.validate_parameter(2) == 2.0
        assert isinstance(gate.validate_parameter(2), float)

    def test_float_accepted(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert gate.validate_parameter(1.5) == 1.5

    def test_parameter_expression_accepted(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        p = Parameter("p")
        assert gate.validate_parameter(p) is p

    def test_invalid_type_raises(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        with pytest.raises(CircuitError):
            gate.validate_parameter("not-a-param")


class TestDefineAndSynthesis:
    def test_define_populates_definition(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        gate._define()
        assert isinstance(gate.definition, QuantumCircuit)

    def test_definition_property_triggers_synthesis(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        definition = gate.definition
        assert isinstance(definition, QuantumCircuit)
        assert definition.num_qubits == 1

    def test_append_and_decompose(self):
        qc = QuantumCircuit(1)
        qc.append(PauliEvolutionGate(SparsePauliOp("X"), 0.3), [0])
        decomposed = qc.decompose()
        assert decomposed.num_qubits == 1
        # Single-qubit X evolution with time 0.3 = Rx(0.6)
        assert any(inst.operation.name == "rx" for inst in decomposed.data)

    def test_equivalent_gates_compare_equal(self):
        a = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        b = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        assert a == b

    def test_different_time_gates_compare_unequal(self):
        a = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        b = PauliEvolutionGate(SparsePauliOp("X"), 0.4)
        assert a != b

    def test_operator_reassignment_keeps_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.5)
        gate.operator = SparsePauliOp("Z")
        assert gate.operator == SparsePauliOp("Z")
        assert gate.time == 0.5


class TestInternalHelpers:
    def test_to_sparse_op_pauli(self):
        result = pe._to_sparse_op(Pauli("Y"))
        assert isinstance(result, SparsePauliOp)
        assert result.paulis.to_labels() == ["Y"]

    def test_to_sparse_op_returns_same_object(self):
        op = SparsePauliOp("X")
        assert pe._to_sparse_op(op) is op
        obs = SparseObservable("X")
        assert pe._to_sparse_op(obs) is obs

    def test_to_sparse_op_unsupported(self):
        with pytest.raises(ValueError, match="Unsupported operator type"):
            pe._to_sparse_op(42)

    def test_to_sparse_observable_from_sparse_pauli_op(self):
        result = pe._to_sparse_observable(SparsePauliOp("X"))
        assert isinstance(result, SparseObservable)

    def test_to_sparse_observable_passthrough(self):
        obs = SparseObservable("X")
        assert pe._to_sparse_observable(obs) is obs

    def test_extract_sparse_observable_single(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        result = gate._extract_sparse_observable()
        assert isinstance(result, SparseObservable)
        assert len(result) == 1

    def test_extract_sparse_observable_sums_list(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], 0.3)
        result = gate._extract_sparse_observable()
        assert isinstance(result, SparseObservable)
        assert len(result) == 2

    def test_extract_sparse_observable_from_observable(self):
        op = SparseObservable("X")
        gate = PauliEvolutionGate(op, 0.3)
        assert gate._extract_sparse_observable() is op

    def test_merge_two_pauli_evolutions_same_operator(self):
        g1 = PauliEvolutionGate(SparsePauliOp("X"), 0.1)
        g2 = PauliEvolutionGate(SparsePauliOp("X"), 0.2)
        merged = pe._merge_two_pauli_evolutions(g1, g2)
        assert isinstance(merged, PauliEvolutionGate)
        assert merged.time == pytest.approx(0.3)

    def test_merge_two_pauli_evolutions_equivalent_sparse_pauli_ops(self):
        g1 = PauliEvolutionGate(SparsePauliOp(["XX", "YY"], [1, 2]), 0.1)
        g2 = PauliEvolutionGate(SparsePauliOp(["YY", "XX"], [2, 1]), 0.2)
        merged = pe._merge_two_pauli_evolutions(g1, g2)
        assert merged is not None
        assert merged.time == pytest.approx(0.3)

    def test_merge_two_pauli_evolutions_equivalent_observables(self):
        o1 = SparseObservable.from_sparse_pauli_op(SparsePauliOp(["XX", "YY"], [1, 2]))
        o2 = SparseObservable.from_sparse_pauli_op(SparsePauliOp(["YY", "XX"], [2, 1]))
        g1 = PauliEvolutionGate(o1, 0.1)
        g2 = PauliEvolutionGate(o2, 0.2)
        merged = pe._merge_two_pauli_evolutions(g1, g2)
        assert merged is not None
        assert merged.time == pytest.approx(0.3)

    def test_merge_two_pauli_evolutions_different_operators(self):
        g1 = PauliEvolutionGate(SparsePauliOp("X"), 0.1)
        g2 = PauliEvolutionGate(SparsePauliOp("Z"), 0.2)
        assert pe._merge_two_pauli_evolutions(g1, g2) is None

    def test_merge_two_pauli_evolutions_mixed_representations(self):
        g1 = PauliEvolutionGate(SparsePauliOp("X"), 0.1)
        g2 = PauliEvolutionGate(SparseObservable("X"), 0.2)
        # Different representation objects are not merged via the equality fallback
        assert pe._merge_two_pauli_evolutions(g1, g2) is None

    def test_merge_two_pauli_evolutions_non_gate(self):
        g1 = PauliEvolutionGate(SparsePauliOp("X"), 0.1)
        assert pe._merge_two_pauli_evolutions(g1, "not a gate") is None
        assert pe._merge_two_pauli_evolutions("not a gate", g1) is None
        assert pe._merge_two_pauli_evolutions(None, None) is None


    def test_merge_two_pauli_evolutions_default_synthesis(self):
        g1 = PauliEvolutionGate(SparsePauliOp("X"), 0.1)
        g2 = PauliEvolutionGate(SparsePauliOp("X"), 0.2)
        merged = pe._merge_two_pauli_evolutions(g1, g2)
        assert isinstance(merged.synthesis, LieTrotter)
        assert merged.label == "exp(-it X)"
        np.testing.assert_allclose(
            merged.to_matrix(),
            PauliEvolutionGate(SparsePauliOp("X"), 0.3).to_matrix(),
            atol=1e-12,
        )

    def test_merge_two_pauli_evolutions_list_vs_single(self):
        g1 = PauliEvolutionGate([SparsePauliOp("X")], 0.1)
        g2 = PauliEvolutionGate(SparsePauliOp("X"), 0.2)
        assert pe._merge_two_pauli_evolutions(g1, g2) is None

    def test_merge_two_pauli_evolutions_lists(self):
        g1 = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], 0.1)
        g2 = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], 0.2)
        merged = pe._merge_two_pauli_evolutions(g1, g2)
        # Lists of identical operators compare equal via Python equality and merge
        assert isinstance(merged, PauliEvolutionGate)
        assert merged.time == pytest.approx(0.3)


class TestRotationTraceAndDim:
    def test_non_gate_returns_none(self):
        assert pe._pauli_rotation_trace_and_dim("not a gate") is None
        assert pe._pauli_rotation_trace_and_dim(None) is None

    def test_parameterized_returns_none(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), Parameter("t"))
        assert pe._pauli_rotation_trace_and_dim(gate) is None

    def test_single_pauli_rotation(self):
        angle = 0.3
        gate = PauliEvolutionGate(SparsePauliOp("X"), angle)
        trace, dim = pe._pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace == pytest.approx(np.cos(angle))

    def test_multi_qubit_pauli_rotation(self):
        angle = 0.25
        gate = PauliEvolutionGate(SparsePauliOp("ZZ"), angle)
        trace, dim = pe._pauli_rotation_trace_and_dim(gate)
        assert dim == 4
        assert trace == pytest.approx(np.cos(angle))

    def test_identity_strings_ignored_for_dim(self):
        angle = 0.3
        gate = PauliEvolutionGate(SparsePauliOp("IZ"), angle)
        trace, dim = pe._pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace == pytest.approx(np.cos(angle))

    def test_identity_only_pauli(self):
        angle = 0.3
        gate = PauliEvolutionGate(SparsePauliOp("II"), angle)
        trace, dim = pe._pauli_rotation_trace_and_dim(gate)
        assert dim == 1
        assert trace == pytest.approx(np.exp(-1j * angle))

    def test_negative_coefficient(self):
        angle = 0.3
        gate = PauliEvolutionGate(SparsePauliOp("X", coeffs=[-2.0]), angle)
        trace, dim = pe._pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace == pytest.approx(np.cos(-2.0 * angle))

    def test_multi_term_returns_none(self):
        gate = PauliEvolutionGate(SparsePauliOp(["X", "Z"]), 0.3)
        assert pe._pauli_rotation_trace_and_dim(gate) is None

    def test_sum_observable_returns_none(self):
        op = SparseObservable("X") + SparseObservable("Z")
        gate = PauliEvolutionGate(op, 0.3)
        assert pe._pauli_rotation_trace_and_dim(gate) is None

    def test_single_term_observable(self):
        angle = 0.3
        gate = PauliEvolutionGate(SparseObservable("X"), angle)
        trace, dim = pe._pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace == pytest.approx(np.cos(angle))

    def test_observable_multi_qubit(self):
        angle = 0.2
        op = SparseObservable.from_sparse_pauli_op(SparsePauliOp("XZ"))
        gate = PauliEvolutionGate(op, angle)
        trace, dim = pe._pauli_rotation_trace_and_dim(gate)
        assert dim == 4
        assert trace == pytest.approx(np.cos(angle))

    def test_observable_with_projector_returns_none(self):
        for label in ["+", "-", "0", "1"]:
            gate = PauliEvolutionGate(SparseObservable(label), 0.3)
            assert pe._pauli_rotation_trace_and_dim(gate) is None

    def test_observable_identity_term(self):
        angle = 0.3
        gate = PauliEvolutionGate(SparseObservable("I"), angle)
        trace, dim = pe._pauli_rotation_trace_and_dim(gate)
        assert dim == 1
        assert trace == pytest.approx(np.exp(-1j * angle))

    def test_list_single_element(self):
        angle = 0.3
        gate = PauliEvolutionGate([SparsePauliOp("X")], angle)
        trace, dim = pe._pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace == pytest.approx(np.cos(angle))

    def test_list_multiple_elements_returns_none(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], 0.3)
        assert pe._pauli_rotation_trace_and_dim(gate) is None

    def test_list_single_observable(self):
        angle = 0.3
        gate = PauliEvolutionGate([SparseObservable("X")], angle)
        trace, dim = pe._pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace == pytest.approx(np.cos(angle))

    def test_trace_matches_actual_matrix_trace(self):
        # For a single Pauli rotation, Tr(U)/dim should equal cos(angle)
        angle = 0.45
        gate = PauliEvolutionGate(SparsePauliOp("XY"), angle)
        expected_trace, dim = pe._pauli_rotation_trace_and_dim(gate)
        actual = np.trace(gate.to_matrix()) / 2**gate.num_qubits
        assert expected_trace == pytest.approx(actual, abs=1e-12)
        assert dim == 2**gate.num_qubits

class TestMoreEdgeCases:
    def test_to_matrix_with_integer_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 1)
        expected = expm(-1j * 1.0 * np.array([[0, 1], [1, 0]]))
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-12)

    def test_control_of_list_matrix(self):
        time = 0.2
        ops = [SparsePauliOp("X"), SparsePauliOp("Z")]
        controlled = PauliEvolutionGate(ops, time).control()
        H = (SparsePauliOp("X") + SparsePauliOp("Z")).to_matrix()
        expected = expm(-1j * time * np.kron(H, np.diag([0, 1])))
        np.testing.assert_allclose(controlled.to_matrix(), expected, atol=1e-12)

    def test_control_ctrl_state_int_padded(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3)
        ctrl_padded = gate.control(4, ctrl_state=5)  # "0101"
        ctrl_string = gate.control(4, ctrl_state="0101")
        np.testing.assert_allclose(ctrl_padded.to_matrix(), ctrl_string.to_matrix(), atol=1e-12)

    def test_control_of_pauli_operator(self):
        gate = PauliEvolutionGate(Pauli("Y"), 0.3)
        ctrl = gate.control()
        assert isinstance(ctrl.operator, SparseObservable)
        assert ctrl.num_qubits == 2

    def test_time_property_is_first_param(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.42)
        assert gate.time == gate.params[0]

    def test_synthesis_receives_gate(self):
        class RecordingSynthesis(LieTrotter):
            def __init__(self):
                super().__init__()
                self.seen = None

            def synthesize(self, evolution):
                self.seen = evolution
                return super().synthesize(evolution)

        synth = RecordingSynthesis()
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.3, synthesis=synth)
        _ = gate.definition
        assert synth.seen is gate

    def test_identity_operator_evolution_is_global_phase(self):
        # e^{-it * I} = e^{-it} I (a global phase, not the identity matrix)
        time = 0.7
        gate = PauliEvolutionGate(SparsePauliOp("II"), time)
        np.testing.assert_allclose(gate.to_matrix(), np.exp(-1j * time) * np.eye(4), atol=1e-12)

    def test_single_qubit_z_rotation_angles(self):
        # U(t) = e^{-itZ} = diag(e^{-it}, e^{it})
        for time in (0.1, -0.35, 1.0):
            gate = PauliEvolutionGate(SparsePauliOp("Z"), time)
            np.testing.assert_allclose(
                gate.to_matrix(), np.diag([np.exp(-1j * time), np.exp(1j * time)]), atol=1e-12
            )

    def test_time_scaling_linearly_scales_angle(self):
        base = PauliEvolutionGate(SparsePauliOp("X"), 0.2).to_matrix()
        doubled = PauliEvolutionGate(SparsePauliOp("X"), 0.4).to_matrix()
        np.testing.assert_allclose(doubled, base @ base, atol=1e-12)

    def test_pauli_evolution_rejects_unknown_operator_in_list(self):
        with pytest.raises(ValueError, match="Unsupported operator type"):
            PauliEvolutionGate([SparsePauliOp("X"), "not-an-operator"])

# === Segment 1 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.circuit.parameterexpression import ParameterExpression
import qiskit.circuit.library.pauli_evolution as pe
from qiskit.quantum_info import Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, SuzukiTrotter

def _dense_s1(op):
    """Dense matrix of a Pauli / SparsePauliOp / SparseObservable."""
    if isinstance(op, Pauli):
        return op.to_matrix()
    if isinstance(op, SparsePauliOp):
        return op.to_matrix()
    if isinstance(op, SparseObservable):
        return SparsePauliOp.from_sparse_observable(op).to_matrix()
    raise TypeError(type(op))

def _ref_evolution(op, time):
    """First-principles reference exp(-i t H)."""
    return expm(-1j * time * _dense_s1(op))

def test_qsc_r1_to_matrix_multi_term_noncommuting_s1_1():
    """Non-commuting multi-term operator: exact expm reference."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.3), ('Z', 0.7)])
    t = 0.73
    gate = PauliEvolutionGate(op, time=t)
    mat = gate.to_matrix()
    ref = _ref_evolution(op, t)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(mat.imag)) > 0.1

def test_qsc_r1_to_matrix_sparse_observable_s1_2():
    """SparseObservable path in to_matrix (converted to SparsePauliOp)."""
    obs = SparseObservable('XZ') + 0.5 * SparseObservable('YI')
    t = 0.41
    gate = PauliEvolutionGate(obs, time=t)
    mat = gate.to_matrix()
    ref = _ref_evolution(obs, t)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    assert mat.shape == (4, 4)
    assert np.max(np.abs(mat.imag)) > 0.05

def test_qsc_r1_to_matrix_list_of_operators_s1_3():
    """List of operators is summed before exponentiation."""
    ops = [SparsePauliOp('X'), SparsePauliOp('Z')]
    t = 0.29
    gate = PauliEvolutionGate(ops, time=t)
    mat = gate.to_matrix()
    total = SparsePauliOp('X') + SparsePauliOp('Z')
    ref = _ref_evolution(total, t)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_matrix_unbound_parameter_raises_s1_4():
    """Non-numeric ParameterExpression must raise ValueError."""
    p = Parameter('t')
    gate = PauliEvolutionGate(Pauli('Z'), time=p)
    with pytest.raises(ValueError, match='non-numeric'):
        gate.to_matrix()

def test_qsc_r1_inverse_flips_time_and_matrix_s1_5():
    """inverse() must negate time and produce U† (not identity)."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.3)])
    t = 0.61
    gate = PauliEvolutionGate(op, time=t)
    inv = gate.inverse()
    assert inv.time == -t
    U = gate.to_matrix()
    U_inv = inv.to_matrix()
    np.testing.assert_allclose(U_inv, U.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U @ U_inv, np.eye(2), rtol=1e-06, atol=1e-07)
    assert not np.allclose(U, np.eye(2), atol=0.001)

def test_qsc_r1_power_scales_time_s1_6():
    """power(exponent) scales time and matrix accordingly."""
    op = SparsePauliOp('Y')
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    p2 = gate.power(2.0)
    assert p2.time == pytest.approx(2 * t)
    U = gate.to_matrix()
    U2 = p2.to_matrix()
    np.testing.assert_allclose(U2, U @ U, rtol=1e-06, atol=1e-07)
    ph = gate.power(0.5)
    assert ph.time == pytest.approx(0.5 * t)
    np.testing.assert_allclose(ph.to_matrix(), _ref_evolution(op, 0.5 * t), rtol=1e-06, atol=1e-07)

def test_qsc_r1_return_repeat_matches_power_s1_7():
    """_return_repeat delegates to power."""
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op, time=0.5)
    rep = gate._return_repeat(3.0)
    assert rep.time == pytest.approx(1.5)
    np.testing.assert_allclose(rep.to_matrix(), _ref_evolution(op, 1.5), rtol=1e-06, atol=1e-07)

def test_qsc_r1_control_invalid_ctrl_state_length_s1_8():
    """control() with mismatched ctrl_state length raises ValueError."""
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_qsc_r1_extract_sparse_observable_single_s1_9():
    """_extract_sparse_observable on a single SparsePauliOp."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.3)])
    gate = PauliEvolutionGate(op, time=1.0)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)
    np.testing.assert_allclose(_dense_s1(obs), _dense_s1(op), rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_sparse_observable_list_s1_10():
    """_extract_sparse_observable sums a list of operators."""
    ops = [SparsePauliOp('X'), SparsePauliOp('Z')]
    gate = PauliEvolutionGate(ops, time=1.0)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)
    total = SparsePauliOp('X') + SparsePauliOp('Z')
    np.testing.assert_allclose(_dense_s1(obs), _dense_s1(total), rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_sparse_observable_from_observable_s1_11():
    """_extract_sparse_observable on a SparseObservable input."""
    obs_in = SparseObservable('XY') + 0.5 * SparseObservable('ZI')
    gate = PauliEvolutionGate(obs_in, time=1.0)
    obs = gate._extract_sparse_observable()
    np.testing.assert_allclose(_dense_s1(obs), _dense_s1(obs_in), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_sparse_op_pauli_s1_12():
    """_to_sparse_op converts Pauli to SparsePauliOp."""
    res = pe._to_sparse_op(Pauli('XZ'))
    assert isinstance(res, SparsePauliOp)
    np.testing.assert_allclose(_dense_s1(res), _dense_s1(Pauli('XZ')), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_sparse_op_complex_coeff_raises_s1_13():
    """Complex coefficients are rejected."""
    op = SparsePauliOp.from_list([('X', 1j)])
    with pytest.raises(ValueError, match='complex coefficients'):
        pe._to_sparse_op(op)

def test_qsc_r1_to_sparse_op_parameter_raises_s1_14():
    """ParameterExpression coefficients are rejected."""
    p = Parameter('a')
    op = SparsePauliOp.from_list([('X', p)])
    with pytest.raises(ValueError, match='ParameterExpression'):
        pe._to_sparse_op(op)

def test_qsc_r1_to_sparse_op_unsupported_type_raises_s1_15():
    """Unsupported operator type raises ValueError."""
    with pytest.raises(ValueError, match='Unsupported operator type'):
        pe._to_sparse_op('not_an_operator')

def test_qsc_r1_to_sparse_observable_from_spo_s1_16():
    """_to_sparse_observable converts SparsePauliOp."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.3)])
    obs = pe._to_sparse_observable(op)
    assert isinstance(obs, SparseObservable)
    np.testing.assert_allclose(_dense_s1(obs), _dense_s1(op), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_sparse_observable_passthrough_s1_17():
    """_to_sparse_observable returns SparseObservable unchanged."""
    obs_in = SparseObservable('XZ')
    obs = pe._to_sparse_observable(obs_in)
    assert obs is obs_in

def test_qsc_r1_operator_label_single_spo_s1_18():
    """_operator_label on single-term SparsePauliOp."""
    op = SparsePauliOp('XZ')
    assert pe._operator_label(op) == 'XZ'

def test_qsc_r1_operator_label_multi_spo_s1_19():
    """_operator_label on multi-term SparsePauliOp."""
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    label = pe._operator_label(op)
    assert label.startswith('(') and label.endswith(')')
    assert 'X' in label and 'Z' in label

def test_qsc_r1_operator_label_single_observable_s1_20():
    """_operator_label on single-term SparseObservable."""
    obs = SparseObservable('XZ')
    label = pe._operator_label(obs)
    assert 'X' in label and 'Z' in label

def test_qsc_r1_operator_label_multi_observable_s1_21():
    """_operator_label on multi-term SparseObservable."""
    obs = SparseObservable('X') + SparseObservable('Z')
    label = pe._operator_label(obs)
    assert label.startswith('(') and label.endswith(')')

def test_qsc_r1_sparse_term_label_s1_22():
    """_sparse_term_label formats bit labels with indices."""
    obs = SparseObservable('XZ')
    term = obs[0]
    label = pe._sparse_term_label(term)
    assert 'X' in label and 'Z' in label
    assert '0' in label and '1' in label

def test_qsc_r1_get_default_label_single_s1_23():
    """_get_default_label for a single operator."""
    op = SparsePauliOp('XZ')
    label = pe._get_default_label(op)
    assert label == 'exp(-it XZ)'

def test_qsc_r1_get_default_label_list_s1_24():
    """_get_default_label for a list of operators."""
    ops = [SparsePauliOp('X'), SparsePauliOp('Z')]
    label = pe._get_default_label(ops)
    assert label.startswith('exp(-it [')
    assert 'X' in label and 'Z' in label

def test_qsc_r1_merge_two_pauli_evolutions_spo_equal_s1_25():
    """Merging two SparsePauliOp gates with equivalent operators."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.3)])
    g1 = PauliEvolutionGate(op, time=0.4)
    g2 = PauliEvolutionGate(op, time=0.6)
    merged = pe._merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(1.0)
    np.testing.assert_allclose(merged.to_matrix(), _ref_evolution(op, 1.0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_merge_two_pauli_evolutions_spo_different_s1_26():
    """Non-equivalent SparsePauliOp gates return None."""
    g1 = PauliEvolutionGate(SparsePauliOp('X'), time=0.4)
    g2 = PauliEvolutionGate(SparsePauliOp('Z'), time=0.6)
    assert pe._merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r1_merge_two_pauli_evolutions_observable_equal_s1_27():
    """Merging two SparseObservable gates with equal simplified operators."""
    obs = SparseObservable('XZ') + 0.5 * SparseObservable('YI')
    g1 = PauliEvolutionGate(obs, time=0.3)
    g2 = PauliEvolutionGate(obs, time=0.7)
    merged = pe._merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(1.0)

def test_qsc_r1_merge_two_pauli_evolutions_observable_different_s1_28():
    """Non-equal SparseObservable gates return None."""
    g1 = PauliEvolutionGate(SparseObservable('X'), time=0.3)
    g2 = PauliEvolutionGate(SparseObservable('Z'), time=0.7)
    assert pe._merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r1_merge_two_pauli_evolutions_mixed_types_s1_29():
    """Mixed SparsePauliOp / SparseObservable falls back to equality check."""
    g1 = PauliEvolutionGate(SparsePauliOp('X'), time=0.3)
    g2 = PauliEvolutionGate(SparseObservable('X'), time=0.7)
    assert pe._merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r1_merge_two_pauli_evolutions_non_gate_s1_30():
    """Non-PauliEvolutionGate inputs return None."""
    g1 = PauliEvolutionGate(SparsePauliOp('X'), time=0.3)
    assert pe._merge_two_pauli_evolutions(g1, 'not_a_gate') is None
    assert pe._merge_two_pauli_evolutions('not_a_gate', g1) is None

def test_qsc_r1_pauli_rotation_trace_single_spo_s1_31():
    """Trace/dim for a single-qubit Pauli rotation."""
    gate = PauliEvolutionGate(SparsePauliOp('X'), time=0.37)
    res = pe._pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 2
    np.testing.assert_allclose(trace_val, np.cos(0.37), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_rotation_trace_multi_qubit_s1_32():
    """Trace/dim for a multi-qubit Pauli rotation."""
    gate = PauliEvolutionGate(SparsePauliOp('XZ'), time=0.73)
    res = pe._pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_val, np.cos(0.73), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_rotation_trace_identity_s1_33():
    """Identity operator: trace/dim is exp(-i*angle), dim=1."""
    gate = PauliEvolutionGate(SparsePauliOp('II'), time=0.37)
    res = pe._pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 1
    np.testing.assert_allclose(trace_val, np.exp(-1j * 0.37), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_rotation_trace_parameterized_returns_none_s1_34():
    """Parameterized gate returns None."""
    p = Parameter('t')
    gate = PauliEvolutionGate(SparsePauliOp('X'), time=p)
    assert pe._pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_multi_term_returns_none_s1_35():
    """Multi-term operator returns None."""
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    gate = PauliEvolutionGate(op, time=0.5)
    assert pe._pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_list_single_s1_36():
    """List with a single operator is accepted."""
    gate = PauliEvolutionGate([SparsePauliOp('X')], time=0.37)
    res = pe._pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 2
    np.testing.assert_allclose(trace_val, np.cos(0.37), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_rotation_trace_list_multi_returns_none_s1_37():
    """List with multiple operators returns None."""
    gate = PauliEvolutionGate([SparsePauliOp('X'), SparsePauliOp('Z')], time=0.37)
    assert pe._pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_observable_single_s1_38():
    """SparseObservable single-term path."""
    obs = SparseObservable('XZ')
    gate = PauliEvolutionGate(obs, time=0.73)
    res = pe._pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_val, np.cos(0.73), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_rotation_trace_observable_projector_returns_none_s1_39():
    """SparseObservable with projector labels returns None."""
    obs = SparseObservable('0')
    gate = PauliEvolutionGate(obs, time=0.5)
    assert pe._pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_observable_multi_returns_none_s1_40():
    """Multi-term SparseObservable returns None."""
    obs = SparseObservable('X') + SparseObservable('Z')
    gate = PauliEvolutionGate(obs, time=0.5)
    assert pe._pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_non_gate_returns_none_s1_41():
    """Non-gate input returns None."""
    assert pe._pauli_rotation_trace_and_dim('not_a_gate') is None

def test_qsc_r1_empty_list_raises_s1_42():
    """Empty operator list raises ValueError."""
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([], time=1.0)

def test_qsc_r1_mismatched_qubit_counts_raises_s1_43():
    """List of operators with different qubit counts raises ValueError."""
    ops = [SparsePauliOp('X'), SparsePauliOp('XZ')]
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate(ops, time=1.0)

def test_qsc_r1_time_property_getter_setter_s1_44():
    """time property getter and setter."""
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    assert gate.time == 0.5
    gate.time = 1.25
    assert gate.time == 1.25
    np.testing.assert_allclose(gate.to_matrix(), _ref_evolution(Pauli('X'), 1.25), rtol=1e-06, atol=1e-07)

def test_qsc_r1_validate_parameter_int_to_float_s1_45():
    """Integer time is converted to float."""
    gate = PauliEvolutionGate(Pauli('X'), time=2)
    assert isinstance(gate.time, float)
    assert gate.time == 2.0

def test_qsc_r1_default_label_single_s1_46():
    """Default label for single operator."""
    gate = PauliEvolutionGate(Pauli('XZ'), time=1.0)
    assert gate.label == 'exp(-it XZ)'

def test_qsc_r1_default_label_list_s1_47():
    """Default label for list of operators."""
    gate = PauliEvolutionGate([SparsePauliOp('X'), SparsePauliOp('Z')], time=1.0)
    assert gate.label.startswith('exp(-it [')
    assert 'X' in gate.label and 'Z' in gate.label

def test_qsc_r1_custom_label_s1_48():
    """Custom label is preserved."""
    gate = PauliEvolutionGate(Pauli('X'), time=1.0, label='my_evo')
    assert gate.label == 'my_evo'

def test_qsc_r1_default_synthesis_is_lie_trotter_s1_49():
    """Default synthesis is LieTrotter."""
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    assert isinstance(gate.synthesis, LieTrotter)

def test_qsc_r1_custom_synthesis_s1_50():
    """Custom synthesis is stored."""
    synth = SuzukiTrotter(order=2)
    gate = PauliEvolutionGate(Pauli('X'), time=1.0, synthesis=synth)
    assert gate.synthesis is synth

def test_qsc_r1_define_produces_definition_s1_51():
    """_define populates definition via synthesis."""
    gate = PauliEvolutionGate(SparsePauliOp('X'), time=0.37)
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == 1
    from qiskit.quantum_info import Operator
    U_synth = Operator(defn).data
    U_ref = _ref_evolution(SparsePauliOp('X'), 0.37)
    np.testing.assert_allclose(U_synth, U_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_define_multi_term_trotter_approximation_s1_52():
    """Synthesized circuit approximates exact evolution for non-commuting terms."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.5)])
    gate = PauliEvolutionGate(op, time=0.37, synthesis=LieTrotter(reps=4))
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    from qiskit.quantum_info import Operator
    U_synth = Operator(qc).data
    U_ref = _ref_evolution(op, 0.37)
    np.testing.assert_allclose(U_synth, U_ref, rtol=0.01, atol=0.01)

def test_qsc_r1_adjoint_equivariance_s1_53():
    """f(U†) == f(U)† for evolution gates."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.3), ('Z', 0.7)])
    t = 0.61
    gate = PauliEvolutionGate(op, time=t)
    U = gate.to_matrix()
    U_dag = PauliEvolutionGate(op, time=-t).to_matrix()
    np.testing.assert_allclose(U_dag, U.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolution_composition_additive_s1_54():
    """exp(-i t1 H) @ exp(-i t2 H) == exp(-i (t1+t2) H)."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.3)])
    t1, t2 = (0.37, 0.73)
    U1 = PauliEvolutionGate(op, time=t1).to_matrix()
    U2 = PauliEvolutionGate(op, time=t2).to_matrix()
    U12 = PauliEvolutionGate(op, time=t1 + t2).to_matrix()
    np.testing.assert_allclose(U1 @ U2, U12, rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolution_unitarity_s1_55():
    """Evolution of Hermitian operator is unitary."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.3), ('Z', 0.7)])
    U = PauliEvolutionGate(op, time=0.73).to_matrix()
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolution_zero_time_identity_s1_56():
    """Zero time gives identity."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.3)])
    U = PauliEvolutionGate(op, time=0.0).to_matrix()
    np.testing.assert_allclose(U, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_noncommuting_pair_evolution_s1_57():
    """Non-commuting pair: evolution differs from product of individual evolutions."""
    A = SparsePauliOp('X')
    B = SparsePauliOp('Y') + 0.5 * SparsePauliOp('Z')
    comm = A.to_matrix() @ B.to_matrix() - B.to_matrix() @ A.to_matrix()
    assert np.linalg.norm(comm) > 0.1
    t = 0.37
    U_AB = PauliEvolutionGate(A + B, time=t).to_matrix()
    U_A = PauliEvolutionGate(A, time=t).to_matrix()
    U_B = PauliEvolutionGate(B, time=t).to_matrix()
    assert not np.allclose(U_AB, U_A @ U_B, atol=0.001)
    np.testing.assert_allclose(U_AB, _ref_evolution(A + B, t), rtol=1e-06, atol=1e-07)

def test_qsc_r1_asymmetric_two_qubit_evolution_s1_58():
    """Asymmetric 2-qubit operator: qubit 0 and qubit 1 treated differently."""
    op = SparsePauliOp.from_list([('XZ', 0.5), ('ZI', 0.3)])
    t = 0.73
    U = PauliEvolutionGate(op, time=t).to_matrix()
    ref = _ref_evolution(op, t)
    np.testing.assert_allclose(U, ref, rtol=1e-06, atol=1e-07)
    op_swapped = SparsePauliOp.from_list([('ZX', 0.5), ('IZ', 0.3)])
    U_swapped = PauliEvolutionGate(op_swapped, time=t).to_matrix()
    assert not np.allclose(U, U_swapped, atol=0.001)

def test_qsc_r1_xyx_pauli_string_s1_59():
    """XYX has two Y factors (even) but still complex."""
    op = SparsePauliOp('XYX')
    t = 0.73
    U = PauliEvolutionGate(op, time=t).to_matrix()
    ref = _ref_evolution(op, t)
    np.testing.assert_allclose(U, ref, rtol=1e-06, atol=1e-07)
    assert U.shape == (8, 8)

def test_qsc_r1_spo_vs_observable_same_matrix_s1_60():
    """SparsePauliOp and equivalent SparseObservable give identical matrices."""
    spo = SparsePauliOp.from_list([('XZ', 0.5), ('YI', 0.3)])
    obs = SparseObservable('XZ') * 0.5 + SparseObservable('YI') * 0.3
    t = 0.61
    U_spo = PauliEvolutionGate(spo, time=t).to_matrix()
    U_obs = PauliEvolutionGate(obs, time=t).to_matrix()
    np.testing.assert_allclose(U_spo, U_obs, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_vs_spo_same_matrix_s1_61():
    """Pauli and equivalent SparsePauliOp give identical matrices."""
    p = Pauli('XZ')
    spo = SparsePauliOp(p)
    t = 0.37
    U_p = PauliEvolutionGate(p, time=t).to_matrix()
    U_spo = PauliEvolutionGate(spo, time=t).to_matrix()
    np.testing.assert_allclose(U_p, U_spo, rtol=1e-06, atol=1e-07)

def test_qsc_r1_list_vs_sum_same_matrix_s1_62():
    """List of operators vs their sum give identical matrices."""
    ops = [SparsePauliOp('X'), SparsePauliOp('Z')]
    total = SparsePauliOp('X') + SparsePauliOp('Z')
    t = 0.37
    U_list = PauliEvolutionGate(ops, time=t).to_matrix()
    U_sum = PauliEvolutionGate(total, time=t).to_matrix()
    np.testing.assert_allclose(U_list, U_sum, rtol=1e-06, atol=1e-07)

def test_qsc_r1_basis_change_covariance_s1_63():
    """Evolution is covariant under unitary basis change: U(V H V†) = V U(H) V†."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.3)])
    H = op.to_matrix()
    H_rot = V @ H @ V.conj().T
    t = 0.37
    U = PauliEvolutionGate(op, time=t).to_matrix()
    U_rot = expm(-1j * t * H_rot)
    np.testing.assert_allclose(U_rot, V @ U @ V.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fractional_time_complex_phase_s1_64():
    """Fractional time produces exact complex phase (not collapsed)."""
    op = SparsePauliOp('Z')
    t = 0.37
    U = PauliEvolutionGate(op, time=t).to_matrix()
    np.testing.assert_allclose(U[0, 0], np.exp(-1j * t), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U[1, 1], np.exp(1j * t), rtol=1e-06, atol=1e-07)
    assert abs(U[0, 0].imag) > 0.1
    assert abs(U[1, 1].imag) > 0.1

def test_qsc_r1_negative_time_complex_phase_s1_65():
    """Negative time flips the phase sign."""
    op = SparsePauliOp('Z')
    t = -0.73
    U = PauliEvolutionGate(op, time=t).to_matrix()
    np.testing.assert_allclose(U[0, 0], np.exp(-1j * t), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U[1, 1], np.exp(1j * t), rtol=1e-06, atol=1e-07)

def test_qsc_r1_large_time_wraps_phase_s1_66():
    """Large time still produces exact phase (no collapse)."""
    op = SparsePauliOp('X')
    t = 2.5 * np.pi
    U = PauliEvolutionGate(op, time=t).to_matrix()
    ref = _ref_evolution(op, t)
    np.testing.assert_allclose(U, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U, -1j * np.array([[0, 1], [1, 0]]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_density_matrix_evolution_s1_67():
    """Apply evolution gate to a complex mixed density matrix."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    np.testing.assert_allclose(rho, rho.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(rho), 1.0, rtol=1e-06, atol=1e-07)
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.3), ('Z', 0.7)])
    t = 0.37
    U = PauliEvolutionGate(op, time=t).to_matrix()
    rho_evolved = U @ rho @ U.conj().T
    np.testing.assert_allclose(np.trace(rho_evolved), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_evolved, rho_evolved.conj().T, rtol=1e-06, atol=1e-07)
    U_ref = _ref_evolution(op, t)
    np.testing.assert_allclose(rho_evolved, U_ref @ rho @ U_ref.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_statevector_evolution_complex_phase_s1_68():
    """Apply evolution gate to a complex-phase statevector."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.3)])
    t = 0.37
    U = PauliEvolutionGate(op, time=t).to_matrix()
    psi_evolved = U @ psi
    np.testing.assert_allclose(np.linalg.norm(psi_evolved), 1.0, rtol=1e-06, atol=1e-07)
    U_ref = _ref_evolution(op, t)
    np.testing.assert_allclose(psi_evolved, U_ref @ psi, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(psi_evolved.imag)) > 0.1

def test_qsc_r1_round_trip_inverse_s1_69():
    """evolve(U) followed by evolve(U†) returns original state."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.3), ('Z', 0.7)])
    t = 0.61
    gate = PauliEvolutionGate(op, time=t)
    inv = gate.inverse()
    psi_evolved = gate.to_matrix() @ psi
    psi_back = inv.to_matrix() @ psi_evolved
    np.testing.assert_allclose(psi_back, psi, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_with_phases_s1_70():
    """SparseObservable with complex-phase-relevant Pauli terms."""
    obs = SparseObservable('XY') + 0.5 * SparseObservable('YZ') + 0.3 * SparseObservable('ZX')
    t = 0.37
    U = PauliEvolutionGate(obs, time=t).to_matrix()
    ref = _ref_evolution(obs, t)
    np.testing.assert_allclose(U, ref, rtol=1e-06, atol=1e-07)
    assert U.shape == (4, 4)
    assert np.max(np.abs(U.imag)) > 0.1

def test_qsc_r1_unsupported_operator_type_raises_s1_71():
    """Unsupported operator type in constructor raises ValueError."""
    with pytest.raises(ValueError, match='Unsupported operator type'):
        PauliEvolutionGate('not_an_operator', time=1.0)

def test_qsc_r1_complex_coeff_in_constructor_raises_s1_72():
    """Complex coefficients in operator raise ValueError."""
    op = SparsePauliOp.from_list([('X', 1j)])
    with pytest.raises(ValueError, match='complex coefficients'):
        PauliEvolutionGate(op, time=1.0)

def test_qsc_r1_parameter_coeff_in_constructor_raises_s1_73():
    """ParameterExpression coefficients in operator raise ValueError."""
    p = Parameter('a')
    op = SparsePauliOp.from_list([('X', p)])
    with pytest.raises(ValueError, match='ParameterExpression'):
        PauliEvolutionGate(op, time=1.0)

def test_qsc_r1_trace_helper_matches_actual_trace_s1_74():
    """_pauli_rotation_trace_and_dim matches actual Tr(U)/dim."""
    for label, t in [('X', 0.37), ('Y', 0.73), ('Z', 1.1), ('XZ', 0.5), ('XY', 0.9)]:
        gate = PauliEvolutionGate(SparsePauliOp(label), time=t)
        res = pe._pauli_rotation_trace_and_dim(gate)
        assert res is not None
        trace_val, dim = res
        U = gate.to_matrix()
        actual = np.trace(U) / U.shape[0]
        np.testing.assert_allclose(trace_val, actual, rtol=1e-06, atol=1e-07)
        assert dim == U.shape[0]

def test_qsc_r1_lie_trotter_vs_suzuki_trotter_s1_75():
    """LieTrotter and SuzukiTrotter both approximate exact evolution."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.5)])
    t = 0.37
    U_ref = _ref_evolution(op, t)
    for synth in [LieTrotter(reps=4), SuzukiTrotter(order=2, reps=2)]:
        gate = PauliEvolutionGate(op, time=t, synthesis=synth)
        qc = QuantumCircuit(1)
        qc.append(gate, [0])
        from qiskit.quantum_info import Operator
        U_synth = Operator(qc).data
        np.testing.assert_allclose(U_synth, U_ref, rtol=0.01, atol=0.01)

def test_qsc_r1_three_qubit_evolution_s1_76():
    """3-qubit evolution with mixed Pauli terms."""
    op = SparsePauliOp.from_list([('XYZ', 0.5), ('ZII', 0.3), ('IYI', 0.7)])
    t = 0.37
    U = PauliEvolutionGate(op, time=t).to_matrix()
    ref = _ref_evolution(op, t)
    np.testing.assert_allclose(U, ref, rtol=1e-06, atol=1e-07)
    assert U.shape == (8, 8)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.circuit.parameterexpression import ParameterExpression
import qiskit.circuit.library.pauli_evolution as pe
from qiskit.quantum_info import Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, SuzukiTrotter

def _dense_s2(op):
    """Dense matrix of a Pauli / SparsePauliOp / SparseObservable."""
    if isinstance(op, Pauli):
        return op.to_matrix()
    if isinstance(op, SparsePauliOp):
        return op.to_matrix()
    if isinstance(op, SparseObservable):
        return SparsePauliOp.from_sparse_observable(op).to_matrix()
    raise TypeError(type(op))

def _ref_evolution_s2(op, time):
    """First-principles reference exp(-i t H)."""
    return expm(-1j * time * _dense_s2(op))

def _assert_hs_overlap(U, U_ref, rtol=1e-06, atol=1e-07):
    """Gauge-invariant normalized Hilbert-Schmidt overlap check."""
    d = U.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def test_qsc_r1_to_matrix_parameter_expression_numeric_s2_1():
    """ParameterExpression that can be numerically evaluated."""
    p = Parameter('t')
    gate = PauliEvolutionGate(Pauli('Z'), time=p)
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    bound_qc = qc.assign_parameters({p: 0.37})
    bound = bound_qc.data[0].operation
    mat = bound.to_matrix()
    ref = _ref_evolution_s2(Pauli('Z'), 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[0, 0], np.exp(-1j * 0.37), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat[1, 1], np.exp(1j * 0.37), rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.circuit.parameterexpression import ParameterExpression
import qiskit.circuit.library.pauli_evolution as pe
from qiskit.quantum_info import Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, SuzukiTrotter

def _dense_s3(op):
    """Dense matrix of a Pauli / SparsePauliOp / SparseObservable."""
    if isinstance(op, Pauli):
        return op.to_matrix()
    if isinstance(op, SparsePauliOp):
        return op.to_matrix()
    if isinstance(op, SparseObservable):
        return SparsePauliOp.from_sparse_observable(op).to_matrix()
    raise TypeError(type(op))

def _ref_evolution_s3(op, time):
    """First-principles reference exp(-i t H)."""
    return expm(-1j * time * _dense_s3(op))

def test_qsc_r2_to_sparse_op_pauli_and_passthrough_s3_1():
    p = Pauli('Y')
    out = pe._to_sparse_op(p)
    assert isinstance(out, SparsePauliOp)
    np.testing.assert_allclose(out.to_matrix(), p.to_matrix(), rtol=1e-12, atol=1e-12)
    assert out.coeffs[0] == 1.0
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, -0.3])
    out2 = pe._to_sparse_op(spo)
    assert out2 is spo
    so = SparseObservable('XZ')
    out3 = pe._to_sparse_op(so)
    assert out3 is so

def test_qsc_r2_to_sparse_op_rejects_complex_coeffs_s3_2():
    spo = SparsePauliOp(['X'], coeffs=[0.5 + 0.25j])
    with pytest.raises(ValueError, match='complex coefficients'):
        pe._to_sparse_op(spo)
    so = SparseObservable('X')
    so = so * (1.0 + 1j)
    with pytest.raises(ValueError, match='complex coefficients'):
        pe._to_sparse_op(so)

def test_qsc_r2_to_sparse_op_rejects_parameter_expression_s3_3():
    theta = Parameter('theta')
    spo = SparsePauliOp(['X'], coeffs=[theta])
    with pytest.raises(ValueError, match='ParameterExpression'):
        pe._to_sparse_op(spo)

def test_qsc_r2_to_sparse_op_rejects_unsupported_type_s3_4():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        pe._to_sparse_op(np.eye(2))

def test_qsc_r2_to_sparse_observable_conversion_and_passthrough_s3_5():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.3])
    so = pe._to_sparse_observable(spo)
    assert isinstance(so, SparseObservable)
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(so).to_matrix(), spo.to_matrix(), rtol=1e-12, atol=1e-12)
    so2 = SparseObservable('XY')
    assert pe._to_sparse_observable(so2) is so2

def test_qsc_r2_operator_label_single_and_multi_s3_6():
    assert pe._operator_label(SparsePauliOp(['Y'])) == 'Y'
    assert pe._operator_label(SparsePauliOp(['X', 'Z'])) == '(X + Z)'
    assert pe._operator_label(SparsePauliOp(['XI', 'IZ'])) == '(XI + IZ)'

def test_qsc_r2_get_default_label_forms_s3_7():
    assert pe._get_default_label(SparsePauliOp(['Y'])) == 'exp(-it Y)'
    assert pe._get_default_label(SparsePauliOp(['X', 'Z'])) == 'exp(-it (X + Z))'
    lst = [SparsePauliOp(['X']), SparsePauliOp(['Z'])]
    assert pe._get_default_label(lst) == 'exp(-it [X, Z])'

def test_qsc_r2_constructor_empty_list_raises_s3_8():
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([])

def test_qsc_r2_constructor_mismatched_qubit_counts_raises_s3_9():
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([SparsePauliOp(['X']), SparsePauliOp(['XZ'])])

def test_qsc_r2_constructor_list_operator_and_label_s3_10():
    ops = [SparsePauliOp(['X']), SparsePauliOp(['Z'])]
    gate = PauliEvolutionGate(ops, time=0.37)
    assert gate.num_qubits == 1
    assert gate.time == 0.37
    assert gate.label == 'exp(-it [X, Z])'
    assert isinstance(gate.operator, list)
    assert len(gate.operator) == 2

def test_qsc_r2_validate_parameter_int_to_float_s3_11():
    gate = PauliEvolutionGate(SparsePauliOp(['X']), time=1)
    assert isinstance(gate.time, float)
    assert gate.time == 1.0
    assert gate.validate_parameter(3) == 3.0
    assert isinstance(gate.validate_parameter(3), float)
    assert gate.validate_parameter(0.37) == 0.37

def test_qsc_r2_time_setter_updates_params_s3_12():
    gate = PauliEvolutionGate(SparsePauliOp(['X']), time=0.5)
    gate.time = 1.25
    assert gate.time == 1.25
    assert gate.params == [1.25]

def test_qsc_r2_to_matrix_single_pauli_matches_expm_s3_13():
    for label in ['X', 'Y', 'Z', 'IY', 'XYX']:
        op = SparsePauliOp([label], coeffs=[0.7])
        gate = PauliEvolutionGate(op, time=0.37)
        np.testing.assert_allclose(gate.to_matrix(), _ref_evolution_s3(op, 0.37), rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_noncommuting_sum_matches_expm_s3_14():
    op = SparsePauliOp(['X', 'Z', 'Y'], coeffs=[0.5, -0.3, 0.8])
    gate = PauliEvolutionGate(op, time=0.73)
    np.testing.assert_allclose(gate.to_matrix(), _ref_evolution_s3(op, 0.73), rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_list_operator_sums_terms_s3_15():
    ops = [SparsePauliOp(['X'], coeffs=[0.5]), SparsePauliOp(['Z'], coeffs=[0.3])]
    gate = PauliEvolutionGate(ops, time=0.37)
    total = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.3])
    np.testing.assert_allclose(gate.to_matrix(), _ref_evolution_s3(total, 0.37), rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_sparse_observable_operator_s3_16():
    so = SparseObservable('XZ') * 0.5 + SparseObservable('ZI') * 0.3
    gate = PauliEvolutionGate(so, time=0.37)
    ref = SparsePauliOp.from_sparse_observable(so)
    np.testing.assert_allclose(gate.to_matrix(), _ref_evolution_s3(ref, 0.37), rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_unbound_parameter_raises_s3_17():
    theta = Parameter('theta')
    gate = PauliEvolutionGate(SparsePauliOp(['X']), time=theta)
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()

def test_qsc_r2_inverse_negates_time_and_roundtrips_s3_18():
    op = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.3])
    gate = PauliEvolutionGate(op, time=0.37)
    inv = gate.inverse()
    assert isinstance(inv, PauliEvolutionGate)
    assert inv.time == -0.37
    np.testing.assert_allclose(inv.to_matrix() @ gate.to_matrix(), np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(inv.to_matrix(), gate.to_matrix().conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_power_scales_time_s3_19():
    op = SparsePauliOp(['Y'], coeffs=[0.7])
    gate = PauliEvolutionGate(op, time=0.37)
    p2 = gate.power(2)
    assert isinstance(p2, PauliEvolutionGate)
    assert p2.time == pytest.approx(0.74)
    np.testing.assert_allclose(p2.to_matrix(), _ref_evolution_s3(op, 0.74), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(p2.to_matrix(), gate.to_matrix() @ gate.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_return_repeat_matches_power_s3_20():
    op = SparsePauliOp(['X'], coeffs=[0.5])
    gate = PauliEvolutionGate(op, time=0.37)
    rep = gate._return_repeat(3)
    assert isinstance(rep, PauliEvolutionGate)
    assert rep.time == pytest.approx(1.11)
    np.testing.assert_allclose(rep.to_matrix(), _ref_evolution_s3(op, 1.11), rtol=1e-06, atol=1e-07)

def test_qsc_r2_control_ctrl_state_length_mismatch_raises_s3_21():
    gate = PauliEvolutionGate(SparsePauliOp(['X']), time=0.37)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_qsc_r2_extract_sparse_observable_single_and_list_s3_22():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.3])
    gate = PauliEvolutionGate(spo, time=0.37)
    so = gate._extract_sparse_observable()
    assert isinstance(so, SparseObservable)
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(so).to_matrix(), spo.to_matrix(), rtol=1e-12, atol=1e-12)
    ops = [SparsePauliOp(['X'], coeffs=[0.5]), SparsePauliOp(['Z'], coeffs=[0.3])]
    gate2 = PauliEvolutionGate(ops, time=0.37)
    so2 = gate2._extract_sparse_observable()
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(so2).to_matrix(), spo.to_matrix(), rtol=1e-12, atol=1e-12)

def test_qsc_r2_merge_two_pauli_evolutions_spo_s3_23():
    op = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.3])
    g1 = PauliEvolutionGate(op, time=0.37)
    g2 = PauliEvolutionGate(op, time=0.73)
    merged = pe._merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(1.1)
    np.testing.assert_allclose(merged.to_matrix(), _ref_evolution_s3(op, 1.1), rtol=1e-06, atol=1e-07)

def test_qsc_r2_merge_two_pauli_evolutions_sparse_observable_s3_24():
    so = SparseObservable('XZ') * 0.5
    g1 = PauliEvolutionGate(so, time=0.37)
    g2 = PauliEvolutionGate(so, time=0.73)
    merged = pe._merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(1.1)

def test_qsc_r2_merge_two_pauli_evolutions_non_matching_returns_none_s3_25():
    g1 = PauliEvolutionGate(SparsePauliOp(['X']), time=0.37)
    g2 = PauliEvolutionGate(SparsePauliOp(['Z']), time=0.73)
    assert pe._merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r2_merge_two_pauli_evolutions_non_gate_returns_none_s3_26():
    g1 = PauliEvolutionGate(SparsePauliOp(['X']), time=0.37)
    assert pe._merge_two_pauli_evolutions(g1, 'not a gate') is None
    assert pe._merge_two_pauli_evolutions('not a gate', g1) is None

def test_qsc_r2_merge_two_pauli_evolutions_mixed_types_returns_none_s3_27():
    g1 = PauliEvolutionGate(SparsePauliOp(['X']), time=0.37)
    g2 = PauliEvolutionGate(SparseObservable('X'), time=0.73)
    assert pe._merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r2_pauli_rotation_trace_and_dim_single_pauli_s3_28():
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[0.5]), time=0.37)
    res = pe._pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace, dim = res
    assert dim == 2
    np.testing.assert_allclose(trace, np.cos(0.5 * 0.37), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_multi_qubit_s3_29():
    gate = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[0.7]), time=0.37)
    res = pe._pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace, np.cos(0.7 * 0.37), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_identity_only_s3_30():
    gate = PauliEvolutionGate(SparsePauliOp(['II'], coeffs=[0.5]), time=0.37)
    res = pe._pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace, dim = res
    assert dim == 1
    np.testing.assert_allclose(trace, np.exp(-1j * 0.5 * 0.37), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_returns_none_cases_s3_31():
    assert pe._pauli_rotation_trace_and_dim('not a gate') is None
    theta = Parameter('theta')
    g_param = PauliEvolutionGate(SparsePauliOp(['X']), time=theta)
    assert pe._pauli_rotation_trace_and_dim(g_param) is None
    g_multi = PauliEvolutionGate(SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.3]), time=0.37)
    assert pe._pauli_rotation_trace_and_dim(g_multi) is None
    ops = [SparsePauliOp(['X']), SparsePauliOp(['Z'])]
    g_list = PauliEvolutionGate(ops, time=0.37)
    assert pe._pauli_rotation_trace_and_dim(g_list) is None
    so = SparseObservable('+')
    g_so = PauliEvolutionGate(so, time=0.37)
    assert pe._pauli_rotation_trace_and_dim(g_so) is None

def test_qsc_r2_pauli_rotation_trace_and_dim_list_single_element_s3_32():
    ops = [SparsePauliOp(['X'], coeffs=[0.5])]
    gate = PauliEvolutionGate(ops, time=0.37)
    res = pe._pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace, dim = res
    assert dim == 2
    np.testing.assert_allclose(trace, np.cos(0.5 * 0.37), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_sparse_observable_single_term_s3_33():
    so = SparseObservable('XZ') * 0.7
    gate = PauliEvolutionGate(so, time=0.37)
    res = pe._pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace, np.cos(0.7 * 0.37), rtol=1e-12, atol=1e-12)

def test_qsc_r2_define_uses_synthesis_s3_34():
    op = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.3])
    gate = PauliEvolutionGate(op, time=0.37, synthesis=LieTrotter(reps=2))
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == 1

def test_qsc_r2_define_suzuki_synthesis_s3_35():
    op = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.3])
    gate = PauliEvolutionGate(op, time=0.37, synthesis=SuzukiTrotter(order=2, reps=1))
    gate._define()
    assert gate.definition is not None
    assert gate.definition.num_qubits == 1

def test_qsc_r2_differential_spo_vs_sparse_observable_matrix_s3_36():
    spo = SparsePauliOp(['X', 'Z', 'Y'], coeffs=[0.5, -0.3, 0.8])
    so = SparseObservable.from_sparse_pauli_op(spo)
    g1 = PauliEvolutionGate(spo, time=0.73)
    g2 = PauliEvolutionGate(so, time=0.73)
    np.testing.assert_allclose(g1.to_matrix(), g2.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_power_vs_repeated_matrix_s3_37():
    op = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.3])
    gate = PauliEvolutionGate(op, time=0.37)
    U = gate.to_matrix()
    p3 = gate.power(3)
    np.testing.assert_allclose(p3.to_matrix(), U @ U @ U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_merge_vs_sequential_evolution_s3_38():
    op = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.3])
    g1 = PauliEvolutionGate(op, time=0.37)
    g2 = PauliEvolutionGate(op, time=0.73)
    merged = pe._merge_two_pauli_evolutions(g1, g2)
    np.testing.assert_allclose(merged.to_matrix(), g2.to_matrix() @ g1.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_inverse_vs_adjoint_s3_39():
    op = SparsePauliOp(['X', 'Y', 'Z'], coeffs=[0.5, 0.3, -0.7])
    gate = PauliEvolutionGate(op, time=0.37)
    inv = gate.inverse()
    np.testing.assert_allclose(inv.to_matrix(), gate.to_matrix().conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_evolution_on_superposition_state_s3_40():
    op = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.3])
    gate = PauliEvolutionGate(op, time=0.37)
    U = gate.to_matrix()
    psi = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    evolved = U @ psi
    ref = _ref_evolution_s3(op, 0.37) @ psi
    np.testing.assert_allclose(evolved, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.vdot(evolved, evolved), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_qubit_asymmetry_two_qubit_s3_41():
    op = SparsePauliOp(['XI', 'IZ'], coeffs=[0.5, 0.3])
    gate = PauliEvolutionGate(op, time=0.37)
    U = gate.to_matrix()
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    U_swapped = swap @ U @ swap
    op_swapped = SparsePauliOp(['IX', 'ZI'], coeffs=[0.5, 0.3])
    ref_swapped = _ref_evolution_s3(op_swapped, 0.37)
    np.testing.assert_allclose(U_swapped, ref_swapped, rtol=1e-06, atol=1e-07)
    assert not np.allclose(U, U_swapped, rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_odd_y_pauli_strings_s3_42():
    for label in ['IY', 'XYX', 'YIY']:
        op = SparsePauliOp([label], coeffs=[0.7])
        gate = PauliEvolutionGate(op, time=0.37)
        np.testing.assert_allclose(gate.to_matrix(), _ref_evolution_s3(op, 0.37), rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.circuit.parameterexpression import ParameterExpression
import qiskit.circuit.library.pauli_evolution as pe
from qiskit.quantum_info import Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, SuzukiTrotter

def _dense_s4(op):
    """Dense matrix of a Pauli / SparsePauliOp / SparseObservable."""
    if isinstance(op, Pauli):
        return op.to_matrix()
    if isinstance(op, SparsePauliOp):
        return op.to_matrix()
    if isinstance(op, SparseObservable):
        return SparsePauliOp.from_sparse_observable(op).to_matrix()
    raise TypeError(type(op))

def _ref_evolution_s4(op, time):
    """First-principles reference exp(-i t H)."""
    return expm(-1j * time * _dense_s4(op))

def _assert_equivalent_up_to_phase(U, U_ref, rtol=1e-06, atol=1e-07):
    """Assert two unitaries agree up to a global phase."""
    d = U.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def test_qsc_r2_operator_label_sparse_observable_s4_1():
    so = SparseObservable('XZ')
    label = pe._operator_label(so)
    assert label == 'Z0 X1'
    so2 = SparseObservable('XZ') + SparseObservable('ZI')
    label2 = pe._operator_label(so2)
    assert label2.startswith('(') and label2.endswith(')')
    assert 'Z0 X1' in label2
    assert 'Z0' in label2

def test_qsc_r2_sparse_term_label_indices_s4_2():
    so = SparseObservable('XZ')
    term = so[0]
    assert pe._sparse_term_label(term) == 'Z0 X1'

def test_qsc_r2_to_matrix_parameterized_numeric_expression_s4_3():
    theta = Parameter('theta')
    gate = PauliEvolutionGate(SparsePauliOp(['X']), time=theta)
    bound_time = gate.time.assign(theta, 0.37)
    assert isinstance(bound_time, ParameterExpression)
    bound_gate = PauliEvolutionGate(SparsePauliOp(['X']), time=bound_time)
    np.testing.assert_allclose(bound_gate.to_matrix(), _ref_evolution_s4(SparsePauliOp(['X']), 0.37), rtol=1e-06, atol=1e-07)
