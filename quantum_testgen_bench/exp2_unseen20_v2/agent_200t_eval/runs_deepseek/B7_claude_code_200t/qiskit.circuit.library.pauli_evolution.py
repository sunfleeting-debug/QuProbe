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
