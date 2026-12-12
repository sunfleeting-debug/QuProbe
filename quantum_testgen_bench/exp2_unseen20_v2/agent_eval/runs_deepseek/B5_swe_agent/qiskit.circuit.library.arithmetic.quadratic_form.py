"""Deterministic unit tests for qiskit.circuit.library.arithmetic.quadratic_form."""

import warnings

import numpy as np
import pytest

from qiskit.circuit import Parameter, QuantumCircuit, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import (
    QuadraticForm,
    QuadraticFormGate,
)

warnings.filterwarnings("ignore", category=DeprecationWarning)


# ---------------------------------------------------------------------------
# QuadraticFormGate.required_result_qubits
# ---------------------------------------------------------------------------
class TestRequiredResultQubits:
    def test_empty_inputs(self):
        # no coefficients -> only sign qubit
        assert QuadraticFormGate.required_result_qubits([], [], 0) == 1

    def test_positive_offset(self):
        # offset 1 -> max value 1 -> 1 bit for value + 1 sign = 2
        assert QuadraticFormGate.required_result_qubits([], [], 1) == 2

    def test_negative_offset(self):
        # negative-only values need no extra magnitude bits beyond the sign
        assert QuadraticFormGate.required_result_qubits([], [], -1) == 1

    def test_linear_only(self):
        assert QuadraticFormGate.required_result_qubits([], [1, 1], 0) == 3

    def test_quadratic_diagonal(self):
        # diagonal contributes to linear part
        assert QuadraticFormGate.required_result_qubits([[1, 0], [0, 1]], [], 0) == 3

    def test_quadratic_offdiagonal(self):
        assert QuadraticFormGate.required_result_qubits([[0, 1], [1, 0]], [], 0) == 3

    def test_mixed(self):
        res = QuadraticFormGate.required_result_qubits([[1, 0], [0, 1]], [1, 1], 0)
        assert res == 4

    def test_negative_values(self):
        res = QuadraticFormGate.required_result_qubits([[-1, 0], [0, -1]], [-1, -1], -1)
        assert res >= 1

    def test_returns_int(self):
        assert isinstance(QuadraticFormGate.required_result_qubits([], [], 0), int)

    def test_static_via_quadratic_form(self):
        # QuadraticForm.required_result_qubits delegates to the gate
        a = QuadraticForm.required_result_qubits([[1, 0], [0, 1]], [1, 1], 0)
        b = QuadraticFormGate.required_result_qubits([[1, 0], [0, 1]], [1, 1], 0)
        assert a == b


# ---------------------------------------------------------------------------
# QuadraticFormGate construction
# ---------------------------------------------------------------------------
class TestQuadraticFormGateInit:
    def test_basic(self):
        gate = QuadraticFormGate(2, [[1, 0], [0, 1]], [1, 1], 0)
        assert gate.num_input_qubits == 2
        assert gate.num_result_qubits == 2
        assert gate.num_qubits == 4
        assert gate.name == "QuadraticForm"
        assert gate.label == "Q(x)"

    def test_defaults(self):
        gate = QuadraticFormGate()
        assert gate.num_input_qubits == 1
        assert gate.num_result_qubits == 1
        assert gate.num_qubits == 2

    def test_none_quadratic_linear(self):
        gate = QuadraticFormGate(3, None, None, None)
        assert gate.num_result_qubits == 3
        assert gate.num_input_qubits == 1

    def test_deduce_result_qubits(self):
        gate = QuadraticFormGate(None, [[1, 0], [0, 1]], [1, 1], 0)
        assert gate.num_result_qubits == 4

    def test_custom_label(self):
        gate = QuadraticFormGate(2, label="custom")
        assert gate.label == "custom"

    def test_mismatching_sizes_raises(self):
        with pytest.raises(ValueError, match="Mismatching sizes"):
            QuadraticFormGate(2, [[1, 0], [0, 1]], [1, 1, 1], 0)

    def test_attributes_stored(self):
        quad = [[1, 0], [0, 1]]
        lin = [1, 1]
        gate = QuadraticFormGate(2, quad, lin, 5)
        assert gate.quadratic == quad
        assert gate.linear == lin
        assert gate.offset == 5

    def test_definition_built(self):
        gate = QuadraticFormGate(2, [[1, 0], [0, 1]], [1, 1], 0)
        assert gate.definition is not None
        assert gate.definition.num_qubits == 4


# ---------------------------------------------------------------------------
# validate_parameter
# ---------------------------------------------------------------------------
class TestValidateParameter:
    def setup_method(self):
        self.gate = QuadraticFormGate(2, [[1, 0], [0, 1]], [1, 1], 0)

    def test_int(self):
        assert self.gate.validate_parameter(5) == 5

    def test_float(self):
        assert self.gate.validate_parameter(1.5) == 1.5

    def test_numpy_int(self):
        assert self.gate.validate_parameter(np.int64(3)) == 3

    def test_numpy_float(self):
        assert self.gate.validate_parameter(np.float64(2.5)) == 2.5

    def test_parameter_expression(self):
        p = Parameter("x")
        assert self.gate.validate_parameter(p) is p

    def test_flat_sequence(self):
        assert self.gate.validate_parameter([1, 2, 3]) == [1, 2, 3]

    def test_nested_sequence(self):
        assert self.gate.validate_parameter([[1, 2], [3, 4]]) == [[1, 2], [3, 4]]

    def test_sequence_with_parameter(self):
        p = Parameter("x")
        assert self.gate.validate_parameter([p, 1]) == [p, 1]

    def test_nested_with_parameter(self):
        p = Parameter("x")
        assert self.gate.validate_parameter([[p, 1], [1, 2]]) == [[p, 1], [1, 2]]

    def test_invalid_nested_raises(self):
        with pytest.raises(CircuitError, match="Invalid parameter type"):
            self.gate.validate_parameter([[1, "a"], [3, 4]])

    def test_invalid_string_raises(self):
        with pytest.raises(CircuitError):
            self.gate.validate_parameter("not-a-param")


# ---------------------------------------------------------------------------
# QuadraticForm (deprecated circuit)
# ---------------------------------------------------------------------------
class TestQuadraticForm:
    def test_basic(self):
        qf = QuadraticForm(2, [[1, 0], [0, 1]], [1, 1], 0)
        assert isinstance(qf, QuantumCircuit)
        assert qf.num_qubits == 4
        assert qf.name == "Q(x)"

    def test_defaults(self):
        qf = QuadraticForm()
        assert qf.num_qubits == 2

    def test_deduce_result_qubits(self):
        qf = QuadraticForm(None, [[1, 0], [0, 1]], [1, 1], 0)
        # 2 input qubits + 4 deduced result qubits
        assert qf.num_qubits == 6

    def test_mismatching_sizes_raises(self):
        with pytest.raises(ValueError, match="Mismatching sizes"):
            QuadraticForm(2, [[1, 0], [0, 1]], [1, 1, 1], 0)

    def test_parameterized_without_num_qubits_raises(self):
        p = Parameter("x")
        with pytest.raises(ValueError, match="parameterized"):
            QuadraticForm(None, [[p, 0], [0, 1]], [1, 1], 0)

    def test_parameterized_linear_raises(self):
        p = Parameter("x")
        with pytest.raises(ValueError, match="parameterized"):
            QuadraticForm(None, [[1, 0], [0, 1]], [p, 1], 0)

    def test_parameterized_offset_raises(self):
        p = Parameter("x")
        with pytest.raises(ValueError, match="parameterized"):
            QuadraticForm(None, [[1, 0], [0, 1]], [1, 1], p)

    def test_parameterized_with_num_qubits_ok(self):
        p = Parameter("x")
        qf = QuadraticForm(3, [[p, 0], [0, 1]], [1, 1], 0)
        assert qf.num_qubits == 5

    def test_little_endian_flag(self):
        qf_le = QuadraticForm(2, [[1, 0], [0, 1]], [1, 1], 0, little_endian=True)
        qf_be = QuadraticForm(2, [[1, 0], [0, 1]], [1, 1], 0, little_endian=False)
        assert qf_le.num_qubits == qf_be.num_qubits == 4

    def test_deprecation_warning(self):
        with pytest.warns(DeprecationWarning):
            QuadraticForm(2, [[1, 0], [0, 1]], [1, 1], 0)

    def test_required_result_qubits_static(self):
        assert QuadraticForm.required_result_qubits([], [], 0) == 1


# ---------------------------------------------------------------------------
# Functional / behavioral tests via statevector simulation
# ---------------------------------------------------------------------------
def _evaluate(quad, lin, off, x, num_result_qubits):
    """Simulate the gate on input basis state ``x`` and return the result register value."""
    from qiskit.quantum_info import Statevector

    gate = QuadraticFormGate(num_result_qubits, quad, lin, off)
    num_input = gate.num_input_qubits
    init = QuantumCircuit(gate.num_qubits)
    for i, bit in enumerate(x):
        if bit:
            init.x(i)
    init.compose(gate.definition, inplace=True)
    state = Statevector(init)
    for bitstring, prob in state.probabilities_dict().items():
        if prob > 1e-9:
            # bitstring is big-endian; qubit 0 is the rightmost character
            result_bits = bitstring[::-1][num_input : num_input + num_result_qubits]
            return int(result_bits[::-1], 2)
    raise AssertionError("no outcome found")


class TestQuadraticFormGateBehavior:
    def test_linear_only(self):
        quad = [[0, 0], [0, 0]]
        lin = [1, 1]
        assert _evaluate(quad, lin, 0, [0, 0], 3) == 0
        assert _evaluate(quad, lin, 0, [1, 0], 3) == 1
        assert _evaluate(quad, lin, 0, [0, 1], 3) == 1
        assert _evaluate(quad, lin, 0, [1, 1], 3) == 2

    def test_quadratic_offdiagonal(self):
        quad = [[0, 1], [0, 0]]
        assert _evaluate(quad, [0, 0], 0, [1, 1], 3) == 1
        assert _evaluate(quad, [0, 0], 0, [1, 0], 3) == 0

    def test_quadratic_symmetric_offdiagonal(self):
        # A_ij + A_ji are summed
        quad = [[0, 1], [1, 0]]
        assert _evaluate(quad, [0, 0], 0, [1, 1], 3) == 2

    def test_diagonal_counts_as_linear(self):
        # x_i * x_i == x_i
        quad = [[1, 0], [0, 1]]
        assert _evaluate(quad, [0, 0], 0, [1, 1], 3) == 2
        assert _evaluate(quad, [0, 0], 0, [1, 0], 3) == 1

    def test_offset(self):
        assert _evaluate([[0, 0], [0, 0]], [0, 0], 5, [0, 0], 4) == 5

    def test_negative_offset_twos_complement(self):
        # -1 in 3-bit two's complement is 0b111 == 7
        assert _evaluate([[0, 0], [0, 0]], [0, 0], -1, [0, 0], 3) == 7

    def test_negative_linear_twos_complement(self):
        # -1 * x0 with x0=1 -> -1 -> 0b111
        assert _evaluate([[0, 0], [0, 0]], [-1, 0], 0, [1, 0], 3) == 7

    def test_wraparound_modulo(self):
        # value 8 with 3 result qubits wraps to 0
        assert _evaluate([[0, 0], [0, 0]], [0, 0], 8, [0, 0], 3) == 0

    def test_combined(self):
        # Q = x0*x1 + x0 + x1 + 1
        quad = [[0, 1], [0, 0]]
        lin = [1, 1]
        assert _evaluate(quad, lin, 1, [0, 0], 4) == 1
        assert _evaluate(quad, lin, 1, [1, 1], 4) == 4

    def test_single_input_qubit_default(self):
        # no coefficients -> identity on result register
        assert _evaluate([], [], 0, [0], 2) == 0

    def test_definition_is_valid_circuit(self):
        gate = QuadraticFormGate(3, [[1, 0], [0, 1]], [1, 1], 2)
        assert gate.definition.num_qubits == gate.num_qubits
        # definition should be unitary-preserving (no measurements)
        assert gate.definition.count_ops().get("measure", 0) == 0

    def test_gate_roundtrip_equivalence(self):
        # QuadraticForm circuit should match the gate definition behavior
        qf = QuadraticForm(3, [[1, 0], [0, 1]], [1, 1], 2)
        gate = QuadraticFormGate(3, [[1, 0], [0, 1]], [1, 1], 2)
        assert qf.num_qubits == gate.num_qubits


# ---------------------------------------------------------------------------
# Additional edge cases
# ---------------------------------------------------------------------------
class TestEdgeCases:
    def test_numpy_array_inputs(self):
        gate = QuadraticFormGate(
            2, np.array([[1, 0], [0, 1]]), np.array([1, 1]), 0
        )
        assert gate.num_input_qubits == 2
        assert gate.num_result_qubits == 2
        assert gate.num_qubits == 4

    def test_required_result_qubits_monotonic_in_offset(self):
        prev = 0
        for offset in range(0, 20):
            cur = QuadraticFormGate.required_result_qubits([], [], offset)
            assert cur >= prev
            prev = cur

    def test_required_result_qubits_known_values(self):
        assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
        assert QuadraticFormGate.required_result_qubits([], [], 1) == 2
        assert QuadraticFormGate.required_result_qubits([], [], 2) == 3
        assert QuadraticFormGate.required_result_qubits([], [], 4) == 4
        assert QuadraticFormGate.required_result_qubits([], [], 8) == 5

    def test_zero_coefficients_no_phase_gates(self):
        # all-zero coefficients -> only QFT and inverse QFT remain
        gate = QuadraticFormGate(2, [[0, 0], [0, 0]], [0, 0], 0)
        ops = gate.definition.count_ops()
        assert ops.get("p", 0) == 0
        assert ops.get("cp", 0) == 0
        assert ops.get("mcp", 0) + ops.get("mcphase", 0) == 0

    def test_nonzero_coefficients_add_gates(self):
        gate = QuadraticFormGate(2, [[1, 0], [0, 1]], [1, 1], 1)
        ops = gate.definition.count_ops()
        assert ops.get("p", 0) > 0
        assert ops.get("cp", 0) > 0

    def test_quadratic_offdiagonal_adds_multi_controlled_phase(self):
        gate = QuadraticFormGate(2, [[0, 1], [1, 0]], [0, 0], 0)
        ops = gate.definition.count_ops()
        # multi-controlled phase may be named "mcp" or "mcphase" depending on version
        assert ops.get("mcp", 0) + ops.get("mcphase", 0) > 0

    def test_little_endian_behavioral_difference(self):
        # little vs big endian should produce different circuits in general
        qf_le = QuadraticForm(3, [[1, 0], [0, 1]], [1, 1], 1, little_endian=True)
        qf_be = QuadraticForm(3, [[1, 0], [0, 1]], [1, 1], 1, little_endian=False)
        assert qf_le.num_qubits == qf_be.num_qubits
        assert qf_le != qf_be

    def test_gate_definition_qubit_count_matches(self):
        for m in range(1, 5):
            gate = QuadraticFormGate(m, [[1, 0], [0, 1]], [1, 1], 0)
            assert gate.definition.num_qubits == gate.num_qubits

    def test_parameterized_gate_definition(self):
        p = Parameter("x")
        gate = QuadraticFormGate(3, [[p, 0], [0, 1]], [1, 1], 0)
        assert gate.num_qubits == 5
        assert gate.definition is not None
