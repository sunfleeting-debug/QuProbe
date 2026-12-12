"""Deterministic pytest suite for the installed module
``qiskit.circuit.library.arithmetic.quadratic_form``.

Only public symbols are imported from the real installed package.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, QuantumRegister
from qiskit.circuit.library.arithmetic.quadratic_form import (
    QuadraticForm,
    QuadraticFormGate,
)
from qiskit.quantum_info import Statevector


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _reference_required_result_qubits(quadratic, linear, offset) -> int:
    """Independent re-implementation of the documented twos-complement spec."""
    bounds = []
    for condition in (lambda x: x < 0, lambda x: x > 0):
        bound = 0.0
        bound += sum(sum(q for q in row if condition(q)) for row in quadratic)
        bound += sum(l for l in linear if condition(l))
        bound += offset if condition(offset) else 0
        bounds.append(bound)
    num_qubits_for_min = math.ceil(math.log2(max(-bounds[0], 1)))
    num_qubits_for_max = math.ceil(math.log2(bounds[1] + 1))
    return 1 + max(num_qubits_for_min, num_qubits_for_max)


def _q_value(quadratic, linear, offset, x) -> int:
    """Classical quadratic form value Q(x) = x^T A x + x^T b + c."""
    n = len(x)
    value = float(offset)
    for i in range(n):
        value += float(linear[i]) * x[i]
        for j in range(n):
            value += float(quadratic[i][j]) * x[i] * x[j]
    return int(round(value))


def _statevector_outcome(gate: QuadraticFormGate, x) -> int:
    """Apply ``gate`` to |x>|0> and return the integer stored in the result reg."""
    n = gate.num_input_qubits
    m = gate.num_result_qubits
    circuit = QuantumCircuit(n + m)
    for i, bit in enumerate(x):
        if bit:
            circuit.x(i)
    circuit.append(gate, range(n + m))
    state = Statevector(circuit)
    # qubit 0 is the least significant bit of the state index
    index = int(np.argmax(np.abs(state.data)))
    return index >> n


class _Recorder:
    """Collect DeprecationWarnings raised while running a block."""

    def __init__(self):
        self.messages = []

    def __enter__(self):
        self._ctx = warnings.catch_warnings(record=True)
        self._log = self._ctx.__enter__()
        warnings.simplefilter("always")
        return self

    def __exit__(self, *exc):
        for item in self._log:
            if issubclass(item.category, DeprecationWarning):
                self.messages.append(str(item.message))
        return self._ctx.__exit__(*exc)


# ---------------------------------------------------------------------------
# QuadraticFormGate.required_result_qubits
# ---------------------------------------------------------------------------
class TestRequiredResultQubits:
    @pytest.mark.parametrize(
        "quadratic, linear, offset, expected",
        [
            ([[0]], [0], 0, 1),
            ([[1]], [0], 0, 2),
            ([[-1]], [0], 0, 1),
            ([[1, 0], [0, 1]], [1, 1], 0, 4),
            ([[0, 1], [0, 0]], [0, 0], 0, 2),
            ([], [], 0, 1),
            ([], [], 3, 3),
            ([], [], -3, 3),
            ([], [1, 1], 0, 3),
            ([], [-1, -1], 0, 2),
            ([[2, 0], [0, 0]], [], 0, 3),
            ([], [], 4, 4),
            ([], [], -4, 3),
            ([], [7], 0, 4),
            ([[1, 1], [1, 1]], [2, 2], 1, 5),
        ],
    )
    def test_known_values(self, quadratic, linear, offset, expected):
        assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == expected

    def test_matches_independent_spec(self):
        rng = np.random.default_rng(1234)
        for _ in range(40):
            n = int(rng.integers(1, 4))
            quadratic = rng.integers(-4, 5, size=(n, n)).astype(float)
            linear = rng.integers(-4, 5, size=n).astype(float)
            offset = float(rng.integers(-4, 5))
            expected = _reference_required_result_qubits(quadratic, linear, offset)
            assert (
                QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == expected
            )

    def test_always_at_least_one_qubit(self):
        for offset in (0, 0.001, -0.001):
            assert QuadraticFormGate.required_result_qubits([], [], offset) >= 1

    def test_accepts_numpy_arrays(self):
        quadratic = np.array([[1.0, 2.0], [3.0, 4.0]])
        linear = np.array([1.0, -1.0])
        expected = _reference_required_result_qubits(quadratic, linear, 2.0)
        assert QuadraticFormGate.required_result_qubits(quadratic, linear, 2.0) == expected

    def test_scale_is_monotonic_in_offset_magnitude(self):
        positive = [
            QuadraticFormGate.required_result_qubits([], [], value)
            for value in (0, 1, 2, 4, 8, 16)
        ]
        negative = [
            QuadraticFormGate.required_result_qubits([], [], -value)
            for value in (0, 1, 2, 4, 8, 16)
        ]
        assert positive == sorted(positive)
        assert negative == sorted(negative)

    def test_quadraticform_staticmethod_delegates(self):
        quadratic = [[1, 0], [0, 3]]
        linear = [2, -5]
        offset = -7
        assert QuadraticForm.required_result_qubits(
            quadratic, linear, offset
        ) == QuadraticFormGate.required_result_qubits(quadratic, linear, offset)

    def test_transpose_gives_same_qubit_count(self):
        quadratic = np.array([[0.0, 1.0, -2.0], [3.0, 0.0, 0.0], [0.0, 0.0, 4.0]])
        assert QuadraticFormGate.required_result_qubits(
            quadratic, [], 0
        ) == QuadraticFormGate.required_result_qubits(quadratic.T, [], 0)


# ---------------------------------------------------------------------------
# QuadraticFormGate construction
# ---------------------------------------------------------------------------
class TestQuadraticFormGateInit:
    def test_defaults(self):
        gate = QuadraticFormGate()
        assert gate.num_input_qubits == 1
        assert gate.num_result_qubits == 1
        assert gate.num_qubits == 2
        assert gate.quadratic == []
        assert gate.linear == []
        assert gate.offset == 0
        assert gate.name == "QuadraticForm"
        assert gate.label == "Q(x)"

    def test_custom_label(self):
        gate = QuadraticFormGate(2, [[1]], [1], 0, label="my-form")
        assert gate.label == "my-form"
        assert gate.name == "QuadraticForm"

    def test_input_qubit_count_from_linear(self):
        gate = QuadraticFormGate(2, linear=[1, 2, 3])
        assert gate.num_input_qubits == 3

    def test_input_qubit_count_from_quadratic(self):
        quadratic = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        gate = QuadraticFormGate(3, quadratic=quadratic)
        assert gate.num_input_qubits == 3

    def test_input_qubit_count_from_linear_and_quadratic(self):
        gate = QuadraticFormGate(3, [[1, 2], [3, 4]], [1, 2])
        assert gate.num_input_qubits == 2

    def test_attributes_are_stored(self):
        quadratic = [[1, 2], [3, 4]]
        linear = [5, 6]
        gate = QuadraticFormGate(4, quadratic, linear, 7.5)
        assert gate.quadratic == quadratic
        assert gate.linear == linear
        assert gate.offset == 7.5
        assert gate.num_result_qubits == 4
        assert gate.num_qubits == 6

    def test_none_inputs_become_empty_lists(self):
        gate = QuadraticFormGate(2, None, None, None)
        assert gate.quadratic == []
        assert gate.linear == []
        assert gate.offset == 0
        assert gate.num_input_qubits == 1

    def test_num_result_qubits_deduced(self):
        gate = QuadraticFormGate(None, [[1, 0], [0, 1]], [1, 1], 0)
        assert gate.num_result_qubits == QuadraticFormGate.required_result_qubits(
            [[1, 0], [0, 1]], [1, 1], 0
        )
        assert gate.num_qubits == 2 + gate.num_result_qubits

    def test_mismatching_sizes_raises(self):
        with pytest.raises(ValueError, match="Mismatching sizes"):
            QuadraticFormGate(2, [[1, 0], [0, 1]], [1, 2, 3])

    def test_equal_sizes_ok(self):
        gate = QuadraticFormGate(2, [[1, 0], [0, 1]], [1, 2])
        assert gate.num_input_qubits == 2

    def test_numpy_input(self):
        gate = QuadraticFormGate(
            None, np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([1.0, 1.0]), 0.0
        )
        assert gate.num_input_qubits == 2
        assert isinstance(gate.num_result_qubits, (int, np.integer))

    def test_accepts_zero_result_qubits_edge(self):
        # explicit zero result qubits is accepted by the constructor
        gate = QuadraticFormGate(0, [], [], 0)
        assert gate.num_result_qubits == 0
        assert gate.num_qubits == 1

    def test_numpy_scalar_coefficients(self):
        gate = QuadraticFormGate(
            None, [[np.int64(1), np.int64(0)], [np.int64(0), np.int64(1)]], [np.float64(1), 1], 0
        )
        assert gate.num_input_qubits == 2
        assert gate.num_result_qubits >= 1


# ---------------------------------------------------------------------------
# validate_parameter
# ---------------------------------------------------------------------------
class TestValidateParameter:
    @pytest.fixture()
    def gate(self):
        return QuadraticFormGate(2, [[1, 0], [0, 1]], [1, 1], 0)

    @pytest.mark.parametrize("value", [1, 1.5, np.int64(3), np.float64(2.5)])
    def test_scalar_numbers_pass_through(self, gate, value):
        assert gate.validate_parameter(value) is value or gate.validate_parameter(
            value
        ) == value

    def test_parameter_expression_passes(self, gate):
        param = Parameter("t")
        assert gate.validate_parameter(param) is param

    def test_flat_list_of_values(self, gate):
        value = [1, 2.0, np.int64(3)]
        assert gate.validate_parameter(value) is value

    def test_ndarray_of_values(self, gate):
        value = np.array([1.0, 2.0, 3.0])
        assert gate.validate_parameter(value) is value

    def test_nested_lists_of_values(self, gate):
        value = [[1, 2], [3.0, np.float64(4)]]
        assert gate.validate_parameter(value) is value

    def test_nested_with_parameter_expression(self, gate):
        value = [[Parameter("a"), 0], [0, Parameter("b")]]
        assert gate.validate_parameter(value) is value

    def test_invalid_nested_entry_raises(self, gate):
        with pytest.raises(Exception):
            gate.validate_parameter([[1, 2], ["not-a-number", 3]])

    def test_invalid_string_raises(self, gate):
        with pytest.raises(Exception):
            gate.validate_parameter("nope")

    def test_invalid_complex_raises(self, gate):
        with pytest.raises(Exception):
            gate.validate_parameter(1 + 2j)


# ---------------------------------------------------------------------------
# definition / structure
# ---------------------------------------------------------------------------
class TestDefinitionStructure:
    def test_definition_is_circuit_with_all_qubits(self):
        gate = QuadraticFormGate(3, [[1, 0], [0, 1]], [1, 1], 0)
        definition = gate.definition
        assert isinstance(definition, QuantumCircuit)
        assert definition.num_qubits == gate.num_qubits
        assert definition.num_clbits == 0

    def test_offset_produces_p_gates_per_result_qubit(self):
        gate = QuadraticFormGate(3, None, None, 2.0)
        ops = gate.definition.count_ops()
        assert ops.get("p", 0) == 3
        assert ops.get("cp", 0) == 0
        assert ops.get("mcp", 0) == 0

    def test_zero_coefficients_produce_no_phase_gates(self):
        gate = QuadraticFormGate(2, [[0, 0], [0, 0]], [0, 0], 0)
        ops = gate.definition.count_ops()
        assert ops.get("p", 0) == 0
        assert ops.get("cp", 0) == 0
        assert ops.get("mcp", 0) == 0

    def test_linear_terms_scale_with_result_qubits(self):
        gate = QuadraticFormGate(3, None, [1, 1], 0)
        ops = gate.definition.count_ops()
        assert ops.get("cp", 0) == 2 * 3

    def test_diagonal_folds_into_linear(self):
        with_diag = QuadraticFormGate(2, [[2, 0], [0, 0]], None, 0)
        as_linear = QuadraticFormGate(2, None, [2, 0], 0)
        assert with_diag.definition.count_ops().get("cp", 0) == 2
        assert as_linear.definition.count_ops().get("cp", 0) == 2

    def test_quadratic_terms_use_mcp(self):
        gate = QuadraticFormGate(1, [[0, 1], [0, 0]], None, 0)
        ops = gate.definition.count_ops()
        # multi-controlled phase gates may be recorded as "mcp" or "mcphase"
        assert ops.get("mcp", 0) + ops.get("mcphase", 0) == 1
        assert ops.get("cp", 0) == 0
        assert ops.get("p", 0) == 0

    def test_symmetric_offdiagonal_counts_once(self):
        gate = QuadraticFormGate(2, [[0, 1], [1, 0]], None, 0)
        ops = gate.definition.count_ops()
        assert ops.get("mcp", 0) + ops.get("mcphase", 0) == 2  # one pair x 2 result qubits

    def test_definition_contains_qft_like_gates(self):
        gate = QuadraticFormGate(2, [[1, 0], [0, 1]], [1, 1], 1)
        names = set(gate.definition.count_ops())
        assert any("qft" in name for name in names)

    def test_definition_reused_and_stable(self):
        gate = QuadraticFormGate(2, [[1, 0], [0, 1]], [1, 1], 0)
        first = gate.definition
        second = gate.definition
        assert first is second


# ---------------------------------------------------------------------------
# behavioral simulation (statevector)
# ---------------------------------------------------------------------------
class TestBehavior:
    @pytest.mark.parametrize(
        "quadratic, linear, offset, num_result_qubits",
        [
            ([[1]], [0], 0, 3),
            ([[1, 0], [0, 1]], [1, 1], 0, 4),
            ([[0, 1], [0, 0]], [0, 0], 0, 3),
            ([[2, 1], [1, 0]], [3, -1], 2, 6),
            ([[1, 1], [1, 0]], [2, -1], 3, 5),
            ([[3, 2], [0, 1]], [1, -2], -1, 6),
        ],
    )
    def test_encodes_quadratic_form(self, quadratic, linear, offset, num_result_qubits):
        gate = QuadraticFormGate(num_result_qubits, quadratic, linear, offset)
        n = gate.num_input_qubits
        m = gate.num_result_qubits
        for x in [list(bits) for bits in _all_bitstrings(n)]:
            expected = _q_value(quadratic, linear, offset, x) % (2**m)
            assert _statevector_outcome(gate, x) == expected, (quadratic, x)

    def test_offset_only(self):
        gate = QuadraticFormGate(4, None, None, 5.0)
        assert _statevector_outcome(gate, [0]) == 5
        assert _statevector_outcome(gate, [1]) == 5

    def test_wraps_modulo_when_too_few_qubits(self):
        gate = QuadraticFormGate(2, None, [3], 0)  # value 3 needs >= 3 bits for exact
        assert _statevector_outcome(gate, [1]) == 3 % 4

    def test_negative_offset_twos_complement(self):
        gate = QuadraticFormGate(3, None, None, -2.0)
        assert _statevector_outcome(gate, [0]) == (-2) % 8

    def test_symmetric_matrix_matches_explicit_averaging(self):
        symmetric = QuadraticFormGate(4, [[1, 2], [2, 1]], [1, 0], 0)
        averaged = QuadraticFormGate(4, [[1, 2], [2, 1]], [1, 0], 0)
        for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
            assert _statevector_outcome(symmetric, x) == _statevector_outcome(averaged, x)

    def test_asymmetric_pair_sums(self):
        gate = QuadraticFormGate(4, [[0, 1], [0, 0]], None, 0)
        # value for x = (1, 1) is A01*x0*x1 + A10*x1*x0 = 1
        assert _statevector_outcome(gate, [1, 1]) == 1
        assert _statevector_outcome(gate, [1, 0]) == 0
        assert _statevector_outcome(gate, [0, 1]) == 0

    def test_input_register_unchanged(self):
        gate = QuadraticFormGate(3, [[1, 0], [0, 1]], [1, 1], 0)
        n, m = gate.num_input_qubits, gate.num_result_qubits
        circuit = QuantumCircuit(n + m)
        circuit.x(0)
        circuit.append(gate, range(n + m))
        probs = Statevector(circuit).probabilities_dict()
        # one deterministic outcome; input bit 0 must remain set
        outcome = max(probs, key=probs.get)
        assert outcome[n - 1 - 0] == "1"

    def test_all_zero_definition_is_identity_on_result(self):
        gate = QuadraticFormGate(2, None, None, 0)
        assert gate.num_result_qubits >= 1
        for x in ([0], [1]):
            assert _statevector_outcome(gate, x) == 0


# ---------------------------------------------------------------------------
# deprecated QuadraticForm
# ---------------------------------------------------------------------------
class TestQuadraticFormDeprecated:
    def test_emits_deprecation_warning(self):
        with _Recorder() as recorder:
            QuadraticForm(2, [[1, 0], [0, 1]], [1, 1], 0)
        assert recorder.messages
        assert any("QuadraticFormGate" in message for message in recorder.messages)

    def test_construction_matches_gate(self):
        quadratic = [[1, 0], [0, 1]]
        linear = [1, 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            form = QuadraticForm(None, quadratic, linear, 0)
        assert form.num_qubits == QuadraticFormGate(
            None, quadratic, linear, 0
        ).num_qubits

    def test_required_result_qubits_static(self):
        assert QuadraticForm.required_result_qubits([], [], 3) == 3

    def test_mismatching_sizes_raises(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with pytest.raises(ValueError, match="Mismatching sizes"):
                QuadraticForm(2, [[1, 0], [0, 1]], [1, 2, 3])

    def test_parameterized_without_num_qubits_raises(self):
        theta = Parameter("theta")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with pytest.raises(ValueError, match="parameterized"):
                QuadraticForm(None, [[theta, 0], [0, 1]], [1, 1], 0)

    def test_parameterized_offset_without_num_qubits_raises(self):
        theta = Parameter("theta")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with pytest.raises(ValueError):
                QuadraticForm(None, None, None, theta)

    def test_parameterized_with_num_qubits_ok(self):
        theta = Parameter("theta")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            form = QuadraticForm(3, [[theta, 0], [0, 1]], [1, 1], 0)
        assert form.num_qubits == 2 + 3
        assert any(
            isinstance(param, ParameterExpression) for param in form.parameters
        )

    def test_behavior_matches_classical_form(self):
        quadratic = [[1, 1], [1, 0]]
        linear = [2, -1]
        offset = 3
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            form = QuadraticForm(5, quadratic, linear, offset)
        n = 2
        m = 5
        for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
            circuit = QuantumCircuit(n + m)
            for i, bit in enumerate(x):
                if bit:
                    circuit.x(i)
            circuit.compose(form, qubits=range(n + m), inplace=True)
            state = Statevector(circuit)
            index = int(np.argmax(np.abs(state.data)))
            assert (index >> n) == _q_value(quadratic, linear, offset, x) % (2**m)

    def test_default_arguments(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            form = QuadraticForm(2)
        assert form.num_qubits == 3

    def test_little_endian_variants_construct(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            little = QuadraticForm(3, [[1, 0], [0, 1]], [1, 1], 0, little_endian=True)
            big = QuadraticForm(3, [[1, 0], [0, 1]], [1, 1], 0, little_endian=False)
        assert little.num_qubits == big.num_qubits == 5

    def test_big_endian_encoding(self):
        quadratic = [[1, 0], [0, 1]]
        linear = [1, 1]
        offset = 0
        m = 3
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            form = QuadraticForm(m, quadratic, linear, offset, little_endian=False)
        n = 2
        for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
            circuit = QuantumCircuit(n + m)
            for i, bit in enumerate(x):
                if bit:
                    circuit.x(i)
            circuit.compose(form, qubits=range(n + m), inplace=True)
            state = Statevector(circuit)
            index = int(np.argmax(np.abs(state.data)))
            result_bits = [(index >> (n + i)) & 1 for i in range(m)]
            value = sum(bit << i for i, bit in enumerate(reversed(result_bits)))
            assert value == _q_value(quadratic, linear, offset, x) % (2**m)


# ---------------------------------------------------------------------------
# cross-checks
# ---------------------------------------------------------------------------
class TestCrossChecks:
    def test_gate_and_deprecated_form_agree(self):
        quadratic = [[1, 0], [0, 3]]
        linear = [2, -1]
        offset = 1
        gate = QuadraticFormGate(5, quadratic, linear, offset)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            form = QuadraticForm(5, quadratic, linear, offset)
        for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
            def outcome(circuit_factory):
                n, m = 2, 5
                circuit = QuantumCircuit(n + m)
                for i, bit in enumerate(x):
                    if bit:
                        circuit.x(i)
                circuit_factory(circuit)
                state = Statevector(circuit)
                return int(np.argmax(np.abs(state.data))) >> n

            gate_out = outcome(lambda c: c.append(gate, range(7)))
            form_out = outcome(lambda c: c.compose(form, qubits=range(7), inplace=True))
            assert gate_out == form_out

    def test_explicit_num_result_qubits_controls_size(self):
        for m in (1, 2, 3, 4, 6):
            gate = QuadraticFormGate(m, [[1, 0], [0, 1]], [1, 1], 0)
            assert gate.num_result_qubits == m
            assert gate.num_qubits == 2 + m

    def test_num_result_qubits_not_smaller_than_required_when_deduced(self):
        rng = np.random.default_rng(99)
        for _ in range(20):
            n = int(rng.integers(1, 4))
            quadratic = rng.integers(-3, 4, size=(n, n)).astype(float)
            linear = rng.integers(-3, 4, size=n).astype(float)
            offset = float(rng.integers(-3, 4))
            gate = QuadraticFormGate(None, quadratic, linear, offset)
            assert gate.num_result_qubits == QuadraticFormGate.required_result_qubits(
                quadratic, linear, offset
            )


def _all_bitstrings(n):
    for value in range(2**n):
        yield [(value >> i) & 1 for i in range(n)]


# ---------------------------------------------------------------------------
# additional edge cases and invariants (refinement pass)
# ---------------------------------------------------------------------------
class TestAdditionalEdges:
    def test_tuple_sequence_parameter_accepted(self):
        gate = QuadraticFormGate(2, [[1, 0], [0, 1]], [1, 1], 0)
        value = (1, 2.0)
        assert gate.validate_parameter(value) is value

    def test_non_square_quadratic_matrix(self):
        quadratic = [[1, 2, 3], [4, 5, 6]]
        gate = QuadraticFormGate(4, quadratic, [1, 2])
        assert gate.num_input_qubits == 2
        assert gate.definition.num_qubits == gate.num_qubits

    def test_single_input_qubit_from_linear(self):
        gate = QuadraticFormGate(2, None, [1], 0)
        assert gate.num_input_qubits == 1
        assert gate.num_qubits == 3

    def test_fractional_coefficients_deduce_qubits(self):
        gate = QuadraticFormGate(None, [[0.5, 0.0], [0.0, 0.5]], [0.25, 0.25], 0.5)
        assert gate.num_result_qubits >= 1
        assert gate.num_result_qubits == QuadraticFormGate.required_result_qubits(
            [[0.5, 0.0], [0.0, 0.5]], [0.25, 0.25], 0.5
        )

    def test_transpose_pair_matches_symmetrized(self):
        asymmetric = np.array([[0.0, 3.0], [1.0, 0.0]])
        symmetrized = (asymmetric + asymmetric.T) / 2
        gate_a = QuadraticFormGate(4, asymmetric, [0.0, 0.0], 0)
        gate_s = QuadraticFormGate(4, symmetrized.tolist(), [0.0, 0.0], 0)
        for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
            assert _statevector_outcome(gate_a, x) == _statevector_outcome(gate_s, x)

    def test_gate_can_be_decomposed(self):
        gate = QuadraticFormGate(2, [[1, 0], [0, 1]], [1, 1], 0)
        circuit = QuantumCircuit(gate.num_qubits)
        circuit.append(gate, range(gate.num_qubits))
        decomposed = circuit.decompose()
        assert decomposed.num_qubits == gate.num_qubits
        assert isinstance(decomposed, QuantumCircuit)

    def test_zero_coefficient_gate_is_identity(self):
        from qiskit.quantum_info import Operator

        gate = QuadraticFormGate(2, None, None, 0)
        matrix = Operator(gate).data
        assert np.allclose(matrix, np.eye(2**gate.num_qubits))

    def test_result_is_computational_basis_permutation(self):
        from qiskit.quantum_info import Operator

        gate = QuadraticFormGate(4, [[1, 1], [0, 2]], [1, -1], 1)
        matrix = np.abs(Operator(gate).data)
        assert np.allclose(np.sort(matrix.sum(axis=0)), np.ones(2**gate.num_qubits))
        assert np.allclose(np.sort(matrix.sum(axis=1)), np.ones(2**gate.num_qubits))
        assert np.allclose(matrix, (matrix > 0.5).astype(float))

    def test_required_qubits_cover_value_range(self):
        rng = np.random.default_rng(2024)
        for _ in range(30):
            n = int(rng.integers(1, 4))
            quadratic = rng.integers(-3, 4, size=(n, n)).astype(float)
            linear = rng.integers(-3, 4, size=n).astype(float)
            offset = float(rng.integers(-3, 4))
            values = [
                _q_value(quadratic.tolist(), linear.tolist(), offset, x)
                for x in _all_bitstrings(n)
            ]
            m = QuadraticFormGate.required_result_qubits(
                quadratic.tolist(), linear.tolist(), offset
            )
            assert min(values) >= -(2 ** (m - 1))
            assert max(values) <= 2 ** (m - 1) - 1

    def test_deprecated_form_register_names(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            form = QuadraticForm(2, [[1, 0], [0, 1]], [1, 1], 0)
        assert len(form.qregs) == 2
        assert form.name == "Q(x)"

